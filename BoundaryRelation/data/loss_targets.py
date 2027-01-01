"""Conservative two-view supervision for cached SuperPoint detections."""
from pathlib import Path

import numpy as np
import torch


def read_depth(path, scale):
    path = Path(path)
    if path.suffix.lower() == '.npy':
        depth = np.load(path, allow_pickle=False)
    else:
        import h5py
        with h5py.File(path, 'r') as f:
            depth = f['depth'][()]
    if depth.ndim != 2:
        raise ValueError(f'Expected 2D depth at {path}')
    return torch.as_tensor(depth, dtype=torch.float64) * scale


def sample_depth(depth, points, size):
    # Resize mapping of pixel centers for aligned maps of a different resolution.
    h, w = depth.shape
    uv = ((points + .5) * points.new_tensor([w, h]) / size).floor().long()
    x, y = uv.unbind(-1)
    return depth[y.clamp(0, h-1), x.clamp(0, w-1)]


def project(source, target, depths, k, dest_k, r, t, cfg):
    p = source['keypoints'].double()
    q = target['keypoints'].double()
    size = target['image_size'].double()
    z = sample_depth(depths[0], p, source['image_size'])
    ok = (z > 0) & torch.isfinite(z)
    rays = torch.nn.functional.pad(p, (0, 1), value=1.) @ torch.linalg.inv(k).T
    xyz = (rays * z[:, None]) @ r.T + t
    ok &= (xyz[:, 2] > 1e-8) & torch.isfinite(xyz).all(1)
    uvz = xyz @ dest_k.T
    xy = uvz[:, :2] / uvz[:, 2:].clamp_min(1e-8)
    inside = ((xy >= 0) & (xy < size)).all(1)
    dst = sample_depth(depths[1], xy, size)
    consistent = (dst > 0) & torch.isfinite(dst) & (
        (dst - xyz[:, 2]).abs() <= cfg['depth_tolerance'] * dst)
    visible = ok & inside & consistent
    dist, ids = torch.cdist(xy.nan_to_num(), q).min(1)
    margin = cfg['negative_radius']
    outside = ((xy < -margin) | (xy >= size + margin)).any(1)
    # Unknown depth, inconsistent depth and the radius gap are ignored.
    negative = (ok & outside) | (visible & (dist > margin))
    return ids, visible & (dist <= cfg['gt_radius']), negative


def targets(a, b, gt, row, root, cfg, need_neg, rebuild):
    m, n = len(a['keypoints']), len(b['keypoints'])
    neg0, neg1 = torch.zeros(m, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    if rebuild or need_neg:
        if not rebuild and 'unmatched0' in row and 'unmatched1' in row:
            for mask, name in [(neg0, 'unmatched0'), (neg1, 'unmatched1')]:
                indices = torch.as_tensor(row[name])
                if indices.numel():
                    if indices.dtype != torch.long or indices.ndim != 1 or (
                            (indices < 0) | (indices >= len(mask))).any():
                        raise ValueError(f'Invalid {name} indices')
                    mask[indices] = True
        else:
            if not all(row.get(k) for k in ('depth0', 'depth1')):
                raise ValueError('Provide depth0/depth1 or explicit unmatched0/unmatched1 indices')
            depths = [read_depth(root / row[k], cfg['depth_scale']) for k in ('depth0', 'depth1')]
            k0, k1, r, t = [torch.as_tensor(row[k], dtype=torch.float64)
                            for k in ('K0', 'K1', 'R', 't')]
            t = t.reshape(3)
            j, v0, neg0 = project(a, b, depths, k0, k1, r, t, cfg)
            i, v1, neg1 = project(b, a, depths[::-1], k1, k0, r.T, -r.T @ t, cfg)
            if rebuild:
                keep = v0 & v1[j] & (i[j] == torch.arange(m))
                gt = torch.stack([torch.arange(m)[keep], j[keep]], 1)
    if gt.ndim != 2 or gt.shape[1] != 2 or gt.dtype != torch.long:
        raise ValueError('Expected int64 GT [K,2]')
    if len(gt):
        i, j = gt.unbind(1)
        if (gt < 0).any() or i.max() >= m or j.max() >= n:
            raise ValueError('Invalid GT keypoint index')
        # Cached positives take priority. Missing positives alone never imply unmatched.
        neg0[i], neg1[j] = False, False
    return gt, neg0, neg1
