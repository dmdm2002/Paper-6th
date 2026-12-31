import json
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader


def ground_truth(row, a, b, radius):
    """원본 xy 좌표의 H 또는 [x0,y0,x1,y1]에서 상호 유일한 양성 쌍을 생성."""
    p, q = a['keypoints'], b['keypoints']
    if 'H' in row:
        h = torch.as_tensor(row['H'], dtype=p.dtype).reshape(3, 3)
        uv = torch.cat((p, torch.ones_like(p[:, :1])), 1) @ h.T
        ok = uv[:, 2].abs() > 1e-7
        i = torch.where(ok)[0]
        xy = uv[ok, :2] / uv[ok, 2:]
    elif 'xyxy' in row:
        gt = torch.as_tensor(row['xyxy'], dtype=p.dtype).reshape(-1, 4)
        d, i = torch.cdist(gt[:, :2], p).min(1)
        ok = d <= radius
        i, xy = i[ok], gt[ok, 2:]
    else:
        return torch.empty(0, 2, dtype=torch.long)
    if not len(i):
        return torch.empty(0, 2, dtype=torch.long)
    dist = torch.cdist(xy, q)
    d, j = dist.min(1)
    keep = (d <= radius) & (dist.argmin(0)[j] == torch.arange(len(i)))
    # 중복 source 검출은 오차가 작은 쌍을 사용
    pairs = {}
    for k in d.argsort().tolist():
        if keep[k]:
            pairs.setdefault(int(i[k]), int(j[k]))
    return torch.tensor(list(pairs.items()), dtype=torch.long).reshape(-1, 2)


def prepare(config, manifest, root):
    from models.dinov2 import Extractor
    extractor = Extractor(config)
    manifest = Path(manifest)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.glob('*.pt')):
        raise FileExistsError('Use a new cache directory to avoid mixing runs')
    for idx, line in enumerate(manifest.read_text(encoding='utf-8').splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        views = []
        for k in ('0', '1'):
            view, _ = extractor(manifest.parent / row['image'+k])
            # D7: 외부 donor map을 원본 좌표계로 재표본화
            if 'wrong'+k in row:
                _, z = extractor(manifest.parent / row['wrong'+k])
                wrong = extractor.sampler(z, view['keypoints'], view['image_size'])
                view.update({'wrong_'+name: value.cpu() for name, value in wrong.items()})
            views.append(view)
        gt = ground_truth(row, *views, config['gt_radius'])
        torch.save((*views, gt), root / f'{idx:07d}.pt')
        print(idx, 'keypoints', [len(v['keypoints']) for v in views], 'GT', len(gt))


class PairDataset(Dataset):
    def __init__(self, root, mode, seed):
        self.files = sorted(Path(root).glob('*.pt'))
        if not self.files:
            raise ValueError(f'No cache files in {root}')
        self.mode, self.seed = mode, seed

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        a, b, gt = torch.load(self.files[idx], map_location='cpu', weights_only=True)
        rng = torch.Generator().manual_seed(self.seed + idx)
        for view in (a, b):
            if self.mode == 'D6':
                ids = torch.where(view['valid'])[0]
                view['other'][ids] = view['other'][ids[torch.randperm(len(ids), generator=rng)]]
            if self.mode == 'D7':
                if 'wrong_valid' not in view:
                    raise ValueError('D7 requires wrong0 and wrong1 donor images')
                view.update({k[6:]: v for k, v in view.items() if k.startswith('wrong_')})
            for k in list(view):
                if k.startswith('wrong_'):
                    del view[k]
        return a, b, gt


def get_loader(config, split, shuffle=False):
    dataset = PairDataset(Path(config['path']) / 'cache' / split,
                          config['model_name'], config['seed'])
    return DataLoader(dataset, batch_size=1, shuffle=shuffle)
