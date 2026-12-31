import torch
import torch.nn as nn
import torch.nn.functional as F


class BoundarySampler(nn.Module):
    """DINOv2 patch grid의 인접 feature 차이로 경계 후보를 구성한다."""

    def __init__(self, radius=32., offset=14., min_jump=0.15, min_norm=0.05):
        super().__init__()
        if radius <= 0 or offset <= 0 or not 0 <= min_jump <= 2 or min_norm <= 0:
            raise ValueError('Invalid boundary parameters')
        self.radius, self.offset = radius, offset
        self.min_jump, self.min_norm = min_jump, min_norm

    @staticmethod
    def sample(z, xy, wh):
        # 원본 이미지 픽셀 중심 -> align_corners=False grid
        grid = 2 * (xy + 0.5) / wh - 1
        x = F.grid_sample(z[None], grid[None, None], padding_mode='border',
                          align_corners=False)[0, :, 0].T
        return F.normalize(x, dim=-1)

    def forward(self, z, points, size):
        """z [C,Hg,Wg], points [N,2] xy, size [width,height]."""
        z = F.normalize(z.float(), dim=0)
        wh = torch.as_tensor(size, device=z.device, dtype=z.dtype)
        points = points.to(z)
        _, h, w = z.shape
        step = wh / z.new_tensor([w, h])
        point = self.sample(z, points, wh)
        # 각 수평/수직 patch 쌍의 중점을 경계 후보로 사용
        dx = 1 - (z[:, :, 1:] * z[:, :, :-1]).sum(0)
        dy = 1 - (z[:, 1:] * z[:, :-1]).sum(0)
        hx = (dx >= self.min_jump).nonzero().flip(1).to(z)
        hy = (dy >= self.min_jump).nonzero().flip(1).to(z)
        centers = torch.cat((hx + z.new_tensor([1., .5]),
                             hy + z.new_tensor([.5, 1.]))) * step - .5
        if not len(centers):
            zeros = torch.zeros_like(point)
            return dict(point=point, self_feat=zeros, other=zeros, valid=points.new_zeros(
                len(points), dtype=torch.bool), distance=points.new_full((len(points),), float('inf')),
                normal=torch.zeros_like(points))

        normals = torch.cat((z.new_tensor([[1., 0.]]).expand(len(hx), 2),
                             z.new_tensor([[0., 1.]]).expand(len(hy), 2)))
        # N x 전체 후보 행렬의 peak memory 제한
        nearest = [torch.cdist(p, centers).min(1) for p in points.split(512)]
        distance, index = [torch.cat(x) for x in zip(*nearest)]
        q, n = centers[index], normals[index]
        side = ((q - points) * n).sum(-1, keepdim=True)
        n = n * side.sign()
        a, b = q - self.offset * n, q + self.offset * n
        s, o = self.sample(z, a, wh), self.sample(z, b, wh)
        valid = (distance <= self.radius) & (side[:, 0].abs() > 1e-4)
        valid &= ((a >= 0) & (a <= wh-1) & (b >= 0) & (b <= wh-1)).all(-1)
        valid &= (s - o).norm(dim=-1) >= self.min_norm
        return dict(point=point, self_feat=s, other=o, valid=valid,
                    distance=distance, normal=n)


def variants(tokens):
    s, o = tokens['self_feat'], tokens['other']
    diff = s - o
    return dict(point=tokens['point'], self_feat=s, other=o,
                relation=F.normalize(diff, dim=-1), strength=diff.norm(dim=-1) / 2)


class RelationBias(nn.Module):
    # D0: LightGlue, D1: point, D2: self, D3: 양쪽, D4: 차분, D5: 전체
    modes = {'D0': (), 'D1': ('point',), 'D2': ('self_feat',),
             'D3': ('self_feat', 'other'), 'D4': ('relation',),
             'D5': ('self_feat', 'other', 'relation')}

    def __init__(self, mode, weighted=False):
        super().__init__()
        self.names = self.modes[mode]
        self.weighted = weighted
        self.gates = nn.ParameterDict({k: nn.Parameter(torch.zeros(())) for k in self.names})

    def forward(self, left, right):
        if not self.names:
            return None
        a, b = variants(left), variants(right)
        bias = sum(self.gates[k] * (a[k] @ b[k].transpose(-1, -2)) for k in self.names)
        if 'point' not in self.names:
            wa, wb = left['valid'].float(), right['valid'].float()
            if self.weighted:
                wa, wb = wa * a['strength'], wb * b['strength']
            bias = bias * wa.unsqueeze(-1) * wb.unsqueeze(-2)
        return bias.unsqueeze(1)  # [B,1,N,M] 모든 head/layer에서 공유
