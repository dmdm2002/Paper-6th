"""Single-pair losses for the frozen LightGlue D5 gate experiment."""
import torch
import torch.nn.functional as F

from loss import matching_loss


# Unmatched NLL, robust geometry, centered bias penalty
EXPERIMENTS = {'L0': (False, False, False), 'L1': (True, False, False),
               'L2': (False, True, False), 'L3': (True, True, False),
               'L4': (True, True, True)}


def fundamental(row):
    """Pixel coordinates. X1 = R @ X0 + t. Preserve t scale for depth elsewhere."""
    k0, k1, r, t = [torch.as_tensor(row[k], dtype=torch.float64)
                    for k in ('K0', 'K1', 'R', 't')]
    x, y, z = t.reshape(3).tolist()
    skew = t.new_tensor([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    f = torch.linalg.inv(k1).T @ skew @ r @ torch.linalg.inv(k0)
    norm = f.norm()
    if not torch.isfinite(norm) or norm == 0:
        raise ValueError('Degenerate fundamental matrix')
    return (f / norm).float()


@torch.no_grad()
def sampson_cost(x0, x1, f, tau):
    """x0 [N,2], x1 [M,2]. Return bounded [N,M] cost and nondegenerate mask."""
    p, q = F.pad(x0.float(), (0, 1), value=1.), F.pad(x1.float(), (0, 1), value=1.)
    line1, line0 = p @ f.T, q @ f
    num = (line1 @ q.T).square()
    den = line1[:, :2].square().sum(1)[:, None] + line0[:, :2].square().sum(1)[None, :]
    valid = (den > 0) & torch.isfinite(num) & torch.isfinite(den)
    cost = num / (num + tau**2 * den).clamp_min(torch.finfo(num.dtype).tiny)
    return cost.masked_fill(~valid, 0), valid


def geometry_loss(scores, geometry):
    cost, valid = geometry
    # Weight every non-dustbin candidate before thresholding. Keep denominator differentiable.
    weights = scores[0, :-1, :-1].float().exp() * valid
    return (weights * cost).sum() / weights.sum().clamp_min(1e-12)


def unmatched_loss(scores, neg0, neg1):
    # Empty side contributes zero, weights remain 0.5 per direction.
    def masked_mean(x, mask):
        return -(x * mask).sum() / mask.sum().clamp_min(1)
    return .5 * (masked_mean(scores[0, :-1, -1], neg0)
                 + masked_mean(scores[0, -1, :-1], neg1))


def bias_loss(bias):
    return .5 * (bias.var(dim=-1, unbiased=False).mean()
                 + bias.var(dim=-2, unbiased=False).mean())


def objective(group, scores, gt, cfg, negatives=None, geometry=None, bias=None, audit=None):
    use_u, use_g, use_b = EXPERIMENTS[group]
    pos = matching_loss(scores, gt)
    zero = pos.new_zeros(())
    u = unmatched_loss(scores, *negatives) if use_u else zero
    g = geometry_loss(scores, geometry) if use_g else zero
    b = bias_loss(bias) if use_b else zero
    total = pos + cfg['unmatched_weight']*u + cfg['geo_weight']*g + cfg['bias_weight']*b
    if audit is not None:
        audit('positive', pos)
        if use_u:
            audit('unmatched', cfg['unmatched_weight']*u)
        if use_g:
            audit('geometry', cfg['geo_weight']*g)
        if use_b:
            audit('bias', cfg['bias_weight']*b)
    return total, torch.stack((pos, u, g, b, total)).detach()
