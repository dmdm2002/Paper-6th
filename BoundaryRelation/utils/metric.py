import torch
import torch.nn.functional as F

from models.layer.boundary import variants


@torch.no_grad()
def e0(loader, radius):
    """동일한 GT와 appearance hard negative 집합에서 각 feature의 식별력 비교."""
    totals = {key: torch.zeros(3, dtype=torch.float64)
              for key in ('appearance', 'point', 'self_feat', 'other', 'both', 'relation')}
    count = positives = 0
    for a, b, gt in loader:
        i, j = gt[0].unbind(1)
        positives += len(i)
        valid = a['valid'][0, i] & b['valid'][0, j]
        i, j = i[valid], j[valid]
        if not len(i):
            continue
        q = b['keypoints'][0]
        x = F.normalize(a['descriptors'][0, i], dim=-1)
        y = F.normalize(b['descriptors'][0], dim=-1)
        allowed = (torch.cdist(q[j], q) > radius) & b['valid'][0][None]
        scores = (x @ y.T).masked_fill(~allowed, -torch.inf)
        keep = allowed.any(1)
        i, j, k = i[keep], j[keep], scores.argmax(1)[keep]
        count += len(i)
        left, right = variants(a), variants(b)

        def compare(target):
            sim = {'appearance': (x[keep] * y[target]).sum(-1)}
            for key in ('point', 'self_feat', 'other', 'relation'):
                sim[key] = (left[key][0, i] * right[key][0, target]).sum(-1)
            sim['both'] = (sim['self_feat'] + sim['other']) / 2
            return sim

        pos, neg = compare(j), compare(k)
        for key in totals:
            win = (pos[key] > neg[key]).float() + .5 * (pos[key] == neg[key]).float()
            totals[key] += torch.stack([pos[key].sum(), neg[key].sum(), win.sum()])
    if not count:
        raise ValueError('E0 requires GT pairs and valid hard negatives')
    result = {'gt': positives, 'evaluated': count, 'coverage': count / positives}
    for key, values in totals.items():
        pos, neg, rank = (values / count).tolist()
        result[key] = dict(positive=pos, negative=neg, gap=pos-neg, ranking=rank)
    return result
