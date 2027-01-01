"""Controlled L0-L4 ablations for D5. See LOSS_EXPERIMENT.md."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.dataset import PairDataset
from data.loss_targets import targets
from gate_ablation import read_manifest, write_csv, pose_error, auc, THRESHOLDS
from loss.geometry import EXPERIMENTS, fundamental, objective, sampson_cost
from models.matcher.relation_glue import RelationGlue
from relation_gate_sweep import summarize
from utils.config import get_configs, save_configs


def views(pair, device):
    return [{k: v[None].to(device) for k, v in view.items()} for view in pair]


def prepare_targets(dataset, rows, args, cfg):
    labels, stats = [], []
    need_neg = any(EXPERIMENTS[g][0] for g in args.groups)
    for idx, row in enumerate(rows):
        a, b, gt = dataset[idx]
        try:
            gt, n0, n1 = targets(a, b, gt, row, args.train_manifest.parent, cfg,
                                 need_neg, args.rebuild_gt)
        except Exception as exc:
            raise ValueError(f'Train pair {row["pair_id"]}: {exc}') from exc
        labels.append((gt, n0, n1, fundamental(row)))
        stats.append(dict(index=idx, pair_id=row['pair_id'], positives=len(gt),
                          unmatched0=int(n0.sum()), unmatched1=int(n1.sum()),
                          used=int(len(gt) > 0)))
    write_csv(args.out/'supervision.csv', stats)
    if not any(s['used'] for s in stats):
        raise ValueError('No training positives. Check camera/depth alignment or use --rebuild-gt.')
    if need_neg and not any(s['used'] and (s['unmatched0'] or s['unmatched1']) for s in stats):
        raise ValueError('No confirmed unmatched points. Check supervision.csv.')
    print('Training pairs with positives:', sum(s['used'] for s in stats), '/', len(stats))
    return labels


def train(args, cfg, model):
    dataset = PairDataset(args.path/'cache'/'train', 'D5', cfg['seed'])
    rows = read_manifest(args.train_manifest, dataset.files)
    labels = prepare_targets(dataset, rows, args, cfg)
    device = cfg['device']
    for group in args.groups:
        dest = args.out/group
        dest.mkdir()
        # Only the three scalar D5 gates change. Reset both weights and optimizer.
        with torch.no_grad():
            for gate in model.bias.parameters():
                gate.zero_()
        opt = torch.optim.AdamW(model.bias.parameters(), lr=cfg['lr'],
                                weight_decay=cfg['weight_decay'])
        rng = torch.Generator().manual_seed(cfg['seed'])
        save_configs(dict(cfg, experiment=group), dest/'train_parameters.yml')
        use_u, use_g, use_b = EXPERIMENTS[group]
        history, gradients = [], []
        for epoch in range(cfg['epoch']):
            total = torch.zeros(5, device=device)
            steps = 0
            for idx in torch.randperm(len(dataset), generator=rng).tolist():
                gt, n0, n1, f = labels[idx]
                if not len(gt):
                    continue
                a, b, _ = dataset[idx]
                left, right = views((a, b), device)
                opt.zero_grad(set_to_none=True)
                scores = model(left, right)['log_assignment']
                negatives = (n0.to(device), n1.to(device)) if use_u else None
                geometry = sampson_cost(left['keypoints'][0], right['keypoints'][0],
                                        f.to(device), cfg['sampson_tau']) if use_g else None
                # Same differentiable shared bias, computed only once for the penalty.
                bias = model.bias(left, right) if use_b else None
                def audit(term, weighted):
                    gates = model.bias.gates
                    grad = torch.autograd.grad(weighted, tuple(gates.values()), retain_graph=True)
                    gradients.append(dict(epoch=epoch+1, index=idx, term=term,
                                          weighted=weighted.item(),
                                          **{k: v.item() for k, v in zip(gates.keys(), grad)}))

                loss, components = objective(group, scores, gt[None].to(device), cfg,
                                             negatives, geometry, bias,
                                             audit if steps < args.audit_steps else None)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f'{group} pair {idx}: nonfinite loss')
                loss.backward()
                if not all(p.grad is not None and torch.isfinite(p.grad).all()
                           for p in model.bias.parameters()):
                    raise FloatingPointError(f'{group} pair {idx}: invalid gate gradient')
                opt.step()
                total += components
                steps += 1
                del scores, loss, geometry, bias
            names = ('positive', 'unmatched', 'geometry', 'bias', 'total')
            gates = {k: p.item() for k, p in model.bias.gates.items()}
            item = dict(epoch=epoch+1, steps=steps, **dict(zip(names, (total/steps).tolist())), **gates)
            history.append(item)
            print(group, item, flush=True)
            write_csv(dest/'history.csv', history)
            if gradients:
                write_csv(dest/'gradient_audit.csv', gradients)
            torch.save(model.bias.state_dict(), dest/'gates.pt')
            torch.save(model.bias.state_dict(), dest/f'epoch_{epoch+1:03d}.pt')


@torch.inference_mode()
def evaluate(args, cfg, model):
    from loss import matching_loss

    dataset = PairDataset(args.path/'cache'/args.split, 'D5', cfg['seed'])
    rows = read_manifest(args.val_manifest, dataset.files)
    states = {g: torch.load(args.out/g/'gates.pt', map_location='cpu', weights_only=True)
              for g in args.groups}
    records = {g: [] for g in states}
    for idx, row in enumerate(rows):
        a, b, gt = dataset[idx]
        if args.rebuild_gt:
            gt, _, _ = targets(a, b, gt, row, args.val_manifest.parent, cfg, False, True)
        left, right = views((a, b), cfg['device'])
        u, v = gt.unbind(1)
        for group, state in states.items():
            model.bias.load_state_dict(state)
            pred = model(left, right)
            m = pred['matches0'][0].cpu()
            i = torch.where(m >= 0)[0]
            xy = torch.cat((a['keypoints'][i], b['keypoints'][m[i]]), 1).numpy()
            err = pose_error(xy, row, args.ransac_px, cfg['seed']+idx)
            nll = matching_loss(pred['log_assignment'], gt[None].to(cfg['device'])).item() if len(gt) else ''
            records[group].append(dict(index=idx, pair_id=row['pair_id'], scene=row.get('scene', ''),
                                       group=group, matches=len(i), gt=len(gt), correct=int((m[u] == v).sum()),
                                       nll=nll, pose_error_deg=err))
        if (idx+1) % 50 == 0:
            print('Evaluated', idx+1, '/', len(rows), flush=True)
    dest = args.out / args.split
    dest.mkdir(exist_ok=True)
    summary = [summarize(g, states[g], data) for g, data in records.items()]
    write_csv(dest/'summary.csv', summary)
    write_csv(dest/'pairs.csv', [record for data in records.values() for record in data])
    for item in summary:
        print(item)
    ci = paired_intervals(records, args.bootstrap, cfg['seed'])
    if ci:
        write_csv(dest/'paired_ci.csv', ci)


def paired_intervals(records, repeats, seed):
    """Same resampled pair indices for all models; pointwise percentile intervals."""
    contrasts = [(a, b) for a, b in [('L1','L0'), ('L2','L0'), ('L3','L0'), ('L4','L0'),
                                    ('L3','L1'), ('L3','L2'), ('L4','L3')]
                 if a in records and b in records]
    if not repeats or not contrasts:
        return []
    errors = {g: np.array([r['pose_error_deg'] for r in rows]) for g, rows in records.items()}
    rng = np.random.default_rng(seed)
    n = len(next(iter(errors.values())))
    draws = {g: [] for g in records}
    for start in range(0, repeats, 128):
        idx = rng.integers(n, size=(min(128, repeats-start), n))
        for g, e in errors.items():
            sample = e[idx]
            draws[g].append(np.stack([auc(sample, t) for t in THRESHOLDS], axis=1))
    draws = {g: np.concatenate(v) for g, v in draws.items()}
    ci = []
    for a, b in contrasts:
        lo, hi = np.quantile(draws[a] - draws[b], [.025, .975], axis=0)
        for j, t in enumerate(THRESHOLDS):
            ci.append(dict(comparison=f'{a}-{b}', threshold=t,
                           delta=auc(errors[a], t)-auc(errors[b], t),
                           low95=lo[j], high95=hi[j]))
    return ci


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path, default=Path('outputs'))
    parser.add_argument('--out', type=Path)
    parser.add_argument('--task', choices=['train', 'eval', 'all'], default='all')
    parser.add_argument('--groups', nargs='+', choices=tuple(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument('--config', default='configs.yml')
    parser.add_argument('--loss-config', default='loss_configs.yml')
    parser.add_argument('--train-manifest', type=Path, default=Path('manifests/train.jsonl'))
    parser.add_argument('--val-manifest', type=Path, help='Default: manifests/<split>.jsonl')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--rebuild-gt', action='store_true', help='Use mutual depth reprojection instead of cached positives')
    parser.add_argument('--device')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--audit-steps', type=int, default=3, help='Per-loss gate gradients per epoch')
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--ransac-px', type=float, default=1.)
    args = parser.parse_args()
    args.val_manifest = args.val_manifest or Path('manifests') / f'{args.split}.jsonl'
    args.out = args.out or args.path/'loss_ablation'
    if len(set(args.groups)) != len(args.groups):
        parser.error('Duplicate groups')
    if args.task == 'eval':
        cfg = get_configs(args.out/'settings.yml')
        args.rebuild_gt = cfg['rebuild_gt']
    else:
        cfg = {**get_configs(args.config), **get_configs(args.loss_config)}
        cfg['rebuild_gt'] = args.rebuild_gt
        if args.epochs is not None:
            cfg['epoch'] = args.epochs
    if args.device:
        cfg['device'] = args.device
    if not (cfg['epoch'] > 0 and 0 < cfg['gt_radius'] < cfg['negative_radius']
            and 0 < cfg['depth_tolerance'] < 1 and cfg['sampson_tau'] > 0
            and cfg['depth_scale'] > 0 and args.audit_steps >= 0 and args.bootstrap >= 0 and args.ransac_px > 0
            and all(cfg[k] > 0 for k in ('geo_weight', 'bias_weight', 'unmatched_weight'))):
        parser.error('Invalid training/evaluation parameters')
    if args.task != 'eval':
        args.out.mkdir(parents=True, exist_ok=False)
        save_configs(cfg, args.out/'settings.yml')
    (args.out/f'{args.task}_args.json').write_text(json.dumps(vars(args), default=str, indent=2),
                                                  encoding='utf-8')
    torch.manual_seed(cfg['seed'])
    model = RelationGlue('D5', weighted=cfg['weighted']).to(cfg['device']).eval()
    if args.task != 'eval':
        train(args, cfg, model)
    if args.task != 'train':
        evaluate(args, cfg, model)


if __name__ == '__main__':
    main()
