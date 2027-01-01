"""D5 Relation Gate Sweep. Run inside BoundaryRelation.

python relation_gate_sweep.py --path outputs --manifest manifests/val.jsonl --plot
python relation_gate_sweep.py --path outputs --export-only --out gate_exports
python relation_gate_sweep.py --path outputs --groups S4 S6 S8 --out quick

S4 = learned, S6 = zero, S8 = sign-flipped. Other layers and gates stay fixed.
Use the exact JSONL order and RANSAC threshold used for gate_ablation.py.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from gate_ablation import KEYS, THRESHOLDS, auc, gate_states, pose_error, read_manifest, write_csv
from loss import matching_loss


GRID = (-2., -1.5, -1., -.75, 'learned', -.25, 0., .25, 'flip', .75, 1., 1.5, 2.)
GROUPS = tuple(f'S{i}' for i in range(len(GRID)))


def sweep_states(original, groups=GROUPS):
    base = gate_states(original, ['G7'])['G7']
    learned = base[KEYS[2]]
    states = {}
    for group in groups:
        value = GRID[GROUPS.index(group)]
        state = {k: v.clone() for k, v in base.items()}
        if value == 'flip':
            state[KEYS[2]].neg_()
        elif value != 'learned':
            state[KEYS[2]] = learned.new_tensor(value)
        states[group] = state
    return states


def summarize(group, state, records):
    n = sum(r['gt'] for r in records)
    m = sum(r['matches'] for r in records)
    correct = sum(r['correct'] for r in records)
    labeled = [r for r in records if r['gt']]
    result = dict(group=group, **{k.split('.')[-1]: float(v) for k, v in state.items()},
                  pairs=len(records), labeled_pairs=len(labeled), matches=m, correct=correct,
                  gt=n, precision=correct/m if m else '', recall=correct/n if n else '',
                  nll_pair=np.mean([r['nll'] for r in labeled]) if n else '',
                  nll_gt=sum(r['nll']*r['gt'] for r in labeled)/n if n else '')
    if records[0]['pose_error_deg'] != '':
        errors = np.array([r['pose_error_deg'] for r in records])
        result.update({f'auc{t}': auc(errors, t) for t in THRESHOLDS})
        result.update(median_deg=np.median(errors), failed=int(np.isinf(errors).sum()))
    return result


def intervals(results, repeats, seed):
    """Joint pair bootstrap. Report pointwise intervals against learned and zero."""
    rng = np.random.default_rng(seed)
    n = len(next(iter(results.values())))
    refs = [g for g in ('S4', 'S6') if g in results]
    contrasts = [(g, ref) for ref in refs for g in results if g != ref]
    if not contrasts or not repeats:
        return []
    values = {}
    for g, rows in results.items():
        values[g] = {}
        if any(r['gt'] for r in rows):
            values[g]['nll_pair'] = np.array([r['nll'] if r['gt'] else np.nan for r in rows])
        if rows[0]['pose_error_deg'] != '':
            e = np.array([r['pose_error_deg'] for r in rows])
            for t in THRESHOLDS:
                values[g][f'auc{t}'] = e
    draws = {g: {} for g in results}
    for start in range(0, repeats, 128):
        indices = rng.integers(n, size=(min(128, repeats-start), n))
        for g, metrics in values.items():
            for key, arr in metrics.items():
                sample = arr[indices]
                if key == 'nll_pair':
                    count = np.isfinite(sample).sum(1)
                    scores = np.nansum(sample, axis=1) / np.where(count, count, np.nan)
                else:
                    scores = auc(sample, int(key[3:]))
                draws[g].setdefault(key, []).append(scores)
    output = []
    for g, ref in contrasts:
        for key in values[g]:
            d = np.concatenate(draws[g][key]) - np.concatenate(draws[ref][key])
            d = d[np.isfinite(d)]
            if not len(d):
                continue
            lo, hi = np.quantile(d, [.025, .975])
            def estimate(x):
                return np.nanmean(x) if key == 'nll_pair' else auc(x, int(key[3:]))
            output.append(dict(comparison=f'{g}-{ref}', metric=key,
                               delta=estimate(values[g][key])-estimate(values[ref][key]),
                               low95=lo, high95=hi, draws=len(d)))
    return output


def plot_summary(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = sorted(rows, key=lambda r: r['relation'])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for ax, key in zip(axes.flat, ('nll_pair', 'auc5', 'auc10', 'auc20')):
        series = [(r['relation'], r[key]) for r in rows if r.get(key, '') != '']
        ax.set_title('Mean positive NLL per pair (lower)' if key == 'nll_pair'
                     else f'Pose AUC @{key[3:]}° (higher)')
        if not series:
            ax.text(.5, .5, 'No labels or pose metadata', ha='center', transform=ax.transAxes)
            continue
        x, y = zip(*series)
        ax.plot(x, y, 'o-', color='#176b79')
        ax.axvline(0, ls=':', color='gray')
        for r in rows:
            if r['group'] in ('S4', 'S6', 'S8'):
                ax.annotate(r['group'], (r['relation'], r[key]), xytext=(3, 6),
                            textcoords='offset points')
        ax.set_xlabel('Relation gate')
        ax.margins(y=.2)
        ax.ticklabel_format(axis='y', useOffset=False)
        ax.grid(alpha=.18)
    fig.savefig(path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def evaluate(args, states, folder):
    from data.dataset import get_loader
    from models.matcher.relation_glue import RelationGlue
    from utils.config import get_configs

    default = args.checkpoint.parent / 'train_parameters.yml'
    cfg = get_configs(args.config or (default if default.exists() else 'configs.yml'))
    cfg.update(path=str(args.path), model_name='D5')
    device = args.device or cfg['device']
    seed = int(cfg['seed'])
    torch.manual_seed(seed)
    loader = get_loader(cfg, args.split, shuffle=False)
    manifest = read_manifest(args.manifest, loader.dataset.files) if args.manifest else None
    model = RelationGlue('D5', weighted=cfg['weighted']).to(device).eval()
    model.bias.load_state_dict(next(iter(states.values())), strict=True)
    relation = model.bias.gates['relation']
    records = {g: [] for g in states}
    print('Pairs:', len(loader), 'Device:', device, 'weighted:', cfg['weighted'])
    with (folder/'pairs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = None
        for index, (a, b, gt) in enumerate(loader):
            left, right = [{k: v.to(device) for k, v in x.items()} for x in (a, b)]
            row = manifest[index] if manifest else {}
            gpu_gt = gt.to(device)
            u, v = gt[0].unbind(-1)
            for group, state in states.items():
                value = float(state[KEYS[2]])
                relation.fill_(value)
                pred = model(left, right)
                nll = ''
                if len(u):
                    nll = matching_loss(pred['log_assignment'], gpu_gt).item()
                    if not np.isfinite(nll):
                        raise ValueError(f'Nonfinite NLL at pair {index}, {group}')
                m = pred['matches0'][0].cpu()
                i = torch.where(m >= 0)[0]
                err = ''
                if manifest:
                    xy = torch.cat((a['keypoints'][0, i], b['keypoints'][0, m[i]]), 1).numpy()
                    err = pose_error(xy, row, args.ransac_px, seed+index)
                record = dict(index=index, pair_id=row.get('pair_id', index),
                              scene=row.get('scene', ''), group=group, relation=value,
                              matches=len(i), correct=int((m[u] == v).sum()), gt=len(u),
                              nll=nll, pose_error_deg=err)
                records[group].append(record)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                del pred
            if (index+1) % 50 == 0:
                f.flush()
                print(f'{index+1}/{len(loader)}', flush=True)
    summary = [summarize(g, states[g], rows) for g, rows in records.items()]
    write_csv(folder/'summary.csv', summary)
    for row in summary:
        print(row)
    if not summary[0]['gt']:
        print('No GT in cache. NLL and recall omitted.')
    ci = intervals(records, args.bootstrap, seed)
    if ci:
        write_csv(folder/'paired_ci.csv', ci)
    if args.plot:
        plot_summary(summary, folder/'sweep.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--path', type=Path, default=Path('outputs'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device')
    parser.add_argument('--out', type=Path, help='New directory only')
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='val')
    parser.add_argument('--groups', nargs='+', choices=GROUPS, default=GROUPS)
    parser.add_argument('--manifest', type=Path, help='Original JSONL with K0,K1,R,t for pose AUC')
    parser.add_argument('--ransac-px', type=float, default=1.)
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--export-only', action='store_true')
    args = parser.parse_args()
    if not 0 < args.ransac_px < np.inf or args.bootstrap < 0:
        parser.error('Check --ransac-px and --bootstrap')
    args.checkpoint = args.checkpoint or args.path/'D5'/'gates.pt'
    original = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    states = sweep_states(original, args.groups)
    folder = args.out or args.path/'relation_sweep'/args.split
    folder.mkdir(parents=True, exist_ok=False)
    for group, state in states.items():
        (folder/group).mkdir()
        torch.save(state, folder/group/'gates.pt')
        print(group, [float(v) for v in state.values()])
    (folder/'run.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
    if not args.export_only:
        evaluate(args, states, folder)


if __name__ == '__main__':
    main()
