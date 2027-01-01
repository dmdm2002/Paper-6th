"""D5 inference-only gate ablation. Run in BoundaryRelation.

python gate_ablation.py --path outputs --manifest manifests/val.jsonl
python gate_ablation.py --path outputs --groups G0 G4 G7 G8 --out quick --export-only

Use the manifest from prepare in unchanged cache order. K0,K1 are in original
pixel units; R,t transform camera 0 to camera 1. Each pair gets a fixed seed.
For identical historical solver settings, use --export-only and evaluate the
generated G*/gates.pt through the same D5 evaluator as the original model.
"""
import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch


KEYS = ('gates.self_feat', 'gates.other', 'gates.relation')
MASKS = {
    'G0': (0, 0, 0), 'G1': (1, 0, 0), 'G2': (0, 1, 0),
    'G3': (0, 0, 1), 'G4': (1, 1, 0), 'G5': (1, 0, 1),
    'G6': (0, 1, 1), 'G7': (1, 1, 1), 'G8': (1, 1, -1),
}
THRESHOLDS = (5, 10, 20)


def gate_states(state, groups):
    """매 조건을 원본 D5에서 독립적으로 생성한다. G8은 학습된 부호를 뒤집는다."""
    if set(state) != set(KEYS):
        raise ValueError(f'Expected D5 bias.state_dict() with {KEYS}, got {list(state)[:8]}')
    for k in KEYS:
        x = state[k]
        if not torch.is_tensor(x) or x.ndim or not x.is_floating_point() or not x.isfinite():
            raise ValueError(f'Expected a finite scalar gate: {k}')
    return {g: {k: state[k].detach().clone() * sign for k, sign in zip(KEYS, MASKS[g])}
            for g in groups}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path, files):
    rows = []
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for k, shape in [('K0', (3, 3)), ('K1', (3, 3)), ('R', (3, 3)), ('t', (3,))]:
            row[k] = np.asarray(row[k], dtype=float).reshape(shape)
            if not np.isfinite(row[k]).all():
                raise ValueError(f'Nonfinite {k} in row {len(rows)}')
        if np.linalg.norm(row['t']) == 0 or any(
                np.linalg.det(row[k]) == 0 for k in ('K0', 'K1')):
            raise ValueError(f'Invalid translation or intrinsics in row {len(rows)}')
        row['pair_id'] = str(row.get('pair_id', len(rows)))
        rows.append(row)
    if len(rows) != len(files) or len({r['pair_id'] for r in rows}) != len(rows):
        raise ValueError('Check cache length and unique manifest pair_id values')
    if any(p.stem != f'{i:07d}' for i, p in enumerate(files)):
        raise ValueError('Expected consecutive 0000000.pt ... in original manifest order')
    return rows


def pose_error(xy, row, px, seed):
    """Calibrated OpenCV RANSAC. 실패한 쌍도 AUC 분모에 포함한다."""
    import cv2
    if len(xy) < 5:
        return np.inf

    def normalize(points, k):
        uv = np.c_[points, np.ones(len(points))] @ np.linalg.inv(k).T
        return np.ascontiguousarray(uv[:, :2] / uv[:, 2:])

    p = normalize(xy[:, :2], row['K0'])
    q = normalize(xy[:, 2:], row['K1'])
    f = np.mean([row[k][i, i] for k in ('K0', 'K1') for i in (0, 1)])
    cv2.setRNGSeed(int(seed) % (2**31 - 1))
    try:
        E, mask = cv2.findEssentialMat(p, q, np.eye(3), method=cv2.RANSAC,
                                      prob=.99999, threshold=px / f)
        if E is None or mask is None:
            return np.inf
        best, err = 0, np.inf
        for e in E.reshape(-1, 3, 3):
            n, r, t, _ = cv2.recoverPose(e, p, q, np.eye(3), mask=mask.copy())
            if n <= best:
                continue
            best = n
            cos_r = (np.trace(r.T @ row['R']) - 1.) / 2
            cos_t = abs(t.ravel() @ row['t']) / (np.linalg.norm(t) * np.linalg.norm(row['t']))
            err = float(np.degrees(np.arccos(np.clip(min(cos_r, cos_t), -1., 1.))))
        return err if np.isfinite(err) else np.inf
    except cv2.error:
        return np.inf


def auc(errors, limit):
    """Trapezoidal pose AUC using sorted errors with a terminal recall plateau."""
    e = np.sort(np.asarray(errors, dtype=float), axis=-1)
    return _auc_sorted(e, limit)


def _auc_sorted(e, limit):
    n = e.shape[-1]
    k = (e < limit).sum(axis=-1)
    last = np.take_along_axis(e, np.maximum(k-1, 0)[..., None], axis=-1)[..., 0]
    total = np.where(e < limit, e, 0.).sum(axis=-1)
    return (k * limit - total + .5 * np.where(k > 0, last, 0.)) / (limit*n)


def bootstrap(errors, repeats, seed):
    """G7 minus each control, resampling the same pair indices for every group."""
    rng = np.random.default_rng(seed)
    n = len(errors['G7'])
    controls = [g for g in errors if g != 'G7']
    deltas = {g: [] for g in controls}
    for start in range(0, repeats, 128):
        ids = rng.integers(n, size=(min(128, repeats-start), n))
        scores = {}
        for g, e in errors.items():
            samples = np.sort(np.asarray(e)[ids], axis=1)
            scores[g] = np.stack([_auc_sorted(samples, t) for t in THRESHOLDS], axis=1)
        for g in controls:
            deltas[g].append(scores['G7'] - scores[g])
    rows = []
    for g in controls:
        lo, hi = np.quantile(np.concatenate(deltas[g]), [.025, .975], axis=0)
        for j, t in enumerate(THRESHOLDS):
            rows.append(dict(comparison='G7-'+g, threshold=t,
                             delta=auc(errors['G7'], t)-auc(errors[g], t),
                             low95=lo[j], high95=hi[j]))
    return rows


@torch.inference_mode()
def evaluate(args, states, folder):
    from data.dataset import get_loader
    from models.matcher.relation_glue import RelationGlue
    from utils.config import get_configs

    default = args.path / 'D5' / 'train_parameters.yml'
    config = get_configs(args.config or (default if default.exists() else 'configs.yml'))
    config.update(path=str(args.path), model_name='D5')
    device = args.device or config['device']
    seed = int(config['seed'])
    torch.manual_seed(seed)
    loader = get_loader(config, args.split, shuffle=False)
    rows = read_manifest(args.manifest, loader.dataset.files) if args.manifest else None
    model = RelationGlue('D5', weighted=config['weighted']).to(device).eval()
    errors = {g: [] for g in states}
    totals = {g: [0, 0, 0] for g in states}
    print('Pairs:', len(loader), 'Device:', device, 'weighted:', config['weighted'])
    with ExitStack() as stack:
        streams = {}
        if args.save_matches:
            for g in states:
                streams[g] = stack.enter_context((folder/g/f'{args.split}_matches.jsonl').open(
                    'w', encoding='utf-8'))
        csv_file = stack.enter_context((folder/'pairs.csv').open('w', newline='', encoding='utf-8'))
        writer = csv.writer(csv_file)
        writer.writerow(['index', 'pair_id', 'scene', 'group', 'matches', 'correct',
                         'gt', 'pose_error_deg'])
        for index, (a, b, gt) in enumerate(loader):
            left, right = [{k: v.to(device) for k, v in view.items()} for view in (a, b)]
            row = rows[index] if rows else {}
            u, v = gt[0].unbind(-1)
            for g, state in states.items():
                model.bias.load_state_dict(state, strict=True)
                pred = model(left, right)
                m = pred['matches0'][0].cpu()
                i = torch.where(m >= 0)[0]
                xy = torch.cat((a['keypoints'][0, i], b['keypoints'][0, m[i]]), 1).numpy()
                correct = int((m[u] == v).sum())
                totals[g][0] += len(i)
                totals[g][1] += correct
                totals[g][2] += len(u)
                err = ''
                if rows:
                    err = pose_error(xy, row, args.ransac_px, seed+index)
                    errors[g].append(err)
                writer.writerow([index, row.get('pair_id', index), row.get('scene', ''), g,
                                 len(i), correct, len(u), err])
                if streams:
                    record = dict(index=index, xyxy=xy.tolist(),
                                  confidence=pred['confidence'][0].cpu()[i].tolist())
                    print(json.dumps(record), file=streams[g])
                del pred
            if (index+1) % 50 == 0:
                print(f'{index+1}/{len(loader)}', flush=True)
    summary = []
    for g, (matches, correct, gt_count) in totals.items():
        item = dict(group=g, **{k.split('.')[-1]: float(states[g][k]) for k in KEYS},
                    matches=matches, correct=correct, gt=gt_count,
                    recall=correct/gt_count if gt_count else '')
        if rows:
            item.update({f'auc{t}': auc(errors[g], t) for t in THRESHOLDS})
            item.update(median_deg=np.median(errors[g]),
                        failed=int(np.isinf(errors[g]).sum()))
        print(item)
        summary.append(item)
    write_csv(folder/'summary.csv', summary)
    if rows and args.bootstrap and 'G7' in states and len(states) > 1:
        write_csv(folder/'paired_ci.csv', bootstrap(errors, args.bootstrap, seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--path', type=Path, default=Path('outputs'))
    parser.add_argument('--checkpoint', type=Path, help='Default: PATH/D5/gates.pt')
    parser.add_argument('--out', type=Path, help='New output directory')
    parser.add_argument('--config', type=Path, help='Defaults to D5/train_parameters.yml or configs.yml')
    parser.add_argument('--device', help='cpu / cuda')
    parser.add_argument('--groups', nargs='+', choices=list(MASKS), default=list(MASKS))
    parser.add_argument('--split', default='val', choices=['train', 'val', 'test'])
    parser.add_argument('--manifest', type=Path, help='Original JSONL with K0,K1,R,t for pose AUC')
    parser.add_argument('--ransac-px', type=float, default=1.)
    parser.add_argument('--bootstrap', type=int, default=10000, help='Paired draws; 0 disables')
    parser.add_argument('--save-matches', action='store_true')
    parser.add_argument('--export-only', action='store_true', help='Generate bias checkpoints only')
    args = parser.parse_args()
    if args.ransac_px <= 0 or args.bootstrap < 0:
        parser.error('Invalid RANSAC threshold or bootstrap count')
    checkpoint = args.checkpoint or args.path/'D5'/'gates.pt'
    original = torch.load(checkpoint, map_location='cpu', weights_only=True)
    states = gate_states(original, args.groups)
    folder = args.out or args.path/'gate_ablation'/args.split
    folder.mkdir(parents=True, exist_ok=False)
    for g, state in states.items():
        (folder/g).mkdir()
        torch.save(state, folder/g/'gates.pt')
        print(g, [float(state[k]) for k in KEYS])
    (folder/'run.json').write_text(json.dumps(vars(args), default=str, indent=2), encoding='utf-8')
    if not args.export_only:
        evaluate(args, states, folder)


if __name__ == '__main__':
    main()
