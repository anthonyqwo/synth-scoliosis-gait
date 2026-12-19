"""Check E1-E4 against the same official 118 real sequences and predictions."""
import argparse
import csv
import hashlib
import json
import os
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
LABELS = ['negative', 'neutral', 'positive']


def audit_mix(root, split, expected, with_negative=False, angle_field='mesh_angle'):
    original = Path(yaml.safe_load(Path('output/prepared/E1.yaml').read_text())['data_cfg']['dataset_root'])
    real_ids = expected['TRAIN_SET']
    if split['TEST_SET'] != expected['TEST_SET'] or split['TRAIN_SET'][:len(real_ids)] != real_ids:
        raise ValueError('E4 must retain the full real training and test splits')
    extra = split['TRAIN_SET'][len(real_ids):]
    wanted = Counter(neutral=224, positive=224)
    if with_negative:
        wanted['negative'] = 89
    if len(extra) != sum(wanted.values()) or len(set(extra)) != len(extra):
        raise ValueError('Incorrect number of distinct synthetic sequences')
    for sid in real_ids + expected['TEST_SET']:
        (src,) = (original / sid).glob('*/*/*.pkl')
        (dst,) = (root / sid).glob('*/*/*.pkl')
        if src.relative_to(original) != dst.relative_to(root) or src.read_bytes() != dst.read_bytes():
            raise ValueError(f'Real data mismatch for {sid}')
    counts, errors, curves, clips, hashes = Counter(), [], set(), set(), set()
    for sid in extra:
        (src,) = (root / sid).glob('*/*/*.pkl')
        label = src.parent.parent.name
        meta = json.loads((root.parent / f'{sid}.json').read_text(encoding='utf-8'))
        lo, hi = {'negative': (0, 5), 'neutral': (8, 12), 'positive': (15, 45)}[label]
        if not sid.startswith('S_') or label != meta['label'] or not lo <= meta[angle_field] <= hi:
            raise ValueError(f'Class or geometry mismatch for {sid}')
        if angle_field == 'projected_angle':
            if (meta['face_flips'][-1] or abs(meta[angle_field]-meta['target']) > .02
                    or not np.isfinite(meta['jitter']) or meta['jitter'] <= 0):
                raise ValueError('Invalid E12 rest mesh, angle or motion')
        arr = np.asarray(pickle.loads(src.read_bytes()))
        if arr.shape != (90,64,64) or arr.dtype != np.uint8 or not arr.any(axis=(1,2)).all():
            raise ValueError(f'Invalid silhouettes for {sid}')
        hashes.add(hashlib.sha256(arr.tobytes()).digest())
        counts[label] += 1
        curves.add(meta['curve'])
        clips.add(meta['clip'])
        errors.append(abs(meta[angle_field] - meta['target']))
    if counts != wanted or len(hashes) != len(extra):
        raise ValueError('Unexpected class mix or duplicate synthetic silhouettes')
    return dict(counts=counts, curves=len(curves), clips=len(clips), mean_error_deg=np.mean(errors),
                max_error_deg=max(errors), unique_sequences=len(hashes))


def verify_predictions(folder, truth):
    report = json.loads((folder / 'metrics.json').read_text(encoding='utf-8'))
    with (folder / 'predictions.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if Counter(r['id'] for r in rows) != Counter(truth.keys()) or report['n'] != len(truth):
        raise ValueError('Evaluation must include each expected sequence exactly once')
    actual = [truth[r['id']] for r in rows]
    pred = [r['prediction'] for r in rows]
    if actual != [r['truth'] for r in rows] or not set(pred).issubset(LABELS):
        raise ValueError('Unexpected prediction or mismatched ground truth')
    cm = confusion_matrix(actual, pred, labels=LABELS)
    if report['classes'] != LABELS or report['confusion_matrix'] != cm.tolist():
        raise ValueError('Confusion matrix disagrees with predictions')
    p, r, f1, _ = precision_recall_fscore_support(actual, pred, labels=LABELS, zero_division=0)
    specific = [guess != 'positive' for y, guess in zip(actual, pred) if y != 'positive']
    stats = dict(accuracy=accuracy_score(actual, pred), macro_precision=p.mean(),
                 macro_recall=r.mean(), macro_f1=f1.mean(), specificity=np.mean(specific),
                 sensitivity=r[2], **{f'recall_{k}': v for k, v in zip(LABELS, r)})
    for key, value in stats.items():
        if not np.isclose(value, report['metrics'][key], rtol=0, atol=1e-8):
            raise ValueError(f'{key} disagrees with predictions')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key', choices=['E1', 'E2', 'E3', 'E4', 'E7_negative', 'E9', 'E12', 'E18', 'E19'])
    parser.add_argument('--data-only', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    os.chdir(ROOT)
    path = Path('output/prepared') / f'{args.key}.yaml'
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    split = Path(cfg['data_cfg']['dataset_partition'])
    expected = json.loads(Path('third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json').read_text())
    root = Path(cfg['data_cfg']['dataset_root'])
    if args.key == 'E12':
        e9 = yaml.safe_load(Path('output/prepared/E9.yaml').read_text())
        if split != Path(e9['data_cfg']['dataset_partition']) or root.resolve() == Path(e9['data_cfg']['dataset_root']).resolve():
            raise ValueError('E12 needs E9 partition and separate silhouettes')
        for section in ('trainer_cfg','evaluator_cfg'):
            e9[section]['save_name'] = 'E12_spatial'
        e9['data_cfg']['dataset_root'] = root.as_posix()
        if e9 != cfg:
            raise ValueError('E12 and E9 protocols differ')
    if args.key in ('E4', 'E7_negative', 'E9', 'E12'):
        result = audit_mix(root, json.loads(split.read_text()), expected, with_negative=args.key != 'E4',
                           angle_field='projected_angle' if args.key=='E12' else 'mesh_angle')
        print(json.dumps(result, indent=2))
        Path(f'output/{args.key}-data-audit.json').write_text(json.dumps(result, indent=2))
    elif json.loads(split.read_text()) != expected:
        raise ValueError('Split differs from official 118')
    truth = {}
    for sid in expected['TEST_SET']:
        (pkl,) = (root / sid).glob('*/*/*.pkl')
        truth[sid] = pkl.parent.parent.name
    if Counter(truth.values()) != Counter(negative=204, neutral=126, positive=419):
        raise ValueError('Unexpected test counts')
    if args.data_only:
        print(args.key, 'verified official test set', len(truth))
        return
    name = cfg['trainer_cfg']['save_name'] + f'_seed{args.seed}'
    folder = Path('output/Scoliosis1K') / cfg['model_cfg']['model'] / name
    digest = hashlib.sha256(path.read_bytes() + split.read_bytes()).hexdigest()
    stamp = json.loads((folder / 'run.json').read_text())
    if stamp != dict(key=args.key, seed=args.seed, total=20000, digest=digest):
        raise ValueError('Training run and current configuration do not match')
    checkpoint = folder / 'checkpoints' / f'{name}-20000.pt'
    if not checkpoint.is_file() or not checkpoint.stat().st_size:
        raise ValueError('Missing final checkpoint')
    stats = verify_predictions(folder / 'eval_20000', truth)
    print(name, json.dumps(stats, indent=2))
    if args.key == 'E1' and not 0.79 <= stats['accuracy'] <= 0.85:
        raise SystemExit('E1 outside the 79-85% reproduction gate. Review configuration before continuing.')


if __name__ == '__main__':
    main()
