"""Portable, single-GPU experiment driver. Only run/smoke/features use CUDA."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import yaml

from synthgait.prepare import OUT, prepare, dump

ROOT = Path(__file__).resolve().parent
RESULTS = Path('output/Scoliosis1K')


def select(plan, names):
    keys = list(plan['experiments'])
    result = []
    for name in names:
        if name == 'all':
            result.extend(k for k in keys if not k.startswith('VAL') and k not in ('FT', 'E9', 'E18', 'E19'))
        elif name == 'VAL':
            result.extend(k for k in keys if k.startswith('VAL'))
        elif name in ('E12', 'E14', 'HYB02', 'HYB02_ZERO', 'HYB02_SINE'):
            result.append(name)
        elif name in keys:
            result.append(name)
        elif name in ('E5','E7','E8'):
            if name == 'E5':
                result.extend(['E1', 'E4'])
            result.extend(k for k in keys if k.startswith(name + '_'))
        else:
            raise ValueError(f'Unknown experiment {name}. Options: {keys}')
    return list(dict.fromkeys(result))


def launch(cfg, seed, phase, *extra):
    subprocess.run([sys.executable, 'scripts/run_opengait.py', '--cfgs', str(cfg), '--seed', str(seed),
                    '--phase', phase, '--log_to_file', *extra], check=True)


def paths(key, seed):
    path = OUT / f'{key}.yaml'
    if not path.exists():
        raise FileNotFoundError(f'First run python pipeline.py prepare {key}')
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    name = cfg['trainer_cfg']['save_name'] + f'_seed{seed}'
    folder = RESULTS / cfg['model_cfg']['model'] / name
    return path, cfg, folder


def run(key, seed, phase):
    if key == 'E12':
        subprocess.run([sys.executable,'scripts/verify_real.py',key,'--data-only'],check=True)
    path, cfg, folder = paths(key, seed)
    total = cfg['trainer_cfg']['total_iter']
    partition = Path(cfg['data_cfg']['dataset_partition'])
    digest = hashlib.sha256(path.read_bytes() + partition.read_bytes()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / 'run.json'
    if stamp.exists() and json.loads(stamp.read_text())['digest'] != digest:
        raise ValueError(f'Changed dataset or config. Archive the previous run first: {folder}')
    dump(stamp, dict(key=key, seed=seed, digest=digest, total=total))
    checkpoints = folder / 'checkpoints'
    last = max((int(p.stem.split('-')[-1]) for p in checkpoints.glob(f'{folder.name}-*.pt')), default=0)
    if phase != 'test' and last < total:
        print('Training', key, seed, 'from', last, flush=True)
        extra = ['--iter', str(last)]
        if key == 'FT' and not last:
            _, source, prev = paths('E6', seed)
            weights = prev / 'checkpoints' / f"{prev.name}-{source['trainer_cfg']['total_iter']:05d}.pt"
            extra = ['--init-weights', str(weights)]
        launch(path, seed, 'train', *extra)
    if phase != 'train':
        if not (checkpoints / f'{folder.name}-{total:05d}.pt').exists():
            raise FileNotFoundError(f'No final checkpoint in {checkpoints}')
        if not (folder / f'eval_{total:05d}/metrics.json').exists():
            launch(path, seed, 'test')
        else:
            print('Already evaluated', key, seed)


def report():
    rows = []
    for stamp in sorted(RESULTS.glob('*/*/run.json')):
        run_info = json.loads(stamp.read_text())
        path = stamp.parent / f"eval_{run_info['total']:05d}/metrics.json"
        if path.exists():
            data = json.loads(path.read_text())
            rows.append(dict(experiment=run_info['key'], seed=run_info['seed'], n=data['n'], **data['metrics']))
    if not rows:
        raise ValueError('No completed evaluations')
    summary = []
    for name in sorted({r['experiment'] for r in rows}):
        group = [r for r in rows if r['experiment'] == name]
        entry = dict(experiment=name, seeds=len(group))
        for metric in list(rows[0])[3:]:
            values = [r[metric] for r in group]
            entry[metric] = np.mean(values)
            entry[metric+'_sd'] = np.std(values, ddof=1) if len(group)>1 else None
        summary.append(entry)
        print(name, 'macro F1', round(entry['macro_f1'],4), 'neutral recall', round(entry['recall_neutral'],4))
        if name == 'E1' and not 0.79 <= entry['accuracy'] <= 0.85:
            print('E1 outside the proposal reproduction range, check the baseline.')
    for filename, table in [('runs',rows), ('summary',summary)]:
        with Path(f'output/{filename}.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    scores = {r['experiment']: r for r in summary}
    if all(k in scores for k in ('VAL1','VAL2','VAL4')):
        print('Best validation macro F1:', max(('VAL1','VAL2','VAL4'), key=lambda k: scores[k]['macro_f1']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2, figsize=(10,4))
    for ax, metric in zip(axes, ['macro_f1', 'recall_neutral']):
        for mode, ref in [('real','E1'),('mix','E4')]:
            keys = [f'E5_112_{mode}', f'E5_114_{mode}', ref, f'E5_1116_{mode}']
            ax.plot(['1:1:2','1:1:4','1:1:8','1:1:16'],
                    [scores.get(k,{}).get(metric,np.nan) for k in keys], 'o-', label=mode)
        ax.set_title(metric)
        ax.set_xlabel('Official split (test sets differ)')
        ax.legend()
    fig.tight_layout()
    fig.savefig('output/e5.png', dpi=150)
    plt.close(fig)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check','prepare','run','smoke','report','features','preview'])
    parser.add_argument('experiments', nargs='*', default=['E1'])
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--phase', choices=['train','test','both'], default='both')
    parser.add_argument('--batch', type=int, nargs=2, metavar=('IDS', 'CLIPS'),
                        help='Override triplet batch dimensions during prepare')
    parser.add_argument('--cache', action='store_true', help='Cache PKLs in host RAM during training and evaluation')
    args = parser.parse_args()
    plan = yaml.safe_load(Path('configs/experiments.yaml').read_text(encoding='utf-8'))
    keys = select(plan, args.experiments)
    if 'E12' in keys and args.command != 'run':
        parser.error('Prepare E12 using python -m research.generate, then run E12 explicitly')
    if 'HYB02' in keys and args.command != 'run':
        parser.error('Prepare HYB02 using python -m research.hyb02_prepare, then run HYB02 explicitly')
    if args.batch or args.cache:
        if args.command != 'prepare' or (args.batch and min(args.batch) < 2):
            parser.error('Use --batch P K (both >=2) and --cache with prepare only')
        plan.update(batch=args.batch, cache=args.cache)
    if args.command in ('check','prepare'):
        prepare(plan, keys, check_only=args.command=='check')
    elif args.command == 'run':
        for key in keys:
            for seed in args.seeds:
                run(key, seed, args.phase)
    elif args.command == 'smoke':
        subprocess.run([sys.executable, 'scripts/make_dummy_dataset.py','output/_smoke'],check=True)
        for phase in ['train','test']:
            launch('output/_smoke/smoke.yaml', 0, phase)
    elif args.command == 'features':
        for seed in args.seeds:
            path, cfg, folder = paths('E1', seed)
            mixed = yaml.safe_load((OUT / 'E4.yaml').read_text(encoding='utf-8'))['data_cfg']
            train = json.loads(Path(mixed['dataset_partition']).read_text())['TRAIN_SET']
            partition = OUT / 'features.json'
            dump(partition, dict(TRAIN_SET=[], TEST_SET=train))
            mixed['dataset_partition'] = partition.as_posix()
            cfg['data_cfg'] = mixed
            tmp = OUT / 'features.yaml'
            tmp.write_text(yaml.safe_dump(cfg), encoding='utf-8')
            launch(tmp, seed, 'test', '--features')
    elif args.command == 'preview':
        from synthgait.prepare import preview
        preview(plan)
    else:
        report()


if __name__ == '__main__':
    main()
