"""Select SMPL-X neutral and walking clips from local licensed archives."""
import argparse
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import zipfile

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synthgait.body import load_smplx
from synthgait.geometry import read_walk

# CMU walking trial labels, USC-SIPI-425 appendix, PDF p.111.
# https://sipi.usc.edu/reports/pdfs/Originals/USC-SIPI-425.pdf#page=111
WALK = {
    2: [1, 2],
    7: [1, 2, 3, 6, 7, 8, 9, 10, 11],
    8: [1, 2, 3, 6, 8, 9, 10],
    12: [1, 2, 3],
    16: [15, 16, 21, 22, 31, 32],
    35: [*range(1, 17), 28, 29, 30, 31],
}


def install(stream, target, validator):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        validator(target)
        return
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        tmp = Path(temp) / target.name
        with tmp.open('wb') as f:
            shutil.copyfileobj(stream, f)
        validator(tmp)
        tmp.replace(target)


def model(path):
    target = Path('data/smplx/SMPLX_NEUTRAL.npz')
    with zipfile.ZipFile(path) as z:
        candidates = [p for p in z.namelist() if Path(p).name.casefold() == target.name.casefold()]
        if len(candidates) != 1:
            raise ValueError(f'Expected one neutral model, found {candidates}')
        with z.open(candidates[0]) as f:
            install(f, target, load_smplx)
    print('Validated', target)


def motions(path):
    settings = yaml.safe_load(Path('configs/experiments.yaml').read_text(encoding='utf-8'))
    frames = settings['frames_per_view']
    rng = np.random.default_rng(settings['seed'])
    names = {f'{s:02d}_{i:02d}_{suffix}.npz' for s, ids in WALK.items()
             for i in ids for suffix in ('poses', 'stageii')}
    accepted = []
    with tarfile.open(path, mode='r|*') as archive:
        for entry in archive:
            name = Path(entry.name).name
            if not entry.isfile() or name not in names:
                continue
            target = Path('data/amass/CMU') / name
            with archive.extractfile(entry) as f:
                try:
                    install(f, target, lambda p: read_walk(p, frames, rng))
                except ValueError as exc:
                    print('Skipped', name, exc)
                    continue
            accepted.append(name)
            print('Validated', name, flush=True)
    if not accepted:
        raise ValueError('No usable CMU walking clips found')
    print(len(accepted), 'walking clips from', len({s.split('_')[0] for s in accepted}), 'subjects')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=['smplx', 'cmu'])
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    path = args.archive.resolve()
    if path.suffix == '.crdownload':
        parser.error('Wait until the browser download is complete')
    os.chdir(ROOT)
    (model if args.kind == 'smplx' else motions)(path)
