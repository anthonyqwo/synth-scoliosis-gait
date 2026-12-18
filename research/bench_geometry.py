"""Partner B: CPU-only, data-free E11/E12 paired simulation benchmark."""
import argparse
import csv
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation

from .register import B, KEEP, err, fit, pose

CAMERA_YAWS = (-10, 0, 10)


def case(seed):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 9)
    ctrl = np.zeros((9, 6))
    ctrl[:, 0] = rng.uniform(.025, .05) * np.sin(2*np.pi*t)
    ctrl[:, 1] = 1-t
    ctrl[:, 2] = rng.uniform(.015, .035) * np.sin(np.pi*t)
    ctrl[:, 3] = .08*np.sin(2*np.pi*t)
    ctrl[:, 4] = rng.uniform(.13, .3)*np.sin(2*np.pi*t)
    ctrl[:, 5] = .22*np.cos(2*np.pi*t)
    w = np.linspace(.052, .088, 17)
    h = np.linspace(.035, .049, 17)
    template = np.column_stack((w,h,np.zeros(17)))[:,None,:] * np.array(
        [[-1,1,0],[1,1,0],[1,-1,0],[-1,-1,0]])/2
    return ctrl, template, rng.normal(size=(17,4,2))


def evaluate(seed, mismatch, noisy, yaw_deg=None, camera_known=True):
    ctrl, template, noise = case(seed)
    camera = None if (yaw_deg is None or yaw_deg == 0) else Rotation.from_euler('y', yaw_deg, degrees=True).as_matrix()
    xyz, rot, target = pose(ctrl, template * ([1.1,.9,1] if mismatch else [1,1,1]), camera=camera)
    obs = target.copy()
    if noisy:
        obs[KEEP] += .0025*noise[KEEP]
    obs[~KEEP] = np.nan
    fit_camera = camera if camera_known else None
    for mode in ('coronal','spatial'):
        _, runs = fit(obs,template,seed,three=mode=='spatial',camera=fit_camera)
        invalid, cost, solution, projected = runs[0]
        centers, rotations, _ = pose(solution,template)
        row = dict(seed=seed, mismatch=int(mismatch), noise_mm=int(noisy))
        if yaw_deg is not None:
            row.update(yaw_deg=int(yaw_deg), camera_known=int(camera_known))
        row.update(model=mode, starts=len(runs), failed_starts=sum(int(r[0]) for r in runs),
                   failed=int(invalid), cost=float(cost),
                   held_pct=err(projected,target,~KEEP),
                   center_mm=float(400*np.linalg.norm(centers-xyz,axis=1).mean()),
                   rotation_deg=float(np.degrees((rotations*rot.inv()).magnitude()).mean()),
                   axial_deg=float(np.abs(np.degrees(B@(solution[:,4]-ctrl[:,4]))).mean()))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--camera-yaw', action='store_true',
                        help='Sweep global camera yaw (-10, 0, +10 deg) and write 72 rows separately')
    args = parser.parse_args()
    if args.camera_yaw:
        out = Path('output/v2') / ('geometry_camera_quick' if args.quick else 'geometry_camera')
    else:
        out = Path('output/v2') / ('geometry_quick' if args.quick else 'geometry_bench')
    out.mkdir(parents=True, exist_ok=True)
    yaws = CAMERA_YAWS if args.camera_yaw else (None,)
    rows = []
    for seed in ([0] if args.quick else [0,1,2]):
        for mismatch, noisy in ([(False,False)] if args.quick else
                                [(False,False),(False,True),(True,False),(True,True)]):
            for yaw in yaws:
                rows.extend(evaluate(seed,mismatch,noisy,yaw_deg=yaw,camera_known=True))
                label = f'{seed} {mismatch} {noisy}' + (f' yaw={yaw}' if yaw is not None else '')
                print(label, 'complete', flush=True)
    if not all(np.isfinite(r[k]) for r in rows for k in r if k!='model'):
        raise ValueError('Non-finite result')
    with (out/'results.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    try:
        commit = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
        dirty = bool(subprocess.check_output(['git','status','--porcelain','--',
                                              'research','synthgait/curves.py'],text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = 'unknown', None
    info = dict(commit=commit, dirty=dirty, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, rows=len(rows),
                failed=sum(r['failed'] for r in rows), reference_length_mm=400)
    if args.camera_yaw:
        info.update(camera_yaws=list(CAMERA_YAWS), camera_known=True)
    (out/'environment.json').write_text(json.dumps(info,indent=2))
    print(out, info)


if __name__=='__main__':
    main()
