"""Render E12 using matched E9 motion, view, target, shape and edge jitter."""
import argparse
import json
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from synthgait.body import load_smplx
from synthgait.curves import CLASS_COBB_RANGE, cobb_from_corners
from synthgait.geometry import read_walk, silhouettes
from .fit_library import OUT, rescue
from .source import LABELS, train
from .transfer import transfer, normals


def plausible(p):
    gap = np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1)
    rot = Rotation.from_euler('xyz',p[:,3:])
    bend = (rot[1:]*rot[:-1].inv()).magnitude()
    return bool(np.isfinite(p).all() and gap.min()>.025 and gap.max()<.11 and bend.max()<.6)


def retarget(params, template, target, mirror, return_mix=False):
    """Scale lateral bending. Cap depth and non-coronal rotation amplification."""
    p = params.copy()
    if mirror:
        p[:, [0,4,5]] *= -1
    span = np.ptp(p[:,5])
    if span < 1e-5 or not np.all(np.isfinite(p)):
        raise ValueError('Degenerate landmark fit')
    scale = np.deg2rad(target)/span
    p[:,0] *= scale
    p[:,2:5] *= min(1.,scale)
    # Solve for the projected endplate angle including out-of-plane rotation.
    p[:,5] *= scale
    # Keep the projected angle and lateral profile where possible. Blend
    # irregular spacing and local rotation toward a smooth reference only
    # when scaling breaks a geometric bound. Never change the target label.
    reference = np.zeros_like(p)
    reference[:,1] = np.linspace(1,0,len(p))
    reference[:,5] = np.linspace(-1,1,len(p))*np.deg2rad(target)/2
    if np.dot(p[:,5],reference[:,5]) < 0:
        reference[:,5] *= -1
    for mix in (0.,.1,.2,.3,.4,.5):
        candidate = (1-mix)*p+mix*reference
        for _ in range(6):
            angle = cobb_from_corners(
                (template@Rotation.from_euler('xyz',candidate[:,3:]).as_matrix().transpose(0,2,1))[...,:2])
            if not np.isfinite(angle) or angle < 1e-6 or abs(angle-target)<.001:
                break
            candidate[:,5] *= target/angle
        if abs(angle-target)<.001 and plausible(candidate):
            return (candidate,angle,mix) if return_mix else (candidate,angle)
    raise ValueError('Invalid retargeted pose')


def motion_for(meta, index, clips):
    label = meta['label']
    rng = np.random.default_rng([42,LABELS.index(label),index])
    rng.choice(['C','S'])
    mirror = bool(rng.integers(2))
    lo,hi = CLASS_COBB_RANGE[label]
    rng.uniform(lo+.1,hi-.1)
    betas = rng.normal(0,.8,len(meta['betas'])).clip(-2,2)
    clip = clips[rng.integers(len(clips))]
    motion, trans, start = read_walk(clip,45,rng)
    distance = rng.uniform(1.4,4.2)
    if (mirror != meta['mirror'] or start != meta['start'] or distance != meta['distance']
            or not np.array_equal(betas,meta['betas']) or clip != Path(meta['clip'])):
        raise ValueError('Cannot replay E9 paired controls')
    return betas,motion,trans,rng


def render(body, meta, index, clips, fit):
    betas,motion,trans,rng = motion_for(meta,index,clips)
    p,angle,mix = retarget(fit['params'],fit['template'],meta['target'],meta['mirror'],True)
    rest = body.shaped(betas)
    ref = normals(rest,body.faces)
    attempts = []
    for gain in (1.,.75,.5,.25,.125,0.):
        v,j = transfer(body,betas,p,gain)
        attempts.append(int(((normals(v,body.faces)*ref).sum(1)<=0).sum()))
        if attempts[-1]==0:
            break
    if attempts[-1]:
        raise ValueError('Residual face inversion')
    vertices = body.pose(v,j,motion,trans,chunk=8)
    seq = silhouettes(vertices,body.faces,distance=meta['distance'])
    kernel = np.ones((3,3),np.uint8)
    for frame in seq:
        edge = cv2.morphologyEx(frame,cv2.MORPH_GRADIENT,kernel)
        frame[(edge>0)&(rng.random(frame.shape)<.035)] ^= 255
        soft = cv2.GaussianBlur(frame.astype(np.float32),(7,7),.75)
        frame[:] = np.clip((soft-105)*5+127,0,255).astype(np.uint8)
    if seq.shape!=(90,64,64) or not seq.any(axis=(1,2)).all():
        raise ValueError('Malformed clip')
    delta = np.abs(np.diff(seq.astype(float),axis=0))[np.arange(89)!=44]
    record = {k:meta[k] for k in ('label','clip','start','distance','mirror','betas','target','curve')}
    record.update(projected_angle=angle,pose_mix=mix,smooth_weight=float(fit.get("weight",1.)),rotation_gain=gain,face_flips=attempts,
                  shoulder_mm=1000*abs(j[16,1]-j[17,1]),jitter=float(delta.mean()),
                  max_shift_mm=float(1000*np.linalg.norm(v-rest,axis=1).max()),
                  axial_deg=float(np.degrees(abs(p[:,4])).mean()))
    return seq, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true',help='Render ready fits only, no training config')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root,paths = train()
    clips = sorted(Path('data/amass').rglob('*.npz'))
    body = load_smplx(Path('data/smplx/SMPLX_NEUTRAL.npz'))
    fits = {}
    invalid = set()
    for file in sorted((OUT/'fits').glob('[0-9][0-9][0-9][0-9].npz')):
        with np.load(file) as f:
            if f['invalid']:
                retry = OUT/'retry'/file.name
                if retry.exists():
                    with np.load(retry) as saved:
                        assert saved['name']==f['name']
                        fits[str(f['name'])]=dict(saved)
                else:
                    recovered = rescue(f)
                    if recovered is None:
                        invalid.add(str(f['name']))
                    else:
                        retry.parent.mkdir(exist_ok=True)
                        np.savez_compressed(retry,name=f['name'],**recovered)
                        fits[str(f['name'])]=recovered
            else:
                fits[str(f['name'])] = {k:f[k] for k in ('params','template')}
    records = []
    failures = []
    for sid,path in paths.items():
        if not sid.startswith('S_'):
            continue
        dest = OUT/'sil'/path.relative_to(root)
        info = OUT/(sid+'.json')
        meta = json.loads((root.parent/info.name).read_text())
        if meta['curve'] not in fits:
            failures.append([sid,'invalid fit' if meta['curve'] in invalid else 'pending'])
            continue
        regenerate = not dest.exists() or not info.exists()
        if not regenerate:
            old = json.loads(info.read_text())
            if 'pose_mix' not in old:
                f = fits[meta['curve']]
                try:
                    _,_,mix = retarget(f['params'],f['template'],meta['target'],meta['mirror'],True)
                except ValueError as exc:
                    failures.append([sid,str(exc)])
                    continue
                if mix:
                    regenerate = True
                else:
                    old.update(pose_mix=0.,smooth_weight=1.)
                    info.write_text(json.dumps(old))
        if regenerate:
            try:
                seq,record = render(body,meta,int(sid.split('_')[-1]),clips,fits[meta['curve']])
            except ValueError as exc:
                failures.append([sid,str(exc)])
                continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            tmp = dest.with_suffix('.tmp')
            tmp.write_bytes(pickle.dumps(seq,protocol=4))
            tmp.replace(dest)
            info.write_text(json.dumps(record))
        records.append(json.loads(info.read_text()))
        if len(records)%10==0:
            print(len(records),flush=True)
    (OUT/'failed.json').write_text(json.dumps(failures))
    print('rendered',len(records),'unavailable',len(failures))
    if args.partial:
        return
    if failures or len(records)!=537:
        raise ValueError('Incomplete paired generation, see failed.json')
    prepared = Path('output/prepared')
    cfg = yaml.safe_load((prepared/'E9.yaml').read_text())
    split = json.loads(Path(cfg['data_cfg']['dataset_partition']).read_text())
    for sid in split['TRAIN_SET']+split['TEST_SET']:
        if not sid.startswith('S_'):
            src, = (root/sid).glob('*/*/*.pkl')
            dest = OUT/'sil'/src.relative_to(root)
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(src,dest)
    cfg['data_cfg']['dataset_root'] = (OUT/'sil').as_posix()
    for section in ('trainer_cfg','evaluator_cfg'):
        cfg[section]['save_name'] = 'E12_spatial'
    (prepared/'E12.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))


if __name__ == '__main__':
    main()
