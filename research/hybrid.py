"""HYB-01 project candidate 3D vertebral poses onto train-only E10 tracks."""
import json
import pickle

import cv2
import numpy as np

from synthgait.curves import CLASS_COBB_RANGE, load_aasce
from .generate import retarget
from .register import ROOT
from .source import OUT, LABELS, SEED, load, train
from .warp import DEST, POSE, tracks


def paired_rows():
    # E10 saved target angles but not mirror flags. Replay and verify all RNG draws.
    rng = np.random.default_rng(SEED)
    curves = load_aasce(ROOT)
    rng.shuffle(curves)
    eligible = [i for i,r in json.loads((DEST/'alignment.json').read_text()).items() if r['eligible']]
    rng.shuffle(eligible)
    meta = json.loads((DEST/'manifest.json').read_text())
    if len(meta)!=267:
        raise ValueError('Expected the fixed E10 cohort')
    for i,m in enumerate(meta):
        label = LABELS[i%3]
        target = rng.uniform(*CLASS_COBB_RANGE[label])
        if (curves[i].name!=m['curve'] or m['label']!=label or target!=m['angle']
                or m['source']!=eligible[i] or m['style']!='matched'):
            raise ValueError('E10 metadata changed')
        yield m,bool(rng.random()<.5)


def project(seq,track,params):
    """Use a continuous front-to-back view proxy, retaining native grayscale."""
    p = params[::-1]
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p[:,:3],axis=0),axis=1))]
    arc /= arc[-1]
    d = p[:,:3]-p[0,:3]-arc[:,None]*(p[-1,:3]-p[0,:3])
    y,x = np.mgrid[:64,:64].astype(np.float32)
    out = np.empty_like(seq)
    peaks = []
    for i,(sx,hx,sy,hy,view,width) in enumerate(track):
        length = hy-sy
        t = (hy-y)/length
        u = np.clip(t,0,1)
        lateral = x-(hx+(sx-hx)*u)
        # Only cosine is estimated. Choose a positive side for the unknown turn.
        c = np.clip(view,-1,1)
        s = np.sqrt(max(0,1-c*c))
        chest = np.exp(-((t-.72)/.29)**4)
        mask = np.exp(-(lateral/max(5.5,.68*width))**4)*np.exp(-((t-.5)/.72)**6)
        def interp(v):
            return np.interp(u[:,0],arc,v)[:,None]
        shift = length*interp(c*d[:,0]-s*d[:,2])
        roll = interp(c*p[:,5]+s*p[:,3])
        twist = interp(p[:,4])
        # Elliptical transverse slices, AP radius 70% of lateral radius.
        a = np.arccos(c)
        projected_width = np.sqrt(1-.51*np.sin(a+twist)**2)/np.sqrt(1-.51*s*s)
        dx = (shift+(projected_width-1)*lateral*chest)*mask
        dy = -np.sin(roll)*lateral*mask*(.4+.6*chest)
        peaks.append(float(np.hypot(dx,dy).max()))
        dest = cv2.remap(seq[i],(x-dx).astype('f'),(y-dy).astype('f'),
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        changed = dest!=seq[i]
        vals = dest[changed]
        vals[vals.argsort(kind='stable')] = np.sort(seq[i][changed])
        dest[changed] = vals
        out[i] = dest
    return out,np.array(peaks)


def main():
    cv2.setNumThreads(1)
    folder = DEST/'hybrid'
    folder.mkdir(exist_ok=True)
    root,paths = train()
    fits = {}
    for f in (OUT/'E12'/'fits').glob('????.npz'):
        with np.load(f) as orig:
            path = OUT/'E12'/'retry'/f.name if orig['invalid'] else f
        with np.load(path) as data:
            fits[str(data['name'])] = data['params'],data['template']
    rows = []
    for m,mirror in paired_rows():
        src = paths[m['source']]
        if src.parent.parent.name!='negative':
            raise ValueError('Expected a real negative training sequence')
        seq = load(src)
        track = tracks(seq,load(POSE/src.relative_to(root)))
        params,angle,mix = retarget(*fits[m['curve']],m['angle'],mirror,True)
        dest = folder/(m['id']+'.pkl')
        info = dest.with_suffix('.json')
        if not dest.exists() or not info.exists():
            out,peaks = project(seq,track,params)
            if not np.array_equal(seq,load(DEST/'zero'/dest.name)) or out.shape!=seq.shape:
                raise ValueError('E10 pair mismatch')
            if not np.all(out.any(axis=(1,2))) or not np.isfinite(peaks).all():
                raise ValueError('Invalid hybrid frame')
            row = dict(id=m['id'],label=m['label'],mirror=mirror,mix=mix,angle=angle,
                       max_shift=float(peaks.max()),p95_step=float(np.quantile(abs(np.diff(peaks)),.95)),
                       mae=float(np.abs(out.astype(float)-seq).mean()))
            dest.write_bytes(pickle.dumps(out,protocol=4))
            info.write_text(json.dumps(row))
        rows.append(json.loads(info.read_text()))
        if len(rows)%25==0:
            print(len(rows),flush=True)
    (folder/'metrics.json').write_text(json.dumps(rows,indent=2))
    print('Completed',len(rows))


if __name__=='__main__':
    main()
