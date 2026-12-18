"""E10 paired, pose-guided train-only silhouette augmentation."""
import argparse
import json
from pathlib import Path
import pickle
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from synthgait.curves import load_aasce,CLASS_COBB_RANGE
from .source import OUT,SEED,train,load,LABELS

DEST=OUT/'E10'
POSE=Path('data/Scoliosis1K-pose-pkl')


def alignment(seq,pose):
    if pose.shape!=(len(seq),17,3) or seq.shape!=(300,64,64) or not np.isfinite(pose).all():
        raise ValueError('Invalid dimensions or pose')
    # Track the lateral separation of feet in the lower silhouette vs pose.
    feet=(seq[:,53:60]>127).any(1)
    span=64-feet.argmax(1)-feet[:,::-1].argmax(1)
    scale=np.maximum(1,pose[:,15:17,1].mean(1)-pose[:,0,1])
    gap=np.abs(pose[:,15,0]-pose[:,16,0])/scale
    if min(gap.std(),span.std())<1e-6:
        raise ValueError('Uninformative ankle motion')
    corr=[np.corrcoef(span[8:-8],gap[8+i:len(seq)-8+i])[0,1] for i in range(-8,9)]
    return float(corr[8]),int(np.argmax(corr))-8


def tracks(seq,pose):
    pts=pose[:,:,:2]
    shoulder=pts[:,5:7].mean(1)
    hip=pts[:,11:13].mean(1)
    height=np.maximum(pts[:,15:17,1].max(1)-pts[:,0,1],1)
    scale=53/height
    # Estimate translation from the foreground centroid in the torso band.
    mass=seq[:,16:36].sum(1)
    mid=(mass@np.arange(64))/np.maximum(mass.sum(1),1)
    center=(hip[:,0]+shoulder[:,0])/2
    x=mid[:,None]+(pts[:,:,0]-center[:,None])*scale[:,None]
    y=7+(pts[:,:,1]-pts[:,0:1,1])*scale[:,None]
    top=y[:,5:7].mean(1)
    bottom=y[:,11:13].mean(1)
    good=(pose[:,[5,6,11,12],2].min(1)>.35)&(bottom-top>10)&(bottom-top<30)&(mass.sum(1)>0)
    if good.mean()<.8:
        raise ValueError('Low torso confidence')
    def smooth(a):
        filled=np.interp(np.arange(len(a)),np.flatnonzero(good),a[good])
        return gaussian_filter1d(filled,2)
    width=x[:,5]-x[:,6]
    view=np.clip(smooth(width)/max(np.percentile(abs(width[good]),90),5),-1,1)
    confidence=gaussian_filter1d(good.astype(float),2)
    return np.stack([smooth(x[:,5:7].mean(1)),smooth(x[:,11:13].mean(1)),
                     smooth(top),smooth(bottom),view*confidence,smooth(abs(width))],axis=1)


def transform(seq,track,curve,style='matched'):
    y,x=np.mgrid[:64,:64].astype(np.float32)
    zero=np.empty_like(seq)
    warp=np.empty_like(seq)
    peaks=[]
    for i,(sx,hx,sy,hy,view,width) in enumerate(track):
        length=hy-sy
        t=(hy-y)/length
        lateral=x-(hx+(sx-hx)*np.clip(t,0,1))
        mask=np.exp(-(lateral/max(5.5,.62*width))**4)*np.exp(-((t-.5)/.72)**6)
        dx=length*np.interp(t,curve.t,curve.d)*mask*view
        # Small endplate tilt at shoulder and pelvis. Fade outside torso.
        roll=curve.slope[-5]*np.exp(-((t-.97)/.16)**2)+curve.slope[4]*np.exp(-(t/.15)**2)
        dy=np.clip(roll,-.5,.5)*lateral*mask*view*.5
        peaks.append(np.max(np.hypot(dx,dy)))
        # Keep the failed double-interpolation pilot reproducible.
        offset=.25 if style=='double' else 0.
        src=cv2.remap(seq[i],x+offset,y+offset,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) if offset else seq[i]
        for output,u,v in ((zero,0,0),(warp,dx,dy)):
            output[i]=cv2.remap(src,(x-u-offset).astype('f'),(y-v-offset).astype('f'),
                                cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            if style=='matched':
                # Preserve the original gray-level histogram inside the
                # altered region only. Integer-grid identity remains exact.
                altered=output[i]!=seq[i]
                values=output[i][altered]
                rank=values.argsort(kind='stable')
                values[rank]=np.sort(seq[i][altered])
                output[i][altered]=values
    if style!='double' and not np.array_equal(zero,seq):
        raise ValueError('Identity remapping failed')
    return zero,warp,np.array(peaks)


def prepare(per_class,style):
    root,paths=train()
    rng=np.random.default_rng(SEED)
    for name in ('zero','warp'):
        (DEST/name).mkdir(parents=True,exist_ok=True)
    eligible=[]
    audit={}
    for sid,p in paths.items():
        if sid.startswith('S_') or p.parent.parent.name!='negative':
            continue
        q=POSE/p.relative_to(root)
        try:
            seq,pose=load(p),load(q)
            corr,shift=alignment(seq,pose)
            track=tracks(seq,pose)
            ok=bool(corr>=.4 and shift==0 and track[:,4].min()<-.5 and track[:,4].max()>.5)
            audit[sid]=dict(corr=corr,lag=shift,eligible=ok)
            if ok:
                eligible.append(sid)
        except (ValueError,FileNotFoundError) as e:
            audit[sid]=dict(error=str(e),eligible=False)
    (DEST/'alignment.json').write_text(json.dumps(audit,indent=2))
    print(len(eligible),'of',len(audit),'eligible',flush=True)
    if not per_class:
        return
    curves=load_aasce(Path('data/aasce'))
    rng.shuffle(curves)
    rng.shuffle(eligible)
    if len(eligible)<3*per_class or len(curves)<3*per_class:
        raise ValueError('Not enough independent sources')
    meta=[]
    examples=[]
    for i,sid in enumerate(eligible[:3*per_class]):
        label=LABELS[i%3]
        source=paths[sid]
        seq=load(source)
        track=tracks(seq,load(POSE/source.relative_to(root)))
        target=rng.uniform(*CLASS_COBB_RANGE[label])
        curve=curves[i].scaled_to_cobb(target)
        if rng.random()<.5:
            curve=curve.mirrored()
        zero,warp,peaks=transform(seq,track,curve,style)
        name=f'W_{label}_{sid}'
        for kind,data in [('zero',zero),('warp',warp)]:
            (DEST/kind/(name+'.pkl')).write_bytes(pickle.dumps(data,protocol=4))
        jitter=np.abs(np.diff(peaks))
        meta.append(dict(id=name,source=sid,curve=curve.name,angle=target,label=label,style=style,
                         max_shift=float(peaks.max()),p95_step=float(np.quantile(jitter,.95)),
                         mae=float(np.abs(warp.astype(float)-zero).mean())))
        if i<3:
            examples.append((seq,zero,warp,track[:,4],peaks,label))
    (DEST/'manifest.json').write_text(json.dumps(meta,indent=2))
    plot(examples)


def plot(examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(13,9))
    for row,(seq,zero,warp,view,peaks,label) in enumerate(examples):
        idx=np.linspace(0,len(seq)-1,8,dtype=int)
        delta=np.abs(warp.astype(float)-zero)
        axes[row,0].imshow(np.vstack([np.hstack(a[idx]) for a in (seq,zero,warp,delta)]),cmap='gray',vmin=0,vmax=255)
        axes[row,0].set_title(label+' / original, zero, warped, absolute difference')
        axes[row,0].axis('off')
        ax=axes[row,1]
        ax.plot(view,label='Signed view proxy')
        ax.plot(peaks,label='Max displacement (px)')
        ax.plot(np.abs(np.diff(warp.astype(float),axis=0)).mean((1,2))/10,label='Frame change / 10')
        ax.plot(np.abs(np.diff(zero.astype(float),axis=0)).mean((1,2))/10,'--',label='Control change / 10')
        ax.legend(fontsize=8,ncol=2)
        ax.set_xlabel('Frame')
    fig.tight_layout()
    fig.savefig(DEST/'quality.png',dpi=120)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--per-class',type=int,default=0)
    parser.add_argument('--style',choices=['double','linear','matched'],default='matched')
    args=parser.parse_args()
    prepare(args.per_class,args.style)
