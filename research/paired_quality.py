"""SYN-01 paired quality checks. Only anonymous summaries leave output/."""
from collections import Counter
import json
import numpy as np
from .fit_library import OUT
from .source import LABELS, train, load


def temporal(seq):
    """Normalized frame differences within two independent 45-frame views."""
    x = seq.astype(np.float32).reshape(2,45,64,64)/255
    return float(np.abs(np.diff(x,axis=1)).mean())


def audit():
    root,paths = train()
    rows = []
    for sid,path in paths.items():
        if not sid.startswith('S_'):
            continue
        a = json.loads((root.parent/(sid+'.json')).read_text())
        b = json.loads((OUT/(sid+'.json')).read_text())
        for key in ('curve','label','clip','start','distance','betas','mirror','target'):
            if a[key] != b[key]:
                raise ValueError(f'Unmatched {key}')
        orig = load(path)
        new = load(OUT/'sil'/path.relative_to(root))
        if orig.shape != new.shape or new.shape != (90,64,64) or b['face_flips'][-1]:
            raise ValueError('Bad pair')
        g = b['rotation_gain']
        rows.append(dict(label=b['label'],gain=g,regularized=int(b['smooth_weight']>1),blended=int(b['pose_mix']>0),reduced=int(g<1),zero=int(g==0),
                         projected_error_deg=abs(b['projected_angle']-b['target']),
                         shift_mm=b['max_shift_mm'],shoulder_mm=b['shoulder_mm'],
                         axial_input_deg=b['axial_deg'],axial_applied_deg=g*b['axial_deg'],
                         before_delta=temporal(orig),after_delta=temporal(new),
                         paired_mae=float(np.abs(new.astype(np.float32)-orig).mean()/255)))
    if Counter(r['label'] for r in rows)!=Counter(negative=89,neutral=224,positive=224):
        raise ValueError('Incomplete paired audit')
    report = {}
    for label in LABELS:
        group = [r for r in rows if r['label']==label]
        stats = dict(n=len(group))
        for k in group[0]:
            if k=='label':
                continue
            x = np.array([r[k] for r in group])
            stats[k] = dict(mean=float(x.mean()),p90=float(np.percentile(x,90)))
            if k in ('reduced','zero','regularized','blended'):
                stats[k]['count'] = int(x.sum())
        report[label] = stats
    fits = []
    for f in (OUT/'fits').glob('????.npz'):
        with np.load(f) as data:
            fits.append([float(data['reprojection_pct']),float(data['axial_sd_deg'].mean()),
                         int(data['failed']),int(data['invalid'])])
    x = np.asarray(fits)
    report['fits'] = dict(n=len(fits),fitted_pct_mean=x[:,0].mean(),
                          axial_multistart_sd_deg_mean=x[:,1].mean(),
                          failed_starts=int(x[:,2].sum()),invalid=int(x[:,3].sum()))
    retries = []
    for f in (OUT/'retry').glob('????.npz'):
        with np.load(f) as data:
            retries.append([int(data['retry_starts']),int(data['retry_failed'])])
    report['fits']['recovered_curves'] = len(retries)
    report['fits']['retry_starts'] = sum(r[0] for r in retries)
    report['fits']['retry_failures'] = sum(r[0]-10+r[1] for r in retries)
    return report


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout='constrained')
    i = np.arange(3)
    for ax,keys,title in zip(axes,[['reduced'],['axial_input_deg','axial_applied_deg'],
                                  ['before_delta','after_delta']],
                             ['Reduced gain (%)','Mean absolute axial angle (deg)',
                              'Within-view frame change (MAE)']):
        for j,k in enumerate(keys):
            y = [report[label][k]['mean']*(100 if k=='reduced' else 1) for label in LABELS]
            labels = dict(reduced='Reduced',axial_input_deg='Input',axial_applied_deg='After gain',
                          before_delta='E9',after_delta='E12')
            bars = ax.bar(i+(j-(len(keys)-1)/2)*.36,y,.36,color=['#214966','#c26b34'][j],label=labels[k])
            ax.bar_label(bars,fmt='%.3g',fontsize=8,padding=2)
        ax.set_xticks(i,LABELS)
        ax.set_title(title,fontsize=11)
        ax.set_ylim(0,max(ax.get_ylim()[1]*1.22,.001))
        if len(keys)>1:
            ax.legend(loc='upper left',frameon=False,ncol=2,fontsize=8)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('E12  |  Paired synthetic gait quality, 537 clips')
    fig.savefig(OUT/'paired_quality.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    result = audit()
    (OUT/'paired_quality.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    plot(result)
    print(result['fits'])
