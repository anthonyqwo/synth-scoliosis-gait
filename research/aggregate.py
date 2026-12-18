"""Export aggregate probes only. Never publish folds, file names or predictions."""
import csv
import json
from pathlib import Path
import platform
import numpy as np
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path('output/v2')
DEST = ROOT/'aggregate'
METHODS = ['E9','E12','zero','warp','hybrid']
FEATURES = ['outline','frozen E1']


def read(path):
    return json.loads((ROOT/path).read_text())


def write(name,rows):
    with (DEST/name).open('w',newline='',encoding='utf8') as f:
        out = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


def summary():
    signals = read('E12/angle_probe.json')
    rows = []
    for feature in FEATURES:
        tag = 'outline' if feature=='outline' else 'frozen'
        derivatives = read('E10/signal_'+tag+'_hybrid.json')
        for method in METHODS:
            source = read('E16_'+method+'_'+feature.replace(' ','_')+'.json')
            if source['method']!=method or source['features']!=feature or len(source['folds'])!=5:
                raise ValueError('Missing probe or wrong feature extractor')
            reference = 'E9' if method in ('E9','E12') else 'zero'
            base = read('E16_'+reference+'_'+feature.replace(' ','_')+'.json')
            for a,b in zip(source['folds'],base['folds']):
                if a['train']!=b['train'] or a['test']!=b['test']:
                    raise ValueError('Inconsistent evaluation pairs')
            angle = signals[method+'_'+tag] if reference=='E9' else derivatives[method]
            low,high = source['fold_bootstrap_ci95'][0]
            rows.append(dict(method=method,feature=feature,source_n=source['test_n'],
                             source_bacc=source['balanced_accuracy'],ci_low=low,ci_high=high,
                             source_auc=source['auc'],angle_n=angle.get('n',derivatives['n']),
                             angle_bacc=angle['balanced_accuracy'],angle_macro_f1=angle['macro_f1']))
    return rows


def chart(rows):
    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,k,title,baseline in zip(axes,['source_bacc','angle_bacc'],
            ['Real vs synthetic source','Assigned bending class'],[50,100/3]):
        for j,feature in enumerate(FEATURES):
            data = [r for r in rows if r['feature']==feature]
            heights = [100*r[k] for r in data]
            bars = ax.bar(np.arange(5)+(.18 if j else -.18),heights,.36,
                          color=['#214966','#c26b34'][j],label=feature)
            ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2,bbox=dict(fc='white',ec='none',pad=.35))
        ax.axhline(baseline,ls='--',lw=1,color='#3e4448')
        ax.axvline(1.5,color='#bdbdbd',lw=1)
        ax.set_xticks(range(5),['E9','E12','Identity','2D warp','Hybrid'])
        ax.set_ylabel('Balanced accuracy (%)')
        ax.set_title(title)
        ax.set_ylim(0,115 if k=='source_bacc' else 55)
        ax.spines[['top','right']].set_visible(False)
    axes[1].legend(loc='upper right',frameon=False,ncol=2)
    fig.suptitle('Train-only probes  |  AMASS renderings and real-gait derivatives')
    fig.savefig(DEST/'probes.png',dpi=160)
    plt.close(fig)


def main():
    DEST.mkdir(exist_ok=True)
    rows = summary()
    write('probes.csv',rows)
    chart(rows)
    cohort = read('E10/manifest.json')
    hybrid = read('E10/hybrid/metrics.json')
    if [r['id'] for r in cohort]!=[r['id'] for r in hybrid]:
        raise ValueError('Unmatched derivatives')
    stats = []
    for method,seq in [('warp',cohort),('hybrid',hybrid)]:
        for label in ('negative','neutral','positive'):
            group = [r for r in seq if r['label']==label]
            stats.append(dict(method=method,label=label,n=len(group),
                              unchanged=sum(r['mae']==0 for r in group),
                              **{k+'_median':np.median([r[k] for r in group])
                                 for k in ['max_shift','p95_step','mae']}))
    write('displacement.csv',stats)
    print(platform.python_version(),np.__version__,sklearn.__version__)


if __name__=='__main__':
    main()
