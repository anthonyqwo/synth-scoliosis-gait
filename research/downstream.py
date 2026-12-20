"""REP-01: recompute pooled sequence scores from anonymous confusion matrices."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from pipeline import paths
from scripts.verify_real import LABELS, verify_predictions

KEYS = ('E1','E2','E3','E9','E12','E14','E15','E18','E19','HYB02','HYB02_ZERO','HYB02_SINE')
PEER_KEYS = ('E1','E2','E3','E14','E15','E18','E19','HYB02','HYB02_ZERO','HYB02_SINE')
METRICS = ('accuracy','macro_precision','macro_recall','macro_f1',
           'recall_negative','recall_neutral','recall_positive','sensitivity','specificity')
OUT = Path('output/v2/downstream')


def metrics(matrix):
    a = np.asarray(matrix)
    if a.shape!=(3,3) or a.dtype.kind not in 'iu' or (a<0).any() or a.sum(1).tolist()!=[204,126,419]:
        raise ValueError('Expected official 118 counts with true labels on rows')
    tp = np.diag(a)
    precision = tp/a.sum(0).clip(1)
    recall = tp/a.sum(1)
    f1 = 2*tp/(a.sum(0)+a.sum(1))
    return dict(zip(METRICS,[tp.sum()/749,precision.mean(),recall.mean(),f1.mean(),
                             *recall,recall[2],a[:2,:2].sum()/330]))


def local_rows():
    split = json.loads(Path('third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json').read_text())
    _,cfg,_ = paths('E1',0)
    root = Path(cfg['data_cfg']['dataset_root'])
    truth = {}
    for i in split['TEST_SET']:
        src, = (root/i).glob('*/*/*.pkl')
        truth[i] = src.parent.parent.name
    for key in KEYS:
        if not Path(f'output/prepared/{key}.yaml').exists():
            continue
        for seed in range(3):
            _,cfg,folder = paths(key,seed)
            evaluation = folder/'eval_20000'
            if not (evaluation/'metrics.json').exists():
                continue
            stamp = json.loads((folder/'run.json').read_text())
            sampler = cfg['trainer_cfg']['sampler']
            if (stamp['key']!=key or stamp['seed']!=seed or stamp['total']!=20000
                    or sampler['batch_size']!=[8,4] or sampler['frames_num_fixed']!=30):
                raise ValueError('Unexpected protocol')
            stats = verify_predictions(evaluation,truth)
            report = json.loads((evaluation/'metrics.json').read_text())
            cm = report['confusion_matrix']
            for k,v in metrics(cm).items():
                np.testing.assert_allclose(v,stats[k],atol=1e-8)
            yield key,seed,cm,'A'


def summarize(rows):
    results = {}
    for key,seed,cm,source in rows:
        if key not in KEYS or seed not in range(3) or (key,seed) in results:
            raise ValueError('Duplicate or unplanned run')
        results[key,seed] = dict(model=key,seed=seed,host=source,n=749,
                                 **metrics(cm),**{f'cm{i}{j}':cm[i][j] for i,j in np.ndindex(3,3)})
    summaries,paired = [],[]
    for key in KEYS:
        group = [results[key,s] for s in range(3) if (key,s) in results]
        if not group:
            continue
        record = dict(model=key,n_seeds=len(group),seeds=','.join(str(r['seed']) for r in group))
        for metric in METRICS:
            values = [r[metric] for r in group]
            record[metric] = np.mean(values)
            record[metric+'_sd'] = np.std(values,ddof=1) if len(group)>1 else ''
        summaries.append(record)
        if key!='E12':
            for r in group:
                other = results.get(('E12',r['seed']))
                if other:
                    paired.append(dict(contrast='E12-'+key,seed=r['seed'],
                                       **{k:100*(other[k]-r[k]) for k in METRICS}))
        if key in ('E14','E15','E18','E19','HYB02','HYB02_ZERO','HYB02_SINE'):
            for r in group:
                base = results.get(('E2',r['seed']))
                if base:
                    paired.append(dict(contrast=key+'-E2',seed=r['seed'],
                                       **{k:100*(r[k]-base[k]) for k in METRICS}))
        if key=='HYB02':
            for r in group:
                for ctrl_name in ('HYB02_ZERO','HYB02_SINE'):
                    ctrl = results.get((ctrl_name,r['seed']))
                    if ctrl:
                        paired.append(dict(contrast='HYB02-'+ctrl_name,seed=r['seed'],
                                           **{k:100*(r[k]-ctrl[k]) for k in METRICS}))
    return list(results.values()),summaries,paired


def write_csv(name,rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        if rows:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


def plots(rows,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,key,label in zip(axes,['macro_f1','recall_neutral'],['Macro F1','Neutral recall']):
        for i,r in enumerate(summary):
            scores = [100*v[key] for v in rows if v['model']==r['model']]
            ax.scatter([i]*len(scores),scores,color='#19728b',s=32,zorder=3)
            ax.plot([i-.18,i+.18],[100*r[key]]*2,color='#b55032',lw=2)
            if len(scores)>1:
                ax.errorbar(i,np.mean(scores),yerr=np.std(scores,ddof=1),color='#243f5b',capsize=4)
        ax.set_xticks(range(len(summary)),[f"{r['model']}\nn={r['n_seeds']}" for r in summary])
        ax.set_ylim(0,100)
        ax.set_title(label+' (%)')
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Official 118  |  749 sequences per seed  |  Points, mean and sample SD')
    fig.savefig(OUT/'scores.png',dpi=160)
    plt.close(fig)
    fig,axes = plt.subplots(1,len(summary),figsize=(3.1*len(summary),3.4),squeeze=False,layout='constrained')
    for ax,r in zip(axes[0],summary):
        group = [v for v in rows if v['model']==r['model']]
        cm = np.mean([np.array([v[f'cm{i}{j}'] for i,j in np.ndindex(3,3)]).reshape(3,3) for v in group],axis=0)
        pct = 100*cm/cm.sum(1,keepdims=True)
        ax.imshow(pct,vmin=0,vmax=100,cmap='Blues')
        for i,j in np.ndindex(3,3):
            ax.text(j,i,f'{pct[i,j]:.1f}',ha='center',va='center',color='white' if pct[i,j]>55 else '#112033')
        ax.set_xticks(range(3),['Neg','Neu','Pos'])
        ax.set_yticks(range(3),['Neg','Neu','Pos'])
        ax.set_title(f"{r['model']}  •  n={len(group)}")
    fig.suptitle('Mean confusion (%)  |  Rows: true class    Columns: prediction')
    fig.savefig(OUT/'confusion.png',dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--peer',type=Path,help='Reviewed JSON list of model, seed, classes, confusion_matrix')
    args = parser.parse_args()
    data = list(local_rows())
    if args.peer:
        for r in json.loads(args.peer.read_text(encoding='utf8')):
            if r['classes']!=LABELS or r['model'] not in PEER_KEYS:
                raise ValueError('Check peer baseline and class order')
            data.append((r['model'],r['seed'],r['confusion_matrix'],'B'))
    rows,summary,paired = summarize(data)
    OUT.mkdir(parents=True,exist_ok=True)
    write_csv('runs.csv',rows)
    write_csv('summary.csv',summary)
    write_csv('paired_pp.csv',paired)
    plots(rows,summary)
    print([(r['model'],r['seeds']) for r in summary])


if __name__=='__main__':
    main()
