"""E16. Train-only source probes. Run from repo root: python -m research.source."""
import argparse
import csv
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path('output/v2')
LABELS = ('negative','neutral','positive')
SEED = 42


def load(p):
    with p.open('rb') as f:
        return np.asarray(pickle.load(f))


def train(key="E9"):
    cfg = yaml.safe_load(Path(f'output/prepared/{key}.yaml').read_text())['data_cfg']
    split = json.loads(Path(cfg['dataset_partition']).read_text())
    official = json.loads(Path('third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json').read_text())
    assert split['TEST_SET'] == official['TEST_SET']
    assert [i for i in split['TRAIN_SET'] if not i.startswith('S_')] == official['TRAIN_SET']
    root = Path(cfg['dataset_root'])
    return root, {i: next((root/i).glob('*/000_180/*.pkl')) for i in split['TRAIN_SET']}


def frames(seq):
    if seq.ndim != 3 or seq.shape[1:] != (64,64) or len(seq)<30:
        raise ValueError(seq.shape)
    return seq[((np.arange(30)+.5)*len(seq)/30).astype(int),:,10:-10]


def features(seq):
    x = frames(seq)
    mask = (x > 127).astype(np.uint8)
    edge = np.array([cv2.morphologyEx(f, cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).sum() for f in mask])
    stats = np.column_stack([mask.mean((1,2)), (mask.sum(1)>0).sum(1),
                             (mask.sum(2)>0).sum(1), edge, ((x>0)&(x<255)).mean((1,2)),
                             mask.reshape(30,8,-1).mean(2)])
    return np.r_[stats.mean(0),stats.std(0)]


def samples(method):
    root, paths = train(method if method in ('E9','E12') else 'E9')
    real = {i:p for i,p in paths.items() if not i.startswith('S_')}
    people = {}
    table = Path('data/subjects.csv')
    if table.exists():
        with table.open(encoding='utf-8-sig') as f:
            people = {r['id']:r['subject'] for r in csv.DictReader(f)}
        if not all(people.get(i) for i in real):
            raise ValueError('Incomplete subject map')
    if method in ('E9','E12'):
        synth = {}
        for i in paths.keys()-real.keys():
            meta = json.loads((root.parent/f'{i}.json').read_text())
            synth[i] = (paths[i], 'motion-'+Path(meta['clip']).name.split('_')[0],meta['curve'])
    else:
        meta = json.loads((OUT/'E10'/'manifest.json').read_text())
        synth = {r['id']:(OUT/'E10'/method/(r['id']+'.pkl'),people.get(r['source'],r['source']),r['curve'])
                 for r in meta if r['source'] in real}
        # Never compare a derivative to its exact source in the same fold.
        used = {g for _,g,_ in synth.values()}
        real = {i:p for i,p in real.items() if people.get(i,i) not in used}
    rows = [(i,p,0,people.get(i,i),'',p.parent.parent.name) for i,p in real.items()]
    rows.extend((i,p,1,g,c,paths[i].parent.parent.name if method in ('E9','E12') else i.split('_')[1])
                for i,(p,g,c) in sorted(synth.items()))
    return rows


def run(method, frozen=False):
    OUT.mkdir(parents=True,exist_ok=True)
    rows = samples(method)
    rng = np.random.default_rng(SEED)
    ids,paths,y,groups,curves,labels = map(np.array,zip(*rows))
    if frozen:
        x = np.load(OUT/f'{method}_sconet.npy')
        if ids.tolist()!=json.loads((OUT/f'{method}_ids.json').read_text()):
            raise ValueError('Feature IDs changed')
    else:
        x = np.stack([features(load(p)) for p in paths])
    folds = {}
    for domain in (0,1):
        for j,g in enumerate(rng.permutation(sorted(set(groups[y==domain])-folds.keys()))):
            folds[g] = j%5
    fold = np.array([folds[g] for g in groups])
    details = []
    for k in range(5):
        test = fold==k
        keep = ~np.isin(curves,list(set(curves[test])-{''}))
        def balance(mask):
            chunks = [np.flatnonzero(mask & (labels==c) & (y==d)) for c in LABELS for d in (0,1)]
            n = min(map(len,chunks))
            if not n:
                raise ValueError(f'No matched samples in fold {k}')
            return np.concatenate([rng.choice(v,n,replace=False) for v in chunks])
        a,b = balance(~test & keep),balance(test)
        assert not set(groups[a]) & set(groups[b])
        assert not (set(curves[a]) & set(curves[b]))-{''}
        clf = make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=SEED))
        clf.fit(x[a],y[a])
        prob = clf.predict_proba(x[b])[:,1]
        details.append(dict(fold=k,train=ids[a].tolist(),test=ids[b].tolist(),
                        balanced_accuracy=balanced_accuracy_score(y[b],prob>=.5),
                        auc=roc_auc_score(y[b],prob)))
    scores = np.array([[d['balanced_accuracy'],d['auc']] for d in details])
    means = scores[rng.integers(5,size=(5000,5))].mean(1)
    result = dict(method=method,seed=SEED,frames=30,features='frozen E1' if frozen else 'outline',
                  subject_map=Path('data/subjects.csv').exists(),test_n=sum(len(d['test']) for d in details),
                  balanced_accuracy=scores[:,0].mean(),auc=scores[:,1].mean(),
                  fold_bootstrap_ci95=np.quantile(means,[.025,.975],axis=0).T.tolist())
    print(result)
    path = OUT/f"E16_{method}_{result['features'].replace(' ','_')}.json"
    path.write_text(json.dumps(dict(**result,folds=details),indent=2))
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['E9','E12','warp','zero','hybrid'])
    parser.add_argument('--frozen',action='store_true')
    args=parser.parse_args()
    run(args.method,args.frozen)
