"""Can a probe identify E10's assigned bending class without the original?"""
import argparse
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .source import OUT, LABELS, SEED, features, load, samples


def evaluate(frozen,hybrid=False):
    rows = samples('warp')
    selected = [i for i,row in enumerate(rows) if row[2]]
    ids, _, _, groups, curves, y = map(np.array, zip(*(rows[i] for i in selected)))
    if len(set(curves)) != len(curves):
        raise ValueError('Repeated curve IDs require grouping by curve as well')
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(ids, y, groups))
    report = dict(seed=SEED, n=len(ids), classes=LABELS,
                  evaluation_ids=[ids[b].tolist() for a,b in folds])
    methods = ('zero','warp','hybrid') if hybrid else ('zero','warp')
    for method in methods:
        if frozen:
            order = json.loads((OUT/f'{method}_ids.json').read_text())
            if [order[i] for i in selected] != ids.tolist():
                raise ValueError('Unmatched sequence IDs')
            x = np.load(OUT/f'{method}_sconet.npy')[selected]
        else:
            x = np.stack([features(load(OUT/'E10'/method/(sid+'.pkl'))) for sid in ids])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,random_state=SEED))
        pred = cross_val_predict(model,x,y,cv=folds)
        report[method] = dict(balanced_accuracy=balanced_accuracy_score(y,pred),
                              macro_f1=f1_score(y,pred,average='macro'),
                              confusion=confusion_matrix(y,pred,labels=LABELS).tolist())
        print('frozen' if frozen else 'outline', method, report[method])
    name = 'signal_frozen' if frozen else 'signal_outline'
    if hybrid:
        name += '_hybrid'
    (OUT/'E10'/(name+'.json')).write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--hybrid',action='store_true')
    args=parser.parse_args()
    evaluate(False,args.hybrid)
    if (OUT/'warp_sconet.npy').exists():
        evaluate(True,args.hybrid)
