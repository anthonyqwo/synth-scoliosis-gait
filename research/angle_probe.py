"""Probe assigned angles across held-out AMASS actors without reusing test curves."""
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .source import OUT, LABELS, SEED, samples, features, load


def partitions(groups,curves):
    for actor in sorted(set(groups)):
        test = groups==actor
        train = (~test)&(~np.isin(curves,curves[test]))
        if not test.any() or not train.any() or set(curves[test])&set(curves[train]):
            raise ValueError('Non-independent motion/curve split')
        yield train,test


def evaluate(method, frozen):
    rows = samples(method)
    select = np.array([i for i,row in enumerate(rows) if row[2]])
    ids,paths,_,groups,curves,y = map(np.array, zip(*(rows[i] for i in select)))
    if frozen:
        order = json.loads((OUT/f'{method}_ids.json').read_text())
        if [order[i] for i in select] != ids.tolist():
            raise ValueError('Feature mismatch')
        x = np.load(OUT/f'{method}_sconet.npy')[select]
    else:
        x = np.stack([features(load(p)) for p in paths])
    pred = np.empty_like(y)
    scores = []
    for train,test in partitions(groups,curves):
        if any(set(y[m])!=set(LABELS) for m in (train,test)):
            raise ValueError('Incomplete class coverage')
        model = make_pipeline(StandardScaler(),LogisticRegression(
            class_weight='balanced',random_state=SEED,max_iter=2000))
        model.fit(x[train],y[train])
        pred[test] = model.predict(x[test])
        scores.append(balanced_accuracy_score(y[test],pred[test]))
    return dict(n=len(y),actors=len(scores),balanced_accuracy=balanced_accuracy_score(y,pred),
                actor_mean=np.mean(scores),actor_sd=np.std(scores,ddof=1),
                macro_f1=f1_score(y,pred,average='macro'),
                confusion=confusion_matrix(y,pred,labels=LABELS).tolist())


if __name__ == '__main__':
    a,b = samples('E9'), samples('E12')
    if [r[:1]+r[2:] for r in a] != [r[:1]+r[2:] for r in b]:
        raise ValueError('Unmatched E9 and E12 data')
    report = dict(labels=LABELS,seed=SEED)
    for method in ('E9','E12'):
        for frozen in (False,True):
            key = method+('_frozen' if frozen else '_outline')
            report[key] = evaluate(method,frozen)
            print(key,report[key],flush=True)
    (OUT/'E12'/'angle_probe.json').write_text(json.dumps(report,indent=2,allow_nan=False))
