"""GAP-01. Reuse E16 folds to quantify source information in each feature family."""
import csv
import json
import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .source import OUT, SEED, samples, load, frames


def describe(seq):
    x = frames(seq)
    mask = (x>127).astype(np.uint8)
    area = mask.mean(axis=(1,2))
    width = (mask.sum(1)>0).sum(1)
    height = (mask.sum(2)>0).sum(1)
    edge = np.stack([cv2.morphologyEx(f,cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)) for f in mask])
    bands = mask.reshape(30,8,-1).mean(2)
    gray = ((x>0)&(x<255)).mean(axis=(1,2))
    hist = np.histogram(x[(x>0)&(x<255)],bins=np.linspace(0,256,17))[0]
    hist = hist/max(hist.sum(),1)
    # Sample 15 consecutive frames at each end of the sequence, never across the view join.
    windows = np.stack([seq[:15,:,10:-10],seq[-15:,:,10:-10]])>127
    change = (windows[:,1:]!=windows[:,:-1]).mean(axis=(2,3)).ravel()

    # Same binary normalization on both sources. Bound boxes estimated per frame.
    canonical = []
    for f in mask:
        a,b,w,h = cv2.boundingRect(f)
        if not w or not h:
            raise ValueError('Empty silhouette')
        canonical.append(cv2.resize(f[b:b+h,a:a+w],(20,64),interpolation=cv2.INTER_NEAREST))
    canonical = np.stack(canonical).reshape(30,8,-1).mean(2)

    def moments(data):
        return np.r_[np.mean(data,axis=0),np.std(data,axis=0)]
    return dict(area=moments(area),width=moments(width),height=moments(height),
                boundary=moments(edge.mean(axis=(1,2))),gray_fraction=moments(gray),
                gray_hist=hist,bands=moments(bands),motion=moments(change),
                canonical_bands=moments(canonical),torso_only=moments(canonical[:,2:5]))


def evaluate(method):
    rows = {i:(p,y) for i,p,y,*_ in samples(method)}
    folds = json.loads((OUT/f'E16_{method}_outline.json').read_text())['folds']
    ids = sorted({i for f in folds for i in f['train']+f['test']})
    index = {i:j for j,i in enumerate(ids)}
    features = [describe(load(rows[i][0])) for i in ids]
    labels = np.array([rows[i][1] for i in ids])
    result = []
    groups = {key:[key] for key in features[0]}
    groups['binary_outline'] = ['area','width','height','boundary','bands']
    for key,columns in groups.items():
        x = np.stack([np.concatenate([f[c] for c in columns]) for f in features])
        scores = []
        held = []
        for fold in folds:
            a,b = [[index[i] for i in fold[k]] for k in ('train','test')]
            if set(a)&set(b) or labels[b].mean()!=.5:
                raise ValueError('Check E16 partitions')
            model = make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=SEED))
            model.fit(x[a],labels[a])
            prob = model.predict_proba(x[b])[:,1]
            scores.append([balanced_accuracy_score(labels[b],prob>=.5),roc_auc_score(labels[b],prob)])
            held.extend(b)
        mean = np.mean(scores,axis=0)
        abs_diff = np.abs(x[held][labels[held]==0].mean(0)-x[held][labels[held]==1].mean(0))
        col = int(np.argmax(abs_diff)) if key=='gray_hist' else 0
        result.append(dict(method=method,feature=key,n=len(held),balanced_accuracy=mean[0],
                           sd=np.std(scores,axis=0,ddof=1)[0],auc=mean[1],descriptor_index=col,
                           real_mean=x[held][labels[held]==0,col].mean(),
                           synthetic_mean=x[held][labels[held]==1,col].mean()))
        print(key,np.round(mean,4),round(result[-1]['real_mean'],5),
              round(result[-1]['synthetic_mean'],5),flush=True)
    return result


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('method',choices=['E12','hybrid'])
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = evaluate(args.method)
    with (OUT/f'gap_{args.method}.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)
