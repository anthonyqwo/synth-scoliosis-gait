"""Additional sequence-level metrics using ScoNet's original decision rule."""
import csv
import json
from pathlib import Path

import numpy as np

CLASSES = ('negative', 'neutral', 'positive')


def score(labels, logits):
    scores = np.asarray(logits)
    if scores.ndim != 3 or scores.shape[:2] != (len(labels), 3) or not np.isfinite(scores).all():
        raise ValueError("Expected finite ScoNet logits [N, 3, parts]")
    pred = scores.mean(-1).argmax(-1)
    truth = np.array([CLASSES.index(label) for label in labels], dtype=int)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (truth, pred), 1)
    actual, guessed = cm.sum(1), cm.sum(0)
    if np.any(actual == 0):
        raise ValueError("Test split must include all three classes")
    hits = cm.diagonal()
    recalls = hits / actual
    stats = {
        'accuracy': hits.sum() / cm.sum(),
        'macro_precision': (hits / np.maximum(guessed, 1)).mean(),
        'macro_recall': recalls.mean(),
        'macro_f1': (2 * hits / (actual + guessed)).mean(),
        'sensitivity': recalls[2],
        'specificity': cm[:2, :2].sum() / actual[:2].sum(),
        **{f'recall_{name}': recalls[i] for i, name in enumerate(CLASSES)},
    }
    return stats, cm.tolist(), pred


def install_evaluator(folder: Path):
    from evaluation import evaluator
    original = evaluator.evaluate_scoliosis

    def evaluate_scoliosis(data, dataset, metric='euc'):
        stats, matrix, pred = score(data['types'], data['embeddings'])
        result = original(data, dataset, metric)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'view', 'truth', 'prediction'])
            for sid, view, label, idx in zip(data['labels'], data['views'], data['types'], pred, strict=True):
                writer.writerow([sid, view, label, CLASSES[idx]])
        report = dict(metrics=stats, classes=CLASSES, confusion_matrix=matrix, n=len(pred))
        (folder / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(folder, stats)
        result.update({f'scalar/test_{k}/': v for k, v in stats.items()})
        return result

    evaluator.evaluate_scoliosis = evaluate_scoliosis

def install_features(folder):
    """Extract pooled identity features on the E4 training set using E1 weights."""
    from evaluation import evaluator
    from modeling import models
    original = models.ScoNet.forward

    def forward(self, inputs):
        out = original(self, inputs)
        x = out['training_feat']['triplet']['embeddings']
        out['inference_feat']['embeddings'] = x.float().mean(-1)
        return out

    def plot(data, dataset, metric='euc'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
        x = data['embeddings']
        coords = TSNE(random_state=42, init='pca', perplexity=min(30,len(x)-1)).fit_transform(x)
        synthetic = np.array([s.startswith('S_') for s in data['labels']])
        fig, ax = plt.subplots(figsize=(8,6))
        for mask, title in [(synthetic, 'Synthetic'), (~synthetic, 'Real')]:
            ax.scatter(*coords[mask].T, label=title, alpha=.6, s=10)
        ax.set_title('E1 features on E4 training sequences')
        ax.legend()
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / 'tsne.png', dpi=160)
        plt.close(fig)
        np.savez_compressed(folder / 'features.npz', features=x, xy=coords,
                            ids=data['labels'], classes=data['types'])
        return {}

    models.ScoNet.forward = forward
    evaluator.evaluate_scoliosis = plot
