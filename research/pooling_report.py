"""Anonymous comparison of whole-sequence and clip-averaged evaluation for finished runs.

    python -m research.pooling_report --out reports/a/EVAL-04 --iter 12000 \
        --runs DEV_E2=ScoNet/DEV_E2_repeat_seed0 DEV_HYB02=ScoNet/DEV_HYB02_biomech_seed0 \
        --contrast DEV_HYB02:DEV_E2
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from research.stats_analysis import paired_bootstrap

CLASSES = ("negative", "neutral", "positive")
COUNTS = {149: [119, 15, 15], 749: [204, 126, 419]}


def load(folder):
    """Return ids, truth, prediction and the stored metrics, after checking that they agree."""
    with (folder / "predictions.csv").open(encoding="utf-8") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r["id"], r["view"]))
    keys = [(r["id"], r["view"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate predictions in {folder}")
    code = {str(i): i for i in range(3)} | {c: i for i, c in enumerate(CLASSES)}
    truth, pred = (np.array([code[r[k]] for r in rows]) for k in ("truth", "prediction"))
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (truth, pred), 1)
    stored = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if stored["confusion_matrix"] != cm.tolist():
        raise ValueError(f"metrics.json disagrees with predictions.csv in {folder}")
    if cm.sum(1).tolist() != COUNTS.get(len(rows)):
        raise ValueError(f"Unexpected class counts {cm.sum(1).tolist()} in {folder}")
    return keys, truth, pred, cm


def scores(cm):
    hit = cm.diagonal()
    out = {"n": int(cm.sum()), "accuracy": hit.sum() / cm.sum(),
           "macro_f1": (2 * hit / (cm.sum(0) + cm.sum(1))).mean()}
    out.update({f"recall_{c}": hit[i] / cm[i].sum() for i, c in enumerate(CLASSES)})
    return {k: v if k == "n" else round(float(v), 6) for k, v in out.items()}


def report(root, runs, iteration, clip, contrasts):
    data, metrics, paired = {}, [], []
    for name, folder in runs.items():
        for pooling, suffix in (("all", ""), (f"clip{clip}", f"_clip{clip}")):
            data[name, pooling] = load(root / folder / f"eval_{iteration:05d}{suffix}")
            metrics.append({"model": name, "pooling": pooling, **scores(data[name, pooling][3]),
                            "confusion_matrix": json.dumps(data[name, pooling][3].tolist())})
    keys, truth = next(iter(data.values()))[:2]
    if any(d[0] != keys or (d[1] != truth).any() for d in data.values()):
        raise ValueError("Runs were not evaluated on the same sequences")

    def add(kind, label, a, b):
        r = paired_bootstrap(truth, data[a][2], data[b][2])
        paired.append({"kind": kind, "contrast": label,
                       **{k: round(v, 2) for k, v in r.items() if not k.endswith("_p")}})

    for name in runs:
        add(f"clip{clip} - all", name, (name, f"clip{clip}"), (name, "all"))
    for pooling in ("all", f"clip{clip}"):
        for a, b in contrasts:
            add(pooling, f"{a} - {b}", (a, pooling), (b, pooling))
    return metrics, paired


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="NAME=MODEL/RUN_FOLDER")
    p.add_argument("--contrast", nargs="*", default=[], help="A:B gives A - B")
    p.add_argument("--iter", type=int, required=True)
    p.add_argument("--clip-frames", type=int, default=30)
    p.add_argument("--root", type=Path, default=Path("output/Scoliosis1K"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    metrics, paired = report(a.root, dict(r.split("=", 1) for r in a.runs), a.iter, a.clip_frames,
                             [c.split(":") for c in a.contrast])
    a.out.mkdir(parents=True, exist_ok=True)
    write(a.out / "metrics.csv", metrics)
    write(a.out / "paired.csv", paired)
    for r in metrics + paired:
        print(r)


if __name__ == "__main__":
    main()
