"""E5-112: compare models from different official splits on their common test sequences.

`matrix` runs where the predictions are and writes anonymous confusion matrices only.
`compare` reads those matrices and applies the rule fixed in TASKS.md before training.

    python -m research.common_compare matrix --out matrices.csv HYB02:0=output/.../HYB02_biomech_seed0
    python -m research.common_compare compare matrices.csv [more.csv ...] --out comparison.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

LABELS = ("negative", "neutral", "positive")
SPLITS = Path("third_party/OpenGait/datasets/Scoliosis1K")
COMMON_ROWS = (110, 9, 259)
POOLINGS = {"all": "eval_20000", "clip30": "eval_20000_clip30"}
CONTRASTS = (("HYB02", "REAL112"), ("REAL112", "E2"), ("HYB02", "E2"))
METRICS = ("accuracy", "recall_positive")
SEEDS = (0, 1, 2)
T95 = 4.302653  # two-sided 95%, 2 degrees of freedom
MARGIN = 5.0
FIELDS = ["model", "seed", "pooling", "scope", "n", "accuracy", "recall_positive",
          "precision_positive", "confusion_matrix"]


def confusion(rows, keep=None):
    """3x3 counts (truth by prediction); fails on duplicate or missing sequences."""
    rows = [r for r in rows if keep is None or r["id"] in keep]
    ids = {r["id"] for r in rows}
    if len(ids) != len(rows):
        raise ValueError("duplicate sequences")
    if keep is not None and len(ids) != len(keep):
        raise ValueError(f"expected {len(keep)} sequences, found {len(ids)}")
    counts = Counter((r["truth"], r["prediction"]) for r in rows)
    cm = [[counts[t, p] for p in LABELS] for t in LABELS]
    if sum(map(sum, cm)) != len(rows):
        raise ValueError("unknown label")
    return cm


def summarise(cm):
    n, hit = sum(map(sum, cm)), cm[2][2]
    called = sum(row[2] for row in cm)
    return dict(n=n, accuracy=sum(cm[i][i] for i in range(3)) / n, recall_positive=hit / sum(cm[2]),
                precision_positive=hit / called if called else 0.0)


def matrix(args):
    s112, s118 = (set(json.loads((args.splits / f"Scoliosis1K_{k}.json").read_text())["TEST_SET"])
                  for k in ("112", "118"))
    out = []
    for spec in args.runs:
        name, folder = spec.split("=", 1)
        model, seed = name.split(":")
        for pooling, sub in POOLINGS.items():
            with (Path(folder) / sub / "predictions.csv").open(newline="", encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            scopes = {"common_378": s112 & s118}
            if model == "REAL112":
                scopes["official_112"] = s112
            for scope, keep in scopes.items():
                cm = confusion(rows, keep)
                if scope == "common_378" and tuple(map(sum, cm)) != COMMON_ROWS:
                    raise ValueError(f"unexpected class counts {[sum(r) for r in cm]}")
                s = {k: round(v, 6) for k, v in summarise(cm).items()}
                out.append(dict(model=model, seed=seed, pooling=pooling, scope=scope, **s,
                                confusion_matrix=json.dumps(cm)))
    write(args.out, FIELDS, out)


def contrast(diffs):
    """Mean and 95% t interval in percentage points; None unless all three seeds exist."""
    if len(diffs) != len(SEEDS):
        return None
    m, half = mean(diffs), T95 * stdev(diffs) / len(diffs) ** 0.5
    return m, m - half, m + half


def verdict(intervals):
    """Pre-registered rule for HYB02 - REAL112, given one interval per primary metric."""
    if any(i is None for i in intervals):
        return "pending"
    if any(i[2] < 0 for i in intervals):
        return "real_better"
    return "close" if all(i[1] > -MARGIN for i in intervals) else "undetermined"


def compare(args):
    runs = {}
    for path in args.matrices:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["scope"] != "common_378":
                    continue
                key = r["model"], int(r["seed"]), r["pooling"]
                if key in runs:
                    raise ValueError(f"duplicate run {key}")
                runs[key] = summarise(json.loads(r["confusion_matrix"]))
    out = []
    for pooling in POOLINGS:
        for a, b in CONTRASTS:
            rows, intervals = [], []
            for metric in METRICS:
                d = {s: 100 * (runs[a, s, pooling][metric] - runs[b, s, pooling][metric])
                     for s in SEEDS if (a, s, pooling) in runs and (b, s, pooling) in runs}
                ci = contrast(list(d.values()))
                intervals.append(ci)
                row = dict(pooling=pooling, contrast=f"{a} - {b}", metric=metric, n_seeds=len(d))
                row.update({f"seed{s}": f"{d[s]:.2f}" if s in d else "" for s in SEEDS})
                row.update(zip(("mean_pp", "t95_lo", "t95_hi"), (f"{v:.2f}" for v in ci) if ci else ("",) * 3))
                rows.append(row)
            for row in rows:
                row["verdict"] = verdict(intervals) if (a, b) == CONTRASTS[0] else ""
            out += rows
    write(args.out, list(out[0]), out)


def write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("matrix")
    p.add_argument("runs", nargs="+", metavar="MODEL:SEED=RUN_DIR")
    p.add_argument("--splits", type=Path, default=SPLITS)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=matrix)
    p = sub.add_parser("compare")
    p.add_argument("matrices", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(func=compare)
    a = ap.parse_args()
    a.func(a)