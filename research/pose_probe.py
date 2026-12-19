"""POSE-01: do simple 2D-pose features of the real training sequences carry class signal?

Reads only the official 118 TRAIN_SET poses (never the test split) and fits
class-weighted logistic regressions on hand-made feature groups. Writes group
summaries only. Asymmetry features are signed in the body frame (left minus
right), so they do not flip between the front and back views.

    python -m research.pose_probe [--pose data/Scoliosis1K-pose-pkl]
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SPLIT = Path("third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json")
OUT = Path("output/v2/pose_probe")
NOSE, LS, RS, LH, RH, LA, RA = 0, 5, 6, 11, 12, 15, 16  # COCO-17
CLASSES = ["negative", "neutral", "positive"]


def features(a: np.ndarray) -> dict[str, list[float]] | None:
    x, y, c = a[..., 0], a[..., 1], a[..., 2]
    width = x[:, LS] - x[:, RS]
    shoulders, hips = (a[:, LS, :2] + a[:, RS, :2]) / 2, (a[:, LH, :2] + a[:, RH, :2]) / 2
    torso = np.linalg.norm(shoulders - hips, axis=1)
    ok = (c[:, [LS, RS, LH, RH]].min(1) > 0.6) & (torso > 5) & (np.abs(width) > 0.12 * torso)
    if ok.sum() < 20:
        return None
    facing, t = np.sign(width[ok]), torso[ok]
    shoulder = (y[ok, LS] - y[ok, RS]) / t
    hip = (y[ok, LH] - y[ok, RH]) / t
    shift = (shoulders[ok, 0] - hips[ok, 0]) * facing / t
    legs = (np.linalg.norm(a[ok, LH, :2] - a[ok, LA, :2], axis=1)
            + np.linalg.norm(a[ok, RH, :2] - a[ok, RA, :2], axis=1)) / 2 / t
    ankles = np.abs(x[ok, LA] - x[ok, RA]) / t
    return {
        "asymmetry_size": [abs(shoulder.mean()), abs(hip.mean()), abs(shift.mean()), abs((shoulder - hip).mean()),
                           np.median(abs(shoulder)), np.median(abs(hip)), np.median(abs(shift))],
        "asymmetry_signed": [shoulder.mean(), hip.mean(), shift.mean()],
        "asymmetry_spread": [shoulder.std(), hip.std(), shift.std()],
        "build": [(np.abs(width[ok]) / t).mean(), (np.abs(x[ok, LH] - x[ok, RH]) / t).mean(), legs.mean()],
        "image_size": [t.mean(), t.max(), t.min()],
        "recording": [ok.mean(), c.mean(), (facing > 0).mean()],
        "stride": [ankles.std(), ankles.mean()],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pose", type=Path, default=Path("data/Scoliosis1K-pose-pkl"))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows, labels, skipped = [], [], 0
    for sid in json.loads(SPLIT.read_text())["TRAIN_SET"]:
        path = next((args.pose / sid).glob("*/*/*.pkl"))
        with open(path, "rb") as f:
            row = features(np.asarray(pickle.load(f), dtype=np.float64))
        if row is None:
            skipped += 1
            continue
        rows.append(row)
        labels.append(path.parts[-3])
    y = np.array(labels)
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))

    def score(groups, target):
        X = np.array([sum((r[g] for g in groups), []) for r in rows])
        values = [balanced_accuracy_score(target, cross_val_predict(
            model, X, target, cv=StratifiedKFold(5, shuffle=True, random_state=s))) for s in range(args.repeats)]
        return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))

    groups = list(rows[0])
    asym = [g for g in groups if g.startswith("asymmetry")]
    other = [g for g in groups if g not in asym]
    rng = np.random.default_rng(0)
    shuffled = [score(groups, rng.permutation(y))["mean"] for _ in range(10)]
    size = np.array([r["asymmetry_size"] for r in rows])
    names = ["shoulder_height", "hip_height", "trunk_shift"]
    result = dict(
        split="official 118 TRAIN_SET only", n=len(y), skipped=skipped,
        counts={c: int((y == c).sum()) for c in CLASSES}, chance=1 / 3, repeats=args.repeats,
        three_class_balanced_accuracy=dict(
            {g: score([g], y) for g in groups},
            asymmetry_all=score(asym, y), not_asymmetry=score(other, y), all=score(groups, y)),
        negative_vs_rest_balanced_accuracy=dict(all=score(groups, y != "negative"), asymmetry_all=score(asym, y != "negative")),
        shuffled_labels_three_class=dict(mean=float(np.mean(shuffled)), max=float(np.max(shuffled))),
        mean_abs_asymmetry_over_torso_length={
            n: {c: float(size[y == c, i].mean()) for c in CLASSES} for i, n in enumerate(names)},
        mean_torso_pixels={c: float(np.mean([r["image_size"][0] for r, l in zip(rows, y) if l == c])) for c in CLASSES},
        max_torso_pixels={c: float(np.mean([r["image_size"][1] for r, l in zip(rows, y) if l == c])) for c in CLASSES},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
