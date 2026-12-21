"""STAT-01: Formal paired statistical significance testing for official 118 screening results.

Produces strictly anonymous aggregate statistics (never exports subject/sequence IDs or
per-case predictions):
1. Seed-level paired t-tests across multi-seed runs in output/v2/downstream/runs.csv.
2. Sequence-level exact two-sided McNemar's test (n=749) on paired seed-0 local predictions.
3. Sequence-level 10,000-resample paired non-parametric bootstrap (95% CI & two-sided p)
   for delta Macro F1, Accuracy, Neutral Recall, and Positive Recall (n=749).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel

from pipeline import paths
from scripts.verify_real import LABELS

OUT = Path("output/v2/stats")
N_BOOT = 10000
BOOT_SEED = 42

SEED_CONTRASTS = [
    ("HYB02", "E2"),
    ("HYB02", "E3"),
    ("HYB02", "E1"),
    ("HYB02", "E9"),
    ("HYB02", "E12"),
    ("HYB02", "E15"),
    ("HYB02", "E19"),
    ("HYB02", "HYB02_ZERO"),
    ("HYB02", "HYB02_SINE"),
    ("HYB02_ZERO", "E2"),
    ("HYB02_SINE", "HYB02_ZERO"),
    ("HYB02_SINE", "E2"),
    ("E12", "E9"),
    ("E19", "E2"),
    ("E15", "E2"),
]

SEQ_CONTRASTS = [
    ("HYB02", "E2"),
    ("HYB02", "HYB02_ZERO"),
    ("HYB02", "HYB02_SINE"),
    ("HYB02_SINE", "HYB02_ZERO"),
    ("HYB02_ZERO", "E2"),
    ("HYB02", "E12"),
    ("HYB02", "E9"),
    ("HYB02", "E1"),
    ("E14", "E12"),
    ("E14", "E9"),
    ("E12", "E9"),
]


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float, float]:
    """Return (accuracy, macro_f1, recall_neutral, recall_positive) in percentage points."""
    acc = float(np.mean(y_true == y_pred)) * 100.0
    f1s = []
    rec = []
    for c in range(3):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom_f1 = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom_f1) if denom_f1 > 0 else 0.0)
        denom_r = tp + fn
        rec.append((tp / denom_r) if denom_r > 0 else 0.0)
    return acc, float(np.mean(f1s)) * 100.0, rec[1] * 100.0, rec[2] * 100.0


def mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """Exact two-sided McNemar test on paired correctness indicators."""
    ca = y_true == pred_a
    cb = y_true == pred_b
    a_only = int(np.sum(ca & ~cb))  # A right, B wrong
    b_only = int(np.sum(~ca & cb))  # A wrong, B right
    n_disc = a_only + b_only
    p_val = float(binomtest(min(a_only, b_only), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return dict(
        n_both_correct=int(np.sum(ca & cb)),
        n_a_only_correct=a_only,
        n_b_only_correct=b_only,
        n_both_wrong=int(np.sum(~ca & ~cb)),
        n_discordant=n_disc,
        mcnemar_exact_p=p_val,
    )


def paired_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    """Vectorized paired bootstrap over n=749 sequences for delta (A - B) metrics."""
    n = len(y_true)
    obs_a = _metrics_from_arrays(y_true, pred_a)
    obs_b = _metrics_from_arrays(y_true, pred_b)
    obs_diff = [obs_a[i] - obs_b[i] for i in range(4)]

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    yt = y_true[idx]
    pa = pred_a[idx]
    pb = pred_b[idx]

    def _batch_metrics(p: np.ndarray):
        acc = (yt == p).mean(axis=1) * 100.0
        f1_sum = np.zeros(n_boot, dtype=np.float64)
        recs = []
        for c in range(3):
            tp = ((yt == c) & (p == c)).sum(axis=1)
            fp = ((yt != c) & (p == c)).sum(axis=1)
            fn = ((yt == c) & (p != c)).sum(axis=1)
            denom_f1 = 2 * tp + fp + fn
            f1_sum += np.where(denom_f1 > 0, 2.0 * tp / np.maximum(denom_f1, 1), 0.0)
            denom_r = tp + fn
            recs.append(np.where(denom_r > 0, tp / np.maximum(denom_r, 1), 0.0) * 100.0)
        return acc, (f1_sum / 3.0) * 100.0, recs[1], recs[2]

    ma = _batch_metrics(pa)
    mb = _batch_metrics(pb)
    names = ("accuracy", "macro_f1", "recall_neutral", "recall_positive")
    out = {}
    for i, name in enumerate(names):
        diffs = ma[i] - mb[i]
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p_pos = float(np.mean(diffs <= 0.0))
        p_neg = float(np.mean(diffs >= 0.0))
        p_two = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        out[f"{name}_diff_pp"] = float(obs_diff[i])
        out[f"{name}_ci95_lo"] = float(lo)
        out[f"{name}_ci95_hi"] = float(hi)
        out[f"{name}_boot_p"] = p_two
    return out


def seed_paired_tests(runs_csv: Path) -> list[dict]:
    """Compute paired t-tests across shared seeds from downstream/runs.csv."""
    runs = _read_csv(runs_csv)
    by_ms = {(r["model"], int(r["seed"])): r for r in runs}
    rows = []
    for a, b in SEED_CONTRASTS:
        shared = sorted(s for s in (0, 1, 2) if (a, s) in by_ms and (b, s) in by_ms)
        if len(shared) < 2:
            continue
        f1_a = np.array([100.0 * float(by_ms[(a, s)]["macro_f1"]) for s in shared])
        f1_b = np.array([100.0 * float(by_ms[(b, s)]["macro_f1"]) for s in shared])
        acc_a = np.array([100.0 * float(by_ms[(a, s)]["accuracy"]) for s in shared])
        acc_b = np.array([100.0 * float(by_ms[(b, s)]["accuracy"]) for s in shared])
        neu_a = np.array([100.0 * float(by_ms[(a, s)]["recall_neutral"]) for s in shared])
        neu_b = np.array([100.0 * float(by_ms[(b, s)]["recall_neutral"]) for s in shared])
        df1 = f1_a - f1_b
        dacc = acc_a - acc_b
        dneu = neu_a - neu_b
        t_f1, p_f1 = ttest_rel(f1_a, f1_b)
        t_acc, p_acc = ttest_rel(acc_a, acc_b)
        t_neu, p_neu = ttest_rel(neu_a, neu_b)
        rows.append(
            dict(
                contrast=f"{a} - {b}",
                n_seeds=len(shared),
                seeds=",".join(str(s) for s in shared),
                macro_f1_diff_mean_pp=round(float(np.mean(df1)), 4),
                macro_f1_diff_sd_pp=round(float(np.std(df1, ddof=1)), 4),
                macro_f1_t=round(float(t_f1), 4),
                macro_f1_p=float(p_f1),
                accuracy_diff_mean_pp=round(float(np.mean(dacc)), 4),
                accuracy_diff_sd_pp=round(float(np.std(dacc, ddof=1)), 4),
                accuracy_p=float(p_acc),
                recall_neutral_diff_mean_pp=round(float(np.mean(dneu)), 4),
                recall_neutral_diff_sd_pp=round(float(np.std(dneu, ddof=1)), 4),
                recall_neutral_p=float(p_neu),
                all_seeds_positive=bool(np.all(df1 > 0)),
            )
        )
    return rows


def load_local_predictions(model: str, seed: int = 0) -> tuple[list[str], np.ndarray, np.ndarray] | None:
    """Load (ids, y_true_int, y_pred_int) sorted by sequence ID for a local model."""
    cfg_path = Path(f"output/prepared/{model}.yaml")
    if not cfg_path.exists():
        return None
    _, _, folder = paths(model, seed)
    pred_csv = folder / "eval_20000" / "predictions.csv"
    if not pred_csv.exists():
        return None
    rows = sorted(_read_csv(pred_csv), key=lambda r: r["id"])
    if len(rows) != 749:
        raise ValueError(f"Expected 749 predictions for {model} seed {seed}, got {len(rows)}")
    label_to_idx = {lbl: i for i, lbl in enumerate(LABELS)}
    ids = [r["id"] for r in rows]
    yt = np.array([label_to_idx[r["truth"]] for r in rows], dtype=np.int64)
    yp = np.array([label_to_idx[r["prediction"]] for r in rows], dtype=np.int64)
    return ids, yt, yp


def main():
    runs_csv = Path("output/v2/downstream/runs.csv")
    seed_rows = seed_paired_tests(runs_csv)

    # Load all available local seed-0 prediction arrays
    preds = {}
    ref_ids = None
    ref_yt = None
    for a, b in SEQ_CONTRASTS:
        for m in (a, b):
            if m not in preds:
                loaded = load_local_predictions(m, seed=0)
                if loaded is not None:
                    ids, yt, yp = loaded
                    if ref_ids is None:
                        ref_ids, ref_yt = ids, yt
                    else:
                        if ids != ref_ids or not np.array_equal(yt, ref_yt):
                            raise ValueError(f"Test set mismatch for {m} seed 0")
                    preds[m] = yp

    seq_rows = []
    for a, b in SEQ_CONTRASTS:
        if a not in preds or b not in preds:
            continue
        mc = mcnemar_exact(ref_yt, preds[a], preds[b])
        bs = paired_bootstrap(ref_yt, preds[a], preds[b], n_boot=N_BOOT, seed=BOOT_SEED)
        row = dict(contrast=f"{a} - {b}", seed=0, n=749, **mc, **bs)
        seq_rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    _write_csv(OUT / "seed_paired_ttests.csv", seed_rows)
    _write_csv(OUT / "sequence_mcnemar_bootstrap.csv", seq_rows)
    summary = dict(
        n_test=749,
        n_bootstrap=N_BOOT,
        bootstrap_seed=BOOT_SEED,
        seed_paired_ttests=seed_rows,
        sequence_mcnemar_bootstrap=seq_rows,
    )
    (OUT / "stat_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== Seed-Level Paired t-Tests (Macro F1) ===")
    for r in seed_rows:
        print(
            f"  {r['contrast']:20s} (n={r['n_seeds']}): "
            f"dF1={r['macro_f1_diff_mean_pp']:+6.2f} ± {r['macro_f1_diff_sd_pp']:4.2f} pp  "
            f"t={r['macro_f1_t']:+6.2f}  p={r['macro_f1_p']:.5f}  "
            f"dNeu={r['recall_neutral_diff_mean_pp']:+6.2f} pp"
        )
    print("\n=== Sequence-Level McNemar & 10,000-Bootstrap (seed 0, n=749) ===")
    for r in seq_rows:
        print(
            f"  {r['contrast']:20s}: dF1={r['macro_f1_diff_pp']:+5.2f} pp "
            f"[{r['macro_f1_ci95_lo']:+5.2f}, {r['macro_f1_ci95_hi']:+5.2f}] (boot p={r['macro_f1_boot_p']:.4f}) | "
            f"McNemar ({r['n_a_only_correct']} vs {r['n_b_only_correct']}, p={r['mcnemar_exact_p']:.5f})"
        )


if __name__ == "__main__":
    main()
