"""Generate publication-grade figures for the AIMI Final Report from anonymous summaries.

All inputs are strictly anonymous aggregate CSV/JSON summaries from reports/b/*,
reports/a/*, and output/v2/{E13,E14,E17,downstream}. Never exports individual
real patient silhouettes, subject IDs, or per-case clinical predictions.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("reports/final/figures")

# Clean publication palette
C_NAVY = "#1d3557"
C_TEAL = "#2a9d8f"
C_CORAL = "#e76f51"
C_GOLD = "#e9c46a"
C_SLATE = "#457b9d"
C_GRAY = "#6c757d"
C_RED = "#c1121f"
C_PURPLE = "#6d597a"


def _style():
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 180,
            "savefig.dpi": 180,
            "axes.grid": True,
            "grid.alpha": 0.22,
        }
    )


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def fig1_ct_drr_recovery():
    """Figure 1: VerSe 5-template CT/DRR vs Mask recovery (CT-05) & SKEL-01 error by Cobb bin."""
    ct05_path = Path("output/coordination/reports/b/CT-05-ce709c8/summary.csv")
    if not ct05_path.exists():
        ct05_path = Path("reports/b/CT-05-ce709c8/summary.csv")
    skel_path = Path("output/coordination/reports/b/SKEL-01-b7e10b4/aasce_fit_summary.csv")
    if not skel_path.exists():
        skel_path = Path("reports/b/SKEL-01-b7e10b4/aasce_fit_summary.csv")
    if not ct05_path.exists() or not skel_path.exists():
        print("Skipping Fig 1 (missing CT-05 or SKEL-01 CSV)")
        return

    ct05 = _read_csv(ct05_path)
    skel = _read_csv(skel_path)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")

    # Panel A: CT-05 Cross-template 3D Rotation Error across camera yaw (-10, 0, +10)
    yaws = ["-10", "0", "10"]
    x = np.arange(len(yaws))
    w = 0.34
    for j, (lt, label, color) in enumerate([("density", "HU-Density DRR", C_TEAL), ("mask", "Binary Mask", C_CORAL)]):
        means, sds = [], []
        for y in yaws:
            r = next(r for r in ct05 if r["template_mode"] == "cross" and r["loss_type"] == lt and r["yaw_deg"] == y)
            means.append(float(r["rotation_deg_mean"]))
            sds.append(float(r["rotation_deg_sd"]))
        bars = axes[0].bar(x + (j - 0.5) * w, means, w, yerr=sds, capsize=3, color=color, label=label, alpha=0.92)
        axes[0].bar_label(bars, fmt="%.1f°", fontsize=8, padding=3)
    axes[0].set_xticks(x, ["-10°", "0°", "+10°"])
    axes[0].set_xlabel("Camera Yaw Angle")
    axes[0].set_ylabel("3D Rotation Error (deg)")
    axes[0].set_title("A. CT-05 Cross-Template 3D Rotation")
    axes[0].set_ylim(0, 42)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)

    # Panel B: CT-05 Overall Same vs Cross (Axial & Center error summary)
    cats = ["Same\nAxial (°)", "Cross\nAxial (°)", "Cross\n3D Rot (°)", "Cross\nCenter (mm)"]
    xc = np.arange(len(cats))
    for j, (lt, label, color) in enumerate([("density", "HU-Density DRR", C_TEAL), ("mask", "Binary Mask", C_CORAL)]):
        same = next(r for r in ct05 if r["template_mode"] == "same" and r["loss_type"] == lt and r["yaw_deg"] == "ALL")
        cross = next(r for r in ct05 if r["template_mode"] == "cross" and r["loss_type"] == lt and r["yaw_deg"] == "ALL")
        vals = [
            float(same["axial_deg_mean"]),
            float(cross["axial_deg_mean"]),
            float(cross["rotation_deg_mean"]),
            float(cross["center_mm_mean"]),
        ]
        bars = axes[1].bar(xc + (j - 0.5) * w, vals, w, color=color, label=label, alpha=0.92)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    axes[1].set_xticks(xc, cats, fontsize=8.5)
    axes[1].set_ylabel("Mean Error (° or mm)")
    axes[1].set_title("B. CT-05 Paired 5-Template (n=450)")
    axes[1].set_ylim(0, 27)

    # Panel C: SKEL-01 Two-Segment Approximation Error by Cobb Angle Bin (C vs S)
    bins = ["<10", "10-25", "25-45", ">=45"]
    xb = np.arange(len(bins))
    for j, (shape, color) in enumerate([("C-like", C_NAVY), ("S-like", C_GOLD)]):
        vals = [
            float(next(r for r in skel if r["shape"] == shape and r["cobb_bin"] == b)["cobb_err_mean_deg"])
            for b in bins
        ]
        bars = axes[2].bar(xb + (j - 0.5) * w, vals, w, color=color, label=shape, alpha=0.92)
        axes[2].bar_label(bars, fmt="%.1f°", fontsize=8, padding=2)
    axes[2].set_xticks(xb, ["<10°", "10–25°", "25–45°", "≥45°"])
    axes[2].set_xlabel("AASCE Target Cobb Bin")
    axes[2].set_ylabel("Mean |Cobb Error| (deg)")
    axes[2].set_title("C. SKEL v1.1 2-Seg Limit (n=535)")
    axes[2].set_ylim(0, 15.5)
    axes[2].legend(frameon=False, loc="upper left", fontsize=8.5)

    fig.suptitle("V2 3D Spine Registration & Skeleton Control Studies (VerSe CT + AASCE)", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig1_ct_drr_recovery.png")
    plt.close(fig)
    print("Saved fig1_ct_drr_recovery.png")


def fig2_e13_thorax_biomarkers():
    """Figure 2: E12 vs E13 Biomechanical Thorax & Shoulder-Girdle Coupling (537 meshes)."""
    p = Path("output/v2/E13/e12_vs_e13_summary.json")
    if not p.exists():
        print("Skipping Fig 2 (missing E13 summary)")
        return
    rows = {r["group"]: r for r in json.loads(p.read_text())}
    classes = ["negative", "neutral", "positive"]
    x = np.arange(len(classes))
    w = 0.34

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), layout="constrained")

    # Panel A: Full Rotation-Gain Retention (%)
    e12_ret = [100.0 * (1.0 - rows[c]["e12_reduced_mean"]) for c in classes]
    e13_ret = [100.0 * (1.0 - rows[c]["e13_reduced_mean"]) for c in classes]
    b1 = axes[0].bar(x - w / 2, e12_ret, w, color=C_SLATE, label="E12 (Spine only)")
    b2 = axes[0].bar(x + w / 2, e13_ret, w, color=C_TEAL, label="E13 (Thorax + Shoulder)")
    axes[0].bar_label(b1, fmt="%.1f%%", fontsize=8, padding=2)
    axes[0].bar_label(b2, fmt="%.1f%%", fontsize=8, padding=2)
    axes[0].set_xticks(x, ["Negative\n(n=89)", "Neutral\n(n=224)", "Positive\n(n=224)"])
    axes[0].set_ylabel("Full Gain (1.0) Retention (%)")
    axes[0].set_ylim(0, 128)
    axes[0].set_title("A. Fold-Free Full Rotation Retention")
    axes[0].legend(frameon=False, loc="upper center", ncol=1, fontsize=8.2)

    # Panel B: Shoulder Height Asymmetry (mm)
    s12 = [rows[c]["e12_shoulder_mm_mean"] for c in classes]
    s13 = [rows[c]["e13_shoulder_mm_mean"] for c in classes]
    b1 = axes[1].bar(x - w / 2, s12, w, color=C_SLATE, label="E12")
    b2 = axes[1].bar(x + w / 2, s13, w, color=C_TEAL, label="E13")
    axes[1].bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    axes[1].bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    axes[1].set_xticks(x, ["Negative", "Neutral", "Positive"])
    axes[1].set_ylabel("Shoulder Height Diff (mm)")
    axes[1].set_ylim(0, 34)
    axes[1].set_title("B. Shoulder-Girdle Asymmetry")

    # Panel C: Posterior Rib Hump Prominence (mm) & Applied Axial Rotation
    r12 = [rows[c]["e12_rib_hump_mm_mean"] for c in classes]
    r13 = [rows[c]["e13_rib_hump_mm_mean"] for c in classes]
    b1 = axes[2].bar(x - w / 2, r12, w, color=C_SLATE, label="E12")
    b2 = axes[2].bar(x + w / 2, r13, w, color=C_TEAL, label="E13")
    axes[2].bar_label(b1, fmt="%.1f", fontsize=8, padding=2)
    axes[2].bar_label(b2, fmt="%.1f", fontsize=8, padding=2)
    axes[2].set_xticks(x, ["Negative", "Neutral", "Positive"])
    axes[2].set_ylabel("Posterior Rib Hump (mm)")
    axes[2].set_ylim(0, 19)
    axes[2].set_title("C. Posterior Rib-Hump Prominence")

    fig.suptitle("E13 Biomechanical Thorax & Shoulder-Girdle Coupling vs E12 (537 Paired SMPL-X Meshes)", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig2_e13_thorax_biomarkers.png")
    plt.close(fig)
    print("Saved fig2_e13_thorax_biomarkers.png")


def fig3_e17_curve_control():
    """Figure 3: E17 Real AASCE Curves vs Matched Sine & Random Spline Curves."""
    p = Path("output/v2/E17/e17_summary.json")
    if not p.exists():
        print("Skipping Fig 3 (missing E17 summary)")
        return
    data = json.loads(p.read_text())
    eff = data["effects"]
    fams = [("real_aasce", "Real AASCE", C_NAVY), ("matched_random", "Matched Random", C_GOLD), ("matched_sine", "Matched Sine", C_CORAL)]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")

    # Panel A: Anatomical Curve Diversity
    m_keys = ["apex_t_sd_all", "upper_share_sd_all", "peak_to_rms_mean_all"]
    m_labels = ["Apex Level SD\n(0=L5, 1=T1)", "Thoracic/Lumbar\nShare SD", "Peak / RMS Slope\n(Focal Sharpness)"]
    x = np.arange(len(m_keys))
    w = 0.25
    for j, (fk, fl, col) in enumerate(fams):
        vals = [eff[fk][k] for k in m_keys]
        bars = axes[0].bar(x + (j - 1) * w, vals, w, color=col, label=fl, alpha=0.92)
        axes[0].bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
    axes[0].set_xticks(x, m_labels, fontsize=9)
    axes[0].set_ylabel("Morphology Metric")
    axes[0].set_ylim(0, 2.45)
    axes[0].set_title("A. Anatomical Heterogeneity (n=537)")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8.5)

    # Panel B: Positive vs Negative Surface Biomarker Effect Size (Cohen's d)
    b_keys = ["shoulder_mm_cohens_d", "waist_asym_mm_cohens_d", "rib_hump_mm_cohens_d"]
    b_labels = ["Shoulder Tilt\n(Cohen's d)", "Waist Asymmetry\n(Cohen's d)", "Posterior Rib Hump\n(Cohen's d)"]
    xb = np.arange(len(b_keys))
    for j, (fk, fl, col) in enumerate(fams):
        vals = [eff[fk][k] for k in b_keys]
        bars = axes[1].bar(xb + (j - 1) * w, vals, w, color=col, label=fl, alpha=0.92)
        axes[1].bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)
    axes[1].set_xticks(xb, b_labels, fontsize=9)
    axes[1].set_ylabel("Positive vs Negative Cohen's d")
    axes[1].set_ylim(0, 5.2)
    axes[1].set_title("B. Surface Effect Size (Sine Over-Stereotyping)")

    fig.suptitle("E17 Curve Control: Real Clinical AASCE Curves vs Matched Sine & Random Splines", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig3_e17_curve_control.png")
    plt.close(fig)
    print("Saved fig3_e17_curve_control.png")


def fig4_source_gap_waterfall():
    """Figure 4: GAP-01 Per-Feature-Family Source Identifiability (E12 vs E14 vs HYB-01 vs HYB-02)."""
    g12_p = Path("reports/a/GAP-01/gap_E12.csv")
    ghy_p = Path("reports/a/GAP-01/gap_hybrid.csv")
    g14_p = Path("output/v2/E14/gap_E14.csv")
    gh2_p = Path("output/v2/E10/hybrid_v2/gap_hyb02.csv")
    if not g12_p.exists() or not ghy_p.exists():
        print("Skipping Fig 4 (missing GAP-01 CSVs)")
        return

    g12 = {r["feature"]: float(r["balanced_accuracy"]) * 100 for r in _read_csv(g12_p)}
    ghy = {r["feature"]: float(r["balanced_accuracy"]) * 100 for r in _read_csv(ghy_p)}
    g14 = {r["feature"]: float(r["balanced_accuracy"]) * 100 for r in _read_csv(g14_p)} if g14_p.exists() else None
    gh2 = {r["feature"]: float(r["balanced_accuracy"]) * 100 for r in _read_csv(gh2_p)} if gh2_p.exists() else None

    order = [
        "height",
        "gray_hist",
        "gray_fraction",
        "width",
        "area",
        "boundary",
        "motion",
        "bands",
        "canonical_bands",
        "torso_only",
        "binary_outline",
    ]
    labels = [
        "Height",
        "Gray Hist",
        "Gray Frac",
        "Width",
        "Area",
        "Boundary",
        "Motion",
        "8-Bands",
        "Norm Bands",
        "Torso Only",
        "All Binary",
    ]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(11.0, 5.6), layout="constrained")
    series = [("E12 (3D SMPL-X)", g12, C_CORAL)]
    if g14:
        series.append(("E14 (E13 + Train-Calibrated 3D)", g14, C_GOLD))
    series.append(("HYB-01 (Real Gait + 3D Warp v1)", ghy, C_SLATE))
    if gh2:
        series.append(("HYB-02 (Real Gait + E13 Biomech)", gh2, C_TEAL))

    n_s = len(series)
    h = 0.78 / n_s
    ax.axvline(50.0, color=C_GRAY, linestyle="--", linewidth=1.2, label="Chance (50% = Indistinguishable)")
    for idx_s, (lbl, d, col) in enumerate(series):
        offset = (idx_s - (n_s - 1) / 2.0) * h
        ax.barh(y + offset, [d[k] for k in order], h, color=col, label=lbl, alpha=0.92)

    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(35, 106)
    ax.set_xlabel("5-Fold Source Classification Balanced Accuracy (%)  [Lower = Smaller Domain Gap]")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.5)
    fig.suptitle("GAP-01 Source Identifiability Across 11 Silhouette Feature Families (Train-Only Folds)", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig4_source_gap_waterfall.png")
    plt.close(fig)
    print("Saved fig4_source_gap_waterfall.png")


def fig6_synthesis_tradeoff():
    """Figure 6: Domain Gap vs Geometric Class Signal Tradeoff + Zero-Shot Real-E1 Probe."""
    probes_p = Path("reports/a/SRC-02/probes.csv")
    e14_p = Path("output/v2/E14/e14_eval_summary.json")
    e14f_p = Path("output/v2/E14/e14_frozen_summary.json")
    hyb2_p = Path("output/v2/E10/hybrid_v2/hyb02_summary.json")
    zs_p = Path("output/v2/zeroshot/zeroshot_e1.csv")
    if not probes_p.exists():
        print("Skipping Fig 6 (missing SRC-02 probes.csv)")
        return

    rows = _read_csv(probes_p)
    # Build unified method table for Frozen E1 probe
    pts = []
    for r in rows:
        if r["feature"] == "frozen E1":
            pts.append(
                (
                    r["method"],
                    float(r["source_bacc"]) * 100,
                    float(r["angle_bacc"]) * 100,
                    float(r["angle_macro_f1"]) * 100,
                )
            )
    if e14f_p.exists():
        d = json.loads(e14f_p.read_text())
        pts.append(
            (
                "E14",
                d["e16_frozen_e1"]["balanced_accuracy"] * 100,
                d["angle_frozen_e1"]["balanced_accuracy"] * 100,
                d["angle_frozen_e1"]["macro_f1"] * 100,
            )
        )
    if hyb2_p.exists():
        d = json.loads(hyb2_p.read_text())
        pts.append(
            (
                "HYB-02",
                d["e16_frozen_e1"]["balanced_accuracy"] * 100,
                d["signal_frozen_e1"]["balanced_accuracy"] * 100,
                d["signal_frozen_e1"]["macro_f1"] * 100,
            )
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")

    # Panel A: Source Identifiability (X, lower better) vs 3-Class Angle Signal (Y, higher better)
    ax = axes[0]
    ax.axvline(50.0, color=C_GRAY, linestyle="--", lw=1.0, alpha=0.7)
    ax.axhline(33.33, color=C_GRAY, linestyle="--", lw=1.0, alpha=0.7)
    ax.text(51.0, 34.0, "3-class chance (33.3%)", fontsize=8, color=C_GRAY)
    colors = {"E9": C_CORAL, "E12": C_RED, "E14": C_GOLD, "zero": C_GRAY, "warp": C_SLATE, "hybrid": C_NAVY, "HYB-02": C_TEAL}
    offsets = {
        "E9": (-13.5, 2.2),
        "E12": (-15.0, -4.4),
        "E14": (-17.5, -0.4),
        "zero": (1.6, -2.2),
        "warp": (-14.0, -0.6),
        "hybrid": (1.6, 1.4),
        "HYB-02": (-9.0, 2.0),
    }
    for name, src_b, ang_b, _ in pts:
        c = colors.get(name, C_NAVY)
        s = 130 if name == "HYB-02" else 80
        m = "*" if name == "HYB-02" else "o"
        ax.scatter(src_b, ang_b, s=s, c=c, marker=m, edgecolors="#111111", linewidths=0.8, zorder=4)
        dx, dy = offsets.get(name, (1.5, 1.0))
        ax.text(src_b + dx, ang_b + dy, f"{name}\n({src_b:.1f}%, {ang_b:.1f}%)", fontsize=8, fontweight="bold" if name == "HYB-02" else "normal")
    ax.set_xlim(48, 105)
    ax.set_ylim(22, 60)
    ax.set_xlabel("E16 Frozen-E1 Source Identifiability (%)  [← Lower Domain Gap]")
    ax.set_ylabel("3-Class Angle Signal Probe (%)  [Higher Signal ↑]")
    ax.set_title("A. Domain Gap vs Geometric Signal (Frozen E1)")

    # Panel B: Zero-Shot Real-E1 Clinical Classifier vs Linear Probe
    ax2 = axes[1]
    if zs_p.exists():
        zs = _read_csv(zs_p)
        names = [r["method"] for r in zs]
        zs_vals = [float(r["zeroshot_bacc"]) * 100 for r in zs]
        x = np.arange(len(names))
        bars = ax2.bar(x, zs_vals, 0.55, color=[C_TEAL if n == "HYB-02" else C_SLATE for n in names], alpha=0.9)
        ax2.axhline(33.33, color=C_RED, linestyle="--", lw=1.2, label="3-class chance (33.3%)")
        ax2.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=2)
        ax2.set_xticks(x, names, rotation=22, ha="right", fontsize=8.5)
        ax2.set_ylim(0, 60)
        ax2.set_ylabel("Zero-Shot Real-E1 Balanced Accuracy (%)")
        ax2.set_title("B. Zero-Shot Real-E1 Recognition (Kinematics Gap)")
        ax2.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.suptitle("Synthesis Paradigm Comparison: Domain Gap, Linear Angle Signal, and Zero-Shot Clinical Transfer", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig6_synthesis_tradeoff.png")
    plt.close(fig)
    print("Saved fig6_synthesis_tradeoff.png")


def fig5_downstream_benchmark(runs_csv: Path | None = None, summary_csv: Path | None = None):
    """Figure 5: Official 118 Downstream Benchmark across all V1/V2/V2.3/V3 methods."""
    if runs_csv is None:
        runs_csv = Path("output/v2/downstream/runs.csv")
    if summary_csv is None:
        summary_csv = Path("output/v2/downstream/summary.csv")
    if not runs_csv.exists() or not summary_csv.exists():
        print("Skipping Fig 5 (missing downstream CSVs)")
        return

    runs = _read_csv(runs_csv)
    summary = _read_csv(summary_csv)

    # Also include V1 collapse points (E4, E7_negative) from output/runs.csv for full story context.
    v1_path = Path("output/runs.csv")
    v1_rows = {}
    if v1_path.exists():
        for r in _read_csv(v1_path):
            if r["experiment"] in ("E4", "E7_negative"):
                v1_rows[r["experiment"]] = r

    models_present = {r["model"] for r in summary}
    preferred_order = [
        "E7_negative", "E4", "E1", "E9", "E12", "E14",
        "E18", "E19", "E3", "E15", "E2", "HYB02_ZERO", "HYB02_SINE", "HYB02",
    ]
    all_models = [m for m in preferred_order if m in models_present or m in v1_rows]
    for r in summary:
        if r["model"] not in all_models:
            all_models.append(r["model"])

    def _color(m: str) -> str:
        if m in ("E4", "E7_negative"):
            return C_RED
        if m in ("E1", "E2", "E3"):
            return C_NAVY
        if m in ("E9", "E12", "E14"):
            return C_CORAL
        if m in ("E15", "E18", "E19"):
            return C_GOLD
        if m in ("HYB02_ZERO", "HYB02_SINE"):
            return C_PURPLE if m == "HYB02_ZERO" else C_SLATE
        if m == "HYB02":
            return C_TEAL
        return C_SLATE

    short_name = {
        "E7_negative": "E7_neg",
        "HYB02_ZERO": "HYB02\nZERO",
        "HYB02_SINE": "HYB02\nSINE",
    }

    e2_summary = next((r for r in summary if r["model"] == "E2"), None)

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.0), layout="constrained")
    for ax, metric, title in zip(axes, ["macro_f1", "recall_neutral"], ["Macro F1 (%)", "Neutral Class Recall (%)"]):
        if e2_summary is not None:
            e2_val = 100.0 * float(e2_summary[metric])
            ax.axhline(e2_val, color=C_NAVY, linestyle="--", lw=1.1, alpha=0.55, zorder=1,
                       label=f"E2 Real Repeat mean ({e2_val:.1f}%)")
        for i, m in enumerate(all_models):
            if m in models_present:
                pts = [100.0 * float(r[metric]) for r in runs if r["model"] == m]
            else:
                pts = [100.0 * float(v1_rows[m][metric])]
            col = _color(m)
            is_star = m == "HYB02"
            ax.scatter(
                [i] * len(pts), pts, color=col,
                s=75 if is_star else 38, marker="*" if is_star else "o",
                edgecolors="#111111" if is_star else "none", linewidths=0.7, zorder=4,
            )
            mean_v = float(np.mean(pts))
            ax.plot([i - 0.24, i + 0.24], [mean_v, mean_v], color="#111111", lw=2.2, zorder=5)
            top_v = max(pts)
            if len(pts) > 1:
                sd_v = float(np.std(pts, ddof=1))
                ax.errorbar(i, mean_v, yerr=sd_v, color=col, capsize=3.5, lw=1.6, zorder=3)
                top_v = max(top_v, mean_v + sd_v)
            ax.text(
                i, min(98.0, top_v + 2.8), f"{mean_v:.1f}",
                ha="center", va="bottom", fontsize=7.8,
                fontweight="bold" if is_star else "normal",
                color=C_TEAL if is_star else "#111111",
            )
        tick_labels = []
        for m in all_models:
            n_s = sum(1 for r in runs if r["model"] == m) if m in models_present else 1
            lbl = short_name.get(m, m)
            tick_labels.append(f"{lbl}\n(n={n_s})")
        ax.set_xticks(range(len(all_models)), tick_labels, fontsize=8.0)
        ax.set_ylim(-3, 105)
        ax.set_title(title)
        ax.legend(frameon=False, loc="lower right", fontsize=8.2)

    # Category color legend above subplots
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, markersize=7, label="V1 Synthetic Collapse"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_NAVY, markersize=7, label="Real Baselines (E1/E2/E3)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_CORAL, markersize=7, label="Pure SMPL-X (E9/E12)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GOLD, markersize=7, label="Pretrain / Feature Mix (E15/E18/E19)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=C_TEAL, markeredgecolor="#111", markersize=10, label="HYB-02 (Real Gait + E13 3D Warp)"),
    ]
    if "HYB02_ZERO" in models_present:
        handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=C_PURPLE, markersize=7, label="HYB02_ZERO (Zero-Warp Control)"))
    if "HYB02_SINE" in models_present:
        handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=C_SLATE, markersize=7, label="HYB02_SINE (E17 Sine-Curve Control)"))
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.8)
    fig.suptitle("Official Scoliosis1K 118 Downstream Screening Performance (749 Test Sequences / Seed)", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig5_downstream_benchmark.png")
    plt.close(fig)
    print("Saved fig5_downstream_benchmark.png")


def fig7_confusion_matrices(runs_csv: Path | None = None, summary_csv: Path | None = None):
    """Figure 7: Row-Normalized Mean Confusion Matrices across key downstream models."""
    if runs_csv is None:
        runs_csv = Path("output/v2/downstream/runs.csv")
    if summary_csv is None:
        summary_csv = Path("output/v2/downstream/summary.csv")
    if not runs_csv.exists() or not summary_csv.exists():
        print("Skipping Fig 7 (missing downstream CSVs)")
        return

    runs = _read_csv(runs_csv)
    summary = {r["model"]: r for r in _read_csv(summary_csv)}
    order = [m for m in ("E1", "E2", "E3", "E9", "E12", "E15", "E19", "HYB02", "HYB02_ZERO", "E14") if m in summary]
    if not order:
        return

    ncols = 4 if len(order) <= 8 else 5
    nrows = int(np.ceil(len(order) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.0 * nrows), layout="constrained")
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, m in zip(axes_flat, order):
        group = [r for r in runs if r["model"] == m]
        mats = [
            np.array([[float(r[f"cm{i}{j}"]) for j in range(3)] for i in range(3)])
            for r in group
        ]
        cm = np.mean(mats, axis=0)
        pct = 100.0 * cm / cm.sum(axis=1, keepdims=True)
        cmap = "Greens" if m == "HYB02" else "Blues"
        ax.imshow(pct, vmin=0, vmax=100, cmap=cmap)
        for i in range(3):
            for j in range(3):
                ax.text(
                    j, i, f"{pct[i, j]:.1f}%",
                    ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if i == j else "normal",
                    color="white" if pct[i, j] > 55 else "#112033",
                )
        ax.set_xticks(range(3), ["Neg", "Neu", "Pos"], fontsize=8.5)
        ax.set_yticks(range(3), ["Neg", "Neu", "Pos"], fontsize=8.5)
        f1 = 100.0 * float(summary[m]["macro_f1"])
        ax.set_title(f"{m} (n={len(group)}) | F1 {f1:.1f}%", fontsize=9.5,
                     color=C_TEAL if m == "HYB02" else "#111111")
        ax.grid(False)

    for ax in axes_flat[len(order):]:
        ax.axis("off")

    fig.suptitle("Row-Normalized Mean Confusion Matrices (%) on Official 118 Test Set (Rows=True, Cols=Pred)", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig7_confusion_matrices.png")
    plt.close(fig)
    print("Saved fig7_confusion_matrices.png")


def fig8_causal_decomposition(runs_csv: Path | None = None):
    """Figure 8: 3-Seed Causal Decomposition Staircase & Per-Seed Reproducibility."""
    if runs_csv is None:
        runs_csv = Path("output/v2/downstream/runs.csv")
    if not runs_csv.exists():
        print("Skipping Fig 8 (missing runs.csv)")
        return

    runs = _read_csv(runs_csv)
    by_ms = {(r["model"], int(r["seed"])): r for r in runs}
    chain = ("E2", "HYB02_ZERO", "HYB02_SINE", "HYB02")
    if not all((m, 0) in by_ms for m in chain):
        print("Skipping Fig 8 (missing causal chain)")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.8), layout="constrained")

    # Panel A: 4-step causal decomposition (3-seed mean ± SD across all 4 steps)
    ax = axes[0]
    means, sds = [], []
    for m in chain:
        pts = [100.0 * float(by_ms[(m, s)]["macro_f1"]) for s in (0, 1, 2) if (m, s) in by_ms]
        means.append(float(np.mean(pts)))
        sds.append(float(np.std(pts, ddof=1)) if len(pts) > 1 else 0.0)
    deltas = [0.0] + [means[i] - means[i - 1] for i in range(1, len(means))]
    labels = [
        "E2\nReal Repeat\n(n=3)",
        "HYB02_ZERO\n0.00 px Control\n(n=3)",
        "HYB02_SINE\nIdeal Sine + E13\n(n=3)",
        "HYB-02\nReal AASCE + E13\n(n=3)",
    ]
    cols = [C_NAVY, C_PURPLE, C_SLATE, C_TEAL]
    x = np.arange(len(means))
    bars = ax.bar(x, means, yerr=sds, capsize=4, width=0.54, color=cols, alpha=0.92, zorder=3)
    for i, (b, v, sd, d) in enumerate(zip(bars, means, sds, deltas)):
        txt = f"{v:.2f}%" if i == 0 else f"{v:.2f}%\n(+{d:.2f} pp)"
        ax.text(
            b.get_x() + b.get_width() / 2.0, v + sd + 0.35, txt,
            ha="center", va="bottom", fontsize=8.6,
            fontweight="bold" if i == 3 else "normal",
            color=C_TEAL if i == 3 else "#111111",
        )
        if i > 0:
            ax.annotate(
                "", xy=(i - 0.28, v), xytext=(i - 0.72, means[i - 1]),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.2, ls="--"),
                zorder=4,
            )
    ax.set_xticks(x, labels, fontsize=8.6)
    ax.set_ylim(76, 93.2)
    ax.set_ylabel("Official 118 Macro F1 (%) [3-Seed Mean ± SD]")
    ax.set_title("A. 3-Seed Causal Staircase (+5.95 pp, p=0.00077)")

    # Panel B: Per-Seed Paired Comparison across all 4 causal models (12 runs)
    ax2 = axes[1]
    seeds = [0, 1, 2]
    seed_labels = ["Seed 0\n(A: 4060 Ti)", "Seed 1\n(B: 3090 / A)", "Seed 2\n(B: T4 / A)"]
    xs = np.arange(len(seeds))
    w = 0.20
    series = [
        ("E2", "E2 (Real Repeat)", C_NAVY, -1.5 * w),
        ("HYB02_ZERO", "HYB02_ZERO (0 px Control)", C_PURPLE, -0.5 * w),
        ("HYB02_SINE", "HYB02_SINE (Sine + E13)", C_SLATE, +0.5 * w),
        ("HYB02", "HYB-02 (Real AASCE + E13)", C_TEAL, +1.5 * w),
    ]
    for m, lbl, col, off in series:
        present_x, present_v = [], []
        for s in seeds:
            if (m, s) in by_ms:
                present_x.append(s + off)
                present_v.append(100.0 * float(by_ms[(m, s)]["macro_f1"]))
        if present_x:
            bs = ax2.bar(present_x, present_v, width=w, color=col, label=lbl, alpha=0.92, zorder=3)
            for bx, bv in zip(bs, present_v):
                ax2.text(
                    bx.get_x() + bx.get_width() / 2.0, bv + 0.25, f"{bv:.1f}",
                    ha="center", va="bottom", fontsize=7.6,
                    fontweight="bold" if m == "HYB02" else "normal",
                )
    ax2.set_xticks(xs, seed_labels, fontsize=8.8)
    ax2.set_ylim(76, 94.0)
    ax2.set_ylabel("Official 118 Macro F1 (%)")
    ax2.set_title("B. Per-Seed Reproducibility Across All 4 Causal Steps")
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.9)

    fig.suptitle("3-Seed Causal Mechanism Decomposition & Cross-Machine Verification of HYB-02", fontweight="bold")
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig8_causal_decomposition.png")
    plt.close(fig)
    print("Saved fig8_causal_decomposition.png")


def main():
    _style()
    fig1_ct_drr_recovery()
    fig2_e13_thorax_biomarkers()
    fig3_e17_curve_control()
    fig4_source_gap_waterfall()
    fig5_downstream_benchmark()
    fig6_synthesis_tradeoff()
    fig7_confusion_matrices()
    fig8_causal_decomposition()


if __name__ == "__main__":
    main()
