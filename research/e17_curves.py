"""E17: Real AASCE X-ray curves vs matched-amplitude/type sine and random spline curves.

Directly tests RESEARCH_PLAN_3D.md E17: holding target Cobb angle, curve type (C vs S),
mirror direction, body shape (betas), and deformation operator identical, quantifies
how real clinician-annotated X-ray spinal curves differ from idealized sinusoidal and
random smooth spline curves in:
1. Vertebral curve morphology (apex level distribution, asymmetry, curvature kurtosis),
2. 3D SMPL-X surface biomarkers (shoulder tilt, waist asymmetry, thoracic L-R contour),
3. Class discriminability (negative vs neutral vs positive surface biomarker separation).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from synthgait.body import load_smplx
from synthgait.curves import SpineCurve, cobb_from_corners, load_aasce, sine_curve
from synthgait.geometry import deform
from .e13_thorax import surface_biomarkers
from .source import LABELS, SEED, train

OUT = Path("output/v2/E17")


def _curve_kind(curve: SpineCurve) -> str:
    """Classify a SpineCurve as 'C' or 'S' based on interior sign changes of curvature."""
    d2 = np.diff(curve.d, 2)
    nz = d2[np.abs(d2) > 0.15 * np.max(np.abs(d2) + 1e-9)]
    changes = int(np.sum(np.sign(nz[1:]) * np.sign(nz[:-1]) < 0))
    return "S" if changes >= 1 else "C"


def matched_random_curve(kind: str, target_cobb: float, mirror: bool, rng: np.random.Generator) -> SpineCurve:
    """Generate a smooth random cubic-spline curve with matched C/S type, target Cobb, and direction."""
    t = np.linspace(0.0, 1.0, 101)
    knots = np.array([0.0, 0.22, 0.48, 0.75, 1.0])
    for _ in range(40):
        if kind == "C":
            apex_val = float(rng.uniform(0.06, 0.14))
            vals = np.array([
                0.0,
                apex_val * float(rng.uniform(0.45, 0.95)),
                apex_val * float(rng.uniform(0.80, 1.05)),
                apex_val * float(rng.uniform(0.35, 0.85)),
                0.0,
            ])
        else:
            a1 = float(rng.uniform(0.05, 0.12))
            a2 = float(rng.uniform(0.04, 0.11))
            vals = np.array([
                0.0,
                a1 * float(rng.uniform(0.8, 1.1)),
                float(rng.uniform(-0.02, 0.02)),
                -a2 * float(rng.uniform(0.8, 1.1)),
                0.0,
            ])
        cs = CubicSpline(knots, vals, bc_type="natural")
        d = cs(t)
        d -= d[0] + t * (d[-1] - d[0])
        c = SpineCurve(name=f"rand_{kind}", d=d)
        if c.cobb() > 2.0:
            c = c.scaled_to_cobb(target_cobb)
            if mirror:
                c = c.mirrored()
            return c
    # Deterministic fallback to sine if random draw degenerated.
    c = sine_curve(kind).scaled_to_cobb(target_cobb)
    return c.mirrored() if mirror else c


def curve_morphology(curve: SpineCurve) -> dict[str, float]:
    """Compute anatomical spine morphology metrics along T1..L5 (t in 0..1, 0=L5, 1=T1)."""
    d = np.asarray(curve.d, dtype=np.float64)
    t = np.asarray(curve.t, dtype=np.float64)
    abs_d = np.abs(d)
    apex_idx = int(np.argmax(abs_d))
    apex_t = float(t[apex_idx])  # 0=L5, 1=T1
    max_lat_pct = float(100.0 * abs_d.max())
    # Upper-vs-lower displacement ratio captures thoracic vs thoracolumbar dominance.
    upper = float(np.mean(abs_d[t >= 0.5]))
    lower = float(np.mean(abs_d[t < 0.5]))
    upper_share = upper / max(upper + lower, 1e-8)
    # Endplate slope kurtosis / peak-to-RMS ratio captures sharp focal curves vs smooth sine waves.
    slope = np.asarray(curve.slope, dtype=np.float64)
    rms_slope = float(np.sqrt(np.mean(slope ** 2)))
    peak_to_rms = float(np.max(np.abs(slope)) / max(rms_slope, 1e-8))
    return dict(
        cobb_deg=float(curve.cobb()),
        apex_t=apex_t,
        max_lat_pct=max_lat_pct,
        upper_share=upper_share,
        peak_to_rms_slope=peak_to_rms,
    )


def run_e17(limit: int | None = None) -> dict:
    """Run paired E17 comparison: Real AASCE vs Matched Sine vs Matched Random Spline."""
    body = load_smplx(Path("data/smplx/SMPLX_NEUTRAL.npz"))
    root, paths = train()
    aasce = {c.name: c for c in load_aasce(Path("data/aasce"))}
    rng = np.random.default_rng(SEED + 17)

    syn_items = [(sid, p) for sid, p in sorted(paths.items()) if sid.startswith("S_")]
    if limit is not None:
        syn_items = syn_items[:limit]

    per_family: dict[str, list[dict]] = {"real_aasce": [], "matched_sine": [], "matched_random": []}

    for idx, (sid, _) in enumerate(syn_items, 1):
        meta = json.loads((root.parent / f"{sid}.json").read_text())
        betas = np.asarray(meta["betas"], dtype=np.float64)
        rest = body.shaped(betas)
        target = float(meta["target"])
        mirror = bool(meta["mirror"])
        label = meta["label"]

        raw_curve = aasce[meta["curve"]]
        kind = _curve_kind(raw_curve)
        c_real = raw_curve.scaled_to_cobb(target)
        if mirror:
            c_real = c_real.mirrored()

        # Match sign of primary displacement at apex for fair directional alignment.
        c_sine = sine_curve(kind).scaled_to_cobb(target)
        if mirror:
            c_sine = c_sine.mirrored()
        if np.dot(c_sine.d, c_real.d) < 0:
            c_sine = c_sine.mirrored()

        c_rand = matched_random_curve(kind, target, mirror, rng)
        if np.dot(c_rand.d, c_real.d) < 0:
            c_rand = c_rand.mirrored()

        for fam, curve in (("real_aasce", c_real), ("matched_sine", c_sine), ("matched_random", c_rand)):
            morph = curve_morphology(curve)
            v, j = deform(body, betas, curve, twist=True)
            bio = surface_biomarkers(body, v, j, rest)
            per_family[fam].append(dict(label=label, kind=kind, target=target, **morph, **bio))

        if idx % 100 == 0 or idx == len(syn_items):
            print(f"E17 curve control: {idx}/{len(syn_items)}", flush=True)

    summary_rows = []
    metrics = (
        "cobb_deg",
        "apex_t",
        "max_lat_pct",
        "upper_share",
        "peak_to_rms_slope",
        "shoulder_mm",
        "waist_asym_mm",
        "thorax_lr_mm",
        "rib_hump_mm",
        "max_shift_mm",
    )
    for fam in ("real_aasce", "matched_sine", "matched_random"):
        rows = per_family[fam]
        for grp_name in (*LABELS, "ALL"):
            grp = rows if grp_name == "ALL" else [r for r in rows if r["label"] == grp_name]
            if not grp:
                continue
            entry = dict(family=fam, group=grp_name, n=len(grp))
            for m in metrics:
                vals = np.array([r[m] for r in grp], dtype=np.float64)
                entry[f"{m}_mean"] = float(vals.mean())
                entry[f"{m}_sd"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            summary_rows.append(entry)

    # Compute paired positive-vs-negative biomarker Cohen's d & apex diversity (SD of apex_t).
    effect_summary = {}
    for fam in ("real_aasce", "matched_sine", "matched_random"):
        rows = per_family[fam]
        pos = [r for r in rows if r["label"] == "positive"]
        neg = [r for r in rows if r["label"] == "negative"]
        eff = {}
        for m in ("shoulder_mm", "waist_asym_mm", "thorax_lr_mm", "rib_hump_mm"):
            if pos and neg:
                p_v = np.array([r[m] for r in pos])
                n_v = np.array([r[m] for r in neg])
                pooled = np.sqrt(0.5 * (p_v.var(ddof=1) + n_v.var(ddof=1)))
                eff[f"{m}_cohens_d"] = float((p_v.mean() - n_v.mean()) / max(pooled, 1e-8))
        eff["apex_t_sd_all"] = float(np.std([r["apex_t"] for r in rows], ddof=1))
        eff["upper_share_sd_all"] = float(np.std([r["upper_share"] for r in rows], ddof=1))
        eff["peak_to_rms_mean_all"] = float(np.mean([r["peak_to_rms_slope"] for r in rows]))
        effect_summary[fam] = eff

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "e17_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)
    out_json = dict(n=len(syn_items), effects=effect_summary, summary=summary_rows)
    (OUT / "e17_summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    return out_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    res = run_e17(limit=args.limit)
    print("\nE17 Effect Summary:")
    for fam, eff in res["effects"].items():
        print(f"  {fam:16s}: {json.dumps({k: round(v, 3) for k, v in eff.items()})}")
