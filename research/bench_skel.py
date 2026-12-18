"""V2.0 SKEL-01: Quantify SKEL v1.1 native spine/thorax control capability.

Evaluates two clearly separated components on SKEL v1.1 (note: RESEARCH_PLAN_3D
targets SKEL v3; v1.1 results below quantify the currently available v1.1 release):
1. Actual SKEL v1.1 mesh forward passes (`control_sweep.csv`, 33 rows): zero-pose,
   single-DOF lumbar/thorax sweeps, and idealized C/S curves evaluated on the real
   SKEL skin & joint mesh.
2. Analytic 2-segment constant-curvature approximation (`aasce_fit_summary.csv`,
   535 real AASCE curves): kinematic centerline fitting upper bound of SKEL v1.1's
   2-segment spine parameterization (no individual IDs exported; not 535 full mesh
   forward passes).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import least_squares

from synthgait.curves import GRID, SpineCurve, load_aasce, measure_cobb, sine_curve

# 5 lumbar gaps (L5->T12) out of 16 total gaps (L5->T1)
LUMBAR_FRAC = 5.0 / 16.0
REF_LENGTH_MM = 400.0

# SKEL v1.1 pose_param indices (verified from skel.kin_skel.pose_param_names)
DOF_INDEX = {
    "lumbar_bending": 17,
    "lumbar_extension": 18,
    "lumbar_twist": 19,
    "thorax_bending": 20,
    "thorax_extension": 21,
    "thorax_twist": 22,
}


def two_segment_centerline(a_lumbar: float, a_thorax: float,
                           split: float = LUMBAR_FRAC, n: int = GRID) -> np.ndarray:
    """Normalized coronal lateral deviation d(t) for 2-segment constant curvature.

    Matches SpineCurve normalization: chord L5->T1 rotated to vertical, divided
    by chord length, so d[0] = d[-1] = 0.
    """
    t = np.linspace(0.0, 1.0, n)
    theta = np.where(
        t <= split,
        a_lumbar * (t / split),
        a_lumbar + a_thorax * ((t - split) / (1.0 - split)),
    )
    dt = np.diff(t)
    mid = 0.5 * (theta[:-1] + theta[1:])
    x = np.concatenate([[0.0], np.cumsum(np.sin(mid) * dt)])
    y = np.concatenate([[0.0], np.cumsum(np.cos(mid) * dt)])
    pts = np.column_stack([x, y])
    axis = pts[-1] - pts[0]
    length = float(np.linalg.norm(axis))
    if length < 1e-8:
        return np.zeros(n, dtype=np.float64)
    up = axis / length
    right = np.array([up[1], -up[0]])
    s = (pts - pts[0]) @ up / length
    d = (pts - pts[0]) @ right / length
    order = np.argsort(s)
    d_grid = np.interp(t, s[order], d[order])
    d_grid -= np.linspace(d_grid[0], d_grid[-1], n)
    return d_grid


def fit_two_segment(curve: SpineCurve, split: float = LUMBAR_FRAC) -> dict:
    """Fit (lumbar_bending, thorax_bending) in radians to a target SpineCurve."""
    target = curve.d
    res = least_squares(
        lambda ab: two_segment_centerline(ab[0], ab[1], split=split) - target,
        x0=np.zeros(2),
        bounds=(-np.deg2rad(75.0), np.deg2rad(75.0)),
        ftol=1e-10,
        xtol=1e-10,
        max_nfev=200,
    )
    a_lum, a_tho = float(res.x[0]), float(res.x[1])
    fitted = two_segment_centerline(a_lum, a_tho, split=split)
    diff = fitted - target
    rmse_pct = float(np.sqrt(np.mean(diff ** 2)) * 100.0)
    max_pct = float(np.max(np.abs(diff)) * 100.0)
    t_grid = np.linspace(0.0, 1.0, len(fitted))
    achieved_cobb = measure_cobb(t_grid, fitted)
    target_cobb = curve.cobb()
    return {
        "lumbar_deg": float(np.degrees(a_lum)),
        "thorax_deg": float(np.degrees(a_tho)),
        "target_cobb_deg": float(target_cobb),
        "achieved_cobb_deg": float(achieved_cobb),
        "cobb_err_deg": float(abs(achieved_cobb - target_cobb)),
        "rmse_pct": rmse_pct,
        "rmse_mm": rmse_pct / 100.0 * REF_LENGTH_MM,
        "max_err_mm": max_pct / 100.0 * REF_LENGTH_MM,
        "failed": int(not res.success),
    }


def classify_curve_shape(curve: SpineCurve) -> str:
    """Classify a spine curve as single (C-like) or double (S-like) by interior sign changes."""
    d = curve.d[5:-5]
    peak = float(np.max(np.abs(d)))
    if peak < 1e-4:
        return "straight"
    pos = float(np.max(d))
    neg = float(-np.min(d))
    return "S-like" if min(pos, neg) >= 0.25 * max(pos, neg) else "C-like"


def cobb_bin(cobb_deg: float) -> str:
    if cobb_deg < 10.0:
        return "<10"
    if cobb_deg < 25.0:
        return "10-25"
    if cobb_deg < 45.0:
        return "25-45"
    return ">=45"


def measure_skel_response(model, poses_np: np.ndarray, ref_skin: np.ndarray,
                          ref_joints: np.ndarray, trunk_mask: np.ndarray,
                          thorax_mask: np.ndarray) -> dict:
    import torch

    with torch.no_grad():
        poses = torch.as_tensor(poses_np[None, :], dtype=torch.float32)
        betas = torch.zeros(1, 10, dtype=torch.float32)
        trans = torch.zeros(1, 3, dtype=torch.float32)
        out = model(poses=poses, betas=betas, trans=trans, poses_type="skel", skelmesh=False)
        skin = out.skin_verts[0].cpu().numpy()
        joints = out.joints[0].cpu().numpy()

    disp = np.linalg.norm(skin - ref_skin, axis=-1) * 1000.0  # mm
    trunk_disp = disp[trunk_mask]

    # Joint indices: 0=pelvis, 14=scapula_r, 15=humerus_r, 19=scapula_l, 20=humerus_l
    pelvis_drift_mm = float(np.linalg.norm(joints[0] - ref_joints[0]) * 1000.0)
    shoulder_dy_mm = float((joints[15, 1] - joints[20, 1]) * 1000.0)
    scapula_dy_mm = float((joints[14, 1] - joints[19, 1]) * 1000.0)

    # Thorax left-right lateral asymmetry (difference in mean |x| between right x<0 and left x>0)
    th = skin[thorax_mask]
    x_center = float(joints[12, 0])
    right_ext = float(np.percentile(x_center - th[th[:, 0] < x_center, 0], 90)) * 1000.0
    left_ext = float(np.percentile(th[th[:, 0] >= x_center, 0] - x_center, 90)) * 1000.0
    thorax_lr_asym_mm = float(abs(right_ext - left_ext))

    return {
        "pelvis_drift_mm": pelvis_drift_mm,
        "shoulder_dy_mm": shoulder_dy_mm,
        "scapula_dy_mm": scapula_dy_mm,
        "thorax_lr_asym_mm": thorax_lr_asym_mm,
        "trunk_disp_mean_mm": float(trunk_disp.mean()),
        "trunk_disp_max_mm": float(trunk_disp.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skel-repo", default=str(Path.home() / "private/scoliosis/SKEL"))
    parser.add_argument("--skel-models", default=None, help="Override SKEL model_path (default: <skel-repo>/data/skel)")
    parser.add_argument("--aasce-root", default="data/aasce")
    parser.add_argument("--gender", choices=["male", "female"], default="male")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    skel_repo = Path(args.skel_repo).expanduser()
    model_path = Path(args.skel_models) if args.skel_models else (skel_repo / "data/skel")
    if not model_path.exists():
        sys.exit(f"SKEL model path not found: {model_path}")
    sys.path.insert(0, str(skel_repo))

    import torch
    from skel.skel_model import SKEL

    torch.set_num_threads(1)
    model = SKEL(gender=args.gender, model_path=str(model_path))
    n_q = int(model.num_q_params)

    with torch.no_grad():
        ref = model(poses=torch.zeros(1, n_q), betas=torch.zeros(1, 10),
                    trans=torch.zeros(1, 3), poses_type="skel", skelmesh=False)
        ref_skin = ref.skin_verts[0].cpu().numpy()
        ref_joints = ref.joints[0].cpu().numpy()

    # Define torso & thorax masks on the neutral reference mesh
    y_lum = float(ref_joints[11, 1])
    y_tho = float(ref_joints[12, 1])
    trunk_mask = (ref_skin[:, 1] >= y_lum - 0.05) & (ref_skin[:, 1] <= y_tho + 0.08) & (np.abs(ref_skin[:, 0]) <= 0.22)
    thorax_mask = (ref_skin[:, 1] >= 0.5 * (y_lum + y_tho)) & (ref_skin[:, 1] <= y_tho + 0.04) & (np.abs(ref_skin[:, 0]) <= 0.22)

    out = Path("output/v2") / ("skel_quick" if args.quick else "skel_bench")
    out.mkdir(parents=True, exist_ok=True)

    # 1. Control sweep: zero, single-DOF sweeps, idealized C/S curves
    sweep_rows = []
    # Zero baseline
    z_resp = measure_skel_response(model, np.zeros(n_q), ref_skin, ref_joints, trunk_mask, thorax_mask)
    sweep_rows.append(dict(
        group="zero", case="neutral_zero", dof="none",
        lumbar_deg=0.0, thorax_deg=0.0, target_cobb_deg=0.0, achieved_cobb_deg=0.0,
        cobb_err_deg=0.0, rmse_pct=0.0, rmse_mm=0.0, max_err_mm=0.0, failed=0, **z_resp
    ))

    # Single-DOF sweeps
    angles = (15.0,) if args.quick else (-20.0, -10.0, 10.0, 20.0)
    for dof_name, idx in DOF_INDEX.items():
        for deg in angles:
            p = np.zeros(n_q, dtype=np.float32)
            p[idx] = np.deg2rad(deg)
            resp = measure_skel_response(model, p, ref_skin, ref_joints, trunk_mask, thorax_mask)
            lum_d = deg if dof_name == "lumbar_bending" else 0.0
            tho_d = deg if dof_name == "thorax_bending" else 0.0
            sweep_rows.append(dict(
                group="single_dof", case=f"{dof_name}_{deg:+.0f}deg", dof=dof_name,
                lumbar_deg=lum_d, thorax_deg=tho_d, target_cobb_deg=float("nan"),
                achieved_cobb_deg=float("nan"), cobb_err_deg=float("nan"),
                rmse_pct=float("nan"), rmse_mm=float("nan"), max_err_mm=float("nan"),
                failed=0, **resp
            ))

    # Idealized C and S curves
    target_cobbs = (20.0,) if args.quick else (10.0, 20.0, 30.0, 40.0)
    for kind in ("C", "S"):
        base = sine_curve(kind)
        for deg in target_cobbs:
            c = base.scaled_to_cobb(deg)
            fit_res = fit_two_segment(c)
            p = np.zeros(n_q, dtype=np.float32)
            p[DOF_INDEX["lumbar_bending"]] = np.deg2rad(fit_res["lumbar_deg"])
            p[DOF_INDEX["thorax_bending"]] = np.deg2rad(fit_res["thorax_deg"])
            resp = measure_skel_response(model, p, ref_skin, ref_joints, trunk_mask, thorax_mask)
            sweep_rows.append(dict(
                group=f"ideal_{kind}", case=f"sine_{kind}_{deg:.0f}deg",
                dof="lumbar+thorax_bending", **fit_res, **resp
            ))

    with (out / "control_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0]))
        w.writeheader()
        w.writerows(sweep_rows)

    # 2. Aggregate AASCE real-curve fitting summary (completely anonymous, no filenames/IDs)
    aasce_root = Path(args.aasce_root)
    aasce_summary = []
    n_aasce = 0
    if aasce_root.exists():
        curves = load_aasce(aasce_root, only_suitable=True)
        if args.quick:
            curves = curves[:20]
        n_aasce = len(curves)
        buckets: dict[tuple[str, str], list[dict]] = {}
        for c in curves:
            shape = classify_curve_shape(c)
            cbin = cobb_bin(c.cobb())
            fit_res = fit_two_segment(c)
            buckets.setdefault((shape, cbin), []).append(fit_res)
            buckets.setdefault(("ALL", "ALL"), []).append(fit_res)
            buckets.setdefault((shape, "ALL"), []).append(fit_res)

        for (shape, cbin), grp in sorted(buckets.items()):
            aasce_summary.append({
                "shape": shape,
                "cobb_bin": cbin,
                "n": len(grp),
                "failed": sum(r["failed"] for r in grp),
                "target_cobb_mean_deg": float(np.mean([r["target_cobb_deg"] for r in grp])),
                "achieved_cobb_mean_deg": float(np.mean([r["achieved_cobb_deg"] for r in grp])),
                "cobb_err_mean_deg": float(np.mean([r["cobb_err_deg"] for r in grp])),
                "cobb_err_p90_deg": float(np.percentile([r["cobb_err_deg"] for r in grp], 90)),
                "rmse_pct_mean": float(np.mean([r["rmse_pct"] for r in grp])),
                "rmse_mm_mean": float(np.mean([r["rmse_mm"] for r in grp])),
                "max_err_mm_mean": float(np.mean([r["max_err_mm"] for r in grp])),
                "max_err_mm_p90": float(np.percentile([r["max_err_mm"] for r in grp], 90)),
            })

        with (out / "aasce_fit_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(aasce_summary[0]))
            w.writeheader()
            w.writerows(aasce_summary)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--",
                                              "research", "synthgait/curves.py"], text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", None

    info = {
        "commit": commit,
        "dirty": dirty,
        "python": platform.python_version(),
        "os": platform.system(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "gender": args.gender,
        "skel_version": "v1.1 (skel_models_v1.1; planned target is SKEL v3)",
        "control_sweep_method": "actual_skel_v1.1_mesh_forward_pass",
        "aasce_fit_method": "analytic_2seg_constant_curvature_approximation",
        "skel_num_q_params": n_q,
        "skel_native_spine_dofs": list(DOF_INDEX.keys()),
        "lumbar_frac": LUMBAR_FRAC,
        "reference_length_mm": REF_LENGTH_MM,
        "control_sweep_rows": len(sweep_rows),
        "aasce_curves_evaluated": n_aasce,
        "aasce_summary_rows": len(aasce_summary),
        "failed": sum(r["failed"] for r in sweep_rows) + sum(r["failed"] for r in aasce_summary if r["shape"] == "ALL"),
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    main()
