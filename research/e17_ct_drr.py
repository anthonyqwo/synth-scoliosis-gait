"""E17-CT: Five-template VerSe CT/DRR control study — Real AASCE vs matched sine curves.

Uses the 5 qualified VerSe 2020 T1-L5 CT templates and differentiable CT HU-density
DRR recovery (`research/drr_recovery.py`, zero-GT-leakage 2D image initialization)
to compare 3D pose and axial rotation recovery errors between:
- `real_aasce`: real clinician-annotated AASCE spinal curves (C and S types)
- `matched_sine`: amplitude-, type-, and sign-matched idealized sinusoidal curves

across all N same-template + N*(N-1) ordered cross-template pairs x 3 camera yaws
(-10, 0, +10 deg). Exports ONLY anonymous grouped statistics (`summary.csv` +
`environment.json`); per-case results stay in private `output/`.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
import torch

from synthgait.curves import SpineCurve, load_aasce, sine_curve
from .drr_recovery import (
    DET_H,
    DET_W,
    _gaussian_kernel2d,
    _image_ncc,
    _rot_angle,
    estimate_initial_controls,
    extract_vertebra_density_cloud,
    render_projection,
    verify_undeformed_projection,
)
from .e17_curves import _curve_kind
from .gpu_pose import rotations
from .register import B


def curve_to_ctrl(curve: SpineCurve, sagittal_amp: float = 0.025) -> np.ndarray:
    """Map a normalized SpineCurve (t=0 at L5, t=1 at T1) to 9x6 spine control points
    (k=0 at T1/y=1, k=8 at L5/y=0) with coupled axial rotation and fixed sagittal profile.
    """
    y_ctrl = np.linspace(1.0, 0.0, 9)  # matches curve.t from T1(1) down to L5(0)
    x = np.interp(y_ctrl, curve.t, curve.d)
    slope_dy = np.interp(y_ctrl, curve.t, curve.slope)  # dd/dy
    # t_ctrl = 1 - y => dx/dt_ctrl = -dd/dy => coronal tilt rz = arctan(-slope_dy)
    rz = np.clip(np.arctan(-slope_dy), -0.65, 0.65)
    # Coupled axial rotation proportional to lateral displacement (Nash-Moe/Perdriolle)
    ry = np.clip(3.2 * x, -0.38, 0.38)
    z = sagittal_amp * np.sin(np.pi * y_ctrl)
    rx = 0.08 * np.sin(2.0 * np.pi * (1.0 - y_ctrl))

    ctrl = np.zeros((9, 6), dtype=np.float64)
    ctrl[:, 0] = x
    ctrl[:, 1] = y_ctrl
    ctrl[:, 2] = z
    ctrl[:, 3] = rx
    ctrl[:, 4] = ry
    ctrl[:, 5] = rz
    return ctrl


def select_paired_curves(curves: list[SpineCurve],
                         target_cobbs: tuple[float, ...] = (15.0, 25.0, 35.0)
                         ) -> list[tuple[int, str, float, SpineCurve, SpineCurve]]:
    """Deterministically select balanced C- and S-type real AASCE curves matched to
    target Cobb angles and pair each with an amplitude-, type-, and sign-matched sine curve.
    """
    by_kind: dict[str, list[SpineCurve]] = {"C": [], "S": []}
    for c in sorted(curves, key=lambda x: x.name):
        if c.cobb() >= 5.0:
            by_kind[_curve_kind(c)].append(c)

    pairs = []
    pair_id = 0
    for kind in ("C", "S"):
        pool = list(by_kind[kind])
        if len(pool) < len(target_cobbs):
            raise ValueError(f"Insufficient {kind}-type AASCE curves: {len(pool)} < {len(target_cobbs)}")
        used: set[str] = set()
        for target in target_cobbs:
            candidates = [c for c in pool if c.name not in used]
            best = min(
                candidates,
                key=lambda c: (abs((c.source_cobb if np.isfinite(c.source_cobb) else c.cobb()) - target), c.name),
            )
            used.add(best.name)
            c_real = best.scaled_to_cobb(target)
            c_sine = sine_curve(kind).scaled_to_cobb(target)
            if float(np.dot(c_sine.d, c_real.d)) < 0.0:
                c_sine = c_sine.mirrored()
            pairs.append((pair_id, kind, float(target), c_real, c_sine))
            pair_id += 1
    return pairs


def _solve_e17_pair_batch(fit_pts_t: torch.Tensor, fit_mu_t: torch.Tensor,
                          truth_pts_t: torch.Tensor, truth_mu_t: torch.Tensor,
                          truth_len: float, mode: str,
                          fit_idx: int, truth_idx: int,
                          curve_family: str,
                          curve_specs: list[tuple[int, str, float, np.ndarray]],
                          yaws: tuple[int, ...],
                          starts: int, steps: int,
                          basis: torch.Tensor, kernel: torch.Tensor,
                          scale: torch.Tensor, prior: torch.Tensor,
                          device: str) -> list[dict]:
    """Batched density-DRR recovery for one (fit, truth, curve_family) group across all
    (curve, yaw) conditions using zero-GT-leakage 2D image initialization.
    """
    cases = list(itertools.product(curve_specs, yaws))
    n_cases = len(cases)

    xyz_gt_list, rot_gt_list, params_gt_list = [], [], []
    cam_list, tgt_drr_list, init_list = [], [], []

    fam_offset = 0 if curve_family == "real_aasce" else 500
    for (pair_id, _, _, ctrl_np), yaw in cases:
        cam_np = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        cam_t = torch.as_tensor(cam_np, dtype=torch.float32, device=device)

        values_gt = B @ ctrl_np
        xyz_gt = torch.as_tensor(values_gt[:, :3], dtype=torch.float32, device=device)
        rot_gt = torch.as_tensor(Rotation.from_euler("xyz", values_gt[:, 3:]).as_matrix(),
                                 dtype=torch.float32, device=device)
        params_gt = torch.as_tensor(values_gt, dtype=torch.float32, device=device)

        with torch.no_grad():
            gt_world = xyz_gt[:, None, :] + torch.matmul(truth_pts_t, rot_gt.transpose(-1, -2))
            target_drr = render_projection(gt_world[None], truth_mu_t[None], cam_t[None], "density", kernel)
            target_drr_n = target_drr / target_drr.mean().clamp(min=1e-6)

        rng_seed = ((fit_idx * 17 + truth_idx) * 10000) + fam_offset + pair_id * 50 + yaw + 20
        init_np = estimate_initial_controls(
            target_drr_n[0].detach().cpu().numpy(), yaw_deg=float(yaw), starts=starts, rng_seed=rng_seed
        )

        xyz_gt_list.append(xyz_gt)
        rot_gt_list.append(rot_gt)
        params_gt_list.append(params_gt)
        cam_list.append(cam_t)
        tgt_drr_list.append(target_drr_n[0])
        init_list.append(init_np)

    init_all = torch.as_tensor(np.concatenate(init_list, axis=0), dtype=torch.float32, device=device)
    cam_cases = torch.stack(cam_list, dim=0)
    cam_all = cam_cases.repeat_interleave(starts, dim=0)
    tgt_cases = torch.stack(tgt_drr_list, dim=0)
    tgt_all = tgt_cases.repeat_interleave(starts, dim=0)

    bsz = n_cases * starts
    fit_pts_b = fit_pts_t[None].expand(bsz, -1, -1, -1)
    fit_mu_b = fit_mu_t[None].expand(bsz, -1, -1)

    t0 = time.perf_counter()
    controls = init_all.clone().requires_grad_()
    opt = torch.optim.Adam([controls], lr=0.008)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    def forward_step():
        v = torch.matmul(basis, controls)
        rot = rotations(v[..., 3:])
        world = v[..., None, :3] + torch.matmul(fit_pts_b, rot.transpose(-1, -2))
        pred = render_projection(world, fit_mu_b, cam_all, mode="density", kernel=kernel)
        pred_n = pred / pred.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        ncc = _image_ncc(pred_n, tgt_all)
        img_loss = (1.0 - ncc) + 0.35 * (pred_n - tgt_all).abs().mean(dim=(-2, -1))
        reg = (
            0.02 * (controls.diff(n=2, dim=1) / scale).square().mean(dim=(-2, -1))
            + 0.01 * (controls[..., 2:5] / prior).square().mean(dim=(-2, -1))
            + 0.05 * (controls[:, -1, 2:5] / 0.05).square().mean(dim=-1)
        )
        return img_loss + reg, v, rot, world

    for _ in range(steps):
        opt.zero_grad()
        forward_step()[0].sum().backward()
        opt.step()
        sched.step()

    if device == "cuda":
        torch.cuda.synchronize()
    per_case_elapsed = (time.perf_counter() - t0) / n_cases

    rows = []
    with torch.no_grad():
        total_loss, v, rot, world = forward_step()
        if not total_loss.isfinite().all():
            raise ValueError("Non-finite E17-CT optimization loss")

        gap = v[..., :3].diff(dim=1).norm(dim=-1)
        bend = _rot_angle(rot[:, 1:] @ rot[:, :-1].transpose(-1, -2))
        valid = (gap.min(-1).values > 0.025) & (gap.max(-1).values < 0.11) & (bend.max(-1).values < 0.6)

        loss_cs = total_loss.view(n_cases, starts)
        valid_cs = valid.view(n_cases, starts)
        v_cs = v.view(n_cases, starts, 17, 6)
        rot_cs = rot.view(n_cases, starts, 17, 3, 3)
        world_cs = world.view(n_cases, starts, 17, -1, 3)

        best_indices = []
        for c_idx in range(n_cases):
            if valid_cs[c_idx].any():
                best = int(loss_cs[c_idx].masked_fill(~valid_cs[c_idx], float("inf")).argmin())
            else:
                best = int(loss_cs[c_idx].argmin())
            best_indices.append(best)

        best_world = torch.stack([world_cs[c, best_indices[c]] for c in range(n_cases)], dim=0)
        fit_mu_c = fit_mu_t[None].expand(n_cases, -1, -1)
        pred_drr = render_projection(best_world, fit_mu_c, cam_cases, mode="density", kernel=kernel)
        pred_drr_n = pred_drr / pred_drr.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
        drr_ncc = _image_ncc(pred_drr_n, tgt_cases)
        drr_mae = (pred_drr_n - tgt_cases).abs().mean(dim=(-2, -1))

        for c_idx, ((pair_id, kind, target_cobb, _), yaw) in enumerate(cases):
            b = best_indices[c_idx]
            center_mm = float((v_cs[c_idx, b, :, :3] - xyz_gt_list[c_idx]).norm(dim=-1).mean() * truth_len)
            rot_deg = float(_rot_angle(rot_cs[c_idx, b] @ rot_gt_list[c_idx].transpose(-1, -2)).rad2deg().mean())
            axial_deg = float((v_cs[c_idx, b, :, 4] - params_gt_list[c_idx][:, 4]).abs().rad2deg().mean())

            rows.append({
                "fit_idx": fit_idx,
                "truth_idx": truth_idx,
                "template_mode": mode,
                "curve_family": curve_family,
                "curve_kind": kind,
                "curve_pair_id": pair_id,
                "target_cobb_deg": target_cobb,
                "yaw_deg": yaw,
                "starts": starts,
                "steps": steps,
                "failed_starts": int((~valid_cs[c_idx]).sum()),
                "failed": int(not valid_cs[c_idx].any()),
                "center_mm": center_mm,
                "rotation_deg": rot_deg,
                "axial_deg": axial_deg,
                "img_ncc": float(drr_ncc[c_idx]),
                "img_mae": float(drr_mae[c_idx]),
                "elapsed_sec": per_case_elapsed,
            })
    return rows


def solve_e17_ct_drr(templates: list[tuple[np.ndarray, np.ndarray, float]],
                     paired_curves: list[tuple[int, str, float, SpineCurve, SpineCurve]],
                     device: str = "cuda", quick: bool = False) -> list[dict]:
    """Run paired E17-CT DRR recovery comparing real AASCE vs matched sine curves across
    all N same + N*(N-1) ordered cross template pairs.
    """
    if len(templates) < 2:
        raise ValueError("E17-CT requires at least 2 distinct templates")
    yaws = (0,) if quick else (-10, 0, 10)
    starts, steps = (2, 25) if quick else (4, 220)

    basis = torch.as_tensor(B, dtype=torch.float32, device=device)
    kernel = _gaussian_kernel2d(device)
    scale = torch.tensor([0.04, 0.025, 0.02, 0.16, 0.3, 0.35], dtype=torch.float32, device=device)
    prior = torch.tensor([0.04, 0.25, 0.4], dtype=torch.float32, device=device)

    gpu_templates = [
        (torch.as_tensor(pts, dtype=torch.float32, device=device),
         torch.as_tensor(mu, dtype=torch.float32, device=device),
         float(length_mm))
        for pts, mu, length_mm in templates
    ]

    real_specs = [(pid, kind, cobb, curve_to_ctrl(c_real)) for pid, kind, cobb, c_real, _ in paired_curves]
    sine_specs = [(pid, kind, cobb, curve_to_ctrl(c_sine)) for pid, kind, cobb, _, c_sine in paired_curves]

    rows = []
    n = len(gpu_templates)
    for fit_idx in range(n):
        fit_pts_t, fit_mu_t, _ = gpu_templates[fit_idx]
        for truth_idx in range(n):
            truth_pts_t, truth_mu_t, truth_len = gpu_templates[truth_idx]
            mode = "same" if fit_idx == truth_idx else "cross"
            for fam, specs in (("real_aasce", real_specs), ("matched_sine", sine_specs)):
                rows.extend(_solve_e17_pair_batch(
                    fit_pts_t, fit_mu_t, truth_pts_t, truth_mu_t, truth_len, mode,
                    fit_idx, truth_idx, fam, specs, yaws, starts, steps,
                    basis, kernel, scale, prior, device,
                ))
    return rows


def summarize_e17_ct(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["template_mode"], r["curve_family"], r["curve_kind"])].append(r)
        groups[(r["template_mode"], r["curve_family"], "ALL")].append(r)
    summary = []
    for (mode, fam, kind), grp in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        n = len(grp)
        failed = sum(r["failed"] for r in grp)
        entry = {
            "template_mode": mode,
            "curve_family": fam,
            "curve_kind": kind,
            "n": n,
            "failed": failed,
            "fail_rate": float(failed / n),
            "failed_starts": sum(r["failed_starts"] for r in grp),
        }
        for key in ("center_mm", "rotation_deg", "axial_deg", "img_ncc", "img_mae", "elapsed_sec"):
            vals = np.array([r[key] for r in grp], dtype=np.float64)
            entry[f"{key}_mean"] = float(np.mean(vals))
            entry[f"{key}_sd"] = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verse-root", required=True, help="Local directory containing VerSe subject folders")
    parser.add_argument("--subjects", nargs="+", required=True,
                        help="Distinct local VerSe subject folder names (>=2)")
    parser.add_argument("--aasce-dir", required=True, help="Local directory containing AASCE XML annotations")
    parser.add_argument("--points-per-vert", type=int, default=384)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Specify --device cpu for debugging.")
    if len(args.subjects) < 2 or len(set(args.subjects)) != len(args.subjects):
        parser.error("--subjects requires at least 2 distinct template folder names.")

    torch.set_num_threads(1)
    verse_root = Path(args.verse_root).expanduser()
    aasce_dir = Path(args.aasce_dir).expanduser()

    all_curves = load_aasce(aasce_dir)
    target_cobbs = (25.0,) if args.quick else (15.0, 25.0, 35.0)
    paired_curves = select_paired_curves(all_curves, target_cobbs=target_cobbs)

    templates = []
    fg_fracs = []
    for idx, subj in enumerate(args.subjects):
        sdir = verse_root / subj
        pts, mu, chord_mm = extract_vertebra_density_cloud(
            sorted(sdir.glob("*_ct.nii.gz"))[0], sorted(sdir.glob("*_msk.nii.gz"))[0],
            points_per_vert=args.points_per_vert, seed=idx,
        )
        chk = verify_undeformed_projection(pts, mu, device=args.device)
        fg_fracs.append(chk["fg_frac"])
        templates.append((pts, mu, chord_mm))

    t_all = time.perf_counter()
    rows = solve_e17_ct_drr(templates, paired_curves, device=args.device, quick=args.quick)
    total_sec = time.perf_counter() - t_all
    summary = summarize_e17_ct(rows)

    out = Path("output/v2") / ("e17_ct_drr_quick" if args.quick else "e17_ct_drr")
    out.mkdir(parents=True, exist_ok=True)
    # Per-case results.csv stays in private output/ only
    with (out / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--",
                                              "research", "synthgait/curves.py"], text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown", None

    import nibabel as nib
    n_templates = len(templates)
    info = {
        "task_id": "E17-CT",
        "commit": commit,
        "dirty": dirty,
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "os": platform.system(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "nibabel": nib.__version__,
        "detector_shape": [DET_H, DET_W],
        "points_per_vertebra": args.points_per_vert,
        "projection_model": "orthographic_parallel_beam_line_integral_density",
        "target_image_mode": "fixed_density_drr",
        "init_mode": "2d_target_image_only_no_gt_leakage",
        "n_templates": n_templates,
        "same_pairs": n_templates,
        "cross_pairs": n_templates * (n_templates - 1),
        "n_curve_pairs": len(paired_curves),
        "target_cobbs_deg": list(target_cobbs),
        "curve_kinds": ["C", "S"],
        "rows": len(rows),
        "summary_rows": len(summary),
        "failed": sum(r["failed"] for r in rows),
        "total_elapsed_sec": round(total_sec, 2),
        "undeformed_check_passed": True,
        "undeformed_fg_frac_min": min(fg_fracs),
        "limitations": [
            "Orthographic parallel-beam camera (no cone-beam perspective magnification).",
            "Isolated vertebral masks only (excludes ribs, soft tissue, and scatter).",
            "Synthetic deformations of VerSe templates with coupled axial rotation (no paired clinical X-ray GT).",
        ],
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    main()
