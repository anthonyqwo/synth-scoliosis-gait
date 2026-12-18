"""V2.2 CT-04: Differentiable CT HU-density DRR vs binary mask projection recovery.

Loads private VerSe 2020 CT volumes (*_ct.nii.gz) and vertebral masks (*_msk.nii.gz)
specified via required local CLI arguments (--verse-root, --fit-subject,
--heldout-subject), verifies canonical RAS+ physical coordinate alignment and
undeformed projections, and compares:
- Binary mask projection loss (`mask`: uniform voxel occupancy, no internal HU)
- CT HU-density line-integral DRR loss (`density`: Beer-Lambert linear attenuation)

using IDENTICAL multi-start initializations across 3 seeds x 3 camera yaws
(-10, 0, +10 deg) for both same-template and cross-template conditions.

Limitations explicitly recorded in environment.json:
- Orthographic parallel-beam projection (not cone-beam perspective).
- Isolated vertebral masks (excludes ribs, soft tissue, and scatter).
- Evaluated on synthetic deformations of VerSe templates (no paired real X-ray GT).

Exports ONLY anonymous grouped statistics (summary.csv + environment.json) for
public reporting; per-case results stay in private output/.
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
import torch.nn.functional as F

from .bench_geometry import case
from .gpu_pose import rotations
from .register import B

VERSE_T1_L5 = list(range(8, 25))
DET_H, DET_W = 96, 64
U_BOUNDS = (-0.32, 0.32)
V_BOUNDS = (-0.10, 1.10)


def _gaussian_kernel2d(device: str) -> torch.Tensor:
    k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
                     dtype=torch.float32, device=device)
    k = k / k.sum()
    return k.view(1, 1, 3, 3)


def extract_vertebra_density_cloud(ct_path: Path, mask_path: Path,
                                   points_per_vert: int = 384,
                                   seed: int = 0) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract canonical RAS+ vertebral 3D point clouds [17, M, 3] and HU linear
    attenuation weights [17, M] from paired VerSe CT and segmentation mask.

    Verifies exact CT/mask shape & affine alignment and S-I centroid monotonicity.
    Returns (rel_points_norm [17, M, 3], mu_weights [17, M], chord_mm).
    """
    import nibabel as nib

    ct_img = nib.as_closest_canonical(nib.load(str(ct_path)))
    msk_img = nib.as_closest_canonical(nib.load(str(mask_path)))
    if nib.aff2axcodes(ct_img.affine) != ("R", "A", "S") or nib.aff2axcodes(msk_img.affine) != ("R", "A", "S"):
        raise ValueError("Expected canonical RAS orientation for both CT and mask")
    if ct_img.shape[:3] != msk_img.shape[:3]:
        raise ValueError(f"CT/mask shape mismatch: {ct_img.shape[:3]} vs {msk_img.shape[:3]}")
    if not np.allclose(ct_img.affine, msk_img.affine, atol=1e-2):
        raise ValueError("CT and mask physical affines do not match")

    msk_data = np.asarray(msk_img.dataobj)
    ct_data = np.asarray(ct_img.dataobj, dtype=np.float32)
    affine = msk_img.affine

    nz = np.argwhere(msk_data > 0)
    nz_vals = msk_data[nz[:, 0], nz[:, 1], nz[:, 2]]
    present = set(int(v) for v in np.unique(nz_vals))
    missing = [lbl for lbl in VERSE_T1_L5 if lbl not in present]
    if missing:
        raise ValueError(f"{mask_path.name}: missing T1-L5 labels {missing}")

    rng = np.random.default_rng(seed)
    centroids_ras = []
    clouds = []
    weights = []
    for lbl in VERSE_T1_L5:
        coords = nz[nz_vals == lbl]
        world_ras = (coords @ affine[:3, :3].T) + affine[:3, 3]
        c = world_ras.mean(axis=0)
        centroids_ras.append(c)
        hu = ct_data[coords[:, 0], coords[:, 1], coords[:, 2]]
        # Linear attenuation proxy (water=1.0, cortical bone~2.0-2.5, air=0.0)
        mu = np.clip((hu + 1000.0) / 1000.0, 0.0, 3.0).astype(np.float32)

        rel_ras = world_ras - c
        # RAS+ (R, A, S) -> project frame (X=-R=Left, Y=S=Up, Z=A=Anterior)
        rel_proj = np.column_stack([-rel_ras[:, 0], rel_ras[:, 2], rel_ras[:, 1]])
        replace = len(rel_proj) < points_per_vert
        idx = rng.choice(len(rel_proj), size=points_per_vert, replace=replace)
        clouds.append(rel_proj[idx])
        weights.append(mu[idx])

    centroids_ras = np.stack(centroids_ras, axis=0)
    if not np.all(np.diff(centroids_ras[:, 2]) < 0):
        raise ValueError(f"{mask_path.name}: T1-L5 centroids are not strictly S-I monotonic")
    chord_mm = float(np.linalg.norm(centroids_ras[0] - centroids_ras[-1]))
    rel_norm = (np.stack(clouds, axis=0) / chord_mm).astype(np.float32)
    mu_arr = np.stack(weights, axis=0).astype(np.float32)
    return rel_norm, mu_arr, chord_mm


def render_projection(pts: torch.Tensor, weights: torch.Tensor, camera: torch.Tensor,
                      mode: str = "density", kernel: torch.Tensor | None = None) -> torch.Tensor:
    """Differentiable orthographic line-integral DRR or binary mask projection.

    pts: [B, 17, M, 3] world 3D coordinates (project frame)
    weights: [B, 17, M] per-voxel attenuation mu (used when mode=='density')
    camera: [B, 3, 3] global camera rotation
    Returns [B, DET_H, DET_W] float32 projection image.
    """
    bsz = pts.shape[0]
    uv = torch.matmul(pts, camera.transpose(-1, -2)[:, None, :, :])[..., :2]  # [B, 17, M, 2]
    u = uv[..., 0].reshape(bsz, -1)
    v = uv[..., 1].reshape(bsz, -1)
    w = weights.reshape(bsz, -1) if mode == "density" else torch.ones_like(u)

    gx = (u - U_BOUNDS[0]) / (U_BOUNDS[1] - U_BOUNDS[0]) * (DET_W - 1)
    gy = (V_BOUNDS[1] - v) / (V_BOUNDS[1] - V_BOUNDS[0]) * (DET_H - 1)

    in_bounds = ((gx >= 0.0) & (gx <= DET_W - 1.001) & (gy >= 0.0) & (gy <= DET_H - 1.001)).to(u.dtype)
    gx_c = gx.clamp(0.0, DET_W - 1.001)
    gy_c = gy.clamp(0.0, DET_H - 1.001)

    x0 = gx_c.floor().long()
    y0 = gy_c.floor().long()
    fx = gx_c - x0.to(u.dtype)
    fy = gy_c - y0.to(u.dtype)

    w_eff = w * in_bounds
    w00 = w_eff * (1.0 - fx) * (1.0 - fy)
    w10 = w_eff * fx * (1.0 - fy)
    w01 = w_eff * (1.0 - fx) * fy
    w11 = w_eff * fx * fy

    idx00 = y0 * DET_W + x0
    idx10 = y0 * DET_W + (x0 + 1)
    idx01 = (y0 + 1) * DET_W + x0
    idx11 = (y0 + 1) * DET_W + (x0 + 1)

    canvas = torch.zeros((bsz, DET_H * DET_W), dtype=u.dtype, device=u.device)
    canvas.scatter_add_(1, idx00, w00)
    canvas.scatter_add_(1, idx10, w10)
    canvas.scatter_add_(1, idx01, w01)
    canvas.scatter_add_(1, idx11, w11)
    img = canvas.view(bsz, 1, DET_H, DET_W)

    if kernel is None:
        kernel = _gaussian_kernel2d(str(u.device))
    img = F.conv2d(img, kernel, padding=1)
    if mode == "mask":
        # Smooth binary occupancy saturation: removes internal HU density contrast
        scale = img.detach().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
        img = 1.0 - torch.exp(-6.0 * img / scale)
    return img.squeeze(1)


def verify_undeformed_projection(rel_pts: np.ndarray, mu: np.ndarray, device: str = "cpu") -> dict:
    """Verify undeformed (ctrl=0) DRR and mask projections are finite, non-empty,
    and physically aligned with the projected 3D spine centroid.
    """
    ctrl0 = np.zeros((9, 6), dtype=np.float32)
    ctrl0[:, 1] = np.linspace(1.0, 0.0, 9)
    center = torch.as_tensor(B @ ctrl0[:, :3], dtype=torch.float32, device=device)
    pts = (center[:, None, :] + torch.as_tensor(rel_pts, dtype=torch.float32, device=device))[None]
    w = torch.as_tensor(mu, dtype=torch.float32, device=device)[None]
    cam = torch.eye(3, dtype=torch.float32, device=device)[None]

    with torch.no_grad():
        drr = render_projection(pts, w, cam, mode="density")[0]
        msk = render_projection(pts, w, cam, mode="mask")[0]

    if not (torch.isfinite(drr).all() and torch.isfinite(msk).all()):
        raise ValueError("Non-finite undeformed projection")
    fg_frac = float((msk > 0.1).float().mean())
    if fg_frac < 0.05:
        raise ValueError(f"Undeformed projection nearly empty: fg_frac={fg_frac:.4f}")

    # Check projected image center-of-mass vs expected center (u=0, v=0.5)
    yy, xx = torch.meshgrid(
        torch.linspace(V_BOUNDS[1], V_BOUNDS[0], DET_H, device=device),
        torch.linspace(U_BOUNDS[0], U_BOUNDS[1], DET_W, device=device),
        indexing="ij",
    )
    mass = drr.sum().clamp(min=1e-6)
    u_com = float((drr * xx).sum() / mass)
    v_com = float((drr * yy).sum() / mass)
    com_err_norm = float(np.hypot(u_com - 0.0, v_com - 0.5))
    if com_err_norm > 0.08:
        raise ValueError(f"Undeformed DRR centroid misaligned: ({u_com:.3f}, {v_com:.3f})")
    return {"fg_frac": round(fg_frac, 4), "u_com": round(u_com, 4), "v_com": round(v_com, 4)}


def _image_ncc(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.flatten(1)
    t = target.flatten(1)
    p = p - p.mean(dim=1, keepdim=True)
    t = t - t.mean(dim=1, keepdim=True)
    num = (p * t).sum(dim=1)
    den = (p.norm(dim=1) * t.norm(dim=1)).clamp(min=1e-6)
    return num / den


def solve_drr_comparison(fit_pts: np.ndarray, fit_mu: np.ndarray, fit_len_mm: float,
                         cross_pts: np.ndarray, cross_mu: np.ndarray, cross_len_mm: float,
                         device: str = "cuda", quick: bool = False) -> list[dict]:
    """Compare mask-projection loss vs CT HU-density DRR loss using identical initializations."""
    seeds = (0,) if quick else (0, 1, 2)
    yaws = (-10, 0, 10)
    modes = ("same", "cross")
    losses = ("mask", "density")
    starts, steps = (2, 25) if quick else (4, 220)

    basis = torch.as_tensor(B, dtype=torch.float32, device=device)
    kernel = _gaussian_kernel2d(device)
    scale = torch.tensor([0.04, 0.025, 0.02, 0.16, 0.3, 0.35], dtype=torch.float32, device=device)
    prior = torch.tensor([0.04, 0.25, 0.4], dtype=torch.float32, device=device)

    fit_pts_t = torch.as_tensor(fit_pts, dtype=torch.float32, device=device)
    fit_mu_t = torch.as_tensor(fit_mu, dtype=torch.float32, device=device)
    cross_pts_t = torch.as_tensor(cross_pts, dtype=torch.float32, device=device)
    cross_mu_t = torch.as_tensor(cross_mu, dtype=torch.float32, device=device)

    rows = []
    for seed, mode, yaw in itertools.product(seeds, modes, yaws):
        ctrl_np, _, _ = case(seed)
        truth_len = fit_len_mm if mode == "same" else cross_len_mm
        truth_pts = fit_pts_t if mode == "same" else cross_pts_t
        truth_mu = fit_mu_t if mode == "same" else cross_mu_t

        cam_np = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        cam_t = torch.as_tensor(cam_np, dtype=torch.float32, device=device)

        # Ground-truth deformed 3D spine and target projections
        values_gt = B @ ctrl_np
        xyz_gt = torch.as_tensor(values_gt[:, :3], dtype=torch.float32, device=device)
        rot_gt = torch.as_tensor(Rotation.from_euler("xyz", values_gt[:, 3:]).as_matrix(),
                                 dtype=torch.float32, device=device)
        params_gt = torch.as_tensor(values_gt, dtype=torch.float32, device=device)

        with torch.no_grad():
            gt_world = xyz_gt[:, None, :] + torch.matmul(truth_pts, rot_gt.transpose(-1, -2))
            target_drr = render_projection(gt_world[None], truth_mu[None], cam_t[None], "density", kernel)
            target_msk = render_projection(gt_world[None], truth_mu[None], cam_t[None], "mask", kernel)
            target_drr_n = target_drr / target_drr.mean().clamp(min=1e-6)
            target_msk_n = target_msk / target_msk.mean().clamp(min=1e-6)

        # Fixed, shared multi-start initializations for BOTH mask and density losses
        rng = np.random.default_rng(seed * 100 + (0 if mode == "same" else 50) + yaw + 20)
        init_np = np.zeros((starts, 9, 6), dtype=np.float32)
        init_np[:, :, 0] = ctrl_np[None, :, 0] + rng.normal(0.0, 0.012, size=(starts, 9))
        init_np[:, :, 1] = ctrl_np[None, :, 1] + rng.normal(0.0, 0.008, size=(starts, 9))
        init_np[:, :, 2] = rng.normal(0.0, 0.015, size=(starts, 9))
        init_np[:, :, 3] = rng.normal(0.0, 0.08, size=(starts, 9))
        init_np[:, :, 4] = rng.normal(0.0, 0.16, size=(starts, 9))
        init_np[:, :, 5] = ctrl_np[None, :, 5] + rng.normal(0.0, 0.08, size=(starts, 9))

        cam_b = cam_t[None].expand(starts, 3, 3)
        fit_pts_b = fit_pts_t[None].expand(starts, -1, -1, -1)
        fit_mu_b = fit_mu_t[None].expand(starts, -1, -1)

        for loss_type in losses:
            t0 = time.perf_counter()
            controls = torch.as_tensor(init_np, dtype=torch.float32, device=device).clone().requires_grad_()
            opt = torch.optim.Adam([controls], lr=0.008)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
            tgt = target_drr_n.expand(starts, -1, -1) if loss_type == "density" else target_msk_n.expand(starts, -1, -1)

            def forward_step():
                v = torch.matmul(basis, controls)  # [S, 17, 6]
                rot = rotations(v[..., 3:])        # [S, 17, 3, 3]
                world = v[..., None, :3] + torch.matmul(fit_pts_b, rot.transpose(-1, -2))
                pred = render_projection(world, fit_mu_b, cam_b, mode=loss_type, kernel=kernel)
                pred_n = pred / pred.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
                ncc = _image_ncc(pred_n, tgt)
                img_loss = (1.0 - ncc) + 0.35 * (pred_n - tgt).abs().mean(dim=(-2, -1))
                reg = (
                    0.02 * (controls.diff(n=2, dim=1) / scale).square().mean(dim=(-2, -1))
                    + 0.01 * (controls[..., 2:5] / prior).square().mean(dim=(-2, -1))
                    + 0.05 * (controls[:, -1, 2:5] / 0.05).square().mean(dim=-1)
                )
                return img_loss + reg, img_loss, v, rot, world

            for _ in range(steps):
                opt.zero_grad()
                forward_step()[0].sum().backward()
                opt.step()
                sched.step()

            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            with torch.no_grad():
                total_loss, _, v, rot, world = forward_step()

                def angle(r):
                    return ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0).acos()

                gap = v[..., :3].diff(dim=1).norm(dim=-1)
                bend = angle(rot[:, 1:] @ rot[:, :-1].transpose(-1, -2))
                valid = (gap.min(-1).values > 0.025) & (gap.max(-1).values < 0.11) & (bend.max(-1).values < 0.6)
                if not total_loss.isfinite().all():
                    raise ValueError("Non-finite DRR optimization loss")

                best = int(total_loss.masked_fill(~valid, float("inf")).argmin())
                if not valid.any():
                    best = int(total_loss.argmin())

                # Evaluate both losses on the SAME target density DRR for comparable image error
                pred_drr = render_projection(world[best:best + 1], fit_mu_b[best:best + 1], cam_t[None], "density", kernel)
                pred_drr_n = pred_drr / pred_drr.mean().clamp(min=1e-6)
                drr_ncc = float(_image_ncc(pred_drr_n, target_drr_n)[0])
                drr_mae = float((pred_drr_n - target_drr_n).abs().mean())

                center_mm = float((v[best, :, :3] - xyz_gt).norm(dim=-1).mean() * truth_len)
                rot_deg = float(angle(rot[best] @ rot_gt.transpose(-1, -2)).rad2deg().mean())
                axial_deg = float((v[best, :, 4] - params_gt[:, 4]).abs().rad2deg().mean())

                rows.append({
                    "seed": seed,
                    "template_mode": mode,
                    "loss_type": loss_type,
                    "yaw_deg": yaw,
                    "starts": starts,
                    "steps": steps,
                    "failed_starts": int((~valid).sum()),
                    "failed": int(not valid.any()),
                    "center_mm": center_mm,
                    "rotation_deg": rot_deg,
                    "axial_deg": axial_deg,
                    "img_ncc": drr_ncc,
                    "img_mae": drr_mae,
                    "elapsed_sec": elapsed,
                })
    return rows


def summarize_drr(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["template_mode"], r["loss_type"], r["yaw_deg"])].append(r)
        groups[(r["template_mode"], r["loss_type"], "ALL")].append(r)
    summary = []
    for (mode, ltype, yaw), grp in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], str(x[0][2]))):
        n = len(grp)
        failed = sum(r["failed"] for r in grp)
        entry = {
            "template_mode": mode,
            "loss_type": ltype,
            "yaw_deg": yaw,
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
    parser.add_argument("--fit-subject", required=True, help="Local VerSe subject folder name for fitting template")
    parser.add_argument("--heldout-subject", required=True, help="Distinct local VerSe subject folder name for held-out template")
    parser.add_argument("--points-per-vert", type=int, default=384)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Specify --device cpu for debugging.")
    if args.fit_subject == args.heldout_subject:
        parser.error("--fit-subject and --heldout-subject must be distinct templates.")

    torch.set_num_threads(1)
    verse_root = Path(args.verse_root).expanduser()
    fit_dir = verse_root / args.fit_subject
    cross_dir = verse_root / args.heldout_subject

    fit_pts, fit_mu, fit_len_mm = extract_vertebra_density_cloud(
        sorted(fit_dir.glob("*_ct.nii.gz"))[0], sorted(fit_dir.glob("*_msk.nii.gz"))[0],
        points_per_vert=args.points_per_vert, seed=0,
    )
    cross_pts, cross_mu, cross_len_mm = extract_vertebra_density_cloud(
        sorted(cross_dir.glob("*_ct.nii.gz"))[0], sorted(cross_dir.glob("*_msk.nii.gz"))[0],
        points_per_vert=args.points_per_vert, seed=1,
    )

    undef_fit = verify_undeformed_projection(fit_pts, fit_mu, device=args.device)
    undef_cross = verify_undeformed_projection(cross_pts, cross_mu, device=args.device)

    t_all = time.perf_counter()
    rows = solve_drr_comparison(
        fit_pts, fit_mu, fit_len_mm, cross_pts, cross_mu, cross_len_mm,
        device=args.device, quick=args.quick,
    )
    total_sec = time.perf_counter() - t_all
    summary = summarize_drr(rows)

    out = Path("output/v2") / ("drr_recovery_quick" if args.quick else "drr_recovery")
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
    info = {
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
        "projection_model": "orthographic_parallel_beam_line_integral",
        "limitations": [
            "Orthographic parallel-beam camera (no cone-beam perspective magnification).",
            "Isolated vertebral masks only (excludes ribs, soft tissue, and scatter).",
            "Synthetic deformations of VerSe templates (no paired clinical X-ray ground truth).",
        ],
        "undeformed_check_passed": True,
        "undeformed_fg_frac_min": min(undef_fit["fg_frac"], undef_cross["fg_frac"]),
        "n_templates": 2,
        "rows": len(rows),
        "summary_rows": len(summary),
        "failed": sum(r["failed"] for r in rows),
        "total_elapsed_sec": round(total_sec, 2),
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    main()
