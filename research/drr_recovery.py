"""V2.2 CT-04 / CT-05: Differentiable CT HU-density DRR vs binary mask projection recovery.

Loads private VerSe 2020 CT volumes (*_ct.nii.gz) and vertebral masks (*_msk.nii.gz)
specified via required local CLI arguments (--verse-root + either --fit-subject /
--heldout-subject or --leave-one-out --subjects ...), verifies canonical RAS+
physical coordinate alignment and undeformed projections, and compares:
- Binary mask forward model (`mask`: uniform voxel occupancy, no internal HU)
- CT HU-density line-integral DRR forward model (`density`: linear attenuation)

Both models optimize against the SAME fixed target density DRR image using
IDENTICAL multi-start initializations derived purely from the 2D target image
and known camera yaw (zero ground-truth parameter leakage) across 3 seeds x
3 camera yaws (-10, 0, +10 deg) for same-template and cross-template conditions.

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


def estimate_initial_controls(target_img: np.ndarray, yaw_deg: float,
                              starts: int, rng_seed: int) -> np.ndarray:
    """Derive multi-start control initializations purely from the 2D target density
    image and known camera yaw, with ZERO access to 3D ground-truth parameters.
    """
    img = np.maximum(np.asarray(target_img, dtype=np.float64), 0.0)
    if img.shape != (DET_H, DET_W):
        raise ValueError(f"Expected target image shape {(DET_H, DET_W)}, got {img.shape}")

    v_grid = np.linspace(V_BOUNDS[1], V_BOUNDS[0], DET_H)[:, None]  # [H, 1]
    u_grid = np.linspace(U_BOUNDS[0], U_BOUNDS[1], DET_W)[None, :]  # [1, W]

    v_levels = np.linspace(1.0, 0.0, 9)
    sigma_v = 0.075
    u_est = np.zeros(9, dtype=np.float64)
    for k, vk in enumerate(v_levels):
        band = np.exp(-0.5 * ((v_grid - vk) / sigma_v) ** 2) * img
        mass = float(band.sum())
        if mass > 1e-8:
            u_est[k] = float((band * u_grid).sum() / mass)

    cos_yaw = max(float(np.cos(np.deg2rad(yaw_deg))), 0.5)
    x_est = np.clip(u_est / cos_yaw, -0.25, 0.25)
    dx_dt = np.gradient(x_est, np.linspace(0.0, 1.0, 9))
    rz_est = np.clip(np.arctan(dx_dt), -0.6, 0.6)

    base = np.zeros((9, 6), dtype=np.float32)
    base[:, 0] = x_est.astype(np.float32)
    base[:, 1] = v_levels.astype(np.float32)
    base[:, 5] = rz_est.astype(np.float32)

    init_np = np.repeat(base[None, :, :], starts, axis=0)
    if starts > 1:
        rng = np.random.default_rng(rng_seed)
        init_np[1:, :, 0] += rng.normal(0.0, 0.015, size=(starts - 1, 9)).astype(np.float32)
        init_np[1:, :, 1] += rng.normal(0.0, 0.008, size=(starts - 1, 9)).astype(np.float32)
        init_np[1:, :, 2] += rng.normal(0.0, 0.015, size=(starts - 1, 9)).astype(np.float32)
        init_np[1:, :, 3] += rng.normal(0.0, 0.08, size=(starts - 1, 9)).astype(np.float32)
        init_np[1:, :, 4] += rng.normal(0.0, 0.18, size=(starts - 1, 9)).astype(np.float32)
        init_np[1:, :, 5] += rng.normal(0.0, 0.10, size=(starts - 1, 9)).astype(np.float32)
    return init_np


def _image_ncc(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = pred.flatten(1)
    t = target.flatten(1)
    p = p - p.mean(dim=1, keepdim=True)
    t = t - t.mean(dim=1, keepdim=True)
    num = (p * t).sum(dim=1)
    den = (p.norm(dim=1) * t.norm(dim=1)).clamp(min=1e-6)
    return num / den


def _rot_angle(r: torch.Tensor) -> torch.Tensor:
    return ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0).acos()


def _solve_pair_batch(fit_pts_t: torch.Tensor, fit_mu_t: torch.Tensor,
                      truth_pts_t: torch.Tensor, truth_mu_t: torch.Tensor,
                      truth_len: float, mode: str,
                      fit_idx: int, truth_idx: int,
                      seeds: tuple[int, ...], yaws: tuple[int, ...],
                      starts: int, steps: int,
                      basis: torch.Tensor, kernel: torch.Tensor,
                      scale: torch.Tensor, prior: torch.Tensor,
                      device: str) -> list[dict]:
    """Run paired mask vs density recovery for one ordered (fit, truth) template pair
    batched over all (seed, yaw) combinations against the SAME fixed target density DRR
    and IDENTICAL 2D-image-derived initializations (no 3D GT leakage).
    """
    cases = list(itertools.product(seeds, yaws))
    n_cases = len(cases)

    xyz_gt_list, rot_gt_list, params_gt_list = [], [], []
    cam_list, tgt_drr_list, init_list = [], [], []

    for seed, yaw in cases:
        ctrl_np, _, _ = case(seed)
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

        rng_seed = ((fit_idx * 17 + truth_idx) * 1000) + seed * 100 + yaw + 20
        init_np = estimate_initial_controls(
            target_drr_n[0].detach().cpu().numpy(), yaw_deg=float(yaw), starts=starts, rng_seed=rng_seed
        )

        xyz_gt_list.append(xyz_gt)
        rot_gt_list.append(rot_gt)
        params_gt_list.append(params_gt)
        cam_list.append(cam_t)
        tgt_drr_list.append(target_drr_n[0])
        init_list.append(init_np)

    # Batch shape: B_all = n_cases * starts
    init_all = torch.as_tensor(np.concatenate(init_list, axis=0), dtype=torch.float32, device=device)
    cam_cases = torch.stack(cam_list, dim=0)  # [C, 3, 3]
    cam_all = cam_cases.repeat_interleave(starts, dim=0)  # [C*S, 3, 3]
    tgt_cases = torch.stack(tgt_drr_list, dim=0)  # [C, H, W]
    tgt_all = tgt_cases.repeat_interleave(starts, dim=0)  # [C*S, H, W]

    bsz = n_cases * starts
    fit_pts_b = fit_pts_t[None].expand(bsz, -1, -1, -1)
    fit_mu_b = fit_mu_t[None].expand(bsz, -1, -1)

    rows = []
    for loss_type in ("mask", "density"):
        t0 = time.perf_counter()
        controls = init_all.clone().requires_grad_()
        opt = torch.optim.Adam([controls], lr=0.008)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

        def forward_step():
            v = torch.matmul(basis, controls)  # [B, 17, 6]
            rot = rotations(v[..., 3:])        # [B, 17, 3, 3]
            world = v[..., None, :3] + torch.matmul(fit_pts_b, rot.transpose(-1, -2))
            # Forward model differs: binary occupancy mask vs HU-weighted density DRR,
            # BOTH optimized against the SAME fixed target density image `tgt_all`.
            pred = render_projection(world, fit_mu_b, cam_all, mode=loss_type, kernel=kernel)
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
        batch_elapsed = time.perf_counter() - t0
        per_case_elapsed = batch_elapsed / n_cases

        with torch.no_grad():
            total_loss, v, rot, world = forward_step()
            if not total_loss.isfinite().all():
                raise ValueError("Non-finite DRR optimization loss")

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
            # Evaluate recovered 3D pose on the SAME fixed target density DRR
            pred_drr = render_projection(best_world, fit_mu_c, cam_cases, mode="density", kernel=kernel)
            pred_drr_n = pred_drr / pred_drr.mean(dim=(-2, -1), keepdim=True).clamp(min=1e-6)
            drr_ncc = _image_ncc(pred_drr_n, tgt_cases)
            drr_mae = (pred_drr_n - tgt_cases).abs().mean(dim=(-2, -1))

            for c_idx, (seed, yaw) in enumerate(cases):
                b = best_indices[c_idx]
                center_mm = float((v_cs[c_idx, b, :, :3] - xyz_gt_list[c_idx]).norm(dim=-1).mean() * truth_len)
                rot_deg = float(_rot_angle(rot_cs[c_idx, b] @ rot_gt_list[c_idx].transpose(-1, -2)).rad2deg().mean())
                axial_deg = float((v_cs[c_idx, b, :, 4] - params_gt_list[c_idx][:, 4]).abs().rad2deg().mean())

                rows.append({
                    "fit_idx": fit_idx,
                    "truth_idx": truth_idx,
                    "seed": seed,
                    "template_mode": mode,
                    "loss_type": loss_type,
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


def solve_drr_comparison(fit_pts: np.ndarray, fit_mu: np.ndarray, fit_len_mm: float,
                         cross_pts: np.ndarray, cross_mu: np.ndarray, cross_len_mm: float,
                         device: str = "cuda", quick: bool = False) -> list[dict]:
    """Compare mask-projection vs CT HU-density DRR forward models on 1 fit + 1 heldout template."""
    seeds = (0,) if quick else (0, 1, 2)
    yaws = (-10, 0, 10)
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
    rows.extend(_solve_pair_batch(
        fit_pts_t, fit_mu_t, fit_pts_t, fit_mu_t, fit_len_mm, "same",
        0, 0, seeds, yaws, starts, steps, basis, kernel, scale, prior, device,
    ))
    rows.extend(_solve_pair_batch(
        fit_pts_t, fit_mu_t, cross_pts_t, cross_mu_t, cross_len_mm, "cross",
        0, 1, seeds, yaws, starts, steps, basis, kernel, scale, prior, device,
    ))
    return rows


def solve_drr_leave_one_out(templates: list[tuple[np.ndarray, np.ndarray, float]],
                            device: str = "cuda", quick: bool = False) -> list[dict]:
    """Paired leave-one-out DRR vs mask comparison across all N*(N) ordered template pairs."""
    if len(templates) < 2:
        raise ValueError("leave-one-out requires at least 2 distinct templates")
    seeds = (0,) if quick else (0, 1, 2)
    yaws = (-10, 0, 10)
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

    rows = []
    n = len(gpu_templates)
    for fit_idx in range(n):
        fit_pts_t, fit_mu_t, _ = gpu_templates[fit_idx]
        for truth_idx in range(n):
            truth_pts_t, truth_mu_t, truth_len = gpu_templates[truth_idx]
            mode = "same" if fit_idx == truth_idx else "cross"
            rows.extend(_solve_pair_batch(
                fit_pts_t, fit_mu_t, truth_pts_t, truth_mu_t, truth_len, mode,
                fit_idx, truth_idx, seeds, yaws, starts, steps, basis, kernel, scale, prior, device,
            ))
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
    parser.add_argument("--fit-subject", help="Local VerSe subject folder name for fitting template (pair mode)")
    parser.add_argument("--heldout-subject", help="Distinct local VerSe subject folder name for held-out template (pair mode)")
    parser.add_argument("--leave-one-out", action="store_true",
                        help="Run all N same + N*(N-1) ordered cross pairs across --subjects")
    parser.add_argument("--subjects", nargs="+",
                        help="Distinct local VerSe subject folder names for --leave-one-out")
    parser.add_argument("--points-per-vert", type=int, default=384)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Specify --device cpu for debugging.")

    torch.set_num_threads(1)
    verse_root = Path(args.verse_root).expanduser()

    if args.leave_one_out:
        if not args.subjects or len(args.subjects) < 2 or len(set(args.subjects)) != len(args.subjects):
            parser.error("--leave-one-out requires at least 2 distinct --subjects.")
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
        n_templates = len(templates)
        same_pairs = n_templates
        cross_pairs = n_templates * (n_templates - 1)
        t_all = time.perf_counter()
        rows = solve_drr_leave_one_out(templates, device=args.device, quick=args.quick)
        total_sec = time.perf_counter() - t_all
        out_name = "drr_recovery_loo_quick" if args.quick else "drr_recovery_loo"
    else:
        if not args.fit_subject or not args.heldout_subject:
            parser.error("Pair mode requires --fit-subject and --heldout-subject (or use --leave-one-out --subjects).")
        if args.fit_subject == args.heldout_subject:
            parser.error("--fit-subject and --heldout-subject must be distinct templates.")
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
        fg_fracs = [undef_fit["fg_frac"], undef_cross["fg_frac"]]
        n_templates = 2
        same_pairs = 1
        cross_pairs = 1
        t_all = time.perf_counter()
        rows = solve_drr_comparison(
            fit_pts, fit_mu, fit_len_mm, cross_pts, cross_mu, cross_len_mm,
            device=args.device, quick=args.quick,
        )
        total_sec = time.perf_counter() - t_all
        out_name = "drr_recovery_quick" if args.quick else "drr_recovery"

    summary = summarize_drr(rows)

    out = Path("output/v2") / out_name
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
        "target_image_mode": "fixed_density_drr",
        "init_mode": "2d_target_image_only_no_gt_leakage",
        "leave_one_out": bool(args.leave_one_out),
        "limitations": [
            "Orthographic parallel-beam camera (no cone-beam perspective magnification).",
            "Isolated vertebral masks only (excludes ribs, soft tissue, and scatter).",
            "Synthetic deformations of VerSe templates (no paired clinical X-ray ground truth).",
        ],
        "undeformed_check_passed": True,
        "undeformed_fg_frac_min": min(fg_fracs),
        "n_templates": n_templates,
        "same_pairs": same_pairs,
        "cross_pairs": cross_pairs,
        "rows": len(rows),
        "summary_rows": len(summary),
        "failed": sum(r["failed"] for r in rows),
        "total_elapsed_sec": round(total_sec, 2),
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    main()
