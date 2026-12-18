"""V2.2 CT-02: Known-pose 3D recovery from real VerSe 2020 vertebra mask projections.

Loads two independent qualified near-normal VerSe 2020 T1-L5 CT masks specified
via required local CLI arguments (--fit-subject, --heldout-subject), extracts 8
real 3D octant-extreme cortical points per vertebra (orthographic landmark
projection, NOT full-image CT density DRR), applies known 3D spline deformations
and global camera yaw (-10, 0, +10 deg), and runs batched differentiable
multi-start recovery on GPU (or CPU for unit tests).

Exports ONLY anonymous grouped statistics and condition-level metrics (no CT
volumes, masks, individual subject IDs, or per-subject lengths).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.transform import Rotation
import torch

from .bench_geometry import case
from .gpu_pose import rotations
from .register import B, KEEP

VERSE_T1_L5 = list(range(8, 25))
OCTANTS = np.array(
    [
        [-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
        [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1],
    ],
    dtype=np.float64,
)


def extract_vertebra_template(mask_path: Path) -> tuple[np.ndarray, float]:
    """Extract real 3D per-vertebra octant-extreme landmarks [17, 8, 3] in normalized
    project coordinates (X=left, Y=up, Z=anterior), centered per vertebra, plus
    physical T1-L5 chord length in mm.
    """
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(str(mask_path)))
    data = np.asarray(img.dataobj)
    affine = img.affine

    nz = np.argwhere(data > 0)
    nz_vals = data[nz[:, 0], nz[:, 1], nz[:, 2]]
    present = set(int(v) for v in np.unique(nz_vals))
    missing = [lbl for lbl in VERSE_T1_L5 if lbl not in present]
    if missing:
        raise ValueError(f"{mask_path.name}: missing T1-L5 labels {missing}")

    centroids_ras = []
    local_clouds = []
    for lbl in VERSE_T1_L5:
        coords = nz[nz_vals == lbl]
        world_ras = (coords @ affine[:3, :3].T) + affine[:3, 3]
        c = world_ras.mean(axis=0)
        centroids_ras.append(c)
        # Convert RAS+ (R, A, S) -> project frame (X=-R=Left, Y=S=Up, Z=A=Anterior)
        rel_ras = world_ras - c
        rel_proj = np.column_stack([-rel_ras[:, 0], rel_ras[:, 2], rel_ras[:, 1]])
        # Deterministic 8-corner cortical hull points via projection onto 8 octant directions
        dots = rel_proj @ OCTANTS.T  # [M, 8]
        # Use 98th percentile direction extreme to resist single-voxel segmentation spikes
        corners = []
        for k in range(8):
            idx = int(np.argsort(dots[:, k])[int(0.98 * (len(rel_proj) - 1))])
            corners.append(rel_proj[idx])
        local_clouds.append(np.stack(corners, axis=0))

    centroids_ras = np.stack(centroids_ras, axis=0)
    chord_mm = float(np.linalg.norm(centroids_ras[0] - centroids_ras[-1]))
    template = np.stack(local_clouds, axis=0) / chord_mm  # [17, 8, 3]
    return template, chord_mm


def solve_recovery(tpl_fit: np.ndarray, tpl_cross: np.ndarray, ref_length_mm: float,
                   device: str = "cuda", quick: bool = False) -> list[dict]:
    """Run batched multi-start 3D pose recovery for same vs cross real CT templates."""
    modes = ("same", "cross")
    yaws = (-10, 0, 10)
    seeds = (0,) if quick else (0, 1, 2)
    noises = (0,) if quick else (0, 1)
    keys = list(itertools.product(seeds, modes, noises, yaws))
    starts, steps = (2, 30) if quick else (10, 600)

    inputs = []
    for seed, mode, noise, yaw in keys:
        ctrl, _, _ = case(seed)
        camera = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        values = B @ ctrl
        center = values[:, :3]
        rot_mat = Rotation.from_euler("xyz", values[:, 3:]).as_matrix()
        actual_tpl = tpl_fit if mode == "same" else tpl_cross
        world = center[:, None, :] + actual_tpl @ rot_mat.transpose(0, 2, 1)  # [17, 8, 3]
        projection = (world @ camera.T)[..., :2]
        rng = np.random.default_rng(seed * 1000 + (0 if mode == "same" else 100) + noise * 10 + yaw + 50)
        eps = rng.normal(size=projection.shape)
        measured = projection[KEEP] + noise * (1.0 / ref_length_mm) * eps[KEEP]

        init = np.zeros((starts, 9, 6))
        init[:, :, 1] = np.linspace(1.0, 0.0, 9)
        init[1:, :, 2:5] = np.random.default_rng(seed + 42).normal(size=(starts - 1, 9, 3)) * [0.012, 0.09, 0.16]
        inputs.append((camera, tpl_fit, measured, init, projection, center, rot_mat, values))

    def tensor(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    camera, tpl, obs, init, truth, xyz, ref, params = [tensor(x)[:, None] for x in zip(*inputs)]
    controls = init[:, 0].clone().requires_grad_()
    basis = tensor(B)
    visible = torch.as_tensor(KEEP, device=device)
    scale = tensor([0.04, 0.025, 0.02, 0.16, 0.3, 0.35])
    prior = tensor([0.04, 0.25, 0.4])
    optimizer = torch.optim.Adam([controls], lr=0.005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

    def forward():
        v = basis @ controls
        rot = rotations(v[..., 3:])
        pts = v[..., None, :3] + tpl @ rot.transpose(-1, -2)
        uv = (pts @ camera[:, :, None].transpose(-1, -2))[..., :2]
        residual = (uv[:, :, visible] - obs) / 0.004
        loss = (torch.sqrt(1.0 + residual.square()) - 1.0).sum((-1, -2, -3))
        loss = loss + 0.5 * (controls.diff(n=2, dim=2) / scale).square().sum((-1, -2))
        loss = loss + 0.5 * (controls[..., 2:5] / prior).square().sum((-1, -2))
        loss = loss + 0.5 * (controls[:, :, -1, 2:5] / 0.005).square().sum(-1)
        return loss, v, rot, uv

    for _ in range(steps):
        optimizer.zero_grad()
        forward()[0].sum().backward()
        optimizer.step()
        scheduler.step()

    rows = []
    with torch.no_grad():
        loss, v, rot, uv = forward()

        def angle(r):
            return ((r.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0).acos()

        gap = v[..., :3].diff(dim=2).norm(dim=-1)
        bend = angle(rot[:, :, 1:] @ rot[:, :, :-1].transpose(-1, -2))
        valid = (gap.min(-1).values > 0.025) & (gap.max(-1).values < 0.11) & (bend.max(-1).values < 0.6)
        if not loss.isfinite().all():
            raise ValueError("Non-finite fitting cost")

        # Select strictly by visible landmarks and prior; evaluate held-out & 3D truth afterwards.
        rank = loss.masked_fill(~valid, float("inf")).argmin(1)
        rank = torch.where(valid.any(1), rank, loss.argmin(1))
        metrics = dict(
            held_pct=(uv - truth)[:, :, ~visible].norm(dim=-1).mean((-1, -2)) * 100.0,
            center_mm=(v[..., :3] - xyz).norm(dim=-1).mean(-1) * ref_length_mm,
            rotation_deg=angle(rot @ ref.transpose(-1, -2)).rad2deg().mean(-1),
            axial_deg=(v[..., 4] - params[..., 4]).abs().rad2deg().mean(-1),
        )
        for i, (seed, mode, noise, yaw) in enumerate(keys):
            rows.append(
                dict(
                    seed=seed,
                    template_mode=mode,
                    noise_mm=noise,
                    yaw_deg=yaw,
                    starts=starts,
                    steps=steps,
                    failed_starts=int((~valid[i]).sum()),
                    failed=int(not valid[i].any()),
                    **{k: float(m[i, rank[i]]) for k, m in metrics.items()},
                )
            )
    return rows


def summarize_rows(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["template_mode"], r["noise_mm"], r["yaw_deg"])].append(r)
        groups[(r["template_mode"], "ALL", r["yaw_deg"])].append(r)
        groups[(r["template_mode"], "ALL", "ALL")].append(r)
    summary = []
    for (mode, noise, yaw), grp in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]), str(x[0][2]))):
        summary.append({
            "template_mode": mode,
            "noise_mm": noise,
            "yaw_deg": yaw,
            "n": len(grp),
            "failed": sum(r["failed"] for r in grp),
            "failed_starts": sum(r["failed_starts"] for r in grp),
            "held_pct_mean": float(np.mean([r["held_pct"] for r in grp])),
            "center_mm_mean": float(np.mean([r["center_mm"] for r in grp])),
            "rotation_deg_mean": float(np.mean([r["rotation_deg"] for r in grp])),
            "axial_deg_mean": float(np.mean([r["axial_deg"] for r in grp])),
        })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verse-root", required=True, help="Local directory containing VerSe subject folders")
    parser.add_argument("--fit-subject", required=True, help="Local VerSe subject folder name for fitting template")
    parser.add_argument("--heldout-subject", required=True, help="Distinct local VerSe subject folder name for held-out template")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Specify --device cpu for debugging.")
    if args.fit_subject == args.heldout_subject:
        parser.error("--fit-subject and --heldout-subject must be distinct templates.")

    torch.set_num_threads(1)
    verse_root = Path(args.verse_root).expanduser()
    fit_msk = sorted((verse_root / args.fit_subject).glob("*_msk.nii.gz"))[0]
    cross_msk = sorted((verse_root / args.heldout_subject).glob("*_msk.nii.gz"))[0]

    tpl_fit, fit_len_mm = extract_vertebra_template(fit_msk)
    tpl_cross, cross_len_mm = extract_vertebra_template(cross_msk)

    rows = solve_recovery(tpl_fit, tpl_cross, ref_length_mm=fit_len_mm,
                          device=args.device, quick=args.quick)
    summary = summarize_rows(rows)

    out = Path("output/v2") / ("ct_recovery_quick" if args.quick else "ct_recovery")
    out.mkdir(parents=True, exist_ok=True)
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
        "projection_type": "mask_octant_extreme_points_orthographic",
        "n_templates": 2,
        "landmarks_per_vertebra": 8,
        "rows": len(rows),
        "summary_rows": len(summary),
        "failed": sum(r["failed"] for r in rows),
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    main()
