"""V2.2 CT-02 / CT-03: Known-pose 3D recovery from real VerSe 2020 vertebra mask projections.

Supports two modes:
1. Pairwise mode (CT-02): --verse-root <DIR> --fit-subject <A> --heldout-subject <B>
2. Leave-one-out mode (CT-03): --leave-one-out --verse-root <DIR> --subjects <S1> ... <SK>
   Evaluates all K same-template pairs and K*(K-1) ordered cross-template pairs
   (for K=5: 5 same + 20 cross = 25 pairs x 3 seeds x 2 noise x 3 yaws = 450 cases).
   Each ground-truth template converts noise and center error using its own physical
   T1-L5 chord length (mm).

Uses 8-octant cortical extreme-point orthographic projections (NOT full-image CT
density DRR). Exports ONLY anonymous grouped statistics (mean, SD, median, IQR,
failure rate) for public reporting; no CT volumes, masks, subject IDs, per-case
results, or per-template lengths are included in public reports.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import platform
import subprocess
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


def verify_octant_correspondence(template: np.ndarray) -> float:
    """Check that 8 octant landmarks lie in their expected anatomical octants.

    Returns fraction of (vertebra, octant, axis) signs matching OCTANTS.
    Raises ValueError if orientation/correspondence is inverted or degenerate.
    """
    if template.shape != (17, 8, 3):
        raise ValueError(f"Expected (17, 8, 3) template, got {template.shape}")
    if not np.isfinite(template).all():
        raise ValueError("Non-finite template coordinates")
    dots = np.einsum("nkc,kc->nk", template, OCTANTS)
    if float(dots.min()) <= 0.0:
        raise ValueError("Octant extreme point inverted relative to its octant direction")
    sign_match = float(np.mean((template * OCTANTS[None, :, :]) > 0))
    if sign_match < 0.90:
        raise ValueError(f"Weak octant sign correspondence: {sign_match:.3f}")
    return sign_match


def extract_vertebra_template(mask_path: Path) -> tuple[np.ndarray, float, float]:
    """Extract real 3D per-vertebra octant-extreme landmarks [17, 8, 3] in normalized
    project coordinates (X=left, Y=up, Z=anterior), centered per vertebra, plus
    physical T1-L5 chord length (mm) and octant sign-match ratio.
    """
    import nibabel as nib

    img = nib.as_closest_canonical(nib.load(str(mask_path)))
    axcodes = nib.aff2axcodes(img.affine)
    if axcodes != ("R", "A", "S"):
        raise ValueError(f"{mask_path.name}: expected canonical RAS orientation, got {axcodes}")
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
        dots = rel_proj @ OCTANTS.T  # [M, 8]
        corners = []
        for k in range(8):
            idx = int(np.argsort(dots[:, k])[int(0.98 * (len(rel_proj) - 1))])
            corners.append(rel_proj[idx])
        local_clouds.append(np.stack(corners, axis=0))

    centroids_ras = np.stack(centroids_ras, axis=0)
    if not np.all(np.diff(centroids_ras[:, 2]) < 0):
        raise ValueError(f"{mask_path.name}: T1-L5 centroids are not strictly S-I monotonic")
    chord_mm = float(np.linalg.norm(centroids_ras[0] - centroids_ras[-1]))
    template = np.stack(local_clouds, axis=0) / chord_mm  # [17, 8, 3]
    sign_match = verify_octant_correspondence(template)
    return template, chord_mm, sign_match


def _run_batched_pairs(pair_specs: list[tuple[np.ndarray, np.ndarray, float, str, int, int, int]],
                       device: str = "cuda", starts: int = 10, steps: int = 600) -> list[dict]:
    """Run batched differentiable multi-start recovery over a list of condition specs.

    Each spec is (tpl_fit, tpl_truth, truth_len_mm, mode, seed, noise_mm, yaw_deg).
    Both 1 mm observation noise and center_mm error are scaled by truth_len_mm.
    """
    inputs = []
    for i, (tpl_fit, tpl_truth, truth_len_mm, mode, seed, noise, yaw) in enumerate(pair_specs):
        ctrl, _, _ = case(seed)
        camera = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
        values = B @ ctrl
        center = values[:, :3]
        rot_mat = Rotation.from_euler("xyz", values[:, 3:]).as_matrix()
        world = center[:, None, :] + tpl_truth @ rot_mat.transpose(0, 2, 1)  # [17, 8, 3]
        projection = (world @ camera.T)[..., :2]
        rng = np.random.default_rng(seed * 100000 + i * 31 + noise * 7 + yaw + 50)
        eps = rng.normal(size=projection.shape)
        measured = projection[KEEP] + noise * (1.0 / truth_len_mm) * eps[KEEP]

        init = np.zeros((starts, 9, 6))
        init[:, :, 1] = np.linspace(1.0, 0.0, 9)
        init[1:, :, 2:5] = np.random.default_rng(seed + 42).normal(size=(starts - 1, 9, 3)) * [0.012, 0.09, 0.16]
        inputs.append((camera, tpl_fit, measured, init, projection, center, rot_mat, values, truth_len_mm))

    def tensor(x):
        return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

    camera, tpl, obs, init, truth, xyz, ref, params = [tensor(x)[:, None] for x in zip(*[u[:8] for u in inputs])]
    truth_lengths = tensor([u[8] for u in inputs])[:, None]  # [N, 1]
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

        rank = loss.masked_fill(~valid, float("inf")).argmin(1)
        rank = torch.where(valid.any(1), rank, loss.argmin(1))
        metrics = dict(
            held_pct=(uv - truth)[:, :, ~visible].norm(dim=-1).mean((-1, -2)) * 100.0,
            center_mm=(v[..., :3] - xyz).norm(dim=-1).mean(-1) * truth_lengths,
            rotation_deg=angle(rot @ ref.transpose(-1, -2)).rad2deg().mean(-1),
            axial_deg=(v[..., 4] - params[..., 4]).abs().rad2deg().mean(-1),
        )
        for i, (_, _, _, mode, seed, noise, yaw) in enumerate(pair_specs):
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


def solve_recovery(tpl_fit: np.ndarray, tpl_cross: np.ndarray, ref_length_mm: float,
                   device: str = "cuda", quick: bool = False,
                   cross_length_mm: float | None = None) -> list[dict]:
    """Pairwise recovery (CT-02): 1 fitting template vs 1 held-out template."""
    yaws = (-10, 0, 10)
    seeds = (0,) if quick else (0, 1, 2)
    noises = (0,) if quick else (0, 1)
    starts, steps = (2, 30) if quick else (10, 600)
    specs = []
    for seed, mode, noise, yaw in itertools.product(seeds, ("same", "cross"), noises, yaws):
        tpl_truth = tpl_fit if mode == "same" else tpl_cross
        t_len = ref_length_mm if (mode == "same" or cross_length_mm is None) else cross_length_mm
        specs.append((tpl_fit, tpl_truth, t_len, mode, seed, noise, yaw))
    return _run_batched_pairs(specs, device=device, starts=starts, steps=steps)


def solve_leave_one_out(templates: list[np.ndarray], lengths_mm: list[float],
                        device: str = "cuda", quick: bool = False) -> list[dict]:
    """Leave-one-out recovery (CT-03): all K same pairs + K*(K-1) ordered cross pairs.

    For K=5 templates: 5 same + 20 cross = 25 pairs x 3 seeds x 2 noise x 3 yaws = 450 cases.
    Each ground-truth template scales noise and center_mm using its own physical chord length.
    """
    if len(templates) < 2 or len(templates) != len(lengths_mm):
        raise ValueError("Need at least 2 templates with matching physical lengths")
    yaws = (-10, 0, 10)
    seeds = (0,) if quick else (0, 1, 2)
    noises = (0,) if quick else (0, 1)
    starts, steps = (2, 30) if quick else (10, 600)
    k = len(templates)
    specs = []
    for truth_i in range(k):
        for fit_i in range(k):
            mode = "same" if fit_i == truth_i else "cross"
            for seed, noise, yaw in itertools.product(seeds, noises, yaws):
                specs.append((templates[fit_i], templates[truth_i], lengths_mm[truth_i],
                              mode, seed, noise, yaw))
    return _run_batched_pairs(specs, device=device, starts=starts, steps=steps)


def summarize_rows(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["template_mode"], r["noise_mm"], r["yaw_deg"])].append(r)
        groups[(r["template_mode"], "ALL", r["yaw_deg"])].append(r)
        groups[(r["template_mode"], r["noise_mm"], "ALL")].append(r)
        groups[(r["template_mode"], "ALL", "ALL")].append(r)
    summary = []
    for (mode, noise, yaw), grp in sorted(groups.items(), key=lambda x: (x[0][0], str(x[0][1]), str(x[0][2]))):
        n = len(grp)
        failed = sum(r["failed"] for r in grp)
        entry = {
            "template_mode": mode,
            "noise_mm": noise,
            "yaw_deg": yaw,
            "n": n,
            "failed": failed,
            "fail_rate": float(failed / n),
            "failed_starts": sum(r["failed_starts"] for r in grp),
        }
        for key in ("held_pct", "center_mm", "rotation_deg", "axial_deg"):
            vals = np.array([r[key] for r in grp], dtype=np.float64)
            entry[f"{key}_mean"] = float(np.mean(vals))
            entry[f"{key}_sd"] = float(np.std(vals, ddof=1)) if n > 1 else 0.0
            entry[f"{key}_median"] = float(np.median(vals))
            entry[f"{key}_iqr"] = float(np.percentile(vals, 75) - np.percentile(vals, 25))
        summary.append(entry)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verse-root", required=True, help="Local directory containing VerSe subject folders")
    parser.add_argument("--leave-one-out", action="store_true",
                        help="Run CT-03 leave-one-out across all --subjects (K same + K*(K-1) cross pairs)")
    parser.add_argument("--subjects", nargs="+",
                        help="Local VerSe subject folder names for --leave-one-out (e.g. 5 qualified templates)")
    parser.add_argument("--fit-subject", help="Local VerSe subject folder name for pairwise fitting template")
    parser.add_argument("--heldout-subject", help="Distinct local VerSe subject folder name for pairwise held-out template")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Specify --device cpu for debugging.")

    torch.set_num_threads(1)
    verse_root = Path(args.verse_root).expanduser()

    if args.leave_one_out:
        if not args.subjects or len(set(args.subjects)) < 2:
            parser.error("--leave-one-out requires at least 2 distinct --subjects")
        templates, lengths, sign_matches = [], [], []
        for subj in args.subjects:
            msk = sorted((verse_root / subj).glob("*_msk.nii.gz"))[0]
            tpl, length_mm, sm = extract_vertebra_template(msk)
            templates.append(tpl)
            lengths.append(length_mm)
            sign_matches.append(sm)
        rows = solve_leave_one_out(templates, lengths, device=args.device, quick=args.quick)
        out = Path("output/v2") / ("ct_recovery_loo_quick" if args.quick else "ct_recovery_loo")
        n_templates = len(templates)
        n_same_pairs = n_templates
        n_cross_pairs = n_templates * (n_templates - 1)
        min_sign_match = min(sign_matches)
    else:
        if not args.fit_subject or not args.heldout_subject or args.fit_subject == args.heldout_subject:
            parser.error("Pairwise mode requires distinct --fit-subject and --heldout-subject")
        fit_msk = sorted((verse_root / args.fit_subject).glob("*_msk.nii.gz"))[0]
        cross_msk = sorted((verse_root / args.heldout_subject).glob("*_msk.nii.gz"))[0]
        tpl_fit, fit_len_mm, sm1 = extract_vertebra_template(fit_msk)
        tpl_cross, cross_len_mm, sm2 = extract_vertebra_template(cross_msk)
        rows = solve_recovery(tpl_fit, tpl_cross, ref_length_mm=fit_len_mm,
                              cross_length_mm=cross_len_mm, device=args.device, quick=args.quick)
        out = Path("output/v2") / ("ct_recovery_quick" if args.quick else "ct_recovery")
        n_templates = 2
        n_same_pairs = 1
        n_cross_pairs = 1
        min_sign_match = min(sm1, sm2)

    summary = summarize_rows(rows)
    out.mkdir(parents=True, exist_ok=True)
    # Per-case results.csv stays strictly in private output/ (do not commit for CT-03)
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
        "mode": "leave_one_out" if args.leave_one_out else "pairwise",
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
        "orientation_verified": "RAS_canonical_SI_monotonic",
        "min_octant_sign_match": round(float(min_sign_match), 4),
        "n_templates": n_templates,
        "n_same_pairs": n_same_pairs,
        "n_cross_pairs": n_cross_pairs,
        "landmarks_per_vertebra": 8,
        "rows": len(rows),
        "summary_rows": len(summary),
        "failed": sum(r["failed"] for r in rows),
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    main()
