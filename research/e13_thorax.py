"""E13: Biomechanical thorax, posterior rib-hump, and shoulder-girdle coupling.

Addresses two limitations identified in SYN-01 / E12:
1. Axilla/collar velocity discontinuity in naive torso-vs-arm skinning caused
   119/224 positive E12 clips to attenuate rotation_gain to avoid inverted faces.
2. Pure spine-centerline rotation lacked explicit thoracic rib-cage posterior
   prominence (rib hump) and rigid clavicle/shoulder-girdle bar coupling.

This module implements C2-smooth thorax + shoulder-girdle coupling, measures
3D surface biomarkers (shoulder height diff, waist triangle asymmetry,
posterior rib hump, thoracic L-R contour asymmetry), and benchmarks E13
against E12 on the exact same 537 paired curves/betas/clips.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from synthgait.body import (
    L_COLLAR,
    L_ELBOW,
    L_SHOULDER,
    L_WRIST,
    NECK,
    PELVIS,
    R_COLLAR,
    R_ELBOW,
    R_SHOULDER,
    R_WRIST,
    TORSO_JOINTS,
    load_smplx,
)
from .fit_library import OUT as E12_OUT
from .generate import retarget
from .source import LABELS, train
from .transfer import normals, transfer as transfer_e12

OUT = Path("output/v2/E13")


def _smoothstep(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def transfer_thorax(
    body,
    betas: np.ndarray,
    params: np.ndarray,
    rotation_gain: float = 1.0,
    rib_coupling: float = 0.65,
    shoulder_coupling: float = 1.0,
):
    """Transfer 17-vertebra 3D poses to SMPL-X with thorax & shoulder-girdle coupling.

    Conventions (SMPL-X rest pose): +y up, +x subject left, +z forward (-z posterior).
    params: [17, 6] T1..L5, cols = (tx, ty, tz) normalized by spine length, (rx, ry, rz) rad.
    """
    p = np.asarray(params, dtype=np.float64)[::-1]  # L5 (t=0) -> T1 (t=1)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
    arc /= max(float(arc[-1]), 1e-8)

    # Deviation relative to straight chord between L5 and T1.
    displacement = p[:, :3] - ((1.0 - arc[:, None]) * p[0, :3] + arc[:, None] * p[-1, :3])
    eulers = rotation_gain * p[:, 3:]
    # Decompose tilt (coronal rz + sagittal rx) and axial rotation (ry) for rib coupling.
    tilt_eulers = eulers.copy()
    tilt_eulers[:, 1] = 0.0
    tilt_rot = Slerp(arc, Rotation.from_euler("xyz", tilt_eulers))
    full_rot = Slerp(arc, Rotation.from_euler("xyz", eulers))

    rest = body.shaped(betas)
    j = body.joints(rest)
    low = float(j[PELVIS, 1])
    length = float(j[NECK, 1] - low)
    if length <= 0:
        raise ValueError("Expected Y-up rest pose")
    spine = j[[0, 3, 6, 9, 12]]

    # Shoulder-girdle reference frame at upper-thoracic / shoulder height.
    t_sh = float(np.clip((0.5 * (j[L_SHOULDER, 1] + j[R_SHOULDER, 1]) - low) / length, 0.0, 1.0))
    sh_center = np.array([np.interp(0.5 * (j[L_SHOULDER, 1] + j[R_SHOULDER, 1]), spine[:, 1], v) for v in spine.T])
    sh_shift = length * np.array([np.interp(t_sh, arc, x) for x in displacement.T])
    sh_roll = float(np.interp(t_sh, arc, eulers[:, 2]))  # coronal tilt at shoulder level
    sh_yaw = float(np.interp(t_sh, arc, eulers[:, 1])) * 0.35 * rib_coupling

    def shoulder_bar_delta(pt: np.ndarray) -> np.ndarray:
        """Rigid shoulder-girdle displacement for a joint/point on left or right side."""
        dx_lat = pt[0] - sh_center[0]
        # Coronal tilt raises one shoulder and lowers the other; mild axial protraction/retraction.
        dy = -shoulder_coupling * np.sin(sh_roll) * dx_lat
        dz = -np.sin(sh_yaw) * dx_lat
        dx = (np.cos(sh_roll) - 1.0) * dx_lat
        return sh_shift + np.array([dx, dy, dz])

    # Precompute vertex-neighbor averaging for gentle diffeomorphic smoothing on dv
    # to eliminate local concave-flank / axilla foldovers without attenuating biomarkers.
    f = body.faces
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    n_v = len(rest)
    deg = np.bincount(edges[:, 0], minlength=n_v).astype(np.float64).clip(1.0)

    def smooth_dv(disp: np.ndarray, mask: np.ndarray, steps: int = 3, lam: float = 0.45) -> np.ndarray:
        out = disp.copy()
        w = mask[:, None]
        for _ in range(steps):
            acc = np.zeros_like(out)
            np.add.at(acc, edges[:, 0], out[edges[:, 1]])
            avg = acc / deg[:, None]
            out = out + lam * w * (avg - out)
        return out

    def torso_field(points: np.ndarray) -> np.ndarray:
        t = np.clip((points[:, 1] - low) / length, 0.0, 1.0)
        center = np.stack([np.interp(points[:, 1], spine[:, 1], v) for v in spine.T], axis=1)
        rel = points - center
        shift = length * np.stack([np.interp(t, arc, x) for x in displacement.T], axis=1)

        # Smooth longitudinal fade at pelvis (t=0) and neck (t=1).
        fade = _smoothstep(t / 0.16) * _smoothstep((1.0 - t) / 0.14)

        # Radial damping near axilla/shoulder height prevents shear inversions where
        # torso skinning meets the upper arm.
        r_lat = np.abs(rel[:, 0])
        axilla_band = np.exp(-((t - 0.78) / 0.15) ** 2)
        rot_damp = 1.0 - axilla_band * _smoothstep((r_lat - 0.10) / 0.08)

        # Blend full 3D rotation smoothly with reduced-amplitude rotation near axilla.
        delta_full = full_rot(t).apply(rel) - rel
        delta_tilt = tilt_rot(t).apply(rel) - rel
        # Rib-cage zone (T2-T12: t in ~0.35..0.85) preserves full axial twist inside rib cage.
        thorax_env = np.exp(-((t - 0.60) / 0.24) ** 4)
        rot_disp = rot_damp[:, None] * delta_full + (1.0 - rot_damp[:, None]) * 0.5 * delta_tilt

        # Explicit posterior rib-hump prominence coupled to thoracic axial rotation ry:
        # In scoliosis, axial rotation rotates the convex posterior rib cage backward (-z).
        axial_t = np.interp(t, arc, eulers[:, 1])
        post_mask = _smoothstep((-rel[:, 2] - 0.01) / 0.06)  # posterior thorax (-z)
        rib_lat_env = np.exp(-((r_lat - 0.075) / 0.065) ** 2)
        rib_hump_z = -rib_coupling * 0.55 * thorax_env * post_mask * rib_lat_env * np.sin(axial_t) * rel[:, 0]
        # Subtle lateral thoracic contour asymmetry (rib cage shift on convex side).
        rib_lat_x = rib_coupling * 0.18 * thorax_env * np.sin(axial_t) * (-rel[:, 2]) * _smoothstep(r_lat / 0.04)

        rib_disp = np.column_stack([rib_lat_x, np.zeros_like(rib_lat_x), rib_hump_z])
        return (shift + rot_disp + rib_disp) * fade[:, None]

    # Joint displacements: torso follows torso_field, collar + shoulder + arm follow coherent shoulder bar.
    dj = np.zeros_like(j)
    dj[TORSO_JOINTS] = torso_field(j[TORSO_JOINTS])
    left_arm_ids = [L_COLLAR, L_SHOULDER, L_ELBOW, L_WRIST, *range(25, 40)]
    right_arm_ids = [R_COLLAR, R_SHOULDER, R_ELBOW, R_WRIST, *range(40, 55)]
    dj[left_arm_ids] = shoulder_bar_delta(j[L_SHOULDER])
    dj[right_arm_ids] = shoulder_bar_delta(j[R_SHOULDER])
    # Collars blend halfway between torso field and shoulder bar to keep clavicular region smooth.
    dj[L_COLLAR] = 0.5 * torso_field(j[[L_COLLAR]])[0] + 0.5 * shoulder_bar_delta(j[L_SHOULDER])
    dj[R_COLLAR] = 0.5 * torso_field(j[[R_COLLAR]])[0] + 0.5 * shoulder_bar_delta(j[R_SHOULDER])

    limb = dj.copy()
    limb[TORSO_JOINTS] = 0.0
    w_torso = body.part_weight(TORSO_JOINTS)
    dv = w_torso[:, None] * torso_field(rest) + body.weights @ limb
    # Smooth displacement across torso + collar/pelvis seam to keep surface Jacobian positive.
    seam_mask = np.clip(w_torso + body.part_weight([L_COLLAR, R_COLLAR]), 0.0, 1.0)
    dv = smooth_dv(dv, seam_mask, steps=4, lam=0.45)
    return rest + dv, j + dj


def surface_biomarkers(body, v: np.ndarray, j: np.ndarray, v_rest: np.ndarray) -> dict[str, float]:
    """Compute anatomical surface biomarkers (mm) on a deformed 3D rest mesh."""
    low = float(j[PELVIS, 1])
    length = max(float(j[NECK, 1] - low), 1e-6)
    t = (v[:, 1] - low) / length
    w_torso = body.part_weight(TORSO_JOINTS + [L_COLLAR, R_COLLAR]) > 0.35
    mid_x = 0.5 * float(j[PELVIS, 0] + j[NECK, 0])
    x_rel = v[:, 0] - mid_x
    z_rel = v[:, 2] - 0.5 * float(j[PELVIS, 2] + j[NECK, 2])

    shoulder_mm = float(1000.0 * abs(j[L_SHOULDER, 1] - j[R_SHOULDER, 1]))

    # Waist triangle asymmetry: left vs right lateral contour extent in lumbar band.
    waist = w_torso & (t >= 0.18) & (t <= 0.44)
    if np.any(waist & (x_rel > 0)) and np.any(waist & (x_rel < 0)):
        l_w = float(np.percentile(x_rel[waist & (x_rel > 0)], 95))
        r_w = float(np.percentile(-x_rel[waist & (x_rel < 0)], 95))
        waist_asym_mm = 1000.0 * abs(l_w - r_w)
    else:
        waist_asym_mm = 0.0

    # Thoracic L-R contour width asymmetry & posterior rib hump prominence (t in 0.45..0.80).
    thorax = w_torso & (t >= 0.45) & (t <= 0.80)
    if np.any(thorax & (x_rel > 0)) and np.any(thorax & (x_rel < 0)):
        l_th = float(np.percentile(x_rel[thorax & (x_rel > 0)], 95))
        r_th = float(np.percentile(-x_rel[thorax & (x_rel < 0)], 95))
        thorax_lr_mm = 1000.0 * abs(l_th - r_th)
    else:
        thorax_lr_mm = 0.0

    post_l = thorax & (x_rel >= 0.03) & (x_rel <= 0.14) & (z_rel < 0.0)
    post_r = thorax & (x_rel <= -0.03) & (x_rel >= -0.14) & (z_rel < 0.0)
    if np.any(post_l) and np.any(post_r):
        # More negative z means stronger posterior prominence (rib hump).
        z_l = float(np.percentile(-z_rel[post_l], 95))
        z_r = float(np.percentile(-z_rel[post_r], 95))
        rib_hump_mm = 1000.0 * abs(z_l - z_r)
    else:
        rib_hump_mm = 0.0

    max_shift_mm = float(1000.0 * np.linalg.norm(v - v_rest, axis=1).max())
    return dict(
        shoulder_mm=shoulder_mm,
        waist_asym_mm=waist_asym_mm,
        thorax_lr_mm=thorax_lr_mm,
        rib_hump_mm=rib_hump_mm,
        max_shift_mm=max_shift_mm,
    )


def fit_transfer_clean(body, betas: np.ndarray, params: np.ndarray, mode: str = "E13"):
    """Find highest rotation_gain with zero inverted faces."""
    rest = body.shaped(betas)
    ref = normals(rest, body.faces)
    fn = transfer_thorax if mode == "E13" else transfer_e12
    attempts = []
    chosen = None
    for gain in (1.0, 0.75, 0.5, 0.25, 0.125, 0.0):
        v, j = fn(body, betas, params, gain)
        flips = int(((normals(v, body.faces) * ref).sum(1) <= 0).sum())
        attempts.append(flips)
        if flips == 0:
            chosen = (v, j, gain, attempts)
            break
    if chosen is None:
        raise ValueError(f"Residual face inversion in {mode}: {attempts}")
    v, j, gain, attempts = chosen
    bio = surface_biomarkers(body, v, j, rest)
    return v, j, gain, attempts, bio


def _load_fits() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    fits = {}
    for f in sorted((E12_OUT / "fits").glob("????.npz")):
        with np.load(f) as orig:
            path = E12_OUT / "retry" / f.name if orig["invalid"] else f
        with np.load(path) as data:
            fits[str(data["name"])] = (data["params"], data["template"])
    return fits


def benchmark_e12_vs_e13(limit: int | None = None) -> dict:
    """Paired 3D mesh biomarker & face-inversion audit: E12 vs E13 on 537 sequences."""
    body = load_smplx(Path("data/smplx/SMPLX_NEUTRAL.npz"))
    root, paths = train()
    fits = _load_fits()

    records = []
    syn_items = [(sid, p) for sid, p in sorted(paths.items()) if sid.startswith("S_")]
    if limit is not None:
        syn_items = syn_items[:limit]

    for idx, (sid, _) in enumerate(syn_items, 1):
        meta = json.loads((root.parent / f"{sid}.json").read_text())
        betas = np.asarray(meta["betas"], dtype=np.float64)
        params, template = fits[meta["curve"]]
        p_scaled, angle, mix = retarget(params, template, meta["target"], meta["mirror"], True)
        axial_in = float(np.degrees(np.abs(p_scaled[:, 4])).mean())

        _, _, g12, att12, bio12 = fit_transfer_clean(body, betas, p_scaled, mode="E12")
        _, _, g13, att13, bio13 = fit_transfer_clean(body, betas, p_scaled, mode="E13")

        records.append(
            dict(
                label=meta["label"],
                target=float(meta["target"]),
                projected_err=abs(float(angle) - float(meta["target"])),
                axial_input_deg=axial_in,
                e12_gain=g12,
                e13_gain=g13,
                e12_reduced=int(g12 < 1.0),
                e13_reduced=int(g13 < 1.0),
                e12_flips_at_1=att12[0],
                e13_flips_at_1=att13[0],
                e12_axial_applied=g12 * axial_in,
                e13_axial_applied=g13 * axial_in,
                **{f"e12_{k}": v for k, v in bio12.items()},
                **{f"e13_{k}": v for k, v in bio13.items()},
            )
        )
        if idx % 100 == 0 or idx == len(syn_items):
            print(f"E13 paired mesh audit: {idx}/{len(syn_items)}", flush=True)

    summary_rows = []
    for grp_name in (*LABELS, "ALL"):
        grp = records if grp_name == "ALL" else [r for r in records if r["label"] == grp_name]
        if not grp:
            continue
        row = dict(group=grp_name, n=len(grp))
        for key in (
            "e12_reduced",
            "e13_reduced",
            "e12_gain",
            "e13_gain",
            "e12_flips_at_1",
            "e13_flips_at_1",
            "axial_input_deg",
            "e12_axial_applied",
            "e13_axial_applied",
            "e12_shoulder_mm",
            "e13_shoulder_mm",
            "e12_waist_asym_mm",
            "e13_waist_asym_mm",
            "e12_rib_hump_mm",
            "e13_rib_hump_mm",
            "e12_thorax_lr_mm",
            "e13_thorax_lr_mm",
            "e12_max_shift_mm",
            "e13_max_shift_mm",
        ):
            vals = np.array([r[key] for r in grp], dtype=np.float64)
            row[key + "_mean"] = float(vals.mean())
            if key in ("e12_reduced", "e13_reduced"):
                row[key + "_count"] = int(vals.sum())
        summary_rows.append(row)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "e12_vs_e13_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)
    (OUT / "e12_vs_e13_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    return dict(n=len(records), summary=summary_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    res = benchmark_e12_vs_e13(limit=args.limit)
    for row in res["summary"]:
        print(
            f"{row['group']:8s} n={row['n']:3d} | reduced E12={row['e12_reduced_count']:3d} vs E13={row['e13_reduced_count']:3d} | "
            f"axial E12={row['e12_axial_applied_mean']:.2f} vs E13={row['e13_axial_applied_mean']:.2f} deg | "
            f"shoulder E12={row['e12_shoulder_mm_mean']:.1f} vs E13={row['e13_shoulder_mm_mean']:.1f} mm | "
            f"rib_hump E12={row['e12_rib_hump_mm_mean']:.1f} vs E13={row['e13_rib_hump_mm_mean']:.1f} mm | "
            f"waist E12={row['e12_waist_asym_mm_mean']:.1f} vs E13={row['e13_waist_asym_mm_mean']:.1f} mm"
        )
