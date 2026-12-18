"""V2.1 GEO-01: Audit VerSe 2020 candidate CT templates for T1-L5 geometry.

Canonicalizes each NIfTI CT + vertebral segmentation mask to RAS+ coordinates,
checks T1-L5 (labels 8..24) coverage, physical voxel spacing, intervertebral
gaps, spine length, natural coronal/sagittal curvature, and outputs:
- templates.csv: per-subject local audit (keep in private output/ ONLY; do not commit)
- group_summary.csv: anonymous grouped summary (qualified vs excluded vs ALL)
- level_stats.csv: per-vertebra (T1-L5) median physical dimensions across qualified templates
- environment.json: software versions, commit, and aggregate counts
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

from synthgait.curves import VERTEBRAE, measure_cobb

# VerSe 2020 labels: 8..19 = T1..T12, 20..24 = L1..L5
VERSE_T1_L5 = list(range(8, 25))


def analyze_centerline_ras(centroids_mm: np.ndarray) -> dict:
    """Compute physical T1-L5 geometry from 17 RAS+ centroids [17, 3] (T1 first, L5 last).

    RAS+: x = Right, y = Anterior, z = Superior (so z decreases from T1 to L5).
    """
    pts = np.asarray(centroids_mm, dtype=np.float64)
    if pts.shape != (17, 3):
        raise ValueError(f"Expected (17, 3) centroids, got {pts.shape}")

    gaps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    chord_mm = float(np.linalg.norm(pts[0] - pts[-1]))
    arc_mm = float(gaps.sum())
    si_monotonic = bool(np.all(np.diff(pts[:, 2]) < 0))

    # Normalized coronal (X vs Z) and sagittal (Y vs Z) centrelines, L5=0 -> T1=1
    rev = pts[::-1]  # L5 first, T1 last
    origin = rev[0]
    axis = rev[-1] - origin
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        raise ValueError("Degenerate spine length")

    # Coronal plane projection (X, Z)
    cor = rev[:, [0, 2]]
    cor_axis = cor[-1] - cor[0]
    cor_len = float(np.linalg.norm(cor_axis))
    cor_up = cor_axis / cor_len
    cor_right = np.array([cor_up[1], -cor_up[0]])
    cor_rel = cor - cor[0]
    t_cor = (cor_rel @ cor_up) / cor_len
    d_cor = (cor_rel @ cor_right) / cor_len
    coronal_cobb_deg = measure_cobb(t_cor, d_cor, smooth=0.002)

    # Sagittal plane projection (Y, Z)
    sag = rev[:, [1, 2]]
    sag_axis = sag[-1] - sag[0]
    sag_len = float(np.linalg.norm(sag_axis))
    sag_up = sag_axis / sag_len
    sag_ant = np.array([sag_up[1], -sag_up[0]])
    sag_rel = sag - sag[0]
    t_sag = (sag_rel @ sag_up) / sag_len
    d_sag = (sag_rel @ sag_ant) / sag_len
    sagittal_curve_deg = measure_cobb(t_sag, d_sag, smooth=0.002)

    return {
        "chord_length_mm": chord_mm,
        "arc_length_mm": arc_mm,
        "gap_min_mm": float(gaps.min()),
        "gap_mean_mm": float(gaps.mean()),
        "gap_max_mm": float(gaps.max()),
        "si_monotonic": int(si_monotonic),
        "coronal_cobb_deg": float(coronal_cobb_deg),
        "sagittal_curve_deg": float(sagittal_curve_deg),
    }


def audit_subject(subject_dir: Path, max_coronal_cobb: float = 10.0) -> tuple[dict, list[dict]]:
    import nibabel as nib

    ct_files = sorted(subject_dir.glob("*_ct.nii.gz"))
    msk_files = sorted(subject_dir.glob("*_msk.nii.gz"))
    if not ct_files or not msk_files:
        raise FileNotFoundError(f"Missing CT or mask NIfTI in {subject_dir}")

    ct_img = nib.load(str(ct_files[0]))
    orig_axcodes = "".join(nib.aff2axcodes(ct_img.affine))
    orig_zooms = tuple(float(z) for z in ct_img.header.get_zooms()[:3])
    orig_shape = tuple(int(s) for s in ct_img.shape[:3])

    msk_img = nib.as_closest_canonical(nib.load(str(msk_files[0])))
    zooms = np.array(msk_img.header.get_zooms()[:3], dtype=np.float64)
    voxel_vol_cm3 = float(np.prod(zooms) / 1000.0)
    data = np.asarray(msk_img.dataobj)
    affine = msk_img.affine

    nz = np.argwhere(data > 0)
    nz_vals = data[nz[:, 0], nz[:, 1], nz[:, 2]]
    present = set(int(v) for v in np.unique(nz_vals))
    missing = [lbl for lbl in VERSE_T1_L5 if lbl not in present]

    centroids = []
    level_rows = []
    if not missing:
        for idx, lbl in enumerate(VERSE_T1_L5):
            coords = nz[nz_vals == lbl]
            world = (coords @ affine[:3, :3].T) + affine[:3, 3]
            c_mm = world.mean(axis=0)
            p5 = np.percentile(world, 5, axis=0)
            p95 = np.percentile(world, 95, axis=0)
            span = p95 - p5
            centroids.append(c_mm)
            level_rows.append({
                "subject": subject_dir.name,
                "level": VERTEBRAE[idx],
                "verse_label": lbl,
                "width_lr_mm": float(span[0]),
                "depth_ap_mm": float(span[1]),
                "height_si_mm": float(span[2]),
                "volume_cm3": float(len(coords) * voxel_vol_cm3),
            })

    if centroids:
        geom = analyze_centerline_ras(np.stack(centroids))
    else:
        geom = {
            "chord_length_mm": float("nan"),
            "arc_length_mm": float("nan"),
            "gap_min_mm": float("nan"),
            "gap_mean_mm": float("nan"),
            "gap_max_mm": float("nan"),
            "si_monotonic": 0,
            "coronal_cobb_deg": float("nan"),
            "sagittal_curve_deg": float("nan"),
        }

    qualified = int(
        len(missing) == 0
        and geom["si_monotonic"] == 1
        and 10.0 <= geom["gap_min_mm"]
        and geom["gap_max_mm"] <= 55.0
        and geom["coronal_cobb_deg"] <= max_coronal_cobb
    )

    summary_row = {
        "subject": subject_dir.name,
        "orig_axcodes": orig_axcodes,
        "shape": "x".join(map(str, orig_shape)),
        "zoom_x_mm": round(orig_zooms[0], 3),
        "zoom_y_mm": round(orig_zooms[1], 3),
        "zoom_z_mm": round(orig_zooms[2], 3),
        "n_labels_total": len(present),
        "t1_l5_complete": int(len(missing) == 0),
        **geom,
        "qualified_near_normal": qualified,
    }
    return summary_row, level_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verse-root", default=str(Path.home() / "private/scoliosis/verse"))
    parser.add_argument("--max-coronal-cobb", type=float, default=10.0)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    import nibabel as nib

    verse_root = Path(args.verse_root).expanduser()
    subjects = sorted(p for p in verse_root.iterdir() if p.is_dir() and p.name.startswith("sub-"))
    if not subjects:
        sys.exit(f"No VerSe subject directories found under {verse_root}")
    if args.quick:
        subjects = subjects[:2]

    out = Path("output/v2") / ("verse_audit_quick" if args.quick else "verse_audit")
    out.mkdir(parents=True, exist_ok=True)

    template_rows = []
    all_levels = []
    failed = 0
    for sdir in subjects:
        try:
            row, levels = audit_subject(sdir, max_coronal_cobb=args.max_coronal_cobb)
            template_rows.append(row)
            if row["qualified_near_normal"]:
                all_levels.extend(levels)
            print(
                f"{row['subject']:14s} complete={row['t1_l5_complete']} "
                f"len={row['chord_length_mm']:.1f}mm cobb={row['coronal_cobb_deg']:.2f}deg "
                f"sag={row['sagittal_curve_deg']:.1f}deg qualified={row['qualified_near_normal']}",
                flush=True,
            )
        except Exception as exc:
            failed += 1
            print(f"FAILED {sdir.name}: {exc}", flush=True)

    with (out / "templates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(template_rows[0]))
        w.writeheader()
        w.writerows(template_rows)

    # Anonymous grouped summary (no subject IDs; safe for public reports/)
    group_rows = []
    buckets = [
        ("qualified_near_normal", [r for r in template_rows if r["qualified_near_normal"] == 1]),
        ("excluded_gt_threshold", [r for r in template_rows if r["qualified_near_normal"] == 0]),
        ("ALL", template_rows),
    ]
    for gname, grp in buckets:
        if not grp:
            continue
        group_rows.append({
            "group": gname,
            "n": len(grp),
            "t1_l5_complete": sum(r["t1_l5_complete"] for r in grp),
            "si_monotonic": sum(r["si_monotonic"] for r in grp),
            "chord_length_mean_mm": float(np.mean([r["chord_length_mm"] for r in grp])),
            "chord_length_min_mm": float(np.min([r["chord_length_mm"] for r in grp])),
            "chord_length_max_mm": float(np.max([r["chord_length_mm"] for r in grp])),
            "gap_mean_mm": float(np.mean([r["gap_mean_mm"] for r in grp])),
            "coronal_cobb_mean_deg": float(np.mean([r["coronal_cobb_deg"] for r in grp])),
            "coronal_cobb_min_deg": float(np.min([r["coronal_cobb_deg"] for r in grp])),
            "coronal_cobb_max_deg": float(np.max([r["coronal_cobb_deg"] for r in grp])),
            "sagittal_curve_mean_deg": float(np.mean([r["sagittal_curve_deg"] for r in grp])),
        })
    with (out / "group_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0]))
        w.writeheader()
        w.writerows(group_rows)

    level_stats = []
    if all_levels:
        for idx, name in enumerate(VERTEBRAE):
            grp = [r for r in all_levels if r["level"] == name]
            level_stats.append({
                "level": name,
                "verse_label": VERSE_T1_L5[idx],
                "n_templates": len(grp),
                "width_lr_median_mm": float(np.median([r["width_lr_mm"] for r in grp])),
                "depth_ap_median_mm": float(np.median([r["depth_ap_mm"] for r in grp])),
                "height_si_median_mm": float(np.median([r["height_si_mm"] for r in grp])),
                "volume_median_cm3": float(np.median([r["volume_cm3"] for r in grp])),
            })
        with (out / "level_stats.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(level_stats[0]))
            w.writeheader()
            w.writerows(level_stats)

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
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "nibabel": nib.__version__,
        "n_scanned": len(subjects),
        "n_complete_t1_l5": sum(r["t1_l5_complete"] for r in template_rows),
        "n_qualified_near_normal": sum(r["qualified_near_normal"] for r in template_rows),
        "max_coronal_cobb_deg": args.max_coronal_cobb,
        "failed": failed,
    }
    (out / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(out, info)


if __name__ == "__main__":
    main()
