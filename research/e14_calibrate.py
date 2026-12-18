"""E14: Strictly train-only empirical imaging, clothing-proportion, cadence & edge calibration.

Builds directly on E13 (biomechanical thorax/rib-hump & shoulder-girdle coupling) and
GAP-01 diagnostics (which isolated exact drivers of E12's 100% source identifiability:
exact 64.0 px height, synthetic Gaussian-blur/clip grayscale histogram spikes, naked
adult SMPL-X band widths vs clothed adolescent students, static 0/180 deg views, and
40% slower consecutive-frame motion).

CRITICAL DATA HYGIENE:
- Calibration statistics are extracted EXCLUSIVELY from official 118 TRAIN_SET real
  sequences (744 sequences). Official TEST_SET is NEVER read during calibration.
- All geometric horizontal band scaling is symmetric about the sequence pelvic axis so
  left-right scoliotic asymmetry (trunk shift, shoulder tilt, waist triangle, rib hump)
  is strictly preserved.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from synthgait.body import load_smplx
from synthgait.geometry import read_walk
from .e13_thorax import _load_fits, fit_transfer_clean
from .gap import describe as gap_describe
from .generate import motion_for, retarget
from .source import LABELS, OUT as V2_OUT, SEED, features as outline_features, frames, load, train

OUT = Path("output/v2/E14")


def fit_train_profile() -> dict:
    """Estimate empirical framing, band-width, and edge-grayscale profile from TRAIN_SET ONLY."""
    split = json.loads(Path("third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json").read_text())
    train_ids = set(split["TRAIN_SET"])
    test_ids = set(split["TEST_SET"])
    assert not (train_ids & test_ids), "Train/test split overlap"

    root, paths = train()
    real_paths = [paths[sid] for sid in sorted(paths) if not sid.startswith("S_")]
    syn_paths = [Path("output/v2/E12/sil") / paths[sid].relative_to(root) for sid in sorted(paths) if sid.startswith("S_")]
    if len(real_paths) != len(train_ids):
        raise ValueError(f"Expected {len(train_ids)} real train clips, found {len(real_paths)}")

    # Verify zero test IDs ever touched.
    for p in real_paths:
        sid = p.parents[2].name
        if sid in test_ids or sid not in train_ids:
            raise ValueError(f"Data hygiene violation: {sid}")

    rng = np.random.default_rng(SEED)
    # Sample 300 real train clips (balanced across classes where possible) and 200 E12 clips for stable estimates.
    real_sample = [real_paths[i] for i in rng.choice(len(real_paths), size=min(300, len(real_paths)), replace=False)]
    syn_sample = [syn_paths[i] for i in rng.choice(len(syn_paths), size=min(200, len(syn_paths)), replace=False)]

    pad_counts = Counter()
    real_bands = []
    edge_vals = []
    real_motion = []
    real_gfrac = []

    for p in real_sample:
        seq = load(p)
        x = frames(seq)
        m = (x > 127).astype(np.uint8)
        for f in m:
            ys = np.where(f.sum(1) > 0)[0]
            if len(ys):
                tp = int(min(ys[0], 2))
                bp = int(min(63 - ys[-1], 2))
                pad_counts[(tp, bp)] += 1
        real_bands.append(m.reshape(30, 8, 8, 44).mean(axis=(0, 2)).sum(axis=1))
        mid = x[(x > 0) & (x < 255)]
        real_gfrac.append(((x > 0) & (x < 255)).mean())
        if len(mid):
            if len(mid) > 400:
                mid = mid[rng.choice(len(mid), size=400, replace=False)]
            edge_vals.append(mid)
        w2 = np.stack([seq[:15, :, 10:-10], seq[-15:, :, 10:-10]]) > 127
        real_motion.append((w2[:, 1:] != w2[:, :-1]).mean())

    syn_bands = []
    for p in syn_sample:
        seq = load(p)
        x = frames(seq)
        m = (x > 127).astype(np.uint8)
        syn_bands.append(m.reshape(30, 8, 8, 44).mean(axis=(0, 2)).sum(axis=1))

    real_bw = np.mean(real_bands, axis=0)
    syn_bw = np.mean(syn_bands, axis=0)
    # Smooth band-width ratio clamped for physical plausibility.
    band_ratio = np.clip(real_bw / np.maximum(syn_bw, 1.0), 0.85, 1.16)

    total_pads = sum(pad_counts.values())
    pad_items = sorted(pad_counts.items())
    pad_pairs = [[k[0], k[1]] for k, _ in pad_items]
    pad_probs = [v / total_pads for _, v in pad_items]

    all_edges = np.concatenate(edge_vals)
    edge_quantiles = np.quantile(all_edges, np.linspace(0.0, 1.0, 256)).astype(np.float64)

    profile = dict(
        source="Scoliosis1K_118_TRAIN_SET_ONLY",
        n_real_sampled=len(real_sample),
        n_e12_sampled=len(syn_sample),
        real_band_widths=real_bw.tolist(),
        e12_band_widths=syn_bw.tolist(),
        band_ratio=band_ratio.tolist(),
        pad_pairs=pad_pairs,
        pad_probs=pad_probs,
        edge_quantiles=edge_quantiles.tolist(),
        real_gray_fraction=float(np.mean(real_gfrac)),
        real_motion_mean=float(np.mean(real_motion)),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def _read_walk_cadence(clip: Path, n: int, rng: np.random.Generator, target_fps: float = 19.5):
    """Read AMASS walk at calibrated corridor cadence, falling back cleanly if clip is short."""
    for fps in (target_fps, 21.5, 24.5, 27.5, 30.0):
        try:
            return read_walk(clip, n, rng, fps=fps), fps
        except ValueError:
            continue
    raise ValueError(f"Could not sample {n} frames from {clip}")


def render_e14_silhouettes(
    vertices: np.ndarray,
    faces: np.ndarray,
    distance: float,
    profile: dict,
    rng: np.random.Generator,
    shape: tuple[int, int] = (64, 64),
) -> np.ndarray:
    """High-res corridor perspective render with train-calibrated framing, clothing bands & edge CDF."""
    h, w = shape
    ss = 4  # 4x supersampling (256x256) for natural INTER_AREA anti-aliasing
    H, W = ss * h, ss * w

    # Row-wise symmetric horizontal scale curve matching real adolescent uniformed proportions.
    # Compensate for removal of E12's +1px blur-offset dilation on narrow head/leg bands.
    band_ratio = np.asarray(profile["band_ratio"], dtype=np.float64)
    dilate_comp = np.array([1.15, 1.02, 1.02, 1.02, 1.04, 1.15, 1.18, 1.22], dtype=np.float64)
    band_ratio = np.clip(band_ratio * dilate_comp, 0.85, 1.28)
    band_centers = (np.arange(8) + 0.5) * (H / 8.0)
    row_y = np.arange(H, dtype=np.float64)
    row_scale = np.interp(row_y, band_centers, band_ratio)
    # Mild per-subject clothing & body-width variation (symmetric left/right).
    width_var = float(np.clip(rng.normal(0.985, 0.055), 0.85, 1.14))
    torso_looseness = float(rng.uniform(0.96, 1.04))
    torso_mask = np.exp(-((row_y / H - 0.36) / 0.16) ** 4)
    row_scale = row_scale * width_var * (1.0 + (torso_looseness - 1.0) * torso_mask)

    # Precompute remap grid for symmetric horizontal band scaling around image center W/2.
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    cx = W / 2.0
    map_x = (cx + (gx - cx) / row_scale[:, None]).astype(np.float32)
    map_y = gy

    pad_pairs = profile["pad_pairs"]
    pad_probs = np.asarray(profile["pad_probs"], dtype=np.float64)
    pad_probs = pad_probs / pad_probs.sum()
    edge_q = np.asarray(profile["edge_quantiles"], dtype=np.float64)

    # Corridor camera trajectory: realistic azimuth offset + continuous gentle turn sweep.
    yaw_offset = float(np.clip(rng.normal(0.0, 12.0), -26.0, 26.0))
    yaw_drift = float(rng.uniform(-5.0, 5.0))
    n_frames = len(vertices)
    t_lin = np.linspace(-1.0, 1.0, n_frames)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edge_k = np.ones((3, 3), np.uint8)
    frames_out = []

    for base_view, sign in ((0.0, 1.0), (180.0, -1.0)):
        for fi, frame in enumerate(vertices):
            angle = base_view + yaw_offset + sign * yaw_drift * t_lin[fi]
            a = np.deg2rad(angle)
            local = frame - (frame.min(0) + frame.max(0)) / 2.0
            depth = distance - local[:, 0] * np.sin(a) - local[:, 2] * np.cos(a)
            xy = np.column_stack((local[:, 0] * np.cos(a) - local[:, 2] * np.sin(a), -local[:, 1]))
            xy /= depth[:, None]
            span = float(np.ptp(xy[:, 1]))
            if span <= 0 or not np.isfinite(xy).all():
                raise ValueError("Invalid projected mesh")

            # Draw at 4x supersampled resolution centered horizontally on wide canvas (2*W).
            xy -= (xy[:, 0].mean(), xy[:, 1].min())
            xy *= (H - 1) / span
            xy[:, 0] += W
            canvas = np.zeros((H, 2 * W), np.uint8)
            pts = np.rint(xy).astype(np.int32)
            tris = pts[faces]
            inside = (pts[:, 0] >= 0) & (pts[:, 0] < canvas.shape[1]) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
            canvas[pts[inside, 1], pts[inside, 0]] = 255
            large = (np.ptp(tris, axis=1) > 1).any(axis=1)
            for tri in tris[large]:
                cv2.fillConvexPoly(canvas, tri, 255)

            # Center horizontally by pixel mass median, crop to H x W.
            col_sum = canvas.sum(0)
            mass = int(col_sum.sum())
            if mass <= 0:
                raise ValueError("Empty silhouette")
            center = int(np.searchsorted(col_sum.cumsum(), mass / 2.0))
            left = int(np.clip(center - W // 2, 0, W))
            crop = canvas[:, left : left + W]

            # 1) Apply gentle symmetric uniform drape closing ONLY in torso/waist region (rows 20%-58%).
            draped = crop.copy()
            r0, r1 = int(0.20 * H), int(0.58 * H)
            draped[r0:r1] = cv2.morphologyEx(crop[r0:r1], cv2.MORPH_CLOSE, close_k)

            # 2) Symmetric row-wise adolescent/uniform proportion scaling about vertical midline.
            scaled = cv2.remap(draped, map_x, map_y, cv2.INTER_NEAREST, borderValue=0)

            # 3) Mild realistic segmentation boundary perturbation (at 2x/4x scale before downsampling).
            grad = cv2.morphologyEx(scaled, cv2.MORPH_GRADIENT, edge_k)
            jitter_mask = (grad > 0) & (rng.random(scaled.shape) < 0.04)
            scaled[jitter_mask] ^= 255

            # 4) Sample train-only empirical top/bottom padding and resize via INTER_AREA -> natural U-shaped edges.
            p_idx = int(rng.choice(len(pad_pairs), p=pad_probs))
            top_pad, bot_pad = pad_pairs[p_idx]
            target_h = max(h - top_pad - bot_pad, 58)
            # Keep aspect ratio consistent with vertical target_h.
            ys = np.where(scaled.sum(1) > 0)[0]
            if len(ys) == 0:
                raise ValueError("Empty scaled silhouette")
            tight = scaled[ys[0] : ys[-1] + 1, :]
            # Compute horizontally centered resize into (w, target_h).
            scale_y = target_h / tight.shape[0]
            new_w = max(1, int(round(tight.shape[1] * scale_y)))
            resized = cv2.resize(tight, (new_w, target_h), interpolation=cv2.INTER_AREA)

            out_f = np.zeros((h, w), dtype=np.uint8)
            if new_w >= w:
                off = (new_w - w) // 2
                out_f[top_pad : top_pad + target_h, :] = resized[:, off : off + w]
            else:
                off = (w - new_w) // 2
                out_f[top_pad : top_pad + target_h, off : off + new_w] = resized

            # 5) Match real Scoliosis1K anti-aliasing sharpness (gfrac ~ 0.020) by snapping
            # outer/inner anti-aliasing tails to 0/255, then monotonically mapping remaining
            # edge pixels (1..254) to the real train-only Scoliosis1K edge CDF.
            target_gfrac = float(profile.get("real_gray_fraction", 0.0202))
            aa_mask = (out_f > 0) & (out_f < 255)
            n_aa = int(aa_mask.sum())
            target_n_edge = max(4, int(round(target_gfrac * (h * 44))))
            if n_aa > 0:
                vals = out_f[aa_mask].astype(np.float64)
                if n_aa > target_n_edge:
                    # Keep the pixels closest to the 127.5 contour boundary as semi-transparent;
                    # snap pixels well below/above 127.5 to 0/255 cleanly.
                    dist = np.abs(vals - 127.5)
                    thresh = float(np.partition(dist, target_n_edge - 1)[target_n_edge - 1])
                    keep = dist <= thresh
                    snapped = np.where(vals < 127.5, 0, 255).astype(np.uint8)
                    keep_idx = np.flatnonzero(keep)
                    if len(keep_idx) > target_n_edge:
                        keep_idx = keep_idx[:target_n_edge]
                    k_vals = vals[keep_idx]
                    order = np.argsort(k_vals, kind="stable")
                    ranks = np.linspace(0.0, 255.0, len(k_vals))
                    mapped = np.interp(ranks, np.arange(256), edge_q)
                    matched = np.empty(len(k_vals), dtype=np.uint8)
                    matched[order] = np.clip(np.rint(mapped), 1, 254).astype(np.uint8)
                    snapped[keep_idx] = matched
                    out_f[aa_mask] = snapped
                elif n_aa >= 4:
                    order = np.argsort(vals, kind="stable")
                    ranks = np.linspace(0.0, 255.0, n_aa)
                    mapped = np.interp(ranks, np.arange(256), edge_q)
                    matched = np.empty(n_aa, dtype=np.uint8)
                    matched[order] = np.clip(np.rint(mapped), 1, 254).astype(np.uint8)
                    out_f[aa_mask] = matched

            frames_out.append(out_f)

    return np.stack(frames_out)


def render_clip(body, meta: dict, index: int, clips: list[Path], fit: tuple[np.ndarray, np.ndarray], profile: dict):
    """Render one paired E14 clip (E13 thorax mesh + train-calibrated imaging)."""
    # Replay E9/E12 RNG cleanly for exact paired betas, clip, mirror, target, distance.
    betas, _, _, rng = motion_for(meta, index, clips)
    # Sample calibrated corridor cadence on the exact same clip!
    cadence_rng = np.random.default_rng([1400, LABELS.index(meta["label"]), index])
    (motion, trans, start_cal), used_fps = _read_walk_cadence(Path(meta["clip"]), 45, cadence_rng, target_fps=19.5)

    p_scaled, angle, mix = retarget(fit[0], fit[1], meta["target"], meta["mirror"], True)
    v, j, gain, attempts, bio = fit_transfer_clean(body, betas, p_scaled, mode="E13")

    vertices = body.pose(v, j, motion, trans, chunk=8)
    seq = render_e14_silhouettes(vertices, body.faces, distance=meta["distance"], profile=profile, rng=cadence_rng)
    if seq.shape != (90, 64, 64) or not seq.any(axis=(1, 2)).all():
        raise ValueError("Malformed E14 clip")

    delta = np.abs(np.diff(seq.astype(float), axis=0))[np.arange(89) != 44]
    record = {k: meta[k] for k in ("label", "clip", "start", "distance", "mirror", "betas", "target", "curve")}
    record.update(
        projected_angle=float(angle),
        pose_mix=float(mix),
        rotation_gain=float(gain),
        face_flips=attempts,
        used_fps=float(used_fps),
        start_cal=int(start_cal),
        jitter=float(delta.mean()),
        axial_deg=float(np.degrees(np.abs(p_scaled[:, 4])).mean()),
        **bio,
    )
    return seq, record


def generate_all(limit: int | None = None, write_config: bool = True) -> dict:
    """Generate paired E14 sequences (537 clips) and E14.yaml matching E9/E12 protocol."""
    cv2.setNumThreads(1)
    profile = fit_train_profile()
    root, paths = train()
    clips = sorted(Path("data/amass").rglob("*.npz"))
    body = load_smplx(Path("data/smplx/SMPLX_NEUTRAL.npz"))
    fits = _load_fits()

    syn_items = [(sid, p) for sid, p in sorted(paths.items()) if sid.startswith("S_")]
    if limit is not None:
        syn_items = syn_items[:limit]

    records = []
    for idx, (sid, path) in enumerate(syn_items, 1):
        dest = OUT / "sil" / path.relative_to(root)
        info = OUT / f"{sid}.json"
        meta = json.loads((root.parent / f"{sid}.json").read_text())
        if not dest.exists() or not info.exists():
            seq, record = render_clip(body, meta, int(sid.split("_")[-1]), clips, fits[meta["curve"]], profile)
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(seq, protocol=4))
            tmp.replace(dest)
            info.write_text(json.dumps(record), encoding="utf-8")
        records.append(json.loads(info.read_text()))
        if idx % 50 == 0 or idx == len(syn_items):
            print(f"E14 rendered: {idx}/{len(syn_items)}", flush=True)

    if write_config and limit is None and len(records) == 537:
        prepared = Path("output/prepared")
        cfg = yaml.safe_load((prepared / "E9.yaml").read_text())
        split = json.loads(Path(cfg["data_cfg"]["dataset_partition"]).read_text())
        for sid in split["TRAIN_SET"] + split["TEST_SET"]:
            if not sid.startswith("S_"):
                (src,) = (root / sid).glob("*/*/*.pkl")
                dest = OUT / "sil" / src.relative_to(root)
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dest)
        cfg["data_cfg"]["dataset_root"] = (OUT / "sil").as_posix()
        for section in ("trainer_cfg", "evaluator_cfg"):
            cfg[section]["save_name"] = "E14_calibrated"
        (prepared / "E14.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print("Wrote output/prepared/E14.yaml", flush=True)

    return dict(n=len(records), profile=profile)


def evaluate_e14() -> dict:
    """Evaluate E14 on paired E16 folds (outline + GAP-01 11 feature families + held-out actor angle probe)."""
    cv2.setNumThreads(1)
    root, paths = train()
    e14_sil = OUT / "sil"
    folds_data = json.loads((V2_OUT / "E16_E12_outline.json").read_text())
    folds = folds_data["folds"]

    # Map every ID in the E16_E12 folds to (path, is_synthetic).
    rows = {}
    for sid, p in paths.items():
        if sid.startswith("S_"):
            rows[sid] = (e14_sil / p.relative_to(root), 1)
        else:
            rows[sid] = (p, 0)

    ids = sorted({i for f in folds for i in f["train"] + f["test"]})
    index = {i: j for j, i in enumerate(ids)}
    labels = np.array([rows[i][1] for i in ids])

    # 1) Full E16 outline source probe on exact same folds as E12.
    X_out = np.stack([outline_features(load(rows[i][0])) for i in ids])
    fold_bacc, fold_auc = [], []
    for fold in folds:
        a = [index[i] for i in fold["train"]]
        b = [index[i] for i in fold["test"]]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
        clf.fit(X_out[a], labels[a])
        prob = clf.predict_proba(X_out[b])[:, 1]
        fold_bacc.append(float(balanced_accuracy_score(labels[b], prob >= 0.5)))
        fold_auc.append(float(roc_auc_score(labels[b], prob)))

    # 2) GAP-01 11 feature families on exact same folds as E12.
    gap_feats = [gap_describe(load(rows[i][0])) for i in ids]
    groups = {k: [k] for k in gap_feats[0]}
    groups["binary_outline"] = ["area", "width", "height", "boundary", "bands"]
    gap_rows = []
    for key, cols in groups.items():
        xg = np.stack([np.concatenate([f[c] for c in cols]) for f in gap_feats])
        scores = []
        held = []
        for fold in folds:
            a = [index[i] for i in fold["train"]]
            b = [index[i] for i in fold["test"]]
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
            clf.fit(xg[a], labels[a])
            prob = clf.predict_proba(xg[b])[:, 1]
            scores.append([balanced_accuracy_score(labels[b], prob >= 0.5), roc_auc_score(labels[b], prob)])
            held.extend(b)
        mean = np.mean(scores, axis=0)
        abs_diff = np.abs(xg[held][labels[held] == 0].mean(0) - xg[held][labels[held] == 1].mean(0))
        col = int(np.argmax(abs_diff)) if key == "gray_hist" else 0
        gap_rows.append(
            dict(
                method="E14",
                feature=key,
                n=len(held),
                balanced_accuracy=float(mean[0]),
                sd=float(np.std(scores, axis=0, ddof=1)[0]),
                auc=float(mean[1]),
                descriptor_index=col,
                real_mean=float(xg[held][labels[held] == 0, col].mean()),
                synthetic_mean=float(xg[held][labels[held] == 1, col].mean()),
            )
        )

    # 3) Held-out AMASS actor 3-class angle probe (outline features) on all 537 E14 clips.
    syn_ids = sorted(sid for sid in paths if sid.startswith("S_"))
    syn_meta = {sid: json.loads((OUT / f"{sid}.json").read_text()) for sid in syn_ids}
    X_ang = np.stack([outline_features(load(rows[sid][0])) for sid in syn_ids])
    y_ang = np.array([LABELS.index(syn_meta[sid]["label"]) for sid in syn_ids])
    actors = np.array([Path(syn_meta[sid]["clip"]).stem.split("_")[0] for sid in syn_ids])
    curves = np.array([syn_meta[sid]["curve"] for sid in syn_ids])

    preds = np.empty_like(y_ang)
    actor_baccs = []
    for actor in sorted(set(actors)):
        te = actors == actor
        te_curves = set(curves[te])
        tr = (~te) & (~np.isin(curves, list(te_curves)))
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        )
        clf.fit(X_ang[tr], y_ang[tr])
        preds[te] = clf.predict(X_ang[te])
        actor_baccs.append(float(balanced_accuracy_score(y_ang[te], preds[te])))

    angle_res = dict(
        n=len(syn_ids),
        actors=len(set(actors)),
        balanced_accuracy=float(balanced_accuracy_score(y_ang, preds)),
        actor_mean=float(np.mean(actor_baccs)),
        actor_sd=float(np.std(actor_baccs, ddof=1)),
        macro_f1=float(f1_score(y_ang, preds, average="macro")),
    )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "gap_E14.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gap_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(gap_rows)

    summary = dict(
        e16_outline=dict(
            n=sum(len(f["test"]) for f in folds),
            balanced_accuracy=float(np.mean(fold_bacc)),
            sd=float(np.std(fold_bacc, ddof=1)),
            auc=float(np.mean(fold_auc)),
            fold_bacc=fold_bacc,
        ),
        angle_outline=angle_res,
        gap_features=gap_rows,
    )
    (OUT / "e14_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"E14 E16 outline: bacc={summary['e16_outline']['balanced_accuracy']:.4f} "
        f"auc={summary['e16_outline']['auc']:.4f} | "
        f"angle outline bacc={angle_res['balanced_accuracy']:.4f} macro_f1={angle_res['macro_f1']:.4f}",
        flush=True,
    )
    for r in gap_rows:
        print(
            f"  GAP {r['feature']:16s}: bacc={r['balanced_accuracy']:.4f} auc={r['auc']:.4f} "
            f"(real={r['real_mean']:.4f} vs E14={r['synthetic_mean']:.4f})"
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.generate:
        generate_all(limit=args.limit)
    if args.eval:
        evaluate_e14()
    if not args.generate and not args.eval:
        generate_all(limit=args.limit)
        if args.limit is None:
            evaluate_e14()
