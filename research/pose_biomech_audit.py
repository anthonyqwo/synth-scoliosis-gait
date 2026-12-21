"""CPU 5-Gate Biomechanical Audit for Pose HYB-AASCE (strictly TRAIN_SET only!).

Tests all 5 quality/source/signal gates requested before launching GPU training:
1. Bone-length consistency (<0.5% relative error across all 12 rigid limb/pelvis/head bones).
2. Joint-angle & anatomical plausibility (shoulder tilt, pelvic tilt, zero limb flips).
3. Temporal continuity (p95 frame-to-frame acceleration/jerk change <5%).
4. Source identifiability (5-fold CV on bone-length, velocity, and 24-dim PAV features).
5. Disease signal separability (3-class PAV linear separability on synthetic neg/neu/pos
   compared against real TRAIN_SET PAV signal).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .e13_thorax import _load_fits
from .generate import retarget
from .pose_biomech import (
    L_HIP,
    L_SH,
    R_HIP,
    R_SH,
    RIGID_BONES,
    compute_raw_pav,
    fit_pav_scaler,
    normalize_pose_128,
    project_e13_pose,
    render_skeleton_map,
    transform_pav,
)
from .source import load, train
from .warp import DEST, POSE, tracks

HYB02_DIR = Path("output/v2/HYB02")
OUT = Path("output/v2/pose_audit")


def _bone_rel_errors(orig: np.ndarray, defm: np.ndarray) -> dict[str, float]:
    errs = {}
    for a, b in RIGID_BONES:
        d0 = np.linalg.norm(orig[:, a, :2] - orig[:, b, :2], axis=1)
        d1 = np.linalg.norm(defm[:, a, :2] - defm[:, b, :2], axis=1)
        valid = d0 > 2.0
        rel = np.abs(d1[valid] - d0[valid]) / d0[valid] if valid.any() else np.array([0.0])
        errs[f"{a}-{b}"] = float(np.percentile(rel, 95) * 100.0)
    return errs


def _temporal_jerk_ratio(orig: np.ndarray, defm: np.ndarray) -> float:
    n0 = normalize_pose_128(orig)[:, :, :2]
    n1 = normalize_pose_128(defm)[:, :, :2]
    acc0 = np.linalg.norm(np.diff(n0, n=2, axis=0), axis=-1)
    acc1 = np.linalg.norm(np.diff(n1, n=2, axis=0), axis=-1)
    base = float(np.percentile(acc0, 95))
    new = float(np.percentile(acc1, 95))
    return float((new - base) / max(base, 1e-6) * 100.0)


def _bone_and_vel_features(pose: np.ndarray) -> np.ndarray:
    n = normalize_pose_128(pose)[:, :, :2]
    feats = []
    for a, b in RIGID_BONES:
        d = np.linalg.norm(n[:, a, :] - n[:, b, :], axis=1)
        feats.extend([float(np.median(d)), float(np.std(d))])
    vel = np.linalg.norm(np.diff(n, axis=0), axis=-1)
    feats.extend([float(np.mean(vel)), float(np.percentile(vel, 95))])
    return np.asarray(feats, dtype=np.float64)


def _cv_bacc(X: np.ndarray, y: np.ndarray, seed: int = 42) -> tuple[float, float]:
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    preds = np.empty_like(y)
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    for tr, va in skf.split(X, y):
        clf.fit(X[tr], y[tr])
        preds[va] = clf.predict(X[va])
    return float(balanced_accuracy_score(y, preds)), float(f1_score(y, preds, average="macro"))


def audit_gain(gain_shift: float, gain_roll: float, n_limit: int = 240):
    root, paths = train()
    fits = _load_fits()
    split = json.loads(Path("third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json").read_text())
    train_real_sids = list(split["TRAIN_SET"])

    # Load real train poses (strictly TRAIN_SET only!)
    real_pavs, real_bv, real_labels = [], [], []
    real_neg_pavs, real_neg_bv = [], []
    for sid in train_real_sids:
        p = next((POSE / sid).glob("*/*/*.pkl"))
        arr = load(p)
        pav = compute_raw_pav(arr)
        bv = _bone_and_vel_features(arr)
        lab = p.parent.parent.name
        real_pavs.append(pav)
        real_bv.append(bv)
        real_labels.append(lab)
        if lab == "negative":
            real_neg_pavs.append(pav)
            real_neg_bv.append(bv)

    lo, span = fit_pav_scaler(real_pavs)
    real_pav_scaled = np.array([transform_pav(v, lo, span).ravel() for v in real_pavs])
    real_labels = np.array(real_labels)
    real_bacc, real_f1 = _cv_bacc(real_pav_scaled, real_labels)

    # Generate balanced sample of Pose HYB-AASCE from HYB02 metadata (strictly eligible train negatives)
    syn_sids = sorted(sid for sid in paths if sid.startswith("S_"))
    by_cls = {"negative": [], "neutral": [], "positive": []}
    for sid in syn_sids:
        m = json.loads((HYB02_DIR / f"{sid}.json").read_text())
        by_cls[m["label"]].append((sid, m))
    per_cls = min(n_limit // 3, min(len(v) for v in by_cls.values()))
    chosen = by_cls["negative"][:per_cls] + by_cls["neutral"][:per_cls] + by_cls["positive"][:per_cls]

    syn_pavs, syn_bv, syn_labels = [], [], []
    bone_err_max = {f"{a}-{b}": 0.0 for a, b in RIGID_BONES}
    jerk_deltas = []
    sh_tilts = {"negative": [], "neutral": [], "positive": []}
    pel_tilts = {"negative": [], "neutral": [], "positive": []}

    for sid, meta in chosen:
        src_sid = meta["source_negative"]
        sil_p = paths[src_sid]
        pose_p = POSE / sil_p.relative_to(root)
        seq = load(sil_p)
        pose = load(pose_p)
        tr = tracks(seq, pose)
        params, _, _ = retarget(*fits[meta["curve"]], meta["target"], meta["mirror"], True)
        defm, diag = project_e13_pose(pose, tr, params, gain_shift=gain_shift, gain_roll=gain_roll)

        errs = _bone_rel_errors(pose, defm)
        for k, v in errs.items():
            bone_err_max[k] = max(bone_err_max[k], v)
        jerk_deltas.append(_temporal_jerk_ratio(pose, defm))
        sh_tilts[meta["label"]].append(diag["mean_sh_tilt_deg"])
        pel_tilts[meta["label"]].append(diag["mean_pelvis_tilt_deg"])

        syn_pavs.append(compute_raw_pav(defm))
        syn_bv.append(_bone_and_vel_features(defm))
        syn_labels.append(meta["label"])

    syn_pav_scaled = np.array([transform_pav(v, lo, span).ravel() for v in syn_pavs])
    syn_bv = np.asarray(syn_bv)
    syn_labels = np.array(syn_labels)

    # Gate 5: 3-class PAV separability on synthetic
    syn_3cls_bacc, syn_3cls_f1 = _cv_bacc(syn_pav_scaled, syn_labels)

    # Gate 4: Source identifiability (Real vs Syn) on bone+vel AND on full 24-dim PAV
    n_cmp = len(syn_pav_scaled)
    rng = np.random.default_rng(42)
    idx_r = rng.choice(len(real_pav_scaled), size=n_cmp, replace=False)
    X_src_bv = np.vstack([np.asarray(real_bv)[idx_r], syn_bv])
    X_src_pav = np.vstack([real_pav_scaled[idx_r], syn_pav_scaled])
    y_src = np.array([0] * n_cmp + [1] * n_cmp)
    src_bv_bacc, _ = _cv_bacc(X_src_bv, y_src)
    src_pav_bacc, _ = _cv_bacc(X_src_pav, y_src)

    # Also compare shoulder L_VD (pair index 2, metric 0) between real positive & syn positive
    real_pos_sh_vd = float(np.mean([v[2, 0] for v, l in zip(real_pavs, real_labels) if l == "positive"]))
    real_neg_sh_vd = float(np.mean([v[2, 0] for v, l in zip(real_pavs, real_labels) if l == "negative"]))
    syn_pos_sh_vd = float(np.mean([v[2, 0] for v, l in zip(syn_pavs, syn_labels) if l == "positive"]))
    syn_neg_sh_vd = float(np.mean([v[2, 0] for v, l in zip(syn_pavs, syn_labels) if l == "negative"]))

    # Quick smoke test of Skeleton Map rendering on 1 deformed pose
    smap = render_skeleton_map(defm[:10])
    assert smap.shape == (10, 2, 64, 64) and smap.dtype == np.uint8 and smap.max() > 100

    return dict(
        gain_shift=gain_shift,
        gain_roll=gain_roll,
        n_syn_audited=n_cmp,
        max_rigid_bone_p95_err_pct=round(float(max(bone_err_max.values())), 4),
        bone_errors_pct={k: round(v, 4) for k, v in bone_err_max.items()},
        temporal_jerk_delta_p95_pct=round(float(np.percentile(jerk_deltas, 95)), 3),
        mean_shoulder_tilt_deg={k: round(float(np.mean(v)), 2) for k, v in sh_tilts.items()},
        mean_pelvis_tilt_deg={k: round(float(np.mean(v)), 2) for k, v in pel_tilts.items()},
        source_ident_bone_vel_bacc_pct=round(src_bv_bacc * 100.0, 2),
        source_ident_pav_bacc_pct=round(src_pav_bacc * 100.0, 2),
        real_train_pav_3cls_bacc_pct=round(real_bacc * 100.0, 2),
        real_train_pav_3cls_f1_pct=round(real_f1 * 100.0, 2),
        syn_pav_3cls_bacc_pct=round(syn_3cls_bacc * 100.0, 2),
        syn_pav_3cls_f1_pct=round(syn_3cls_f1 * 100.0, 2),
        shoulder_vd_128px=dict(
            real_neg=round(real_neg_sh_vd, 3),
            real_pos=round(real_pos_sh_vd, 3),
            syn_neg=round(syn_neg_sh_vd, 3),
            syn_pos=round(syn_pos_sh_vd, 3),
        ),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Train-only sweep over candidate biomechanical gain operating points (0.45, 0.38 locked)
    results = []
    for gs, gr in ((0.40, 0.34), (0.45, 0.38), (0.55, 0.48), (0.72, 0.62)):
        res = audit_gain(gs, gr, n_limit=240)
        results.append(res)
        print(
            f"gain=({gs:.2f},{gr:.2f}) | max_bone_err={res['max_rigid_bone_p95_err_pct']:.4f}% | "
            f"jerk_p95={res['temporal_jerk_delta_p95_pct']:+.2f}% | "
            f"src_bv={res['source_ident_bone_vel_bacc_pct']:.1f}% | "
            f"src_pav={res['source_ident_pav_bacc_pct']:.1f}% | "
            f"syn_3cls={res['syn_pav_3cls_bacc_pct']:.1f}% | "
            f"sh_tilt_pos={res['mean_shoulder_tilt_deg']['positive']:.2f}deg | "
            f"sh_vd(real_pos={res['shoulder_vd_128px']['real_pos']:.2f}, syn_pos={res['shoulder_vd_128px']['syn_pos']:.2f})",
            flush=True,
        )
    (OUT / "pose_biomech_audit.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
