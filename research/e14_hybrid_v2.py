"""HYB-02 (V2.3): E13 biomechanical 3D-guided real-gait silhouette synthesis.

Builds on HYB-01 and E13 diagnostics:
- HYB-01 reduced E16 source identifiability from 100% (E12) to 58.15% (outline) /
  68.70% (frozen E1), but its median pixel displacement was only 0.49 px (neutral)
  and 1.48 px (positive), leaving 3-class angle probe at 30.71% (near 33.3% chance).
- HYB-02 projects the full E13 biomechanical trunk shift, shoulder-girdle elevation
  asymmetry, waist-triangle shift, and thoracic axial rib-cage contour onto the exact
  same 267 train-only real negative gait tracks while preserving native grayscale
  distribution, framing, cadence, and limbs.
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import cv2
import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .e13_thorax import _load_fits
from .gap import describe as gap_describe
from .generate import retarget
from .hybrid import paired_rows
from .source import LABELS, OUT as V2_OUT, SEED, features as outline_features, frames, load, train
from .warp import DEST, POSE, tracks

sys.path.insert(0, str(Path("third_party/OpenGait/opengait").resolve()))
from modeling.models.sconet import ScoNet

OUT = DEST / "hybrid_v2"


def project_e13_gait(seq: np.ndarray, track: np.ndarray, params: np.ndarray, gain: float = 1.65):
    """Project E13 3D spinal displacement, shoulder tilt & rib-cage twist onto a real gait clip.

    When params is straight (zero bend/rotation), dx=dy=0 everywhere so output == seq identically.
    """
    p = np.asarray(params, dtype=np.float64)[::-1]  # L5 (t=0) -> T1 (t=1)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p[:, :3], axis=0), axis=1))]
    arc /= max(float(arc[-1]), 1e-8)

    # Retain full lateral profile relative to pelvis (p[0]) rather than subtracting upper-trunk offset,
    # while gently tapering neck/head above t=1 so head stays naturally aligned.
    d_chord = p[:, :3] - ((1.0 - arc[:, None]) * p[0, :3] + arc[:, None] * p[-1, :3])
    # Upper-thoracic net tilt drives shoulder-girdle elevation asymmetry (E13 coupling).
    sh_roll = float(np.mean(p[11:16, 5]))  # T2-T6 coronal tilt (rad)
    sh_shift_x = float(np.mean(d_chord[11:16, 0]))
    sh_shift_z = float(np.mean(d_chord[11:16, 2]))

    y, x = np.mgrid[:64, :64].astype(np.float32)
    out = np.empty_like(seq)
    peaks = []

    for i, (sx, hx, sy, hy, view, width) in enumerate(track):
        length = max(float(hy - sy), 6.0)
        t = (hy - y) / length
        u = np.clip(t, 0.0, 1.0)
        lateral = x - (hx + (sx - hx) * u)

        c = float(np.clip(view, -1.0, 1.0))
        s = float(np.sqrt(max(0.0, 1.0 - c * c)))

        # Smooth anatomical envelopes (torso + shoulder bar + thoracic rib cage).
        lat_env = np.exp(-((lateral / max(6.5, 0.85 * float(width))) ** 4))
        torso_v = np.exp(-(((t - 0.52) / 0.56) ** 6))
        shoulder_v = np.exp(-(((t - 0.92) / 0.24) ** 4))
        chest_v = np.exp(-(((t - 0.66) / 0.28) ** 4))
        # Keep legs/feet (t < 0.0) and top of head (t > 1.25) strictly zero.
        bounds_v = np.clip(t / 0.12, 0.0, 1.0) * np.clip((1.28 - t) / 0.22, 0.0, 1.0)
        mask = lat_env * bounds_v

        def interp(v):
            return np.interp(u[:, 0], arc, v)[:, None]

        # 1) Coronal + sagittal spinal lateral shift projected by view cosine/sine.
        shift_body = gain * length * interp(c * d_chord[:, 0] - s * d_chord[:, 2]) * torso_v
        # 2) Shoulder-girdle lateral offset + rigid bar vertical tilt (one shoulder up, one down).
        shift_sh = gain * 0.65 * length * (c * sh_shift_x - s * sh_shift_z) * shoulder_v
        roll_local = interp(c * p[:, 5] + s * p[:, 3])
        dy_body = -gain * np.sin(roll_local) * lateral * torso_v * (0.45 + 0.55 * chest_v)
        dy_sh = -gain * 0.90 * np.sin(c * sh_roll) * lateral * shoulder_v

        # 3) Thoracic axial rotation -> elliptical rib-cage cross-section contour modulation.
        twist = gain * interp(p[:, 4])
        a = float(np.arccos(c))
        proj_w = np.sqrt(1.0 - 0.51 * np.sin(a + twist) ** 2) / max(float(np.sqrt(1.0 - 0.51 * s * s)), 0.3)
        dx_rib = (proj_w - 1.0) * lateral * chest_v

        dx = (shift_body + shift_sh + dx_rib) * mask
        dy = (dy_body + dy_sh) * mask

        peaks.append(float(np.hypot(dx, dy).max()))
        if peaks[-1] < 1e-7:
            out[i] = seq[i]
            continue

        dest = cv2.remap(
            seq[i],
            (x - dx).astype(np.float32),
            (y - dy).astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        # Preserve native pixel intensity histogram on changed pixels (zero edge-histogram shortcut).
        changed = dest != seq[i]
        if np.any(changed):
            vals = dest[changed]
            vals[vals.argsort(kind="stable")] = np.sort(seq[i][changed])
            dest[changed] = vals
        out[i] = dest

    return out, np.array(peaks)


def generate_hyb02() -> list[dict]:
    cv2.setNumThreads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    root, paths = train()
    fits = _load_fits()
    rows = []
    for m, mirror in paired_rows():
        src = paths[m["source"]]
        seq = load(src)
        track = tracks(seq, load(POSE / src.relative_to(root)))
        params, angle, mix = retarget(*fits[m["curve"]], m["angle"], mirror, True)
        dest = OUT / f"{m['id']}.pkl"
        info = dest.with_suffix(".json")
        if not dest.exists() or not info.exists():
            out, peaks = project_e13_gait(seq, track, params)
            if not np.all(out.any(axis=(1, 2))) or not np.isfinite(peaks).all():
                raise ValueError(f"Invalid HYB-02 frame for {m['id']}")
            row = dict(
                id=m["id"],
                label=m["label"],
                mirror=mirror,
                mix=float(mix),
                angle=float(angle),
                max_shift=float(peaks.max()),
                median_shift=float(np.median(peaks)),
                p95_step=float(np.quantile(np.abs(np.diff(peaks)), 0.95)),
                mae=float(np.abs(out.astype(float) - seq).mean()),
            )
            dest.write_bytes(pickle.dumps(out, protocol=4))
            info.write_text(json.dumps(row), encoding="utf-8")
        rows.append(json.loads(info.read_text()))
        if len(rows) % 50 == 0 or len(rows) == 267:
            print(f"HYB-02 generated: {len(rows)}/267", flush=True)
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


@torch.inference_mode()
def evaluate_hyb02() -> dict:
    """Evaluate HYB-02 on exact HYB-01/E10 folds: GAP-01, E16 (outline & frozen E1), and 3-class signal."""
    cv2.setNumThreads(1)
    torch.set_num_threads(2)

    # 1) Reuse exact folds from E16_hybrid_outline.json!
    folds_data = json.loads((V2_OUT / "E16_hybrid_outline.json").read_text())
    folds = folds_data["folds"]
    root, paths = train()

    # Map ID -> (path, is_synthetic)
    meta_list = json.loads((DEST / "manifest.json").read_text())
    hyb_ids = {m["id"]: OUT / f"{m['id']}.pkl" for m in meta_list}
    rows = {}
    for sid, p in paths.items():
        if not sid.startswith("S_"):
            rows[sid] = (p, 0)
    for hid, p in hyb_ids.items():
        rows[hid] = (p, 1)

    ids = sorted({i for f in folds for i in f["train"] + f["test"]})
    idx = {sid: j for j, sid in enumerate(ids)}
    y_src = np.array([rows[sid][1] for sid in ids])

    # Outline E16 source probe
    X_out = np.stack([outline_features(load(rows[sid][0])) for sid in ids])
    out_bacc, out_auc = [], []
    for fold in folds:
        a = [idx[i] for i in fold["train"]]
        b = [idx[i] for i in fold["test"]]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
        clf.fit(X_out[a], y_src[a])
        prob = clf.predict_proba(X_out[b])[:, 1]
        out_bacc.append(float(balanced_accuracy_score(y_src[b], prob >= 0.5)))
        out_auc.append(float(roc_auc_score(y_src[b], prob)))

    # GAP-01 11 feature families
    gap_feats = [gap_describe(load(rows[sid][0])) for sid in ids]
    groups = {k: [k] for k in gap_feats[0]}
    groups["binary_outline"] = ["area", "width", "height", "boundary", "bands"]
    gap_rows = []
    for key, cols in groups.items():
        xg = np.stack([np.concatenate([f[c] for c in cols]) for f in gap_feats])
        scores, held = [], []
        for fold in folds:
            a = [idx[i] for i in fold["train"]]
            b = [idx[i] for i in fold["test"]]
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
            clf.fit(xg[a], y_src[a])
            prob = clf.predict_proba(xg[b])[:, 1]
            scores.append([balanced_accuracy_score(y_src[b], prob >= 0.5), roc_auc_score(y_src[b], prob)])
            held.extend(b)
        mean = np.mean(scores, axis=0)
        gap_rows.append(
            dict(
                method="HYB-02",
                feature=key,
                n=len(held),
                balanced_accuracy=float(mean[0]),
                sd=float(np.std(scores, axis=0, ddof=1)[0]),
                auc=float(mean[1]),
            )
        )

    # Frozen E1 extraction (reuse cached real embeddings from hybrid_sconet.npy!)
    cfg = yaml.safe_load(Path("output/prepared/E1.yaml").read_text())
    ck = Path("output/Scoliosis1K/ScoNet/E1_real_118_seed0/checkpoints/E1_real_118_seed0-20000.pt")
    model = ScoNet.__new__(ScoNet)
    torch.nn.Module.__init__(model)
    model.build_network(cfg["model_cfg"])
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["model"], strict=True)
    model.eval()

    hyb1_ids = json.loads((V2_OUT / "hybrid_ids.json").read_text())
    hyb1_emb = np.load(V2_OUT / "hybrid_sconet.npy")
    emb_map = {sid: hyb1_emb[i] for i, sid in enumerate(hyb1_ids) if sid not in hyb_ids}

    todo = sorted(hyb_ids.items())
    for i in range(0, len(todo), 4):
        batch = todo[i : i + 4]
        x = torch.from_numpy(np.stack([frames(load(p)) for _, p in batch])).float() / 255.0
        z = model.Backbone(x[:, None]).amax(dim=2)
        feats = model.FCs(model.HPP(z)).mean(-1).numpy()
        for (sid, _), vec in zip(batch, feats):
            emb_map[sid] = vec

    X_f = np.stack([emb_map[sid] for sid in ids])
    f_bacc, f_auc = [], []
    for fold in folds:
        a = [idx[i] for i in fold["train"]]
        b = [idx[i] for i in fold["test"]]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
        clf.fit(X_f[a], y_src[a])
        prob = clf.predict_proba(X_f[b])[:, 1]
        f_bacc.append(float(balanced_accuracy_score(y_src[b], prob >= 0.5)))
        f_auc.append(float(roc_auc_score(y_src[b], prob)))

    # 3-class signal probe on all 267 HYB-02 clips using StratifiedKFold(5, SEED) matching research/signal.py!
    from sklearn.model_selection import StratifiedKFold

    all_hids = [m["id"] for m in meta_list]
    y_cls = np.array([LABELS.index(m["label"]) for m in meta_list])
    X_sig_out = np.stack([outline_features(load(hyb_ids[h])) for h in all_hids])
    X_sig_frz = np.stack([emb_map[h] for h in all_hids])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    def probe3(X_in):
        preds = np.empty_like(y_cls)
        for tr, te in skf.split(X_in, y_cls):
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
            clf.fit(X_in[tr], y_cls[tr])
            preds[te] = clf.predict(X_in[te])
        return dict(
            balanced_accuracy=float(balanced_accuracy_score(y_cls, preds)),
            macro_f1=float(f1_score(y_cls, preds, average="macro")),
        )

    sig_out = probe3(X_sig_out)
    sig_frz = probe3(X_sig_frz)

    # Displacement stats by class
    m_rows = json.loads((OUT / "metrics.json").read_text())
    disp = {}
    for lab in LABELS:
        vals = [r["max_shift"] for r in m_rows if r["label"] == lab]
        disp[lab] = dict(median_max_shift_px=float(np.median(vals)), mean_max_shift_px=float(np.mean(vals)))

    summary = dict(
        n=267,
        displacement=disp,
        e16_outline=dict(balanced_accuracy=float(np.mean(out_bacc)), auc=float(np.mean(out_auc))),
        e16_frozen_e1=dict(balanced_accuracy=float(np.mean(f_bacc)), auc=float(np.mean(f_auc))),
        signal_outline=sig_out,
        signal_frozen_e1=sig_frz,
        gap_features=gap_rows,
    )
    with (OUT / "gap_hyb02.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(gap_rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(gap_rows)
    (OUT / "hyb02_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "gap_features"}, indent=2))
    return summary


if __name__ == "__main__":
    generate_hyb02()
    evaluate_hyb02()
