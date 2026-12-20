"""Prepare the E17 downstream curve control (HYB02_SINE) matching HYB02 1-to-1.

Uses the exact same 537 synthetic IDs, class labels, target Cobb angles, mirror flags,
C/S curve types, axial-twist amplitudes, matched eligible real negative TRAIN_SET clips,
and E13 biomechanical projection (project_e13_gait) as HYB02, replacing ONLY the real
clinical AASCE spine curves with matched idealized sinusoidal curves.
"""
from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from synthgait.curves import load_aasce, sine_curve
from .e13_thorax import _load_fits
from .e14_hybrid_v2 import project_e13_gait
from .e17_curves import _curve_kind
from .generate import retarget
from .source import load, train
from .warp import POSE, tracks

HYB02_DIR = Path("output/v2/HYB02")
OUT = Path("output/v2/HYB02_SINE")


def _sine_params_like(real_params: np.ndarray, kind: str, target_cobb: float, mirror: bool) -> np.ndarray:
    """Build 17-vertebra T1->L5 pose params from a matched C/S sine curve with matched Cobb & peak |ry|."""
    c = sine_curve(kind).scaled_to_cobb(target_cobb)
    if mirror:
        c = c.mirrored()
    t17 = np.linspace(1.0, 0.0, 17)  # T1 (1.0) -> L5 (0.0), matching fit_library & retarget order
    d17 = np.interp(t17, c.t, c.d)
    slope17 = np.interp(t17, c.t, c.slope)
    span = float(np.ptp(slope17))
    if span > 1e-8:
        slope17 = slope17 * (np.deg2rad(target_cobb) / span)
    # Match axial twist peak magnitude to the paired real fit so only curve morphology differs.
    real_ry_peak = float(np.max(np.abs(real_params[:, 4])))
    d_peak = max(float(np.max(np.abs(d17))), 1e-8)
    ry17 = (d17 / d_peak) * real_ry_peak

    p = np.zeros((17, 6), dtype=np.float64)
    p[:, 0] = d17
    p[:, 1] = t17
    p[:, 4] = ry17
    p[:, 5] = slope17
    # Align coronal tilt sign with real_params so shoulder tilt direction matches mirror convention.
    if float(np.dot(p[:, 0], real_params[:, 0])) < 0:
        p[:, [0, 4, 5]] *= -1.0
    return p


def main():
    cv2.setNumThreads(1)
    root, paths = train()
    fits = _load_fits()
    curves_by_name = {c.name: c for c in load_aasce(Path("data/AASCE"))}
    prepared = Path("output/prepared")
    cfg = yaml.safe_load((prepared / "HYB02.yaml").read_text(encoding="utf-8"))
    split = json.loads(Path(cfg["data_cfg"]["dataset_partition"]).read_text(encoding="utf-8"))
    train_set = set(split["TRAIN_SET"])
    test_set = set(split["TEST_SET"])

    syn_items = [(sid, p) for sid, p in sorted(paths.items()) if sid.startswith("S_")]
    if len(syn_items) != 537:
        raise ValueError(f"Expected 537 synthetic items, got {len(syn_items)}")

    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, (sid, path) in enumerate(syn_items, 1):
        hyb_meta = json.loads((HYB02_DIR / f"{sid}.json").read_text(encoding="utf-8"))
        src_sid = hyb_meta["source_negative"]
        if src_sid in test_set or src_sid not in train_set:
            raise ValueError(f"Source leak detected: {src_sid}")
        dest = OUT / "sil" / path.relative_to(root)
        info = OUT / f"{sid}.json"
        if not dest.exists() or not info.exists():
            src_path = paths[src_sid]
            if src_path.parent.parent.name != "negative":
                raise ValueError(f"Expected negative train clip, got {src_sid}")
            seq = load(src_path)
            track = tracks(seq, load(POSE / src_path.relative_to(root)))
            real_params, angle, mix = retarget(
                *fits[hyb_meta["curve"]], hyb_meta["target"], hyb_meta["mirror"], True
            )
            kind = _curve_kind(curves_by_name[hyb_meta["curve"]])
            sine_params = _sine_params_like(real_params, kind, float(hyb_meta["target"]), bool(hyb_meta["mirror"]))
            out_seq, peaks = project_e13_gait(seq, track, sine_params)
            if not np.all(out_seq.any(axis=(1, 2))) or not np.isfinite(peaks).all():
                raise ValueError(f"Invalid HYB02_SINE output for {sid}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(out_seq, protocol=4))
            tmp.replace(dest)
            rec = dict(hyb_meta)
            rec.update(
                curve_family="matched_sine",
                curve_kind=kind,
                max_shift_px=float(peaks.max()),
                median_shift_px=float(np.median(peaks)),
                n_frames=int(len(out_seq)),
            )
            info.write_text(json.dumps(rec), encoding="utf-8")
        records.append(json.loads(info.read_text(encoding="utf-8")))
        if idx % 50 == 0 or idx == len(syn_items):
            print(f"HYB02_SINE prepared: {idx}/{len(syn_items)}", flush=True)

    for sid in split["TRAIN_SET"] + split["TEST_SET"]:
        if not sid.startswith("S_"):
            (src,) = (root / sid).glob("*/*/*.pkl")
            dst = OUT / "sil" / src.relative_to(root)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)

    cfg["data_cfg"]["dataset_root"] = (OUT / "sil").as_posix()
    for section in ("trainer_cfg", "evaluator_cfg"):
        cfg[section]["save_name"] = "HYB02_sine"
    (prepared / "HYB02_SINE.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    summary = dict(
        n=len(records),
        unique_real_sources=len({r["source_negative"] for r in records}),
        mean_max_shift_px={
            lab: float(np.mean([r["max_shift_px"] for r in records if r["label"] == lab]))
            for lab in ("negative", "neutral", "positive")
        },
        test_leaks=0,
    )
    (OUT / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("HYB02_SINE ready:", json.dumps(summary))


if __name__ == "__main__":
    main()
