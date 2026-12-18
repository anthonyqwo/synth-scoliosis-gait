"""Prepare the full 537-clip HYB-02 downstream dataset matching the E9/E12 protocol.

Uses ONLY eligible real negative sequences from official 118 TRAIN_SET (output/v2/E10/alignment.json),
replays the exact 537 paired AASCE curves, target angles, and mirror flags from E9/E12,
applies E13-coupled 3D-guided real-gait projection (project_e13_gait), and writes
output/prepared/HYB02.yaml matching E9/E12 batch (8x4), frames (30), iterations (20,000),
and source-balanced sampler (synthetic_ids=1).
"""
from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from .e13_thorax import _load_fits
from .e14_hybrid_v2 import project_e13_gait
from .generate import retarget
from .source import SEED, load, train
from .warp import DEST, POSE, tracks

OUT = Path("output/v2/HYB02")


def main():
    cv2.setNumThreads(1)
    root, paths = train()
    fits = _load_fits()
    eligible = sorted(
        sid for sid, r in json.loads((DEST / "alignment.json").read_text()).items() if r["eligible"]
    )
    if len(eligible) < 400:
        raise ValueError(f"Expected >= 400 eligible negative train clips, got {len(eligible)}")

    rng = np.random.default_rng(SEED + 202)
    # Assign eligible negative train clips without reuse for the first len(eligible) clips,
    # then draw distinct remaining clips for the final 537 - len(eligible) clips.
    syn_items = [(sid, p) for sid, p in sorted(paths.items()) if sid.startswith("S_")]
    if len(syn_items) != 537:
        raise ValueError(f"Expected 537 synthetic items, got {len(syn_items)}")

    order = list(rng.permutation(eligible))
    extra = list(rng.permutation(eligible)[: len(syn_items) - len(eligible)])
    sources = order + extra

    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for idx, ((sid, path), src_sid) in enumerate(zip(syn_items, sources), 1):
        dest = OUT / "sil" / path.relative_to(root)
        info = OUT / f"{sid}.json"
        meta = json.loads((root.parent / f"{sid}.json").read_text())
        if not dest.exists() or not info.exists():
            src_path = paths[src_sid]
            if src_path.parent.parent.name != "negative":
                raise ValueError(f"Expected negative train clip, got {src_sid}")
            seq = load(src_path)
            track = tracks(seq, load(POSE / src_path.relative_to(root)))
            params, angle, mix = retarget(*fits[meta["curve"]], meta["target"], meta["mirror"], True)
            out_seq, peaks = project_e13_gait(seq, track, params)
            if not np.all(out_seq.any(axis=(1, 2))) or not np.isfinite(peaks).all():
                raise ValueError(f"Invalid HYB02 output for {sid}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(out_seq, protocol=4))
            tmp.replace(dest)
            rec = {k: meta[k] for k in ("label", "mirror", "target", "curve")}
            rec.update(
                source_negative=src_sid,
                projected_angle=float(angle),
                pose_mix=float(mix),
                max_shift_px=float(peaks.max()),
                median_shift_px=float(np.median(peaks)),
                n_frames=int(len(out_seq)),
            )
            info.write_text(json.dumps(rec), encoding="utf-8")
        records.append(json.loads(info.read_text()))
        if idx % 50 == 0 or idx == len(syn_items):
            print(f"HYB02 prepared: {idx}/{len(syn_items)}", flush=True)

    # Copy real train + test sequences into OUT/sil so OpenGait dataset_root is self-contained.
    prepared = Path("output/prepared")
    cfg = yaml.safe_load((prepared / "E9.yaml").read_text())
    split = json.loads(Path(cfg["data_cfg"]["dataset_partition"]).read_text())
    for sid in split["TRAIN_SET"] + split["TEST_SET"]:
        if not sid.startswith("S_"):
            (src,) = (root / sid).glob("*/*/*.pkl")
            dst = OUT / "sil" / src.relative_to(root)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
    cfg["data_cfg"]["dataset_root"] = (OUT / "sil").as_posix()
    for section in ("trainer_cfg", "evaluator_cfg"):
        cfg[section]["save_name"] = "HYB02_biomech"
    (prepared / "HYB02.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    summary = dict(
        n=len(records),
        unique_real_sources=len({r["source_negative"] for r in records}),
        mean_max_shift_px={
            lab: float(np.mean([r["max_shift_px"] for r in records if r["label"] == lab]))
            for lab in ("negative", "neutral", "positive")
        },
    )
    (OUT / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("HYB02 ready:", json.dumps(summary))


if __name__ == "__main__":
    main()
