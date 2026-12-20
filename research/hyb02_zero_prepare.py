"""Prepare the zero-warp causal control dataset (HYB02_ZERO) matching HYB02 1-to-1.

Uses the exact same 537 synthetic IDs, class labels, and matched eligible real negative
TRAIN_SET source clips recorded in output/v2/HYB02/S_*.json, but copies the raw unwarped
negative silhouette sequences (0.00 px deformation) so any downstream difference between
HYB02 and HYB02_ZERO is strictly attributable to the E13 3D biomechanical warp.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import yaml

from .source import train

HYB02_DIR = Path("output/v2/HYB02")
OUT = Path("output/v2/HYB02_ZERO")


def main():
    root, paths = train()
    prepared = Path("output/prepared")
    cfg = yaml.safe_load((prepared / "HYB02.yaml").read_text(encoding="utf-8"))
    split = json.loads(Path(cfg["data_cfg"]["dataset_partition"]).read_text(encoding="utf-8"))
    train_set = set(split["TRAIN_SET"])
    test_set = set(split["TEST_SET"])

    syn_items = [(sid, p) for sid, p in sorted(paths.items()) if sid.startswith("S_")]
    if len(syn_items) != 537:
        raise ValueError(f"Expected 537 synthetic items, got {len(syn_items)}")

    OUT.mkdir(parents=True, exist_ok=True)
    counts = {"negative": 0, "neutral": 0, "positive": 0}
    sources = set()

    for idx, (sid, path) in enumerate(syn_items, 1):
        hyb_info = HYB02_DIR / f"{sid}.json"
        if not hyb_info.exists():
            raise FileNotFoundError(f"Missing HYB02 metadata: {hyb_info}")
        meta = json.loads(hyb_info.read_text(encoding="utf-8"))
        src_sid = meta["source_negative"]
        if src_sid in test_set or src_sid not in train_set:
            raise ValueError(f"Source leak detected: {src_sid}")
        src_path = paths[src_sid]
        if src_path.parent.parent.name != "negative":
            raise ValueError(f"Expected negative train clip, got {src_sid} ({src_path})")

        dest = OUT / "sil" / path.relative_to(root)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_path, dest)

        rec = dict(meta)
        rec["max_shift_px"] = 0.0
        rec["median_shift_px"] = 0.0
        rec["warp_mode"] = "zero_control"
        (OUT / f"{sid}.json").write_text(json.dumps(rec), encoding="utf-8")

        counts[meta["label"]] += 1
        sources.add(src_sid)
        if idx % 100 == 0 or idx == len(syn_items):
            print(f"HYB02_ZERO synthetic copied: {idx}/{len(syn_items)}", flush=True)

    for sid in split["TRAIN_SET"] + split["TEST_SET"]:
        if not sid.startswith("S_"):
            (src,) = (root / sid).glob("*/*/*.pkl")
            dst = OUT / "sil" / src.relative_to(root)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)

    cfg["data_cfg"]["dataset_root"] = (OUT / "sil").as_posix()
    for section in ("trainer_cfg", "evaluator_cfg"):
        cfg[section]["save_name"] = "HYB02_zero"
    (prepared / "HYB02_ZERO.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    summary = dict(
        n=len(syn_items),
        unique_real_sources=len(sources),
        class_counts=counts,
        mean_max_shift_px={"negative": 0.0, "neutral": 0.0, "positive": 0.0},
        test_leaks=0,
    )
    (OUT / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("HYB02_ZERO ready:", json.dumps(summary))


if __name__ == "__main__":
    main()
