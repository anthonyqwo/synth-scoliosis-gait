"""Prepare leak-free DRF & Multi-Modal Fusion datasets and YAML configs for P0-P6.

Supports two strictly separated modes:
  --mode dev      : Internal 80/20 stratified dev split on official 118 TRAIN_SET ONLY
                    (595 train_inner / 149 val_inner). Official 749 TEST_SET is NEVER
                    read, normalized against, or evaluated.
  --mode official : Final confirmatory official 118 split (744 TRAIN_SET / 749 TEST_SET),
                    using strictly TRAIN_SET-fitted PAV Min-Max scaling and the exact 537
                    paired (source_negative, curve, target, mirror) records from HYB-02.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import StratifiedShuffleSplit

from synthgait.curves import load_aasce
from .e13_thorax import _load_fits
from .e14_hybrid_v2 import project_e13_gait
from .e17_curves import _curve_kind
from .generate import retarget
from .hyb02_sine_prepare import _sine_params_like
from .pose_biomech import (
    compute_raw_pav,
    fit_pav_scaler,
    project_e13_pose,
    render_skeleton_map_torch,
    transform_pav,
)
from .source import load, train
from .warp import DEST, POSE, tracks

OFFICIAL_SPLIT = Path("third_party/OpenGait/datasets/Scoliosis1K/Scoliosis1K_118.json")
HYB02_DIR = Path("output/v2/HYB02")
PREPARED = Path("output/prepared")
DEV_SPLIT_PATH = PREPARED / "dev_118_split.json"


def _write_pkl(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(obj, protocol=4))
    tmp.replace(path)


def _find_real_sil_root() -> Path:
    for cand in (Path("data/Scoliosis1K-sil-pkl"), Path("data/Scoliosis1K-sil-pkl-v2")):
        if cand.exists():
            return cand
    raise FileNotFoundError("Scoliosis1K silhouette directory not found under data/")


def ensure_dev_split() -> dict:
    """Create deterministic 80/20 stratified internal validation split from 744 TRAIN_SET ONLY."""
    if DEV_SPLIT_PATH.exists():
        return json.loads(DEV_SPLIT_PATH.read_text(encoding="utf-8"))
    official = json.loads(OFFICIAL_SPLIT.read_text(encoding="utf-8"))
    train_ids = sorted(official["TRAIN_SET"])
    labels = []
    for sid in train_ids:
        (p,) = (POSE / sid).glob("*/*/*.pkl")
        labels.append(p.parent.parent.name)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    tr_idx, va_idx = next(sss.split(train_ids, labels))
    split = dict(
        TRAIN_SET=[train_ids[i] for i in sorted(tr_idx)],
        TEST_SET=[train_ids[i] for i in sorted(va_idx)],
    )
    # Hard safety assertion: zero overlap with official 749 TEST_SET
    assert not (set(split["TRAIN_SET"] + split["TEST_SET"]) & set(official["TEST_SET"]))
    PREPARED.mkdir(parents=True, exist_ok=True)
    DEV_SPLIT_PATH.write_text(json.dumps(split, indent=2), encoding="utf-8")
    return split


def _make_cfg(
    key: str,
    model_name: str,
    dataset_root: Path,
    partition_path: Path,
    sampler_cfg: dict,
    total_iter: int,
    use_sil: bool,
    save_name: str,
) -> dict:
    base = yaml.safe_load((PREPARED / "E2.yaml").read_text(encoding="utf-8"))
    base["data_cfg"]["dataset_root"] = dataset_root.as_posix()
    base["data_cfg"]["dataset_partition"] = partition_path.as_posix()
    base["data_cfg"]["data_in_use"] = [True, True, bool(use_sil)]
    base["data_cfg"]["cache"] = True
    base["data_cfg"]["num_workers"] = 0

    transforms = [{"type": "BaseSilCuttingTransform"}, {"type": "NoOperation"}]
    if use_sil:
        transforms.append({"type": "BaseSilCuttingTransform"})

    base["model_cfg"]["model"] = model_name
    base["model_cfg"]["backbone_cfg"]["in_channel"] = 2
    base["model_cfg"]["pav_pair_num"] = 8
    base["model_cfg"]["pav_metric_num"] = 3
    base["model_cfg"]["use_pga"] = True

    base["trainer_cfg"]["save_name"] = save_name
    base["trainer_cfg"]["total_iter"] = int(total_iter)
    base["trainer_cfg"]["save_iter"] = 2000
    base["trainer_cfg"]["sampler"] = sampler_cfg
    base["trainer_cfg"]["transform"] = transforms

    base["evaluator_cfg"]["save_name"] = save_name
    base["evaluator_cfg"]["restore_hint"] = int(total_iter)
    base["evaluator_cfg"]["transform"] = transforms

    if total_iter == 12000:
        base["scheduler_cfg"]["milestones"] = [6000, 9000, 11000]
    else:
        base["scheduler_cfg"]["milestones"] = [10000, 14000, 18000]

    out_yaml = PREPARED / f"{key}.yaml"
    out_yaml.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    return base


def _copy_real_bundle(src_root: Path, dst_root: Path, sids: list[str], lo: np.ndarray, span: np.ndarray):
    """Copy cached [00_smap.pkl, 02_sil.pkl] and write scaled 01_pav.pkl for real sequences."""
    for sid in sids:
        (raw_pav_p,) = (src_root / sid).glob("*/*/01_pav_raw.pkl")
        rel_dir = raw_pav_p.parent.relative_to(src_root)
        dst_dir = dst_root / rel_dir
        if not (dst_dir / "00_smap.pkl").exists():
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(raw_pav_p.parent / "00_smap.pkl", dst_dir / "00_smap.pkl")
            shutil.copyfile(raw_pav_p.parent / "02_sil.pkl", dst_dir / "02_sil.pkl")
        if not (dst_dir / "01_pav.pkl").exists():
            raw_pav = pickle.loads(raw_pav_p.read_bytes())
            scaled = transform_pav(raw_pav, lo, span)
            smap_len = len(pickle.loads((dst_dir / "00_smap.pkl").read_bytes()))
            pav_seq = np.repeat(scaled[None, :, :], smap_len, axis=0)
            _write_pkl(dst_dir / "01_pav.pkl", pav_seq)


def build_real_cache(sids: list[str], cache_root: Path):
    """Precompute and cache [00_smap.pkl, 01_pav_raw.pkl, 02_sil.pkl] for real sids."""
    sil_root = _find_real_sil_root()
    cache_root.mkdir(parents=True, exist_ok=True)
    todo = 0
    for idx, sid in enumerate(sids, 1):
        (pose_p,) = (POSE / sid).glob("*/*/*.pkl")
        rel_dir = pose_p.parent.relative_to(POSE)
        out_dir = cache_root / rel_dir
        if (out_dir / "00_smap.pkl").exists() and (out_dir / "01_pav_raw.pkl").exists() and (out_dir / "02_sil.pkl").exists():
            continue
        pose = load(pose_p)
        smap = render_skeleton_map_torch(pose, out_size=64, sigma=2.0)
        raw_pav = compute_raw_pav(pose)
        (sil_p,) = (sil_root / sid).glob("*/*/*.pkl")
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_pkl(out_dir / "00_smap.pkl", smap)
        _write_pkl(out_dir / "01_pav_raw.pkl", raw_pav)
        shutil.copyfile(sil_p, out_dir / "02_sil.pkl")
        todo += 1
        if idx % 100 == 0 or idx == len(sids):
            print(f"Real DRF cache: {idx}/{len(sids)} (built {todo})", flush=True)


def prepare_mode(mode: str):
    if mode == "dev":
        split = ensure_dev_split()
        split_path = DEV_SPLIT_PATH
        total_iter = 12000
        prefix = "DEV_"
        base_out = Path("output/v2/DRF_DEV")
        real_targets = {"negative": 477, "neutral": 238, "positive": 238}
    elif mode == "official":
        split = json.loads(OFFICIAL_SPLIT.read_text(encoding="utf-8"))
        split_path = OFFICIAL_SPLIT
        total_iter = 20000
        prefix = ""
        base_out = Path("output/v2/DRF_118")
        real_targets = {"negative": 596, "neutral": 298, "positive": 298}
    else:
        raise ValueError(f"Unknown mode: {mode}")

    all_sids = list(split["TRAIN_SET"]) + list(split["TEST_SET"])
    train_set = set(split["TRAIN_SET"])
    test_set = set(split["TEST_SET"])
    assert not (train_set & test_set)

    # 1. Build shared real cache (smap + raw_pav + sil)
    cache_root = Path("output/v2/DRF_REAL_CACHE")
    build_real_cache(all_sids, cache_root)

    # 2. Fit PAV Min-Max scaler STRICTLY on TRAIN_SET ONLY!
    train_raw_pavs = []
    for sid in split["TRAIN_SET"]:
        (p,) = (cache_root / sid).glob("*/*/01_pav_raw.pkl")
        train_raw_pavs.append(pickle.loads(p.read_bytes()))
    lo, span = fit_pav_scaler(train_raw_pavs)
    base_out.mkdir(parents=True, exist_ok=True)
    (base_out / "pav_scaler.json").write_text(
        json.dumps(dict(mode=mode, n_train=len(train_raw_pavs), lo=lo.tolist(), span=span.tolist()), indent=2),
        encoding="utf-8",
    )

    # 3. Populate Real dataset folder (P0, P1, P5)
    real_dir = base_out / "real"
    _copy_real_bundle(cache_root, real_dir, all_sids, lo, span)
    print(f"[{mode}] Real DRF bundle ready ({len(all_sids)} seqs)", flush=True)

    # 4. Build synthetic Pose HYB datasets (P2 ZERO, P3 SINE, P4/P6 AASCE)
    sil_root_e9, paths = train()
    fits = _load_fits()
    curves_by_name = {c.name: c for c in load_aasce(Path("data/AASCE"))}
    syn_all = sorted(sid for sid in paths if sid.startswith("S_"))

    # Keep ONLY synthetic items whose real negative source is inside current TRAIN_SET!
    # (For dev mode, this automatically drops any synthetic clip sourced from val_inner -> ZERO leakage!)
    syn_records = []
    for sid in syn_all:
        meta = json.loads((HYB02_DIR / f"{sid}.json").read_text(encoding="utf-8"))
        if meta["source_negative"] in train_set:
            syn_records.append((sid, paths[sid], meta))
    assert all(m["source_negative"] in train_set and m["source_negative"] not in test_set for _, _, m in syn_records)
    print(f"[{mode}] Leak-free synthetic items: {len(syn_records)} (sources strictly in TRAIN_SET)", flush=True)

    syn_split = dict(
        TRAIN_SET=list(split["TRAIN_SET"]) + [sid for sid, _, _ in syn_records],
        TEST_SET=list(split["TEST_SET"]),
    )
    syn_split_path = PREPARED / f"{prefix}P_SYN.json"
    syn_split_path.write_text(json.dumps(syn_split, indent=2), encoding="utf-8")

    variants = [
        ("zero", f"{prefix}P2", "P2_pose_zero", False),
        ("sine", f"{prefix}P3", "P3_pose_sine", False),
        ("aasce", f"{prefix}P4", "P4_pose_aasce", True),
    ]
    for vname, _, _, need_sync_sil in variants:
        vdir = base_out / vname
        _copy_real_bundle(cache_root, vdir, all_sids, lo, span)
        built = 0
        for idx, (sid, e9_path, meta) in enumerate(syn_records, 1):
            rel_dir = e9_path.parent.relative_to(sil_root_e9)
            dst_dir = vdir / rel_dir
            if (dst_dir / "00_smap.pkl").exists() and (dst_dir / "01_pav.pkl").exists() and (dst_dir / "02_sil.pkl").exists():
                continue
            src_sid = meta["source_negative"]
            src_sil_p = paths[src_sid]
            src_pose_p = POSE / src_sil_p.relative_to(sil_root_e9)
            seq = load(src_sil_p)
            pose = load(src_pose_p)

            if vname == "zero":
                out_pose = pose
                out_sil = seq
            else:
                tr = tracks(seq, pose)
                real_params, _, _ = retarget(*fits[meta["curve"]], meta["target"], meta["mirror"], True)
                if vname == "sine":
                    kind = _curve_kind(curves_by_name[meta["curve"]])
                    p_use = _sine_params_like(real_params, kind, float(meta["target"]), bool(meta["mirror"]))
                else:
                    p_use = real_params
                out_pose, _ = project_e13_pose(pose, tr, p_use)
                if need_sync_sil:
                    # Reuse exact HYB02 deformed silhouette if already prepared on disk (100% synced!)
                    hyb_sil_p = HYB02_DIR / "sil" / e9_path.relative_to(sil_root_e9)
                    if hyb_sil_p.exists():
                        out_sil = load(hyb_sil_p)
                    else:
                        out_sil, _ = project_e13_gait(seq, tr, p_use)
                else:
                    out_sil = seq

            smap = render_skeleton_map_torch(out_pose, out_size=64, sigma=2.0)
            pav_scaled = transform_pav(compute_raw_pav(out_pose), lo, span)
            pav_seq = np.repeat(pav_scaled[None, :, :], len(smap), axis=0)
            dst_dir.mkdir(parents=True, exist_ok=True)
            _write_pkl(dst_dir / "00_smap.pkl", smap)
            _write_pkl(dst_dir / "01_pav.pkl", pav_seq)
            _write_pkl(dst_dir / "02_sil.pkl", out_sil)
            built += 1
            if idx % 100 == 0 or idx == len(syn_records):
                print(f"[{mode}] {vname} synthetic: {idx}/{len(syn_records)} (built {built})", flush=True)

    # 5. Write all 7 YAML configs (P0..P6)
    triplet_sampler = {
        "batch_shuffle": True,
        "batch_size": [8, 4],
        "frames_num_fixed": 30,
        "sample_type": "fixed_unordered",
        "type": "TripletSampler",
    }
    repeat_sampler = {
        "batch_shuffle": True,
        "batch_size": [8, 4],
        "frames_num_fixed": 30,
        "sample_type": "fixed_unordered",
        "type": "RepeatSampler",
        "targets": real_targets,
    }
    src_bal_sampler = {
        "batch_shuffle": True,
        "batch_size": [8, 4],
        "frames_num_fixed": 30,
        "sample_type": "fixed_unordered",
        "type": "SourceBalancedSampler",
        "targets": real_targets,
        "synthetic_ids": 1,
    }

    _make_cfg(f"{prefix}P0", "DRF", real_dir, split_path, triplet_sampler, total_iter, False, f"{prefix}P0_drf_real")
    _make_cfg(f"{prefix}P1", "DRF", real_dir, split_path, repeat_sampler, total_iter, False, f"{prefix}P1_drf_bal")
    _make_cfg(f"{prefix}P2", "DRF", base_out / "zero", syn_split_path, src_bal_sampler, total_iter, False, f"{prefix}P2_pose_zero")
    _make_cfg(f"{prefix}P3", "DRF", base_out / "sine", syn_split_path, src_bal_sampler, total_iter, False, f"{prefix}P3_pose_sine")
    _make_cfg(f"{prefix}P4", "DRF", base_out / "aasce", syn_split_path, src_bal_sampler, total_iter, False, f"{prefix}P4_pose_aasce")
    _make_cfg(f"{prefix}P5", "ScoNetDRFFusion", real_dir, split_path, repeat_sampler, total_iter, True, f"{prefix}P5_fusion_real")
    _make_cfg(f"{prefix}P6", "ScoNetDRFFusion", base_out / "aasce", syn_split_path, src_bal_sampler, total_iter, True, f"{prefix}P6_fusion_hyb02")
    print(f"[{mode}] All 7 configs ({prefix}P0..{prefix}P6) ready!", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dev", "official"), required=True)
    args = parser.parse_args()
    prepare_mode(args.mode)


if __name__ == "__main__":
    main()
