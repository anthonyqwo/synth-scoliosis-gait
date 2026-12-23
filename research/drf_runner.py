"""Leak-checked runner & anonymous report exporter for MICCAI-2025 DRF / Pose / Fusion experiments.

Usage:
    python -m research.drf_runner --exp DEV_P0 --seed 0 --smoke-iters 20
    python -m research.drf_runner --exp DEV_P0 DEV_P1 DEV_P2 DEV_P4 DEV_P3 DEV_P5 DEV_P6 --seed 0
    python -m research.drf_runner --exp P0 --seed 0 --report-dir reports/a/P0-00
    python -m research.drf_runner --exp P0 --seed 0 --skip-train --clip-frames 30 --report-dir reports/a/P0-00-clip30
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
PREPARED = ROOT / "output" / "prepared"
OFFICIAL_SPLIT = ROOT / "third_party" / "OpenGait" / "datasets" / "Scoliosis1K" / "Scoliosis1K_118.json"
HYB02_DIR = ROOT / "output" / "v2" / "HYB02"


def _git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    except Exception:
        commit, dirty = "unknown", True
    return commit, dirty


def verify_split_integrity(cfg_path: Path, is_dev: bool):
    """Verify strict train/test isolation (and zero official test leakage for DEV_*)."""
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    split_path = Path(cfg["data_cfg"]["dataset_partition"])
    if not split_path.is_absolute():
        split_path = ROOT / split_path
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_ids = set(split["TRAIN_SET"])
    test_ids = set(split["TEST_SET"])
    if train_ids & test_ids:
        raise AssertionError(f"Train/test overlap detected: {len(train_ids & test_ids)}")

    if is_dev:
        official = json.loads(OFFICIAL_SPLIT.read_text(encoding="utf-8"))
        off_test = set(official["TEST_SET"])
        if (train_ids | test_ids) & off_test:
            raise AssertionError("DEV split touches official 749 TEST_SET!")
        if len(test_ids) != 149:
            raise AssertionError(f"Expected 149 dev val_inner sequences, got {len(test_ids)}")
    else:
        if len(test_ids) != 749:
            raise AssertionError(f"Expected 749 official 118 TEST_SET sequences, got {len(test_ids)}")

    # Verify synthetic items have real negative sources strictly inside TRAIN_SET
    syn_ids = [sid for sid in train_ids if sid.startswith("S_")]
    for sid in syn_ids:
        meta_p = HYB02_DIR / f"{sid}.json"
        if not meta_p.exists():
            raise FileNotFoundError(f"Cannot check the source of a synthetic clip, missing {meta_p}")
        src = json.loads(meta_p.read_text(encoding="utf-8"))["source_negative"]
        if src not in train_ids or src in test_ids:
            raise AssertionError(f"Synthetic clip {sid} leaks source_negative outside TRAIN_SET!")
    return cfg, len(train_ids), len(test_ids), len(syn_ids)


def _make_smoke_cfg(cfg_path: Path, smoke_iters: int) -> Path:
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["trainer_cfg"]["total_iter"] = smoke_iters
    cfg["trainer_cfg"]["save_iter"] = smoke_iters
    cfg["trainer_cfg"]["log_iter"] = max(1, smoke_iters // 2)
    cfg["trainer_cfg"]["save_name"] = f"{cfg['trainer_cfg']['save_name']}_smoke{smoke_iters}"
    cfg["evaluator_cfg"]["restore_hint"] = smoke_iters
    cfg["evaluator_cfg"]["save_name"] = f"{cfg['evaluator_cfg']['save_name']}_smoke{smoke_iters}"
    cfg["scheduler_cfg"]["milestones"] = [max(1, smoke_iters - 2)]
    out_dir = ROOT / "output" / "_smoke_cfgs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{cfg_path.stem}_smoke{smoke_iters}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return out


def run_one(exp: str, seed: int, smoke_iters: int = 0, skip_train: bool = False,
            report_dir: Path | None = None, clip_frames: int = 0):
    if clip_frames and not skip_train:
        raise ValueError("--clip-frames re-evaluates existing weights, add --skip-train")
    is_dev = exp.startswith("DEV_")
    cfg_path = PREPARED / f"{exp}.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing prepared config: {cfg_path}")

    _, n_train, n_test, n_syn = verify_split_integrity(cfg_path, is_dev)
    run_cfg_path = _make_smoke_cfg(cfg_path, smoke_iters) if smoke_iters > 0 else cfg_path
    cfg = yaml.safe_load(run_cfg_path.read_text(encoding="utf-8"))
    total_iter = int(cfg["trainer_cfg"]["total_iter"])

    env = os.environ.copy()
    env["GAIT_RECOMPUTE"] = "1"
    env.setdefault("PYTHONUNBUFFERED", "1")

    t0 = time.time()
    if not skip_train:
        cmd_tr = [
            sys.executable,
            str(ROOT / "scripts" / "run_opengait.py"),
            "--cfgs",
            str(run_cfg_path),
            "--phase",
            "train",
            "--seed",
            str(seed),
        ]
        print(f"\n=== [{exp} seed={seed}] TRAIN ({total_iter} iters, train={n_train}, syn={n_syn}, eval={n_test}) ===", flush=True)
        subprocess.run(cmd_tr, cwd=ROOT, env=env, check=True)
    train_sec = round(time.time() - t0, 1)

    t1 = time.time()
    cmd_ev = [
        sys.executable,
        str(ROOT / "scripts" / "run_opengait.py"),
        "--cfgs",
        str(run_cfg_path),
        "--phase",
        "test",
        "--seed",
        str(seed),
    ]
    if clip_frames:
        cmd_ev += ["--clip-frames", str(clip_frames)]
    print(f"=== [{exp} seed={seed}] EVAL (iter={total_iter}, n_eval={n_test}) ===", flush=True)
    subprocess.run(cmd_ev, cwd=ROOT, env=env, check=True)
    eval_sec = round(time.time() - t1, 1)

    save_name = f"{cfg['evaluator_cfg']['save_name']}_seed{seed}"
    eval_dir = ROOT / "output" / cfg["data_cfg"]["dataset_name"] / cfg["model_cfg"]["model"] / save_name / (f"eval_{total_iter:05d}" + (f"_clip{clip_frames}" if clip_frames else ""))
    metrics_path = eval_dir / "metrics.json"
    pred_path = eval_dir / "predictions.csv"
    if not metrics_path.exists() or not pred_path.exists():
        raise FileNotFoundError(f"Expected eval outputs missing in {eval_dir}")

    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    with pred_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != n_test or int(report["n"]) != n_test:
        raise AssertionError(f"Row count mismatch: csv={len(rows)}, json={report['n']}, expected={n_test}")
    cm = report["confusion_matrix"]
    row_sums = [int(sum(r)) for r in cm]
    if not is_dev and row_sums != [204, 126, 419]:
        raise AssertionError(f"Official 118 class counts mismatch: {row_sums} != [204, 126, 419]")

    commit, dirty = _git_info()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    summary = {
        "exp": exp,
        "mode": "dev_internal_val" if is_dev else "official_118_confirmatory",
        "model": cfg["model_cfg"]["model"],
        "sampler": cfg["trainer_cfg"]["sampler"]["type"],
        "seed": seed,
        "total_iter": total_iter,
        "n_train": n_train,
        "n_syn": n_syn,
        "n_eval": n_test,
        "eval_pooling": f"mean logits over {clip_frames}-frame clips" if clip_frames else "all frames",
        "row_sums": row_sums,
        "metrics": report["metrics"],
        "confusion_matrix": cm,
        "classes": report["classes"],
        "train_sec": train_sec,
        "eval_sec": eval_sec,
        "gpu": gpu_name,
        "git_commit": commit,
        "dirty": dirty,
        "recompute": True,
        "leak_check_passed": True,
    }
    (eval_dir / "summary_anonymous.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m = report["metrics"]
    print(
        f"DONE [{exp} s{seed}] Acc={m['accuracy']*100:.2f}% | MacroF1={m['macro_f1']*100:.2f}% | "
        f"Neg={m['recall_negative']*100:.2f}% Neu={m['recall_neutral']*100:.2f}% Pos={m['recall_positive']*100:.2f}% | "
        f"Spec={m['specificity']*100:.2f}% | CM={cm} | {train_sec:.0f}s+{eval_sec:.0f}s",
        flush=True,
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-iters", type=int, default=0)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--clip-frames", type=int, default=0)
    parser.add_argument("--report-dir", type=str, default="")
    parser.add_argument("--summary-out", type=str, default="")
    args = parser.parse_args()

    results = []
    for exp in args.exp:
        rdir = Path(args.report_dir) / exp if args.report_dir and len(args.exp) > 1 else (Path(args.report_dir) if args.report_dir else None)
        res = run_one(exp, args.seed, args.smoke_iters, args.skip_train, rdir, args.clip_frames)
        results.append(res)

    if args.summary_out:
        out = Path(args.summary_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
