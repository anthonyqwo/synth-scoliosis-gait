"""Create a tiny random dataset in the Scoliosis1K pkl layout, for pipeline smoke tests.

The silhouettes are random blobs, so results mean nothing; this only proves the
training / testing loop runs end to end on this machine.

Usage:
    python scripts/make_dummy_dataset.py <out_dir>
Writes <out_dir>/sil-pkl, <out_dir>/partition.json and <out_dir>/smoke.yaml.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = Path(sys.argv[1]).resolve()
    rng = np.random.default_rng(0)
    data = out / "sil-pkl"
    ids = [f"{i:05d}" for i in range(48)]
    classes = ["negative"] * 4 + ["neutral", "positive"]
    yy, xx = np.mgrid[0:64, 0:64]
    for i, sid in enumerate(ids):
        cls = classes[i % len(classes)]
        frames = []
        for _ in range(40):
            cx = 32 + rng.normal(0, 2)
            sil = ((xx - cx) ** 2 / 100 + (yy - 32) ** 2 / 800 < 1).astype(np.uint8) * 255
            frames.append(sil)
        d = data / sid / cls / "000_180"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "000_180.pkl", "wb") as f:
            pickle.dump(np.stack(frames), f)

    partition = out / "partition.json"
    partition.write_text(json.dumps({"TRAIN_SET": ids[:36], "TEST_SET": ids[36:]}))

    cfg = yaml.safe_load((ROOT / "configs" / "sconet" / "e1_real_118.yaml").read_text(encoding="utf-8"))
    cfg["data_cfg"]["dataset_root"] = str(data)
    cfg["data_cfg"]["num_workers"] = 0
    cfg["data_cfg"]["dataset_partition"] = str(partition)
    for section in ("trainer_cfg", "evaluator_cfg"):
        cfg[section]["save_name"] = "smoke"
    cfg["trainer_cfg"].update(total_iter=20, save_iter=20, log_iter=10)
    cfg["trainer_cfg"]["sampler"]["batch_size"] = [4, 2]
    cfg["evaluator_cfg"]["restore_hint"] = 20
    cfg["scheduler_cfg"]["milestones"] = [10, 15]
    (out / "smoke.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"Wrote {len(ids)} dummy sequences to {data}")
    print(f"Config: {out / 'smoke.yaml'}")


if __name__ == "__main__":
    main()
