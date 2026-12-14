"""Sanity-check an extracted Scoliosis1K pkl folder before training.

Reports the class counts overall and per split for every official partition,
the silhouette array shape / dtype / value range, sequence lengths and views,
and flags anything OpenGait's ScoNet code would choke on (it expects the class
folder names to be exactly: negative, neutral, positive).

Usage:
    python scripts/check_dataset.py [data/Scoliosis1K-sil-pkl]
"""
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = ROOT / "third_party" / "OpenGait" / "datasets" / "Scoliosis1K"
EXPECTED_CLASSES = {"negative", "neutral", "positive"}


def main():
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "Scoliosis1K-sil-pkl"
    if not root.is_dir():
        sys.exit(f"Dataset folder not found: {root}")

    seqs = []  # (id, class, view, pkl path)
    problems = []
    for id_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for cls_dir in sorted(p for p in id_dir.iterdir() if p.is_dir()):
            for view_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
                pkls = sorted(view_dir.glob("*.pkl"))
                if not pkls:
                    problems.append(f"no .pkl in {view_dir}")
                for pkl in pkls:
                    seqs.append((id_dir.name, cls_dir.name, view_dir.name, pkl))

    ids = {s[0] for s in seqs}
    classes = Counter(s[1] for s in seqs)
    print(f"Root: {root}")
    print(f"IDs: {len(ids)}   sequences: {len(seqs)}")
    print(f"Classes: {dict(classes)}")
    print(f"Views: {dict(Counter(s[2] for s in seqs))}")
    if set(classes) != EXPECTED_CLASSES:
        problems.append(
            f"class folders are {sorted(classes)}, but OpenGait's ScoNet expects {sorted(EXPECTED_CLASSES)} "
            "(case-sensitive)")
    per_id = Counter(s[0] for s in seqs)
    if max(per_id.values(), default=0) > 1:
        print(f"IDs with more than one sequence: {sum(v > 1 for v in per_id.values())}")

    # Array format, on a sample spread across the dataset.
    step = max(1, len(seqs) // 200)
    shapes, dtypes, lengths, vmax = Counter(), Counter(), [], 0
    for _, _, _, pkl in seqs[::step]:
        with open(pkl, "rb") as f:
            arr = np.asarray(pickle.load(f))
        shapes[arr.shape[1:]] += 1
        dtypes[str(arr.dtype)] += 1
        lengths.append(arr.shape[0])
        vmax = max(vmax, int(arr.max()))
    if lengths:
        print(f"Sampled {len(lengths)} sequences: frame shape {dict(shapes)}, dtype {dict(dtypes)}, max value {vmax}")
        print(f"Frames per sequence: min {min(lengths)}, median {int(np.median(lengths))}, max {max(lengths)}")
        if min(lengths) < 30:
            print("Note: some sequences are shorter than the 30 frames sampled per training clip.")

    cls_of = {}
    for sid, cls, _, _ in seqs:
        cls_of.setdefault(sid, Counter())[cls] += 1
    for part in sorted(PARTITIONS.glob("Scoliosis1K_*.json")):
        split = json.loads(part.read_text())
        line = [part.stem]
        for key in ("TRAIN_SET", "TEST_SET"):
            c = Counter()
            missing = 0
            for sid in split[key]:
                if sid in cls_of:
                    c.update(cls_of[sid])
                else:
                    missing += 1
            line.append(f"{key}: {dict(sorted(c.items()))}" + (f" (missing IDs: {missing})" if missing else ""))
        overlap = set(split["TRAIN_SET"]) & set(split["TEST_SET"])
        if overlap:
            problems.append(f"{part.stem}: {len(overlap)} IDs are in both train and test")
        print(" | ".join(line))

    if problems:
        print("\nPROBLEMS:")
        for p in problems[:20]:
            print(" -", p)
        sys.exit(1)
    print("\nOK")


if __name__ == "__main__":
    main()
