"""Zero-shot clinical realism probe: evaluate real-trained E1 ScoNet-MT directly on synthetic methods.

Runs strictly on CPU (CUDA_VISIBLE_DEVICES='-1') using the real-only E1_real_118_seed0
checkpoint without any fine-tuning or linear probe fitting. Checks whether a classifier
trained purely on real Scoliosis1K students recognizes synthetic negative/neutral/positive
sequences in the intended clinical direction.
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from .source import LABELS, frames, load, train
from .warp import DEST

sys.path.insert(0, str(Path("third_party/OpenGait/opengait").resolve()))
from modeling.models.sconet import ScoNet

OUT = Path("output/v2/zeroshot")


@torch.inference_mode()
def main() -> list[dict]:
    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path("output/prepared/E1.yaml").read_text())
    ck = Path("output/Scoliosis1K/ScoNet/E1_real_118_seed0/checkpoints/E1_real_118_seed0-20000.pt")
    model = ScoNet.__new__(ScoNet)
    torch.nn.Module.__init__(model)
    model.build_network(cfg["model_cfg"])
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["model"], strict=True)
    model.eval()

    root, paths = train()
    syn_sids = sorted(s for s in paths if s.startswith("S_"))
    meta = json.loads((DEST / "manifest.json").read_text())

    cohorts = [
        ("E9", [(paths[s].parent.parent.name, paths[s]) for s in syn_sids]),
        ("E12", [(paths[s].parent.parent.name, Path("output/v2/E12/sil") / paths[s].relative_to(root)) for s in syn_sids]),
        ("E14", [(paths[s].parent.parent.name, Path("output/v2/E14/sil") / paths[s].relative_to(root)) for s in syn_sids]),
        ("E10_zero", [(m["label"], DEST / "zero" / (m["id"] + ".pkl")) for m in meta]),
        ("E10_warp", [(m["label"], DEST / "warp" / (m["id"] + ".pkl")) for m in meta]),
        ("HYB-01", [(m["label"], DEST / "hybrid" / (m["id"] + ".pkl")) for m in meta]),
        ("HYB-02", [(m["label"], DEST / "hybrid_v2" / (m["id"] + ".pkl")) for m in meta]),
    ]

    rows = []
    for name, items in cohorts:
        y_true, y_pred, probs = [], [], []
        for i in range(0, len(items), 8):
            batch = items[i : i + 8]
            x = torch.from_numpy(np.stack([frames(load(p)) for _, p in batch])).float() / 255.0
            z = model.Backbone(x[:, None]).amax(dim=2)
            emb = model.FCs(model.HPP(z))
            _, logits = model.BNNecks(emb)
            mean_logits = logits.mean(-1)
            prob = torch.softmax(mean_logits, dim=1).numpy()
            pred = mean_logits.argmax(dim=1).numpy()
            y_true.extend([LABELS.index(l) for l, _ in batch])
            y_pred.extend(pred.tolist())
            probs.append(prob)
        probs_arr = np.vstack(probs)
        y_t = np.array(y_true)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
        bacc = float(balanced_accuracy_score(y_true, y_pred))
        nonneg = [float((cm[c, 1] + cm[c, 2]) / max(cm[c].sum(), 1)) for c in range(3)]
        mean_p_pos = [float(probs_arr[y_t == c, 2].mean()) for c in range(3)]
        row = dict(
            method=name,
            n=len(items),
            zeroshot_bacc=bacc,
            nonneg_rate_neg=nonneg[0],
            nonneg_rate_neu=nonneg[1],
            nonneg_rate_pos=nonneg[2],
            mean_p_pos_neg=mean_p_pos[0],
            mean_p_pos_neu=mean_p_pos[1],
            mean_p_pos_pos=mean_p_pos[2],
            cm=json.dumps(cm.tolist()),
        )
        rows.append(row)
        print(
            f"{name:10s} n={len(items):3d} | E1 zero-shot bacc={bacc*100:5.2f}% | "
            f"non-neg%(N/U/P)={nonneg[0]*100:4.1f}/{nonneg[1]*100:4.1f}/{nonneg[2]*100:4.1f} | "
            f"P(pos)={mean_p_pos[0]:.3f}/{mean_p_pos[1]:.3f}/{mean_p_pos[2]:.3f}",
            flush=True,
        )

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "zeroshot_e1.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (OUT / "zeroshot_e1.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
