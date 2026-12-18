"""CPU-only frozen E1 source & held-out-actor angle probes for E14."""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .source import LABELS, OUT as V2_OUT, SEED, frames, load, train

sys.path.insert(0, str(Path("third_party/OpenGait/opengait").resolve()))
from modeling.models.sconet import ScoNet

OUT = Path("output/v2/E14")


@torch.inference_mode()
def run_e14_frozen() -> dict:
    torch.set_num_threads(2)
    cfg = yaml.safe_load(Path("output/prepared/E1.yaml").read_text())
    ck = Path("output/Scoliosis1K/ScoNet/E1_real_118_seed0/checkpoints/E1_real_118_seed0-20000.pt")
    model = ScoNet.__new__(ScoNet)
    torch.nn.Module.__init__(model)
    model.build_network(cfg["model_cfg"])
    model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True)["model"], strict=True)
    model.eval()

    root, paths = train()
    e14_sil = OUT / "sil"
    folds = json.loads((V2_OUT / "E16_E12_outline.json").read_text())["folds"]

    # Reuse already-cached real E1 embeddings from E12_sconet.npy where available!
    e12_ids = json.loads((V2_OUT / "E12_ids.json").read_text())
    e12_emb = np.load(V2_OUT / "E12_sconet.npy")
    emb_map = {sid: e12_emb[i] for i, sid in enumerate(e12_ids) if not sid.startswith("S_")}

    syn_ids = sorted(sid for sid in paths if sid.startswith("S_"))
    todo = [(sid, e14_sil / paths[sid].relative_to(root)) for sid in syn_ids]
    for i in range(0, len(todo), 4):
        batch = todo[i : i + 4]
        x = torch.from_numpy(np.stack([frames(load(p)) for _, p in batch])).float() / 255.0
        z = model.Backbone(x[:, None]).amax(dim=2)
        feats = model.FCs(model.HPP(z)).mean(-1).numpy()
        for (sid, _), vec in zip(batch, feats):
            emb_map[sid] = vec
        if i % 100 == 0:
            print(f"E14 frozen E1 extract: {i}/{len(todo)}", flush=True)

    # 1) E16 source probe on exact E12 folds
    ids = sorted({i for f in folds for i in f["train"] + f["test"]})
    idx = {sid: j for j, sid in enumerate(ids)}
    X = np.stack([emb_map[sid] for sid in ids])
    y = np.array([1 if sid.startswith("S_") else 0 for sid in ids])

    fold_bacc, fold_auc = [], []
    for fold in folds:
        a = [idx[i] for i in fold["train"]]
        b = [idx[i] for i in fold["test"]]
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))
        clf.fit(X[a], y[a])
        prob = clf.predict_proba(X[b])[:, 1]
        fold_bacc.append(float(balanced_accuracy_score(y[b], prob >= 0.5)))
        fold_auc.append(float(roc_auc_score(y[b], prob)))

    # 2) Held-out AMASS actor 3-class angle probe on 537 E14 clips
    syn_meta = {sid: json.loads((OUT / f"{sid}.json").read_text()) for sid in syn_ids}
    X_ang = np.stack([emb_map[sid] for sid in syn_ids])
    y_ang = np.array([LABELS.index(syn_meta[sid]["label"]) for sid in syn_ids])
    actors = np.array([Path(syn_meta[sid]["clip"]).stem.split("_")[0] for sid in syn_ids])
    curves = np.array([syn_meta[sid]["curve"] for sid in syn_ids])

    preds = np.empty_like(y_ang)
    actor_baccs = []
    for actor in sorted(set(actors)):
        te = actors == actor
        te_curves = set(curves[te])
        tr = (~te) & (~np.isin(curves, list(te_curves)))
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        )
        clf.fit(X_ang[tr], y_ang[tr])
        preds[te] = clf.predict(X_ang[te])
        actor_baccs.append(float(balanced_accuracy_score(y_ang[te], preds[te])))

    res = dict(
        e16_frozen_e1=dict(
            n=sum(len(f["test"]) for f in folds),
            balanced_accuracy=float(np.mean(fold_bacc)),
            sd=float(np.std(fold_bacc, ddof=1)),
            auc=float(np.mean(fold_auc)),
            fold_bacc=fold_bacc,
        ),
        angle_frozen_e1=dict(
            n=len(syn_ids),
            actors=len(set(actors)),
            balanced_accuracy=float(balanced_accuracy_score(y_ang, preds)),
            actor_mean=float(np.mean(actor_baccs)),
            actor_sd=float(np.std(actor_baccs, ddof=1)),
            macro_f1=float(f1_score(y_ang, preds, average="macro")),
        ),
    )
    np.save(OUT / "E14_sconet.npy", np.stack([emb_map[sid] for sid in syn_ids]))
    (OUT / "e14_frozen_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"E14 frozen E1 source: bacc={res['e16_frozen_e1']['balanced_accuracy']:.4f} "
        f"auc={res['e16_frozen_e1']['auc']:.4f} | "
        f"angle: bacc={res['angle_frozen_e1']['balanced_accuracy']:.4f} "
        f"macro_f1={res['angle_frozen_e1']['macro_f1']:.4f}",
        flush=True,
    )
    return res


if __name__ == "__main__":
    run_e14_frozen()
