"""Clip-averaged evaluation: pool as many frames at test time as in training.

Training max-pools 30 frames, but all_ordered evaluation max-pools the whole
sequence (about 300 frames). Here each test sequence is split into interleaved
clips of about ``frames`` frames, each clip is pooled on its own, and the logits
are averaged. Every frame is used once and the result is deterministic.
"""
from functools import wraps

import torch


def clip_index(lengths, frames):
    """Frame order, clip lengths and owning sequence for packed sequences."""
    order, sizes, owner, start = [], [], [], 0
    for seq, length in enumerate(lengths):
        count = max(1, round(length / frames))
        for offset in range(count):
            clip = range(start + offset, start + length, count)
            order.extend(clip)
            sizes.append(len(clip))
            owner.append(seq)
        start += length
    return order, sizes, owner


def install(model, frames):
    if frames < 1:
        raise ValueError(f"Need a positive clip length, got {frames}")
    original = model.forward

    @wraps(original)
    def forward(self, inputs):
        ipts, pids, labels, views, seqL = inputs
        if self.training or seqL is None:
            return original(self, inputs)
        lengths = seqL[0].tolist()
        order, sizes, owner = clip_index(lengths, frames)
        index = torch.tensor(order, device=ipts[0].device)
        group = torch.tensor(owner, device=ipts[0].device)
        out = original(self, (
            [x.index_select(1, index) for x in ipts], pids[group.to(pids.device)],
            [labels[i] for i in owner], [views[i] for i in owner] if views is not None else None,
            torch.tensor([sizes], device=seqL[0].device, dtype=seqL[0].dtype)))
        logits = out['inference_feat']['embeddings'].float()
        out['inference_feat']['embeddings'] = torch.stack(
            [logits[group == i].mean(0) for i in range(len(lengths))])
        return out

    model.forward = forward
