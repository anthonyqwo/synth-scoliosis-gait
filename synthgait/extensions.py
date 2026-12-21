"""OpenGait extensions registered only in this single-process launcher."""
import random

import torch
import torch.nn.functional as F
from data import sampler
from modeling import losses, models
from einops import rearrange

from .mixing import mix, partners
from .drf import DRF, ScoNetDRFFusion


class RepeatSampler(sampler.TripletSampler):
    """Virtual class repeats with distinct PIDs in each triplet batch."""
    def __init__(self, dataset, batch_size, targets, batch_shuffle=False):
        super().__init__(dataset, batch_size, batch_shuffle)
        self.groups = {name: [] for name in targets}
        for pid in dataset.label_set:
            self.groups[dataset.types_list[dataset.indices_dict[pid][0]]].append(pid)
        self.pool = [name for name, count in targets.items() for _ in range(count)]

    def __iter__(self):
        p, k = self.batch_size
        if min(map(len, self.groups.values())) < p:
            raise ValueError("Too few distinct IDs for this repeat sampler batch")
        while True:
            classes = random.sample(self.pool, p)
            indices = []
            for name, group in self.groups.items():
                for pid in random.sample(group, classes.count(name)):
                    indices.extend(random.choices(self.dataset.indices_dict[pid], k=k))
            if self.batch_shuffle:
                random.shuffle(indices)
            yield indices


class SourceBalancedSampler(RepeatSampler):
    """Draw classes as in E2, then choose synthetic positions independently."""
    def __init__(self, dataset, batch_size, targets, synthetic_ids=1, batch_shuffle=False):
        super().__init__(dataset, batch_size, targets, batch_shuffle)
        p, _ = batch_size
        if not 0 < synthetic_ids < p:
            raise ValueError("Need both sources in each batch")
        self.synthetic_ids = synthetic_ids
        self.strata = {}
        for name, group in self.groups.items():
            for synthetic in (False, True):
                # OpenGait prefixes each training ID with the dataset name.
                ids = [pid for pid in group if pid.split('-')[-1].startswith('S_') == synthetic]
                if len(ids) < (synthetic_ids if synthetic else p - synthetic_ids):
                    raise ValueError(f"Too few {name} sequences for source {synthetic}")
                self.strata[name, synthetic] = ids

    def __iter__(self):
        p, k = self.batch_size
        while True:
            classes = random.sample(self.pool, p)
            synthetic = set(random.sample(range(p), self.synthetic_ids))
            pairs = [(cls, i in synthetic) for i, cls in enumerate(classes)]
            indices = []
            for pair, group in self.strata.items():
                for pid in random.sample(group, pairs.count(pair)):
                    indices.extend(random.choices(self.dataset.indices_dict[pid], k=k))
            if self.batch_shuffle:
                random.shuffle(indices)
            yield indices


class WeightedCE(losses.CrossEntropyLoss):
    def __init__(self, weights, scale=16, loss_term_weight=1., log_accuracy=True):
        super().__init__(scale=scale, loss_term_weight=loss_term_weight, log_accuracy=log_accuracy)
        self.register_buffer('weights', torch.tensor(weights, dtype=torch.float), persistent=False)

    def forward(self, logits, labels):
        target = labels[:, None].expand(-1, logits.shape[-1])
        ce = F.cross_entropy(logits.float()*self.scale, target, label_smoothing=self.eps, reduction='none')
        weights = self.weights[labels]
        loss = (ce.mean(1) * weights).sum() / weights.sum()
        self.info.update(loss=loss.detach(), accuracy=(logits.argmax(1) == target).float().mean())
        return loss, self.info


class ScoNetBAM(models.ScoNet):
    """Project variant with an auxiliary neutral-vs-rest classifier."""
    def build_network(self, model_cfg):
        super().build_network(model_cfg)
        self.neutral = torch.nn.Linear(model_cfg['SeparateFCs']['out_channels'], 1)

    def forward(self, inputs):
        out = super().forward(inputs)
        if self.training:
            feats = out['training_feat']
            x = feats['triplet']['embeddings'].mean(-1)
            target = (feats['softmax']['labels'] == 1).float()
            feats['bam'] = 0.5 * F.binary_cross_entropy_with_logits(self.neutral(x).flatten().float(), target)
        return out


class ScoNetMix(models.ScoNet):
    """ScoNet whose classifier also sees same-class mixes of real sequences.

    Training only, and only the softmax branch: the triplet loss still gets
    the unmixed embeddings. No extra parameters, so evaluation and
    checkpoints are identical to ScoNet.
    """
    def build_network(self, model_cfg):
        super().build_network(model_cfg)
        self.feature_mix = model_cfg['feature_mix']

    def forward(self, inputs):
        if not self.training:
            return super().forward(inputs)
        ipts, pids, labels, _, seqL = inputs
        classes = {'negative': 0, 'neutral': 1, 'positive': 2}
        label_ids = torch.tensor([classes[x] for x in labels], device=pids.device)
        sils = ipts[0]
        sils = sils.unsqueeze(1) if sils.dim() == 4 else rearrange(sils, 'n s c h w -> n c s h w')
        pooled = self.TP(self.Backbone(sils), seqL, options={"dim": 2})[0]  # [n, c, h, w]
        n = pooled.shape[0]
        source, partner = partners(label_ids, pids)
        if len(source):
            source, partner = source.to(pooled.device), partner.to(pooled.device)
            pooled = torch.cat([pooled, mix(pooled[source], pooled[partner], self.feature_mix)])
            label_ids = torch.cat([label_ids, label_ids[source]])
        embed = self.FCs(self.HPP(pooled))
        _, logits = self.BNNecks(embed)
        return {
            'training_feat': {
                'triplet': {'embeddings': embed[:n], 'labels': pids},
                'softmax': {'logits': logits, 'labels': label_ids},
            },
            'visual_summary': {'image/sils': rearrange(sils, 'n c s h w -> (n s) c h w')},
            'inference_feat': {'embeddings': logits[:n]},
        }


def install():
    sampler.RepeatSampler = RepeatSampler
    sampler.SourceBalancedSampler = SourceBalancedSampler
    losses.WeightedCE = WeightedCE
    models.ScoNetBAM = ScoNetBAM
    models.ScoNetMix = ScoNetMix
    models.DRF = DRF
    models.ScoNetDRFFusion = ScoNetDRFFusion
