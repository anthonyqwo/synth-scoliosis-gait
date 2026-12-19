"""Same-class mixing of real sequences in feature space (E18, E19).

ScoNet pools each sequence over time with an element-wise max, so the max of
two pooled feature maps equals the pooled map of the two frame sets joined
together. 'max' therefore builds the sequence a model would see if two real
people of the same class were recorded as one; 'lerp' is the usual convex
mix. Both stay inside the real feature distribution: no rendering, no warp.

Every class is mixed the same way, so "was mixed" carries no class information.
"""
import torch


def partners(labels, pids, generator=None):
    """Pair each sample with a random same-class sample of another identity.

    labels, pids: 1-D integer tensors of equal length. Returns two index
    tensors (source, partner); samples with no valid partner are left out.
    """
    labels = torch.as_tensor(labels).cpu()
    pids = torch.as_tensor(pids).cpu()
    source, partner = [], []
    for i in range(len(labels)):
        options = torch.nonzero((labels == labels[i]) & (pids != pids[i])).flatten()
        if len(options):
            pick = torch.randint(len(options), (1,), generator=generator).item()
            source.append(i)
            partner.append(options[pick].item())
    return torch.tensor(source, dtype=torch.long), torch.tensor(partner, dtype=torch.long)


def mix(a, b, mode, generator=None):
    """Mix two feature batches of equal shape [m, ...]."""
    if mode == 'max':
        return torch.maximum(a, b)
    if mode == 'lerp':
        lam = 0.2 + 0.6 * torch.rand(a.shape[0], generator=generator)
        lam = lam.to(a.device, a.dtype).view(-1, *[1] * (a.dim() - 1))
        return lam * a + (1 - lam) * b
    raise ValueError(f'Unknown feature_mix {mode}')
