"""Crossed controls. joint=True enables peer messages only, False the liver landmark only."""
import torch
from torch import nn
from torch.nn import functional as F


def volume_features(start, final, image):
    """Use whole-volume statistics before chunking. Axes follow the input grid."""
    if start.shape != final.shape or final.ndim != 4 or image.shape != (3, *final.shape[1:]):
        raise ValueError("Expected matching concept logits and a three-window CT")
    dims = final.shape[1:]
    count = len(start)
    flat = final.float().flatten(1)
    # A soft spatial landmark still exists when all foreground scores are negative.
    axes = [torch.linspace(-1, 1, n, device=flat.device) for n in dims]
    scale = flat.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-4)
    standardized = (flat - flat.mean(dim=1, keepdim=True)) / scale
    peak = flat.amax(1, keepdim=True)
    mass = (flat - peak).exp().view_as(final)
    center = []
    for i, axis in enumerate(axes):
        marginal = mass.sum(tuple(j + 1 for j in range(3) if j != i))
        center.append((marginal * axis).sum(1) / marginal.sum(1))
    pooled = F.avg_pool3d(final.float()[None], 5, 1, 2, count_include_pad=False)[0]
    smooth = F.avg_pool3d(image.float()[None], 5, 1, 2, count_include_pad=False)[0]
    own = torch.stack((start.float().flatten(1), flat, flat - peak, standardized,
                       flat - pooled.flatten(1), peak.expand_as(flat)), -1)
    xyz = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    common = torch.cat((image.flatten(1).T, smooth.flatten(1).T, xyz), -1)
    return own.transpose(0, 1), common, torch.stack(center, -1).view(count, 3)


class RegionalResponse(nn.Module):
    """Refine all active regions together. The independent control only sees itself."""

    def __init__(self, vocab_size, joint=True, width=48):
        super().__init__()
        self.joint = joint
        self.concept = nn.Embedding(vocab_size, 12)
        self.encode = nn.Sequential(nn.Linear(6 + 9 + 3 + 12, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU())
        self.message = nn.Linear(12, 8, bias=False)
        self.update = nn.Sequential(nn.Linear(width + 2 + 8 + 3, width), nn.SiLU(),
                                    nn.Linear(width, 4))

    def forward(self, own, image, centers, ids, anchor, rounds=3):
        """Shapes are (points, regions, features), (points, 9), (regions, 3)."""
        if rounds < 1 or own.shape[1] != len(ids):
            raise ValueError("Expected at least one step and one ID per region")
        n, k = own.shape[:2]
        identity = self.concept(ids)
        shared = image[:, None].expand(-1, k, -1)
        offset = shared[..., -3:] - centers[None]
        condition = torch.cat((own, shared, offset, identity[None].expand(n, -1, -1)), -1)
        state = self.encode(condition)
        origin = own[..., 1]
        last = current = origin
        values = self.message(identity)
        # Competitors send soft occupancy and identity before a hard mask is formed.
        reference = centers if self.joint else centers[anchor:anchor + 1]
        geometry = shared[..., -3:] - reference[None]
        trajectory = []
        for _ in range(rounds):
            prob = current.sigmoid()
            signals = prob[..., None] * values
            peer = signals.sum(1, keepdim=True) - signals if self.joint and k > 1 else signals
            inputs = torch.cat((state, current[..., None], (current-last)[..., None],
                                peer, geometry), -1)
            scores = self.update(inputs).float()
            # The three learned weights choose how much to retain, revise or restore.
            weights = scores[..., :3].softmax(-1)
            options = torch.stack((current, scores[..., 3], last), -1)
            last, current = current, (weights * options).sum(-1)
            trajectory.append(current)
        return torch.stack(trajectory)


def response_loss(trajectory, target, weight, known):
    """Inverse probability weights correct spatial oversampling during training."""
    valid = known.bool()
    if not valid.any():
        raise ValueError("No annotated concepts")
    pred = trajectory[..., valid]
    truth = target[:, valid].float().expand_as(pred)
    w = weight[None, :, None]
    prob = pred.sigmoid()
    ce = F.binary_cross_entropy_with_logits(pred, truth, reduction="none")
    dice = (2 * (w * truth * prob).sum(1) + 1e-5) / ((w * (truth + prob)).sum(1) + 1e-5)
    return 1 - dice.mean() + (w * ce).mean()
