"""Spatial recurrent refinement using frozen expert evidence on the native CT lattice."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .moe_head import EXPERTS, segmentation_loss

CAPACITIES = {'compact': (64, 24), 'large': (192, 96)}


class SpatialBlock(nn.Module):
    def __init__(self, channels, inner, dilation=1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels, inner, 1), nn.SiLU(),
            nn.Conv3d(inner, inner, 3, padding=dilation, dilation=dilation), nn.SiLU(),
            nn.Conv3d(inner, channels, 1),
        )

    def forward(self, value):
        return value + self.layers(value)


class Round(NamedTuple):
    mask: torch.Tensor
    routes: torch.Tensor
    hidden: torch.Tensor
    proposal: torch.Tensor
    prior: torch.Tensor
    expert_logits: torch.Tensor
    utility: torch.Tensor
    update_gain: torch.Tensor
    coverage: torch.Tensor
    cooperation: tuple | None


class DeformableExpertAttention(nn.Module):
    """Sample each expert map at recurrently predicted native-voxel offsets."""

    def __init__(self, width, points=3, max_offset=4):
        super().__init__()
        self.points, self.max_offset = points, max_offset
        self.offsets = nn.Conv3d(width, 3*points, 1)
        self.attention = nn.Conv3d(width, len(EXPERTS)*(points+1), 1)

    def forward(self, hidden, evidence, coverage, grid):
        weights = self.attention(hidden).float().unflatten(1, (self.points+1, len(EXPERTS))).softmax(1)
        offsets = self.offsets(hidden).float().unflatten(1, (self.points, 3))
        shape = evidence.shape[-3:]
        scale = evidence.new_tensor([2/max(size-1, 1) if size > 1 else 0 for size in reversed(shape)])
        numerator = evidence * weights[:, 0]
        mass = coverage * weights[:, 0]
        maps = torch.cat((evidence, coverage.to(evidence)), dim=1)
        for point, offset in enumerate(offsets.unbind(1), start=1):
            sample_grid = grid + self.max_offset * offset.tanh().movedim(1, -1) * scale
            values, support = F.grid_sample(maps, sample_grid, mode='bilinear', align_corners=True).chunk(2, dim=1)
            numerator = numerator + values * weights[:, point]
            mass = mass + support * weights[:, point]
        return numerator / mass.clamp_min(1e-6), mass > 1e-6


class SpatialDynamicMoEHead(nn.Module):
    """A convolutional recurrent head that learns when to retain each voxel."""

    def __init__(self, capacity='large', *, image_only_encoder=False):
        super().__init__()
        width, inner = CAPACITIES[capacity]
        experts = len(EXPERTS)
        self.encoder = nn.Sequential(
            nn.Conv3d(2 if image_only_encoder else 2 + 2*experts, width, 3, padding=1), nn.SiLU(),
            SpatialBlock(width, inner, dilation=2),
            SpatialBlock(width, inner, dilation=4),
        )
        self.transition = nn.Conv3d(2*width + experts + 2, 2*width, 1)
        self.recurrent = SpatialBlock(width, inner)
        self.attention = DeformableExpertAttention(width)
        self.gates = nn.Sequential(nn.Conv3d(width, width, 1), nn.SiLU(), nn.Conv3d(width, experts, 1))
        self.expert_adapters = nn.Conv3d(width, experts, 1)
        self.proposal = nn.Sequential(nn.Conv3d(width + 1, width, 1), nn.SiLU(), nn.Conv3d(width, 1, 1))
        self.quality = nn.Sequential(nn.Conv3d(width + 2, width, 1), nn.SiLU(), nn.Conv3d(width, 1, 1))

    def halo(self, steps):
        return 7 + steps

    tile_alignment = 1

    def encode(self, inputs):
        return self.encoder(inputs)

    def encode_observation(self, image, heatmap, evidence, coverage):
        return self.encode(torch.cat((image, heatmap, evidence, coverage.to(image)), dim=1))

    def refine_hidden(self, hidden, spatial, prior):
        return hidden

    def offer(self, hidden, expert_mix, current, first):
        delta = self.proposal(torch.cat((hidden, expert_mix), dim=1))
        return expert_mix + delta if first else current + delta

    def make_proposal(self, hidden, routes, expert_logits, prior, first, cooperate):
        mixed = (routes * expert_logits).sum(1, keepdim=True)
        return self.offer(hidden, mixed, prior, first).float(), None

    def evolve(self, image, heatmap, evidence, coverage, steps, *, quality_details=False,
               cooperate=True, refine_attention=True):
        evidence = evidence.masked_fill(~coverage, 0)
        spatial = self.encode_observation(image, heatmap, evidence, coverage)
        hidden = torch.zeros_like(spatial)
        current = torch.zeros_like(image)
        routes = torch.zeros_like(evidence)
        axes = [torch.linspace(-1, 1, size, device=image.device) if size > 1 else image.new_zeros(1)
                for size in image.shape[-3:]]
        grid = torch.stack(torch.meshgrid(*axes, indexing='ij')[::-1], dim=-1)[None]
        for step in range(steps):
            first = step == 0
            prior = current
            phase = torch.full_like(prior, float(first))
            inputs = torch.cat((spatial, hidden, routes, prior.sigmoid(), phase), dim=1)
            reset, update = self.transition(inputs).chunk(2, dim=1)
            candidate_hidden = self.recurrent(spatial + reset.sigmoid() * hidden).tanh()
            hidden = torch.lerp(hidden, candidate_hidden, update.sigmoid())
            if not first and refine_attention:
                hidden = self.refine_hidden(hidden, spatial, prior)
            utility = self.gates(hidden).float()
            aligned, available = self.attention(hidden, evidence, coverage, grid)
            positive = utility.tanh().clamp_min(0) * available
            routes = positive / positive.sum(1, keepdim=True).clamp_min(1)
            expert_logits = torch.logit(aligned.clamp(.02, .98)) + self.expert_adapters(hidden).float()
            proposal, cooperation = self.make_proposal(hidden, routes, expert_logits, prior, first, cooperate)
            update_gain = self.quality(torch.cat((hidden, prior.sigmoid(), proposal.sigmoid()), dim=1)).float()
            if first:
                current = proposal
            else:
                accept = (update_gain > 0).to(proposal)
                if self.training:
                    soft = update_gain.sigmoid()
                    accept = accept + (soft - soft.detach())
                current = prior + accept * (proposal - prior)
            if quality_details:
                yield Round(current, routes, hidden, proposal, prior, expert_logits, utility, update_gain, available, cooperation)
            else:
                yield current, routes

    def routing_objective(self, step, result, core, target, valid=True):
        """Train utility from the counterfactual that adds an expert to its peers."""
        with torch.no_grad():
            hidden = result.hidden[core]
            prior = result.prior[core]
            votes = result.expert_logits[core]
            routes = result.routes[core]
            # Compare each expert to the mixture remaining after removing it.
            contributions = routes * votes
            remaining = contributions.sum(1, keepdim=True) - contributions
            peers = (routes.sum(1, keepdim=True) - routes).clamp_min(0)
            gains = []
            for other, mass, expert in zip(remaining.split(1, 1), peers.split(1, 1), votes.split(1, 1)):
                without = self.offer(hidden, other, prior, step == 0)
                with_expert = self.offer(hidden, (other + .5*expert)/(mass + .5).clamp_min(1),
                                         prior, step == 0)
                gains.append(self.error_gain(without, with_expert, target))
        return self.balanced_error(
            F.smooth_l1_loss(result.utility[core], torch.cat(gains, dim=1), reduction='none'),
            target, result.coverage[core] & valid)

    def objectives(self, step, result, core, target):
        """Train expert utility and the proposed update against their actual alternatives."""
        mask = segmentation_loss(result.mask[core], target)
        route = self.routing_objective(step, result, core, target)
        team_loss = mask.new_zeros(())
        if result.cooperation is not None:
            solo, joint, value, has_peers = (item[core] for item in result.cooperation)
            solo_correct = (solo.detach() >= 0) == target.bool()
            joint_correct = (joint.detach() >= 0) == target.bool()
            changed_decision = solo_correct != joint_correct
            hard_gain = joint_correct.to(target) - solo_correct.to(target)
            soft_gain = self.error_gain(solo.detach(), joint.detach(), target)
            gain = torch.where(changed_decision, hard_gain, .25*soft_gain)
            uncertain = has_peers & ((solo.detach().abs() <= 2) | ~solo_correct | changed_decision)
            team_loss = self.balanced_error(F.smooth_l1_loss(value, gain, reduction='none'), target, uncertain)
            joint_error = F.binary_cross_entropy_with_logits(joint, target, reduction='none')
            team_loss = team_loss + self.balanced_error(joint_error, target, uncertain)
        if step == 0:
            return mask, route, team_loss
        proposal = result.proposal[core]
        gain = self.error_gain(result.prior[core].detach(), proposal.detach(), target)
        correction = self.balanced_error(
            F.smooth_l1_loss(result.update_gain[core], gain, reduction='none'), target, True)
        return mask, route, segmentation_loss(proposal, target) + correction + team_loss

    @staticmethod
    def error_gain(before, after, target):
        previous = F.binary_cross_entropy_with_logits(before.float(), target, reduction='none')
        proposed = F.binary_cross_entropy_with_logits(after.float(), target, reduction='none')
        return (previous - proposed).tanh()

    @staticmethod
    def balanced_error(error, target, support):
        foreground = target.bool() & support
        background = ~target.bool() & support
        return ((error * foreground).sum() / foreground.sum().clamp_min(1)
                + (error * background).sum() / background.sum().clamp_min(1)) / 2
