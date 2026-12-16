"""Connected-region evolution and resource allocation inside the corrective decoder."""

import math

from scipy.ndimage import label
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .region_game import LongHorizonRegionalGameDecoder, apply_cat_chunked, apply_concept_chunked


class PopulationRegionalGameDecoder(LongHorizonRegionalGameDecoder):
    """Keep shared attention resources separate from independent semantic masks."""

    def __init__(self, encoder_channels, query_dimension, width=24, rounds=24, margin=8, *,
                 spatial_state_update=False):
        super().__init__(encoder_channels, query_dimension, width, rounds, margin,
                         spatial_state_update=spatial_state_update)
        self.region_embedding = nn.Linear(2 * width + 4, width)
        self.birth_embedding = nn.Parameter(torch.zeros(width))
        self.cooperative_attention = nn.MultiheadAttention(width, 1, bias=False, batch_first=True)
        self.token_norm = nn.LayerNorm(width)
        self.demand = nn.Linear(width, 1)
        self.voxel_query = nn.Conv3d(2 * width, width, 1, bias=False)
        self.region_key = nn.Linear(width, width, bias=False)
        self.resource_strength = nn.Conv3d(width, 1, 1)
        nn.init.constant_(self.resource_strength.bias, -2)

    def population_payoff(self, spatial, hidden, current, relations, support, payoff, resources):
        tokens, counts = self._region_tokens(spatial, hidden, current, support)
        sizes = torch.as_tensor(counts, device=tokens.device) + 1
        classes = torch.arange(len(counts), device=tokens.device).repeat_interleave(sizes)
        tokens, extra_ctx = self._contextualize_with_spatial(tokens, classes, sizes, relations,
                                                             spatial, hidden)
        demand = F.softplus(self.demand(tokens).squeeze(-1)).float()
        class_demand = torch.zeros(len(sizes), device=tokens.device, dtype=torch.float32).index_add(0, classes, demand) / sizes
        exclusive = relations.index_select(-1, self.exclusive_index.reshape(1)).squeeze(-1).float()
        pressure = exclusive @ class_demand / exclusive.sum(1).clamp_min(1)

        use_ckpt = (self.config.get('checkpoint_rounds', False)
                    and self.training and torch.is_grad_enabled())
        if use_ckpt:
            correction, fresh = checkpoint(
                self._voxel_resource_correction, spatial, hidden, tokens, pressure,
                support, resources, counts, use_reentrant=False, preserve_rng_state=False)
        else:
            correction, fresh = self._voxel_resource_correction(
                spatial, hidden, tokens, pressure, support, resources, counts)
        extra = dict(resources=fresh, component_counts=counts, population_correction=correction)
        if extra_ctx is not None:
            extra['spatial_context'] = extra_ctx
        return payoff + correction, fresh, extra

    def _voxel_resource_correction(self, spatial, hidden, tokens, pressure, support, resources, counts):
        keys = self.region_key(tokens).float().split(tuple(count + 1 for count in counts))
        logits = []
        chunk = 4 if self.config.get('calibrated_multiscale', False) else max(1, len(counts))
        offset = 0
        for start in range(0, len(counts), chunk):
            stop = min(len(counts), start + chunk)
            q_part = self.voxel_query(
                torch.cat((spatial[start:stop], hidden[start:stop]), dim=1)).flatten(2).float()
            for local_idx in range(stop - start):
                idx = offset + local_idx
                vector = q_part[local_idx]
                members = keys[idx]
                scores = members @ vector / math.sqrt(vector.shape[0])
                logits.append(torch.logsumexp(scores, dim=0) - math.log(counts[idx] + 1) - pressure[idx])
            offset = stop
        logits = torch.stack(logits).reshape_as(support)
        logits = logits.masked_fill(~support, -torch.inf)
        fresh = torch.cat((logits, torch.zeros_like(logits[:1]))).softmax(dim=0)
        if resources is not None:
            fresh = .5 * (fresh + resources)
        background = fresh[-1:].clamp_min(1e-6)
        evidence = (fresh[:-1].clamp_min(1e-6).log() - background.log()).tanh()
        strength = apply_concept_chunked(
            self.resource_strength, hidden, chunk_size=chunk, use_ckpt=False).squeeze(1).float().sigmoid()
        return strength * evidence, fresh

    def _contextualize_with_spatial(self, tokens, classes, sizes, relations, spatial, hidden):
        return self.contextualize_regions(tokens, classes, sizes, relations), None

    def contextualize_regions(self, tokens, classes, sizes, relations):
        # Balance attention mass across classes with different fragment counts.
        correction = sizes[classes].log().to(tokens)
        attention, _ = self.cooperative_attention(tokens[None], tokens[None], tokens[None],
            attn_mask=(-correction[None, :]).expand(len(tokens), -1), need_weights=False)
        return self.token_norm(tokens + attention[0])

    def _region_tokens(self, spatial, hidden, current, support):
        components = (current.detach() >= .5).cpu().numpy()
        axes = [torch.linspace(-1, 1, size, device=hidden.device, dtype=hidden.dtype)
                if size > 1 else hidden.new_zeros(1) for size in current.shape[1:]]
        coordinates = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=-1).flatten(0, 2)
        fields = torch.cat((spatial, hidden), dim=1).flatten(2).transpose(1, 2)
        tokens, counts = [], []
        for mask, values, probability, eligible in zip(components, fields, current, support):
            regions, count = self.region_components(mask)
            counts.append(count)
            indices = torch.as_tensor(regions.ravel(), device=hidden.device, dtype=torch.long)
            values_f = torch.cat((values, coordinates), dim=1).float()
            prob_f = probability.flatten().float()
            # The birth query pools unexplained voxels in the image-derived search support.
            birth = eligible.flatten().float() * (indices == 0) * (.05 + prob_f)
            weight = torch.where(indices == 0, birth, prob_f)
            buckets = count + 1
            if buckets <= 64:
                # Exact FP32 Tensor-Core pooling avoids bfloat16 atomic contention and mantissa drift.
                indicator = F.one_hot(indices, buckets).to(dtype=torch.float32).T
                w_mat = indicator * weight[None, :]
                mass = w_mat.sum(dim=1)
                total = w_mat @ values_f
            else:
                mass = weight.new_zeros(buckets).index_add(0, indices, weight)
                total = values_f.new_zeros(buckets, values_f.shape[1]).index_add(
                    0, indices, values_f * weight[:, None])
            pooled = (total + 1e-6 * values_f.mean(dim=0)) / (mass[:, None] + 1e-6)
            descriptor = torch.cat((pooled, mass.log1p()[:, None] / math.log1p(len(values_f))), dim=1)
            projected = self.region_embedding(descriptor.to(hidden.dtype))
            tokens.append(torch.cat((projected[:1] + self.birth_embedding, projected[1:])))
        return torch.cat(tokens), tuple(counts)

    def region_components(self, mask):
        return label(mask)


class BoundaryCorrectivePopulationDecoder(PopulationRegionalGameDecoder):
    """Use local state and neighboring evidence to revise boundary memberships."""

    def __init__(self, encoder_channels, query_dimension, width=24, rounds=24, margin=8, *,
                 spatial_state_update=False, deep_boundary=False):
        super().__init__(encoder_channels, query_dimension, width, rounds, margin,
                         spatial_state_update=spatial_state_update)
        if deep_boundary:
            groups = 8 if width % 8 == 0 else max(1, width // 4)
            self.boundary_edit = nn.Sequential(
                nn.Conv3d(width + 2, width, 3, padding=1),
                nn.GroupNorm(groups, width),
                nn.SiLU(),
                nn.Conv3d(width, width, 3, padding=1),
                nn.GroupNorm(groups, width),
                nn.SiLU(),
                nn.Conv3d(width, 2, 1),
            )
        else:
            self.boundary_edit = nn.Sequential(
                nn.Conv3d(width + 2, width, 3, padding=1),
                nn.SiLU(),
                nn.Conv3d(width, 2, 1),
            )
        nn.init.zeros_(self.boundary_edit[-1].weight)
        nn.init.zeros_(self.boundary_edit[-1].bias)

    def edit_logits(self, hidden, current, logits):
        use_ckpt = (self.config.get('checkpoint_rounds', False)
                    and self.training and torch.is_grad_enabled())
        if self.config.get('calibrated_multiscale', False):
            voxels = hidden[0, 0].numel()
            chunk = 1 if (hidden.shape[0] > 8 or voxels > 250_000) else 2
            delta = apply_cat_chunked(
                self.boundary_edit,
                (hidden, current[:, None].to(hidden), (logits[:, None] / 4).tanh().to(hidden)),
                chunk_size=chunk, use_ckpt=use_ckpt,
            ).float()
        else:
            evidence = torch.cat((hidden, current[:, None].to(hidden),
                                  (logits[:, None] / 4).tanh().to(hidden)), dim=1)
            delta = self.boundary_edit(evidence).float()
        return super().edit_logits(hidden, current, logits) + delta


def boundary_error_loss(result, target, valid, boundary):
    """Give wrong assignments extra weight within a class-balanced boundary loss."""
    from .moe_training import class_balanced_mean

    errors = (result['previous'].detach() >= .5) != target.bool()
    error_weight = 1 + 3 * errors.float()
    loss = F.binary_cross_entropy_with_logits(result['logits'], target.float(), reduction='none')
    return class_balanced_mean((loss * error_weight)[:, None], target[:, None],
                               (boundary & valid)[:, None])


def calibrated_boundary_error_loss(result, target, valid, boundary):
    """Error-weighted BCE over the 1-voxel boundary band without 50/50 prior distortion."""
    errors = (result['previous'].detach() >= .5) != target.bool()
    error_weight = 1.0 + 3.0 * errors.float()
    loss = F.binary_cross_entropy_with_logits(result['logits'].float(), target.float(), reduction='none')
    eligible = boundary & valid
    mass = eligible.flatten(1).sum(1)
    known = mass > 0
    per_case = (loss * error_weight * eligible).flatten(1).sum(1) / mass.clamp_min(1)
    return (per_case * known).sum() / known.sum().clamp_min(1)
