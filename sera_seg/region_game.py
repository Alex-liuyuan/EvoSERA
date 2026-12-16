"""Recurrent regional competition and cooperation inside the segmentation decoder."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .exploration import initial_neighborhood
from .network import RELATION_KINDS, SegmentationBackbone, relation_tensor


def apply_concept_chunked(module, tensor, *, chunk_size=4, use_ckpt=False):
    """Apply a per-concept Conv3d/GroupNorm module with mathematically exact chunking."""
    if tensor.shape[0] <= chunk_size:
        if use_ckpt:
            return checkpoint(module, tensor, use_reentrant=False, preserve_rng_state=False)
        return module(tensor)
    outputs = []
    for start in range(0, tensor.shape[0], chunk_size):
        part = tensor[start:start + chunk_size]
        outputs.append(checkpoint(module, part, use_reentrant=False, preserve_rng_state=False)
                       if use_ckpt else module(part))
    return torch.cat(outputs, dim=0)


def apply_cat_chunked(module, tensors, *, chunk_size=2, use_ckpt=False):
    """Slice per-concept tensors first and concatenate inside checkpoint to avoid retaining full inputs."""
    n = tensors[0].shape[0]

    def _run(*parts):
        return module(torch.cat(parts, dim=1))

    if n <= chunk_size:
        if use_ckpt:
            return checkpoint(_run, *tensors, use_reentrant=False, preserve_rng_state=False)
        return _run(*tensors)
    outputs = []
    for start in range(0, n, chunk_size):
        sliced = tuple(t[start:start + chunk_size] for t in tensors)
        outputs.append(checkpoint(_run, *sliced, use_reentrant=False, preserve_rng_state=False)
                       if use_ckpt else _run(*sliced))
    return torch.cat(outputs, dim=0)


def _dilate_binary_3d(mask, radius):
    """Fast GPU morphological dilation on [C, Dx, Dy, Dz] bool tensor; respects singleton axes."""
    if radius <= 0:
        return mask
    x = mask[:, None].float()
    dx, dy, dz = mask.shape[1:]
    kx = 3 if dx > 1 else 1
    ky = 3 if dy > 1 else 1
    kz = 3 if dz > 1 else 1
    pad = (kx // 2, ky // 2, kz // 2)
    for _ in range(int(radius)):
        x = F.max_pool3d(x, kernel_size=(kx, ky, kz), stride=1, padding=pad)
    return x[:, 0] > 0.5


def _base_anchored_envelope(initial_prob, support, discovery_prob=None):
    """Anchor dynamic evolution strictly to base-model localization (never full-image search)."""
    c, dx, dy, dz = initial_prob.shape
    flat = initial_prob.flatten(1)
    peak_val = flat.amax(dim=1)[:, None, None, None]
    # Keep high-confidence anchors plus secondary base-model peaks for multi-focal lesions.
    anchor = (initial_prob >= 0.35) | ((initial_prob >= 0.15) & (initial_prob >= 0.5 * peak_val))
    if discovery_prob is not None:
        disc_pos = discovery_prob >= 0.5
        has_strong_init = (initial_prob >= 0.35).flatten(1).any(dim=1)
        has_disc = disc_pos.flatten(1).any(dim=1)
        # If the base initial mask missed a target (< 0.35 everywhere) while the same-backbone
        # GT-free discovery head confidently detects it (>= 0.5), seed the local anchor there
        # so continuous local evolution can reach it without reverting to full-image search.
        rescue_mask = (~has_strong_init) & has_disc
        if rescue_mask.any():
            anchor = torch.where(rescue_mask[:, None, None, None], anchor | disc_pos, anchor)
    empty = ~anchor.flatten(1).any(dim=1)
    if empty.any():
        peak_idx = flat.argmax(dim=1)
        for k in range(c):
            if bool(empty[k].item()):
                idx = int(peak_idx[k].item())
                px = idx // (dy * dz)
                py = (idx % (dy * dz)) // dz
                pz = idx % dz
                anchor[k, px, py, pz] = True
    extent = max(dx, dy, dz)
    step_radius = 6 if dz == 1 else 4
    max_radius = max(10, int(round(0.22 * extent)))
    max_envelope = _dilate_binary_3d(anchor, max_radius) & support
    return anchor, max_envelope, step_radius


class RegionalGameDecoder(SegmentationBackbone):
    """Update each region from current memberships and neighboring region payoffs."""

    def __init__(self, encoder_channels, query_dimension, width=24, rounds=4, margin=8, *,
                 spatial_state_update=False):
        super().__init__(encoder_channels, query_dimension, width)
        if rounds < 2 or margin < 1:
            raise ValueError('A regional game needs at least two rounds and a positive search margin')
        self.config = dict(encoder_channels=dict(encoder_channels), query_dimension=query_dimension,
                           width=width, rounds=rounds, margin=margin)
        if spatial_state_update:
            groups = 8 if (2 * width) % 8 == 0 else max(1, (2 * width) // 4)
            self.state_update = nn.Sequential(
                nn.Conv3d(2 * width + 2, 2 * width, 3, padding=1),
                nn.GroupNorm(groups, 2 * width),
                nn.SiLU(),
                nn.Conv3d(2 * width, 2 * width, 3, padding=1),
            )
            self.config['spatial_state_update'] = True
        else:
            self.state_update = nn.Conv3d(2 * width + 2, 2 * width, 1)
        self.regional_queries = nn.Linear(width, width, bias=False)
        self.regional_keys = nn.Linear(width, width, bias=False)
        self.relationship_bias = nn.Parameter(torch.zeros(len(RELATION_KINDS)))
        self.cooperation = nn.Conv3d(width, 1, 1, bias=False)
        self.competition = nn.Conv3d(width, 1, 1)
        self.background = nn.Conv3d(width, 1, 1)
        self.region_payoff = nn.Conv3d(width, 1, 1)
        self.update_strength = nn.Conv3d(width, 1, 1)
        self.register_buffer('exclusive_index', torch.tensor(RELATION_KINDS.index('exclusive')),
                             persistent=False)

    def _run_state_update(self, spatial, hidden, current, initial):
        if self.config.get('calibrated_multiscale', False):
            use_ckpt = (self.config.get('checkpoint_rounds', False)
                        and self.training and torch.is_grad_enabled())
            voxels = spatial[0, 0].numel()
            chunk = 1 if (len(spatial) > 8 or voxels > 250_000) else 2
            update = apply_cat_chunked(
                self.state_update,
                (spatial, hidden, current[:, None].to(spatial), initial[:, None].to(spatial)),
                chunk_size=chunk, use_ckpt=use_ckpt,
            )
        else:
            state_in = torch.cat((spatial, hidden, current[:, None].to(spatial),
                                  initial[:, None].to(spatial)), dim=1)
            update = self.state_update(state_in)
        gate, candidate = update.chunk(2, dim=1)
        return torch.lerp(hidden, candidate.tanh(), gate.sigmoid())

    def evolve(self, features, queries, initial, relations, support, *, interact=True, population=True,
               initial_logits=None, rounds=None, adaptive_stop=False, min_rounds=2, max_rounds=None,
               stop_keep_streak=2, stop_min_confidence=0.70, stop_max_error=0.12, stop_min_gain=0.02,
               stop_mask_tol=1e-4):
        """Yield each round's logits, probabilities and directly applied regional payoffs."""
        projected = self.project_features(features)
        use_ckpt = (self.config.get('checkpoint_rounds', False)
                    and self.training and torch.is_grad_enabled())
        if use_ckpt:
            spatial = checkpoint(lambda p: self.spatial_features(features, p), projected,
                                 use_reentrant=False, preserve_rng_state=False)
        else:
            spatial = self.spatial_features(features, projected)
        query = self.query_normalization(self.query(queries))
        scale, bias = self.query_modulation(query).chunk(2, dim=-1)
        modulated = spatial * (1 + scale.tanh()[:, :, None, None, None]) + bias[:, :, None, None, None]
        if self.config.get('calibrated_multiscale', False) and (len(initial) > 4 or use_ckpt):
            voxels = modulated[0, 0].numel()
            c_chunk = 1 if (len(initial) > 8 or voxels > 250_000) else 2
            spatial = apply_concept_chunked(self.concept_decoder, modulated, chunk_size=c_chunk, use_ckpt=use_ckpt)
        else:
            spatial = self.concept_decoder(modulated)
        hidden = torch.zeros_like(spatial)
        initial = initial.float()
        base_logits = (torch.logit(initial.clamp(1e-4, 1 - 1e-4))
                       if initial_logits is None else initial_logits.float())
        current = initial
        logits = base_logits
        rollback_logits = base_logits
        edge = relations.bool().any(dim=-1)
        exclusive = relations.index_select(-1, self.exclusive_index.reshape(1)).squeeze(-1)
        background = self.background(spatial).squeeze(1).float().tanh()
        resources = None
        transition_context = self.transition_context(features)
        transactional = self.config.get('transactional_undo', False)
        per_concept_undo = self.config.get('per_concept_undo', False)
        snapshot = None
        if transactional and per_concept_undo:
            snap_available = torch.zeros(len(initial), dtype=torch.bool, device=logits.device)
            snap_hidden = hidden.clone()
            snap_logits = logits.clone()
            snap_current = current.clone()
            snap_resources = None
            last_committed_action = torch.full((len(initial),), -1, dtype=torch.long, device=logits.device)
            blocked_action = torch.full((len(initial),), -1, dtype=torch.long, device=logits.device)
        min_r = max(1, int(min_rounds))
        if adaptive_stop:
            base_max = self.config['rounds'] if rounds is None else rounds
            horizon = max(min_r, int(max_rounds if max_rounds is not None else base_max))
        else:
            horizon = self.config['rounds'] if rounds is None else rounds
        if horizon < 1:
            raise ValueError('An evolution trajectory requires a positive horizon')
        cal_mode = self.config.get('calibrated_multiscale', False)
        if cal_mode:
            disc_field = features.get('discovery') if isinstance(features, dict) else None
            disc_prob = disc_field.detach().float().sigmoid() if disc_field is not None else None
            anchor_seed, max_envelope, step_radius = _base_anchored_envelope(
                initial, support, discovery_prob=disc_prob)
        else:
            anchor_seed, max_envelope, step_radius = None, support, 0
        prev_plan_logits = None
        keep_streak = 0
        for round_idx in range(horizon):
            previous_state = (hidden, resources, logits, current)
            if cal_mode:
                # Continuous wavefront evolution starting from base-model localization,
                # expanding locally along the current mask contour without full-image search.
                frontier_base = (current.detach() >= 0.5) | anchor_seed
                active_support = _dilate_binary_3d(frontier_base, step_radius) & max_envelope
            else:
                active_support = support
            if cal_mode:
                hidden = self._run_state_update(spatial, hidden, current, initial)
            elif use_ckpt:
                hidden = checkpoint(self._run_state_update, spatial, hidden, current, initial,
                                    use_reentrant=False, preserve_rng_state=False)
            else:
                hidden = self._run_state_update(spatial, hidden, current, initial)
            unary = self.region_payoff(hidden).squeeze(1).float()
            cooperation = torch.zeros_like(unary)
            competition = torch.zeros_like(unary)
            if interact:
                probability = current[:, None].to(hidden)
                region = (hidden * probability).flatten(2).sum(-1)
                region = region / probability.flatten(2).sum(-1).clamp_min(1)
                affinity = self.regional_queries(region) @ self.regional_keys(region).T
                affinity = affinity / self.config['width']**.5 + relations @ self.relationship_bias
                links = affinity.sigmoid() * edge
                exchanged = links @ region
                exchanged = exchanged / edge.sum(1, keepdim=True).clamp_min(1)
                cooperation = self.cooperation((exchanged[:, :, None, None, None] * hidden)).squeeze(1).float()
                contenders = torch.einsum('ij,jxyz->ixyz', (links * exclusive).float(), current)
                competition = contenders * self.competition(hidden).squeeze(1).float().sigmoid()
            payoff = unary + cooperation - competition - background
            extra = {}
            if population:
                text_ctx = (
                    (features['text_encoder_tokens'], features.get('text_token_mask'), features['modality_tokens'])
                    if ('text_encoder_tokens' in features and 'modality_tokens' in features)
                    else None
                )
                self._active_text_context = text_ctx
                try:
                    payoff, resources, extra = self.population_payoff(
                        spatial, hidden, current, relations, active_support, payoff, resources)
                finally:
                    self._active_text_context = None
                spatial_context = extra.pop('spatial_context', None)
                if spatial_context is not None:
                    hidden = hidden + spatial_context.to(hidden)
            if transactional:
                transition_options = {'rollback_available': snap_available if per_concept_undo else snapshot is not None}
            else:
                transition_options = {}
            if cal_mode:
                transition_options['spatial'] = spatial
                transition_options['round_idx'] = round_idx
                transition_options['horizon'] = horizon
                transition_options['prev_plan_logits'] = prev_plan_logits
                if transactional and per_concept_undo:
                    transition_options['blocked_action'] = blocked_action
            result = self.transition(hidden, current, logits, payoff, active_support, rollback_logits,
                                     context=transition_context, **transition_options)
            logits = torch.where(active_support, result['logits'], logits if cal_mode else base_logits)
            current = torch.where(active_support, result['mask'], current if cal_mode else initial)
            if transactional and per_concept_undo:
                restore = result['restore'].bool()
                commit = result['commit'].bool()
                if restore.ndim == 0:
                    restore = restore.expand(len(initial))
                if commit.ndim == 0:
                    commit = commit.expand(len(initial))
                if (restore & ~snap_available).any():
                    raise RuntimeError('UNDO selected without a committed state')
                if restore.any():
                    r5 = restore[:, None, None, None, None]
                    r4 = restore[:, None, None, None]
                    if self.config.get('calibrated_multiscale', False):
                        hidden = torch.where(r5, 0.5 * (snap_hidden + hidden), hidden)
                    else:
                        hidden = torch.where(r5, snap_hidden, hidden)
                    logits = torch.where(r4, snap_logits, logits)
                    current = torch.where(r4, snap_current, current)
                    if resources is not None and snap_resources is not None:
                        if restore.all():
                            resources = snap_resources
                        else:
                            fg_res = torch.where(r4, snap_resources[:-1], resources[:-1])
                            bg_res = (1.0 - fg_res.sum(0, keepdim=True)).clamp_min(1e-6)
                            combined = torch.cat((fg_res, bg_res), dim=0)
                            resources = combined / combined.sum(0, keepdim=True).clamp_min(1e-6)
                    snap_available = snap_available & ~restore
                    rollback_logits = torch.where(r4, logits, rollback_logits)
                    blocked_action = torch.where(restore, last_committed_action, blocked_action)
                c_mask = commit & ~restore
                if c_mask.any():
                    c5 = c_mask[:, None, None, None, None]
                    c4 = c_mask[:, None, None, None]
                    snap_hidden = torch.where(c5, previous_state[0], snap_hidden)
                    snap_logits = torch.where(c4, previous_state[2], snap_logits)
                    snap_current = torch.where(c4, previous_state[3], snap_current)
                    prev_res = previous_state[1]
                    if prev_res is not None:
                        if snap_resources is None:
                            snap_resources = prev_res.clone()
                        else:
                            fg_snap = torch.where(c4, prev_res[:-1], snap_resources[:-1])
                            bg_snap = (1.0 - fg_snap.sum(0, keepdim=True)).clamp_min(1e-6)
                            snap_combined = torch.cat((fg_snap, bg_snap), dim=0)
                            snap_resources = snap_combined / snap_combined.sum(0, keepdim=True).clamp_min(1e-6)
                    snap_available = snap_available | c_mask
                    rollback_logits = torch.where(c4, previous_state[2], rollback_logits)
                    if 'decision' in result:
                        last_committed_action = torch.where(c_mask, result['decision'], last_committed_action)
                    blocked_action = torch.where(c_mask, torch.full_like(blocked_action, -1), blocked_action)
            elif transactional:
                if result['restore'].item():
                    if snapshot is None:
                        raise RuntimeError('UNDO selected without a committed state')
                    hidden, resources, logits, current = snapshot
                    snapshot = None
                    rollback_logits = logits
                elif result['commit'].item():
                    snapshot = previous_state
                    rollback_logits = previous_state[2]
            else:
                rollback_logits = result.get('rollback_logits', rollback_logits)
            if 'next_plan_logits' in result:
                prev_plan_logits = result['next_plan_logits']
            step_num = round_idx + 1
            with torch.no_grad():
                hard_flips = int(((previous_state[2] >= 0) != (logits >= 0)).sum().item())
                prob_delta = float((current - previous_state[3]).abs().mean().item())
            stopped_early = False
            stop_reason = None
            if adaptive_stop:
                with torch.no_grad():
                    all_keep = (bool(result['decision'].eq(0).all().item())
                                if 'decision' in result
                                else (hard_flips == 0 and prob_delta <= stop_mask_tol))
                    plan_wants_keep = (bool(result['planned_next_action'].eq(0).all().item())
                                       if 'planned_next_action' in result else True)
                    max_pos_gain = (float(result['predicted_gains'][:, 1:].amax().item())
                                    if ('predicted_gains' in result and result['predicted_gains'].shape[1] > 1)
                                    else 0.0)
                    if 'mask_confidence' in result:
                        conf_vec = result['mask_confidence'].detach().float()
                        if 'predicted_iou' in result:
                            conf_vec = torch.minimum(conf_vec, result['predicted_iou'].detach().float())
                        min_conf = float(conf_vec.amin().item())
                    else:
                        min_conf = 0.0
                    max_pred_err = (float(result['predicted_remaining_error'].detach().float().amax().item())
                                    if 'predicted_remaining_error' in result else 1.0)
                keep_streak = keep_streak + 1 if (all_keep and hard_flips == 0) else 0
                if step_num >= min_r:
                    confident_done = (
                        all_keep
                        and plan_wants_keep
                        and hard_flips == 0
                        and prob_delta <= stop_mask_tol
                        and max_pos_gain <= stop_min_gain
                        and min_conf >= stop_min_confidence
                        and max_pred_err <= stop_max_error
                    )
                    if self.training:
                        streak_done = (
                            keep_streak >= max(2, int(stop_keep_streak) + 1)
                            and plan_wants_keep
                            and hard_flips == 0
                            and prob_delta <= stop_mask_tol
                        )
                    else:
                        streak_done = (
                            keep_streak >= max(1, int(stop_keep_streak))
                            and hard_flips == 0
                            and max_pos_gain <= stop_min_gain
                        )
                    if confident_done:
                        stopped_early, stop_reason = True, 'converged_confident'
                    elif streak_done:
                        stopped_early, stop_reason = True, 'keep_streak_stop'
                if not stopped_early and step_num == horizon:
                    stop_reason = 'max_rounds_reached'
            yield dict(result, mask=current, logits=logits, cooperation=cooperation,
                       competition=competition, active_support=active_support,
                       step_index=step_num, hard_voxel_flips=hard_flips, prob_delta=prob_delta,
                       stopped_early=stopped_early, stop_reason=stop_reason, **extra)
            if stopped_early:
                break

    def transition_context(self, features):
        return None

    def transition(self, hidden, current, logits, payoff, support, rollback_logits, *, context=None):
        return self.update_mask(hidden, current, logits, payoff)

    def population_payoff(self, spatial, hidden, current, relations, support, payoff, resources):
        return payoff, resources, {}

    def update_mask(self, hidden, current, logits, payoff):
        strength = self.update_strength(hidden).squeeze(1).float().sigmoid()
        updated = logits + strength * payoff
        return dict(mask=updated.sigmoid(), logits=updated)

    def run(self, features, queries, plan, *, interact=True, population=True):
        """Decode an aligned ResEnc feature set with image-only support and relations."""
        if features.schema != self.config['encoder_channels']:
            raise ValueError('Dynamic feature projections must match the ResEnc levels')
        device = next(self.parameters()).device
        initial = features.initial_membership
        support, _, _ = initial_neighborhood(initial, self.config['margin'])
        bounds = tuple(edge for size in features.case.shape for edge in (0, size))
        fields = features.read(bounds, device)
        yield from self.evolve(fields, queries.to(device), initial.to(device), relation_tensor(plan, device),
                               support.to(device), interact=interact, population=population)


class CorrectiveRegionalGameDecoder(RegionalGameDecoder):
    """Let a region retain, add or remove memberships in each round."""

    def __init__(self, encoder_channels, query_dimension, width=24, rounds=4, margin=8, *,
                 spatial_state_update=False):
        super().__init__(encoder_channels, query_dimension, width, rounds, margin,
                         spatial_state_update=spatial_state_update)
        self.correction = nn.Conv3d(width, 2, 1)
        nn.init.constant_(self.correction.bias, -3)

    def update_mask(self, hidden, current, logits, payoff):
        add, remove = self.correction(hidden).float().unbind(dim=1)
        strength = self.update_strength(hidden).squeeze(1).float().sigmoid()
        payoff = strength * payoff
        scores = torch.stack((torch.zeros_like(add), add + payoff, remove - payoff), dim=1)
        retain_rate, add_rate, _ = scores.softmax(dim=1).unbind(dim=1)
        updated = current * retain_rate + add_rate
        return dict(mask=updated, logits=torch.logit(updated.clamp(1e-5, 1 - 1e-5)),
                    previous=current, edit_scores=scores)


class LongHorizonRegionalGameDecoder(CorrectiveRegionalGameDecoder):
    """Make bounded signed corrections to the preceding mask logits."""

    def update_mask(self, hidden, current, logits, payoff):
        scores, strength, add_rate, remove_rate = self.proposal(hidden, current, logits, payoff)
        updated = logits + 2 * strength * (add_rate - remove_rate)
        return dict(mask=updated.sigmoid(), logits=updated, previous=current,
                    edit_scores=scores, previous_logits=logits)

    def proposal(self, hidden, current, logits, payoff):
        add, remove = self.edit_logits(hidden, current, logits).unbind(dim=1)
        strength = self.update_strength(hidden).squeeze(1).float().sigmoid()
        scores = torch.stack((torch.zeros_like(add), add + payoff, remove - payoff), dim=1)
        _, add_rate, remove_rate = scores.softmax(dim=1).unbind(dim=1)
        return scores, strength, add_rate, remove_rate

    def edit_logits(self, hidden, current, logits):
        return self.correction(hidden).float()


def preservation_loss(result, target, valid, support):
    """Protect the preceding correct assignments near the decision boundary."""
    from .moe_training import class_balanced_mean

    sign = target.float().mul(2).sub(1)
    previous_margin = result['previous_logits'].detach() * sign
    correct = (result['previous'].detach() >= .5) == target.bool()
    safe_margin = previous_margin.clamp(0, .5)
    loss = F.relu(safe_margin - result['logits'] * sign)
    return class_balanced_mean(loss[:, None], target[:, None], (valid & support & correct)[:, None])


def calibrated_preservation_loss(result, target, valid, support, boundary=None):
    """Protect correct assignments without extreme foreground/background reweighting."""
    sign = target.float().mul(2).sub(1)
    previous_margin = result['previous_logits'].detach() * sign
    correct = (result['previous'].detach() >= .5) == target.bool()
    safe_margin = previous_margin.clamp(0, .5)
    loss = F.relu(safe_margin - result['logits'].float() * sign)
    eligible = valid & support & correct
    if boundary is not None:
        focus = eligible & (target.bool() | boundary)
    else:
        focus = eligible
    mass = focus.flatten(1).sum(1)
    known = mass > 0
    per_case = (loss * focus).flatten(1).sum(1) / mass.clamp_min(1)
    return (per_case * known).sum() / known.sum().clamp_min(1)


def correction_loss(result, target, valid, support):
    """Supervise the edit relative to the preceding prediction at every round."""
    from .moe_training import class_balanced_mean

    previous = result['previous'].detach() >= .5
    foreground = target.bool()
    add = foreground & ~previous
    remove = ~foreground & previous
    keep = ~(add | remove)
    edit_class = add.long() + 2 * remove.long()
    loss = F.cross_entropy(result['edit_scores'], edit_class, reduction='none')
    known = valid & support
    means = []
    for group in (add, remove, keep):
        eligible = known & group
        if eligible.any():
            means.append(class_balanced_mean(loss[:, None], target[:, None], eligible[:, None]))
    return torch.stack(means).mean() if means else loss.sum() * 0


def calibrated_correction_loss(result, target, valid, support):
    """Supervise add/remove/keep edit directions with uniform per-group averaging."""
    previous = result['previous'].detach() >= .5
    foreground = target.bool()
    add = foreground & ~previous
    remove = ~foreground & previous
    keep = ~(add | remove)
    edit_class = add.long() + 2 * remove.long()
    loss = F.cross_entropy(result['edit_scores'].float(), edit_class, reduction='none')
    known = valid & support
    means = []
    for group in (add, remove, keep):
        eligible = known & group
        mass = eligible.flatten(1).sum(1)
        present = mass > 0
        if present.any():
            per_case = (loss * eligible).flatten(1).sum(1) / mass.clamp_min(1)
            means.append((per_case * present).sum() / present.sum().clamp_min(1))
    return torch.stack(means).mean() if means else loss.sum() * 0
