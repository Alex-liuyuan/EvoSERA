"""Relation-aware attention over the evolving population of connected regions."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .network import RELATION_KINDS
from .population_game import BoundaryCorrectivePopulationDecoder
from .mask_confidence import mask_entropy_confidence_torch
from .region_game import apply_cat_chunked, apply_concept_chunked


QUALITY_ACTIONS = ('keep', 'add', 'remove', 'joint', 'discover', 'undo')
GAIN_SCALE = 20.
DYNAMIC_METHODS = ('EvoSERA-Full', 'Abl-NoGame', 'Abl-NoLocalRecheck',
                   'Abl-NoQualityGate', 'Abl-SingleDir')


def expected_overlap_quality(masks, reference):
    """Score per-voxel overlap with a calibrated foreground probability or a binary target."""
    reference = reference[:, None]
    presence = reference.amax(-1)
    overlap = (masks * reference).sum(-1)
    dice = 2 * overlap / (masks.sum(-1) + reference.sum(-1)).clamp_min(1e-6)
    return presence * dice + (1 - presence) * (1 - masks.mean(-1))


class RegionalAttentionBlock(nn.Module):
    def __init__(self, width=1024, heads=16, inner=2688):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.feedforward_norm = nn.LayerNorm(width)
        self.gate_value = nn.Linear(width, 2 * inner, bias=False)
        self.feedforward_out = nn.Linear(inner, width, bias=False)

    def forward(self, tokens, bias):
        qkv = self.qkv(self.attention_norm(tokens))
        query, key, value = qkv.reshape(len(tokens), 3, self.heads, -1).permute(1, 2, 0, 3).unbind(0)
        message = F.scaled_dot_product_attention(query, key, value, attn_mask=bias.to(query))
        tokens = tokens + self.attention_out(message.transpose(0, 1).flatten(1))
        gate, value = self.gate_value(self.feedforward_norm(tokens)).chunk(2, dim=-1)
        return tokens + self.feedforward_out(F.silu(gate) * value)


class _ResidualReestimateHead(nn.Module):
    """Multi-scale dilated residual 3D refinement head (11x11x11 effective RF)."""

    def __init__(self, in_channels, width):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.mid = nn.Sequential(
            nn.Conv3d(128, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.tail = nn.Sequential(
            nn.Conv3d(128, width, 3, padding=1),
            nn.GroupNorm(8, width),
            nn.SiLU(),
            nn.Conv3d(width, 2, 1),
        )
        nn.init.normal_(self.tail[-1].weight, std=0.01)
        with torch.no_grad():
            self.tail[-1].bias[0] = 0.0
            self.tail[-1].bias[1] = -0.5

    def forward(self, x):
        h = self.stem(x)
        return self.tail(h + self.mid(h))


class FivePopulationDecoder(BoundaryCorrectivePopulationDecoder):
    """Initialize the segmentation and update it using 0.1B shared head weights."""

    def __init__(self, query_dimension, rounds, method='EvoSERA-Full', *,
                 region_reestimation=False, calibrated_multiscale=False,
                 per_concept_undo=False, checkpoint_rounds=False,
                 predict_mask_iou=False, adaptive_rounds=False,
                 min_rounds=2, max_rounds=None, train_max_rounds=None,
                 stop_keep_streak=2, stop_min_confidence=0.70,
                 stop_max_error=0.12, stop_min_gain=0.02):
        if method not in DYNAMIC_METHODS:
            raise ValueError(f'Unknown dynamic head method: {method}')
        self.method = method
        self.calibrated_multiscale = bool(calibrated_multiscale)
        self.region_reestimation = bool(region_reestimation or calibrated_multiscale)
        self.per_concept_undo = bool(per_concept_undo or calibrated_multiscale)
        self.predict_mask_iou = bool(predict_mask_iou)
        self.has_discovery = method != 'Abl-NoLocalRecheck'
        self.has_quality_gate = method != 'Abl-NoQualityGate'
        if method == 'Abl-SingleDir':
            self.directed_proposals = ('joint',)
        elif self.has_discovery:
            self.directed_proposals = ('add', 'remove', 'joint', 'discover')
        else:
            self.directed_proposals = ('add', 'remove', 'joint')

        if self.calibrated_multiscale:
            width, token_width, heads, inner, blocks = 64, 1024, 16, 2560, 8
            encoder_channels = {'resenc_0': 24, 'resenc_1': 48, 'resenc_2': 96,
                                'resenc_3': 160, 'decoded': 24}
            super().__init__(encoder_channels, query_dimension, width, rounds,
                             spatial_state_update=True, deep_boundary=True)
        else:
            width, token_width, heads, inner, blocks = 16, 1024, 16, 2688, 8
            super().__init__({'resenc_0': 24, 'resenc_1': 48}, query_dimension, width, rounds)

        self.initial_mask = nn.Conv3d(24, query_dimension, 1)
        if self.calibrated_multiscale:
            nn.init.constant_(self.initial_mask.bias, -2.5)
        self.context_fusion = nn.Conv3d(24, query_dimension, 1)
        nn.init.zeros_(self.context_fusion.weight)
        nn.init.constant_(self.context_fusion.bias, 1.0 if self.calibrated_multiscale else -2.0)

        if self.calibrated_multiscale:
            self.quality_evidence = nn.Sequential(
                nn.Conv3d(2 * width, width, 3, padding=1),
                nn.GroupNorm(8, width),
                nn.SiLU(),
                nn.Conv3d(width, width, 3, padding=1),
                nn.GroupNorm(8, width),
                nn.SiLU(),
                nn.Conv3d(width, 2, 1),
            )
            nn.init.normal_(self.quality_evidence[-1].weight, std=0.01)
            with torch.no_grad():
                self.quality_evidence[-1].bias[0] = 0.0
                self.quality_evidence[-1].bias[1] = 1.0
            self.discovery_features = nn.Sequential(
                nn.Conv3d(24, width, 3, padding=1),
                nn.GroupNorm(8, width),
                nn.SiLU(),
                nn.Conv3d(width, width, 3, padding=1),
                nn.GroupNorm(8, width),
                nn.SiLU(),
            )
        else:
            self.quality_evidence = nn.Conv3d(width, 1, 1)
            nn.init.zeros_(self.quality_evidence.weight)
            nn.init.zeros_(self.quality_evidence.bias)
            self.discovery_features = nn.Sequential(nn.Conv3d(24, width, 3, padding=1), nn.SiLU())

        self.discovery_mask = nn.Conv3d(width, query_dimension, 1)
        self.discovery_location = nn.Conv3d(width, query_dimension, 1)
        nn.init.constant_(self.discovery_location.bias, -2.)
        nn.init.normal_(self.discovery_mask.weight, std=.001)
        nn.init.zeros_(self.discovery_mask.bias)
        prior_init = 0.0 if self.calibrated_multiscale else -1.5
        self.quality_prior_weight = nn.Parameter(torch.full((query_dimension,), prior_init))
        hidden_gain = 128 if self.calibrated_multiscale else 48
        self.quality_gain = nn.Sequential(nn.Linear(width + 7, hidden_gain), nn.SiLU(),
                                          nn.Linear(hidden_gain, 1))
        nn.init.zeros_(self.quality_gain[-1].weight)
        nn.init.zeros_(self.quality_gain[-1].bias)

        if self.region_reestimation:
            if self.calibrated_multiscale:
                self.reestimate = _ResidualReestimateHead(2 * width + 4, width)
            else:
                self.reestimate = nn.Sequential(
                    nn.Conv3d(width + 3, width, 3, padding=1),
                    nn.GroupNorm(4, width),
                    nn.SiLU(),
                    nn.Conv3d(width, 1, 1),
                )

        self.region_in = nn.Linear(width, token_width)
        self.region_blocks = nn.ModuleList(
            RegionalAttentionBlock(token_width, heads, inner) for _ in range(blocks))
        self.region_out = nn.Sequential(nn.LayerNorm(token_width), nn.Linear(token_width, width, bias=False))
        nn.init.normal_(self.region_out[-1].weight, std=.005)

        if self.calibrated_multiscale:
            self.spatial_grid_in = nn.Linear(2 * width + 3, token_width)
            self.spatial_grid_out = nn.Sequential(
                nn.LayerNorm(token_width),
                nn.Linear(token_width, width, bias=False),
            )
            nn.init.normal_(self.spatial_grid_out[-1].weight, std=.005)
            self.spatial_context_gate = nn.Sequential(
                nn.Conv3d(2 * width, width, 1),
                nn.Sigmoid(),
            )
            self.spatial_token_bias = nn.Parameter(torch.zeros(heads))
            self.text_token_bias = nn.Parameter(torch.zeros(heads))
            plan_in = width + 2 * len(QUALITY_ACTIONS) + 3
            self.next_plan_head = nn.Sequential(
                nn.Linear(plan_in, width),
                nn.SiLU(),
                nn.Linear(width, len(QUALITY_ACTIONS) + 1),
            )
            nn.init.zeros_(self.next_plan_head[-1].weight)
            nn.init.zeros_(self.next_plan_head[-1].bias)
            self.plan_bias_scale = nn.Parameter(torch.tensor(0.05))

        if self.predict_mask_iou:
            # Explicit CARE/SAM-style IoU prediction head complementing binary entropy confidence.
            iou_in = width + 5
            iou_mid = max(32, width)
            self.iou_quality_head = nn.Sequential(
                nn.LayerNorm(iou_in),
                nn.Linear(iou_in, iou_mid),
                nn.SiLU(),
                nn.Linear(iou_mid, 1),
            )
            nn.init.normal_(self.iou_quality_head[-1].weight, std=0.01)
            nn.init.zeros_(self.iou_quality_head[-1].bias)

        self.relation_bias = nn.Parameter(torch.zeros(len(RELATION_KINDS), heads))
        with torch.no_grad():
            self.relation_bias[RELATION_KINDS.index('near')].fill_(.25)
            self.relation_bias[RELATION_KINDS.index('exclusive')].fill_(-.25)

        self.config.update(token_width=token_width, heads=heads, blocks=len(self.region_blocks),
                           quality_actions=list(QUALITY_ACTIONS), quality_gain_scale=GAIN_SCALE,
                           candidate_quality='expected_overlap_with_candidate_residual',
                           transactional_undo=self.has_quality_gate,
                           per_concept_undo=self.per_concept_undo and self.has_quality_gate,
                           checkpoint_rounds=bool(checkpoint_rounds or calibrated_multiscale),
                           calibrated_multiscale=self.calibrated_multiscale,
                           trust_gated_quality_evidence=self.calibrated_multiscale,
                           method=method,
                           active_candidate_slots=list(self.directed_proposals),
                           lesion_recheck_priority='learned_native_occupancy',
                           region_reestimation=self.region_reestimation,
                           step_action_planning=self.calibrated_multiscale,
                           predict_mask_iou=self.predict_mask_iou)
        self.adaptive_rounds = bool(adaptive_rounds)
        if self.adaptive_rounds:
            eval_max = max(int(min_rounds), int(max_rounds if max_rounds is not None else rounds))
            train_max = max(int(min_rounds), int(train_max_rounds if train_max_rounds is not None else min(eval_max, rounds)))
            self.config.update(
                adaptive_rounds=True,
                min_rounds=int(min_rounds),
                max_rounds=eval_max,
                train_max_rounds=train_max,
                stop_keep_streak=int(stop_keep_streak),
                stop_min_confidence=float(stop_min_confidence),
                stop_max_error=float(stop_max_error),
                stop_min_gain=float(stop_min_gain),
            )

    def transition_context(self, features):
        return features['discovery'], features['quality_prior']

    def transition(self, hidden, current, logits, payoff, support, rollback_logits, *,
                   context=None, rollback_available=False, spatial=None, blocked_action=None,
                   round_idx=0, horizon=1, prev_plan_logits=None):
        scores, strength, add_rate, remove_rate = self.proposal(hidden, current, logits, payoff)
        image_proposal, prior = context
        use_ckpt = self.config.get('checkpoint_rounds', False) and self.training and torch.is_grad_enabled()
        voxels = hidden[0, 0].numel()
        chunk = (1 if (len(hidden) > 8 or voxels > 250_000) else 2) if self.calibrated_multiscale else max(1, len(hidden))
        if self.calibrated_multiscale and spatial is not None:
            q_out = apply_cat_chunked(
                self.quality_evidence, (spatial, hidden), chunk_size=chunk, use_ckpt=use_ckpt
            ).float()
        elif self.calibrated_multiscale:
            q_out = apply_cat_chunked(
                self.quality_evidence, (hidden, hidden), chunk_size=chunk, use_ckpt=use_ckpt
            ).float()
        else:
            q_out = apply_concept_chunked(self.quality_evidence, hidden, chunk_size=chunk, use_ckpt=use_ckpt).float()
        if self.calibrated_multiscale:
            q_raw, q_trust = q_out[:, 0], q_out[:, 1].sigmoid()
            evidence = q_trust * prior + q_raw
        else:
            evidence = prior + q_out.squeeze(1)
        foreground = evidence.sigmoid()
        add = 2 * strength * add_rate * foreground
        remove = 2 * strength * remove_rate * (1 - foreground)
        # Positive logit (> 0, i.e., calibrated p > 0.5) is the Bayes foreground decision boundary.
        disc_thresh = 0.0
        discovery = torch.where(image_proposal > disc_thresh, torch.maximum(logits, image_proposal), logits)
        proposals = dict(add=logits + add, remove=logits - remove, joint=logits + add - remove,
                         discover=discovery)
        reconstruction = None
        if self.region_reestimation:
            if self.calibrated_multiscale:
                conditioning = torch.stack(
                    (current, payoff, foreground, (logits / 4.0).tanh()), dim=1).to(hidden)
                parts = ((spatial, hidden, conditioning)
                         if spatial is not None else (hidden, hidden, conditioning))
                re_out = apply_cat_chunked(
                    self.reestimate, parts, chunk_size=chunk, use_ckpt=use_ckpt
                ).float()
                re_delta, re_gate = re_out[:, 0], re_out[:, 1].sigmoid()
                reconstruction = (logits + 4.0 * re_gate * torch.tanh(re_delta / 4.0)).clamp(-10.0, 10.0)
            else:
                conditioning = torch.stack((current, payoff, foreground), dim=1).to(hidden)
                reest_in = torch.cat((hidden, conditioning), dim=1)
                reconstruction = apply_concept_chunked(
                    self.reestimate, reest_in, chunk_size=chunk, use_ckpt=use_ckpt).squeeze(1).float()
            proposals['joint'] = reconstruction
        elif self.method == 'Abl-SingleDir':
            proposals['joint'] = logits + 2 * strength * (scores[:, 1] - scores[:, 2]).tanh()
        if self.calibrated_multiscale:
            proposals = {k: v.clamp(-10.0, 10.0) for k, v in proposals.items()}
        directional = [proposals[action] if action in self.directed_proposals else logits
                       for action in QUALITY_ACTIONS[1:-1]]
        proposals = torch.stack((*directional, rollback_logits), dim=1)
        candidates = torch.where(support[:, None], proposals, logits[:, None])
        options = torch.cat((logits[:, None], candidates), dim=1)
        if self.has_quality_gate:
            if use_ckpt:
                gains = checkpoint(self.score_updates, hidden, evidence, options,
                                   use_reentrant=False, preserve_rng_state=False)
            else:
                gains = self.score_updates(hidden, evidence, options)
            selectable = gains[:, :-1].clone()
            if self.calibrated_multiscale:
                selectable[:, 1:] = selectable[:, 1:] - 0.08
                if prev_plan_logits is not None and hasattr(self, 'plan_bias_scale'):
                    plan_prior = prev_plan_logits[:, :-1].detach().float().tanh()
                    selectable = selectable + self.plan_bias_scale.float().clamp(-0.5, 0.5) * plan_prior
                if blocked_action is not None:
                    for idx in range(len(selectable)):
                        act = int(blocked_action[idx].item())
                        if 0 < act < selectable.shape[1]:
                            selectable[idx, act] = -1e9
            _, forward_action = selectable.max(1)
            forward_gain = gains.gather(1, forward_action[:, None]).squeeze(1)
            if self.config.get('per_concept_undo', False):
                if isinstance(rollback_available, bool):
                    avail = torch.full((len(logits),), rollback_available, dtype=torch.bool,
                                       device=logits.device)
                else:
                    avail = rollback_available.to(device=logits.device, dtype=torch.bool)
                undo = (gains[:, -1] > forward_gain) & avail
                decision = torch.where(undo, len(QUALITY_ACTIONS) - 1, forward_action)
                commit = ~undo & decision.ne(0)
            else:
                # Restoring shared resources requires rolling back all concepts in one transaction.
                undo = (gains[:, -1].sum() > forward_gain.sum()) & rollback_available
                decision = torch.where(undo, len(QUALITY_ACTIONS) - 1, forward_action)
                commit = ~undo & decision.ne(0).any()
        else:
            gains = logits.new_zeros(len(logits), len(QUALITY_ACTIONS))
            if self.config.get('per_concept_undo', False):
                undo = torch.zeros(len(logits), dtype=torch.bool, device=logits.device)
                commit = torch.ones(len(logits), dtype=torch.bool, device=logits.device)
            else:
                undo = torch.tensor(False, device=logits.device)
                commit = torch.tensor(True, device=logits.device)
            decision = torch.full((len(logits),), QUALITY_ACTIONS.index('joint'), device=logits.device)
        selected = options[torch.arange(len(logits), device=logits.device), decision]
        selected_prob = selected.sigmoid()
        result = dict(mask=selected_prob, logits=selected, previous=current, previous_logits=logits,
                    edit_scores=scores, decision=decision, predicted_gains=gains, candidates=candidates,
                    quality_evidence=evidence, restore=undo, commit=commit)
        if reconstruction is not None:
            result['reestimation_logits'] = candidates[:, QUALITY_ACTIONS.index('joint') - 1]
        if self.calibrated_multiscale:
            conf_stats = mask_entropy_confidence_torch(selected_prob.detach())
            result['mask_confidence'] = conf_stats['confidence']
            result['global_mask_confidence'] = conf_stats['global_confidence']
            if hasattr(self, 'next_plan_head'):
                pooled_h = hidden.float().flatten(2).mean(-1)
                action_oh = F.one_hot(decision, num_classes=len(QUALITY_ACTIONS)).float()
                round_feat = torch.full((len(logits), 1), float(round_idx + 1) / max(1, int(horizon)),
                                        device=logits.device, dtype=torch.float32)
                plan_in = torch.cat((
                    pooled_h,
                    gains.detach().float().clamp(-10.0, 10.0) / 10.0,
                    action_oh,
                    conf_stats['confidence'][:, None],
                    conf_stats['global_confidence'][:, None],
                    round_feat,
                ), dim=-1)
                plan_out = self.next_plan_head(plan_in.to(self.next_plan_head[0].weight.dtype)).float()
                next_plan_logits = plan_out[:, :len(QUALITY_ACTIONS)]
                result['next_plan_logits'] = next_plan_logits
                result['planned_next_action'] = next_plan_logits.argmax(dim=1)
                result['predicted_remaining_error'] = plan_out[:, -1].sigmoid()
        if self.predict_mask_iou and hasattr(self, 'iou_quality_head'):
            conf_stats = mask_entropy_confidence_torch(selected_prob.detach())
            if 'mask_confidence' not in result:
                result['mask_confidence'] = conf_stats['confidence']
                result['global_mask_confidence'] = conf_stats['global_confidence']
            prob_flat = selected_prob.detach().float().flatten(1)
            fg_frac = (prob_flat >= 0.5).float().mean(dim=1, keepdim=True)
            prob_mean = prob_flat.mean(dim=1, keepdim=True)
            prob_max = prob_flat.amax(dim=1, keepdim=True)
            pooled_h = hidden.float().flatten(2).mean(-1)
            iou_feat = torch.cat((
                pooled_h,
                prob_mean,
                fg_frac,
                prob_max,
                conf_stats['confidence'][:, None],
                conf_stats['global_confidence'][:, None],
            ), dim=-1)
            iou_dtype = self.iou_quality_head[0].weight.dtype
            result['predicted_iou'] = self.iou_quality_head(iou_feat.to(iou_dtype)).squeeze(-1).float().sigmoid()
        return result

    def score_updates(self, hidden, evidence, options):
        options = options.detach().float().flatten(2)
        ev_flat = evidence.float().flatten(1)
        reference = ev_flat.sigmoid()
        masks = options >= 0
        has_hard_fg = (ev_flat >= 0).any(dim=-1, keepdim=True)
        hard_ref = (torch.where(has_hard_fg, (ev_flat >= 0).float(), reference)
                    if self.calibrated_multiscale else reference)
        hard = expected_overlap_quality(masks.float(), hard_ref)
        probabilities = options.sigmoid()
        soft = expected_overlap_quality(probabilities, reference)
        change = probabilities - probabilities[:, :1]
        add, remove = change.clamp_min(0), (-change).clamp_min(0)
        add_mass, remove_mass = add.sum(-1), remove.sum(-1)
        descriptors = torch.stack((
            add_mass.log1p(), remove_mass.log1p(),
            (add * reference[:, None]).sum(-1) / add_mass.clamp_min(1e-6),
            (remove * reference[:, None]).sum(-1) / remove_mass.clamp_min(1e-6),
            (masks & ~masks[:, :1]).sum(-1).float().log1p(),
            (~masks & masks[:, :1]).sum(-1).float().log1p(),
            (reference.amax(-1)[:, None] * torch.ones_like(hard)),
        ), dim=-1)
        context = hidden.float().flatten(2).mean(-1)[:, None].expand(-1, options.shape[1], -1)
        residual = self.quality_gain(torch.cat((context, descriptors), dim=-1)).squeeze(-1).float()
        score = GAIN_SCALE * (.7 * hard + .3 * soft) + residual
        unchanged = (options == options[:, :1]).all(-1)
        return (score - score[:, :1]).masked_fill(unchanged, 0.)

    def _contextualize_with_spatial(self, tokens, classes, sizes, relations, spatial, hidden):
        if not self.calibrated_multiscale:
            return self.contextualize_regions(tokens, classes, sizes, relations), None
        local = super().contextualize_regions(tokens, classes, sizes, relations)
        # Build dense scene grid tokens (4x4x4 for 3D, 8x8x1 for 2D) jointly with region tokens.
        grid_shape = (8, 8, 1) if spatial.shape[-1] == 1 else (4, 4, 4)
        scene_field = torch.cat((spatial.mean(0, keepdim=True), hidden.mean(0, keepdim=True)), dim=1)
        pooled = F.adaptive_avg_pool3d(scene_field, grid_shape)[0]  # [2W, gx, gy, gz]
        axes = [torch.linspace(-1, 1, size, device=pooled.device, dtype=pooled.dtype)
                if size > 1 else pooled.new_zeros(1) for size in grid_shape]
        coords = torch.stack(torch.meshgrid(*axes, indexing='ij'), dim=0)  # [3, gx, gy, gz]
        grid_desc = torch.cat((pooled, coords), dim=0).flatten(1).transpose(0, 1)  # [G, 2W+3]
        n_regions = len(local)
        n_grid = len(grid_desc)

        relation_bias = relations @ self.relation_bias
        reg_bias = relation_bias[classes[:, None], classes[None, :]].movedim(-1, 0).contiguous()
        reg_bias = reg_bias - sizes[classes].float().log()[None, None, :]
        heads = self.config['heads']
        n_img = n_regions + n_grid
        text_ctx = getattr(self, '_active_text_context', None)
        if text_ctx is not None:
            raw_txt, raw_txt_mask, modality_tokens = text_ctx
            flat_txt = raw_txt.reshape(-1, raw_txt.shape[-1])
            n_txt = len(flat_txt)
            total = n_img + n_txt
            full_bias = reg_bias.new_zeros(heads, total, total)
            full_bias[:, :n_regions, :n_regions] = reg_bias
            full_bias[:, :n_regions, n_regions:n_img] = self.spatial_token_bias[:, None, None]
            full_bias[:, n_regions:n_img, :n_regions] = self.spatial_token_bias[:, None, None]
            full_bias[:, :n_img, n_img:] = self.text_token_bias[:, None, None]
            full_bias[:, n_img:, :n_img] = self.text_token_bias[:, None, None]
            if raw_txt_mask is not None:
                invalid_txt = ~raw_txt_mask.reshape(-1)
                if invalid_txt.any():
                    full_bias[:, :, n_img:] = full_bias[:, :, n_img:].masked_fill(
                        invalid_txt[None, None, :], -1e9
                    )
            if self.training and torch.is_grad_enabled():
                reg_ref, grid_ref = checkpoint(
                    self._refine_joint_with_text, local, grid_desc, flat_txt, modality_tokens, full_bias,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                reg_ref, grid_ref = self._refine_joint_with_text(
                    local, grid_desc, flat_txt, modality_tokens, full_bias
                )
        else:
            total = n_img
            full_bias = reg_bias.new_zeros(heads, total, total)
            full_bias[:, :n_regions, :n_regions] = reg_bias
            full_bias[:, :n_regions, n_regions:] = self.spatial_token_bias[:, None, None]
            full_bias[:, n_regions:, :n_regions] = self.spatial_token_bias[:, None, None]

            if self.training and torch.is_grad_enabled():
                reg_ref, grid_ref = checkpoint(self._refine_joint, local, grid_desc, full_bias,
                                               use_reentrant=False, preserve_rng_state=False)
            else:
                reg_ref, grid_ref = self._refine_joint(local, grid_desc, full_bias)

        use_ckpt = self.training and torch.is_grad_enabled()
        if use_ckpt:
            spatial_context = checkpoint(self._apply_spatial_context, grid_ref, hidden, grid_shape,
                                         use_reentrant=False, preserve_rng_state=False)
        else:
            spatial_context = self._apply_spatial_context(grid_ref, hidden, grid_shape)
        return local + reg_ref, spatial_context

    def _apply_spatial_context(self, grid_ref, hidden, grid_shape):
        grid_feat = grid_ref.transpose(0, 1).reshape(1, -1, *grid_shape)
        upsampled = F.interpolate(grid_feat, size=hidden.shape[2:], mode='trilinear',
                                  align_corners=False)
        voxels = hidden[0, 0].numel()
        chunk = (1 if (len(hidden) > 8 or voxels > 250_000) else 2) if self.calibrated_multiscale else max(1, len(hidden))
        outputs = []
        for start in range(0, len(hidden), chunk):
            h_part = hidden[start:start + chunk]
            u_part = upsampled.expand(len(h_part), -1, -1, -1, -1)
            gate = self.spatial_context_gate(torch.cat((h_part, u_part), dim=1))
            outputs.append(gate * u_part)
        return torch.cat(outputs, dim=0)

    def _refine_joint(self, region_tokens, grid_desc, bias):
        n_regions = len(region_tokens)
        joint = torch.cat((self.region_in(region_tokens), self.spatial_grid_in(grid_desc)), dim=0)
        for block in self.region_blocks:
            joint = block(joint, bias)
        return self.region_out(joint[:n_regions]), self.spatial_grid_out(joint[n_regions:])

    def _refine_joint_with_text(self, region_tokens, grid_desc, text_tokens, modality_tokens, bias):
        """Run joint attention on concat(t_I, t_T) + t_mod and slice only leading image tokens."""
        n_regions = len(region_tokens)
        n_grid = len(grid_desc)
        img_tokens = torch.cat((self.region_in(region_tokens), self.spatial_grid_in(grid_desc)), dim=0)
        img_tokens = img_tokens + modality_tokens[0].to(img_tokens)
        txt_tokens = text_tokens.to(img_tokens) + modality_tokens[1].to(img_tokens)
        joint = torch.cat((img_tokens, txt_tokens), dim=0)
        for block in self.region_blocks:
            joint = block(joint, bias)
        # Strictly keep only leading image tokens Enc(t)[0:|t_I|] as decoder K/V context.
        image_encoded = joint[:n_regions + n_grid]
        return self.region_out(image_encoded[:n_regions]), self.spatial_grid_out(image_encoded[n_regions:])

    def contextualize_regions(self, tokens, classes, sizes, relations):
        local = super().contextualize_regions(tokens, classes, sizes, relations)
        relation_bias = relations @ self.relation_bias
        bias = relation_bias[classes[:, None], classes[None, :]].movedim(-1, 0).contiguous()
        bias = bias - sizes[classes].float().log()[None, None, :]
        text_ctx = getattr(self, '_active_text_context', None)
        if text_ctx is not None:
            raw_txt, raw_txt_mask, modality_tokens = text_ctx
            flat_txt = raw_txt.reshape(-1, raw_txt.shape[-1])
            n_regions = len(local)
            n_txt = len(flat_txt)
            heads = self.config['heads']
            full_bias = bias.new_zeros(heads, n_regions + n_txt, n_regions + n_txt)
            full_bias[:, :n_regions, :n_regions] = bias
            txt_bias = getattr(self, 'text_token_bias', None)
            if txt_bias is not None:
                full_bias[:, :n_regions, n_regions:] = txt_bias[:, None, None]
                full_bias[:, n_regions:, :n_regions] = txt_bias[:, None, None]
            if raw_txt_mask is not None:
                invalid_txt = ~raw_txt_mask.reshape(-1)
                if invalid_txt.any():
                    full_bias[:, :, n_regions:] = full_bias[:, :, n_regions:].masked_fill(
                        invalid_txt[None, None, :], -1e9
                    )
            if self.training and torch.is_grad_enabled():
                refinement = checkpoint(
                    self._refine_regions_with_text, local, flat_txt, modality_tokens, full_bias,
                    use_reentrant=False, preserve_rng_state=False,
                )
            else:
                refinement = self._refine_regions_with_text(local, flat_txt, modality_tokens, full_bias)
            return local + refinement
        if self.training and torch.is_grad_enabled():
            refinement = checkpoint(self.refine_regions, local, bias, use_reentrant=False,
                                    preserve_rng_state=False)
        else:
            refinement = self.refine_regions(local, bias)
        return local + refinement

    def _refine_regions_with_text(self, tokens, text_tokens, modality_tokens, bias):
        n_regions = len(tokens)
        img_tokens = self.region_in(tokens)
        img_tokens = img_tokens + modality_tokens[0].to(img_tokens)
        txt_tokens = text_tokens.to(img_tokens) + modality_tokens[1].to(img_tokens)
        joint = torch.cat((img_tokens, txt_tokens), dim=0)
        for block in self.region_blocks:
            joint = block(joint, bias)
        return self.region_out(joint[:n_regions])

    def refine_regions(self, tokens, bias):
        tokens = self.region_in(tokens)
        for block in self.region_blocks:
            tokens = block(tokens, bias)
        return self.region_out(tokens)

    def region_components(self, mask):
        regions, count = super().region_components(mask)
        cap = 12
        if count <= cap:
            return regions, count
        sizes = np.bincount(regions.ravel(), minlength=count + 1)
        largest = np.argsort(-sizes[1:], kind='stable')[:cap - 1] + 1
        remap = np.full(count + 1, cap, dtype=np.int32)
        remap[0] = 0
        remap[largest] = np.arange(1, cap)
        return remap[regions], cap
