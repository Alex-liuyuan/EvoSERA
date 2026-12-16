"""Trainable 2D and 3D ResEnc features with one shared population dynamic head."""

import math

from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .bioclinical_text import (
    BioClinicalTextPromptBranch,
    DEFAULT_BIOCLINICAL_BERT_PATH,
    LayerWiseTextVisualAdapter,
    compute_mask_size_position_hint,
    format_structured_entity_prompt,
)
from .five_data import CT_LESION_CONCEPT
from .five_local_recheck import recheck_native_crops
from .five_population_attention import GAIN_SCALE, QUALITY_ACTIONS, FivePopulationDecoder
from .moe_training import boundary_mask, calibrated_mask_loss, class_balanced_mean, mask_loss
from .network import RELATION_KINDS
from .population_game import boundary_error_loss, calibrated_boundary_error_loss
from .region_game import (
    calibrated_correction_loss,
    calibrated_preservation_loss,
    correction_loss,
    preservation_loss,
)


class ResEncFeatures(nn.Module):
    """Retain the ResEnc feature pyramid and U-Net skip fusion."""

    def __init__(self, unet, *, return_all_skips=False):
        super().__init__()
        self.encoder = unet.encoder
        self.upsample = unet.decoder.transpconvs
        self.fuse = unet.decoder.stages
        self.return_all_skips = bool(return_all_skips)

    @staticmethod
    def _run_fuse(upsample, fuse, decoded, skip):
        return fuse(torch.cat((upsample(decoded), skip), dim=1))

    def forward(self, image, *, layer_adapters=None, text_pooled=None):
        if self.return_all_skips and self.training and torch.is_grad_enabled():
            x = self.encoder.stem(image) if self.encoder.stem is not None else image
            skips = []
            for stage in self.encoder.stages:
                x = checkpoint(stage, x, use_reentrant=False, preserve_rng_state=False)
                skips.append(x)
            if layer_adapters is not None and text_pooled is not None:
                skips = list(skips)
                skips[-2] = layer_adapters[0](skips[-2], text_pooled)
                skips[-1] = layer_adapters[1](skips[-1], text_pooled)
            decoded = skips[-1]
            for upsample, fuse, skip in zip(self.upsample, self.fuse, reversed(skips[:-1])):
                decoded = checkpoint(self._run_fuse, upsample, fuse, decoded, skip,
                                     use_reentrant=False, preserve_rng_state=False)
            return skips[:4], decoded
        skips = list(self.encoder(image))
        if layer_adapters is not None and text_pooled is not None:
            skips[-2] = layer_adapters[0](skips[-2], text_pooled)
            skips[-1] = layer_adapters[1](skips[-1], text_pooled)
        decoded = skips[-1]
        for upsample, fuse, skip in zip(self.upsample, self.fuse, reversed(skips[:-1])):
            decoded = fuse(torch.cat((upsample(decoded), skip), dim=1))
        return (skips[:4] if self.return_all_skips else skips[:2]), decoded


class FiveDatasetSegmentation(nn.Module):
    def __init__(self, concepts, rounds, method='EvoSERA-Full', *, independent_lesion_proposals=False,
                 region_reestimation=False, calibrated_multiscale=False, ct_multi_window=False,
                 per_concept_undo=False, native_direct_fusion=False, highres_view=False,
                 ct_multi_concept_down=3, use_bioclinical_text=False, bioclinical_bert_path=None,
                 care_freeze_policy=False, layer_wise_fusion=False, predict_mask_iou=False,
                 adaptive_rounds=False, min_rounds=2, max_rounds=None, train_max_rounds=None,
                 stop_keep_streak=2, stop_min_confidence=0.70, stop_max_error=0.12,
                 stop_min_gain=0.02):
        super().__init__()
        self.concepts = tuple(concepts)
        self.calibrated_multiscale = bool(calibrated_multiscale)
        self.use_bioclinical_text = bool(use_bioclinical_text)
        self.care_freeze_policy = bool(care_freeze_policy)
        self.layer_wise_fusion = bool(layer_wise_fusion)
        self.predict_mask_iou = bool(predict_mask_iou)
        if self.layer_wise_fusion and not self.use_bioclinical_text:
            raise ValueError('layer_wise_fusion requires use_bioclinical_text=True')
        self.ct_multi_window = bool(ct_multi_window or calibrated_multiscale)
        self.native_direct_fusion = bool(native_direct_fusion or calibrated_multiscale)
        self.highres_view = bool(highres_view or calibrated_multiscale)
        self.ct_multi_concept_down = int(ct_multi_concept_down)
        self.independent_lesion_proposals = bool(independent_lesion_proposals or calibrated_multiscale)
        self.bases = nn.ModuleDict({f'{dimensions}d': self.make_base(dimensions)
                                    for dimensions in (2, 3)})
        self.adaptive_rounds = bool(adaptive_rounds)
        self.game = FivePopulationDecoder(
            len(self.concepts), rounds, method=method,
            region_reestimation=region_reestimation or calibrated_multiscale,
            calibrated_multiscale=calibrated_multiscale,
            per_concept_undo=per_concept_undo or calibrated_multiscale,
            checkpoint_rounds=calibrated_multiscale,
            predict_mask_iou=self.predict_mask_iou,
            adaptive_rounds=self.adaptive_rounds,
            min_rounds=min_rounds,
            max_rounds=max_rounds,
            train_max_rounds=train_max_rounds,
            stop_keep_streak=stop_keep_streak,
            stop_min_confidence=stop_min_confidence,
            stop_max_error=stop_max_error,
            stop_min_gain=stop_min_gain,
        )
        self.game.config['independent_lesion_proposals'] = self.independent_lesion_proposals
        if self.calibrated_multiscale:
            self.game.config['ct_multi_window'] = self.ct_multi_window
            self.game.config['native_direct_fusion'] = self.native_direct_fusion
            self.game.config['highres_view'] = self.highres_view
            self.game.config['ct_multi_concept_down'] = self.ct_multi_concept_down
        if self.independent_lesion_proposals:
            with torch.no_grad():
                for lesion in CT_LESION_CONCEPT.values():
                    if lesion in self.concepts:
                        self.game.discovery_mask.bias[self.concepts.index(lesion)] = -2.
        if self.use_bioclinical_text:
            self.text_prompt = BioClinicalTextPromptBranch(
                query_dim=len(self.concepts),
                token_dim=self.game.config['token_width'],
                bert_path=bioclinical_bert_path or DEFAULT_BIOCLINICAL_BERT_PATH,
            )
            self.game.config['use_bioclinical_text'] = True
            self.game.config['bioclinical_bert_identity'] = self.text_prompt.identity
            if self.layer_wise_fusion:
                token_dim = self.game.config['token_width']
                self.layer_fusion = nn.ModuleDict({
                    dim: nn.ModuleList([
                        LayerWiseTextVisualAdapter(token_dim, 160),
                        LayerWiseTextVisualAdapter(token_dim, 224),
                    ])
                    for dim in ('2d', '3d')
                })
                self.game.config['layer_wise_fusion'] = True
            else:
                self.layer_fusion = None
        else:
            self.text_prompt = None
            self.layer_fusion = None
        if self.care_freeze_policy:
            self.game.config['care_freeze_policy'] = True
            self.configure_care_freeze_policy()

    def configure_care_freeze_policy(
        self,
        *,
        unfreeze_last_encoder_stages: int = 2,
        freeze_all_base: bool = False,
    ) -> dict[str, int]:
        """CARE update policy: freeze BioClinicalBERT and base decoder; train Proj_I, late Enc, Proj_T, fusion, game.

        When freeze_all_base=True (Phase-1 alignment warmup), freeze the entire base encoder/decoder
        so newly added Proj_T, layer_fusion, and dynamic head align first without corrupting visual weights.
        """
        if self.text_prompt is not None:
            self.text_prompt.bert.model.requires_grad_(False)
            self.text_prompt.bert.model.eval()
            for p in self.text_prompt.parameters():
                p.requires_grad = True
        if self.layer_fusion is not None:
            for p in self.layer_fusion.parameters():
                p.requires_grad = True
        for base in self.bases.values():
            if base.encoder.stem is not None:
                for p in base.encoder.stem.parameters():
                    p.requires_grad = not freeze_all_base
            stages = list(base.encoder.stages)
            keep_from = max(0, len(stages) - int(unfreeze_last_encoder_stages))
            for idx, stage in enumerate(stages):
                trainable = (not freeze_all_base) and (idx >= keep_from)
                for p in stage.parameters():
                    p.requires_grad = trainable
            for p in base.upsample.parameters():
                p.requires_grad = False
            for p in base.fuse.parameters():
                p.requires_grad = False
        for p in self.game.parameters():
            p.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        if self.text_prompt is not None:
            frozen += sum(p.numel() for p in self.text_prompt.bert.parameters())
        return {'trainable_parameters': trainable, 'frozen_parameters': frozen}

    def make_base(self, dimensions):
        conv, norm = (nn.Conv2d, nn.InstanceNorm2d) if dimensions == 2 else (nn.Conv3d, nn.InstanceNorm3d)
        in_channels = 3 if (dimensions == 2 or self.ct_multi_window) else 1
        model = ResidualEncoderUNet(in_channels, 5, [24, 48, 96, 160, 224],
                                    conv, [3] * 5, [1, 2, 2, 2, 2], [1, 3, 4, 6, 6],
                                    len(self.concepts), [1] * 4, conv_bias=True,
                                    norm_op=norm, norm_op_kwargs={'eps': 1e-5, 'affine': True},
                                    nonlin=nn.LeakyReLU, nonlin_kwargs={'inplace': True},
                                    deep_supervision=False)
        model.apply(ResidualEncoderUNet.initialize)
        return ResEncFeatures(model, return_all_skips=self.calibrated_multiscale)

    def encode(self, image, rgb, *, text_pooled=None):
        inputs = image[None, ..., 0] if rgb else image[None]
        if not rgb and self.ct_multi_window and inputs.shape[1] == 1:
            inputs = inputs.expand(-1, 3, -1, -1, -1)
        dim_key = '2d' if rgb else '3d'
        base = self.bases[dim_key]
        adapters = (self.layer_fusion[dim_key]
                    if (self.layer_fusion is not None and text_pooled is not None) else None)
        spatial = inputs.shape[2:]
        padded = [max(32, math.ceil(size / 16) * 16) for size in spatial]
        padding = tuple(v for dim in reversed(range(len(spatial))) for v in (0, padded[dim] - spatial[dim]))
        features, decoder_features = base(
            F.pad(inputs, padding, mode='replicate'),
            layer_adapters=adapters,
            text_pooled=text_pooled,
        )
        if rgb:
            features = [item.unsqueeze(-1) for item in features]
            decoder_features = decoder_features.unsqueeze(-1)
        return features, decoder_features

    def game_downsample_factor(self, dataset, rgb, start, num_concepts):
        if not self.calibrated_multiscale:
            return 4 if rgb else 2 if dataset == 'msd_hippocampus' else (3 if start is not None else 4)
        if rgb:
            return 2
        if dataset == 'msd_hippocampus':
            return 1
        if start is not None:
            return 2
        if num_concepts > 4:
            return self.ct_multi_concept_down
        return 2

    def inputs(self, image, concepts, dataset, native_shape, start=None, context=None, stop=None,
               *, entity_prompts=None):
        rgb = dataset == 'kvasir'
        text_pack = None
        if self.text_prompt is not None:
            text_pack = self.text_prompt.encode_entities(
                concepts, entity_prompts=entity_prompts, device=image.device
            )
        text_pooled = text_pack['pooled_token'] if (text_pack is not None and self.layer_fusion is not None) else None
        features, decoder_features = self.encode(image, rgb, text_pooled=text_pooled)
        dims = image.shape[1:]
        native_slice = (slice(None), slice(None), *(slice(s) for s in dims))
        decoded = decoder_features[native_slice]
        fine_logits = self.game.initial_mask(decoded)
        full_logits_all = fine_logits
        context_features = None
        ctx_alpha_full = None
        if context is not None:
            context_features, decoded_context = self.encode(context, False, text_pooled=text_pooled)
            context_slice = (slice(None), slice(None), *(slice(s) for s in context.shape[1:]))
            decoded_ctx = decoded_context[context_slice]
            context_logits = self.game.initial_mask(decoded_ctx)
            context_logits = self.interpolate(context_logits.float(), dims)
            fine_weight = self.game.context_fusion(decoded).float().sigmoid()
            full_logits_all = torch.lerp(context_logits, fine_logits.float(), fine_weight)
            ctx_alpha_full = fine_weight.mean(dim=1, keepdim=True)
            decoded_ctx_up = self.interpolate(decoded_ctx.float(), dims)
            decoded = torch.lerp(decoded_ctx_up, decoded.float(), ctx_alpha_full).to(decoded.dtype)
        ids = torch.tensor([self.concepts.index(name) for name in concepts], device=image.device)
        full_logits = full_logits_all[0].index_select(0, ids).float()

        # The spatial lattice stays fixed for every population round.
        down = self.game_downsample_factor(dataset, rgb, start, len(concepts))
        game_shape = tuple(max(1, math.ceil(size / down)) for size in dims)
        seed_logits = self.interpolate(full_logits.detach()[None], game_shape)[0]
        if self.game.has_discovery:
            if self.calibrated_multiscale and self.training and torch.is_grad_enabled():
                proposal_features = checkpoint(self.game.discovery_features, decoded,
                                               use_reentrant=False, preserve_rng_state=False)
            else:
                proposal_features = self.game.discovery_features(decoded)
            residual = self.game.discovery_mask(proposal_features)
            discovery = full_logits_all.detach().to(residual.dtype) + residual
            lesion = CT_LESION_CONCEPT.get(dataset)
            if self.independent_lesion_proposals and lesion in concepts:
                channel = self.concepts.index(lesion)
                anchored = (torch.arange(len(self.concepts), device=image.device) != channel)
                discovery = torch.where(anchored[None, :, None, None, None], discovery, residual)
            discovery = discovery[0].index_select(0, ids).float()
            discovery_map = self.interpolate(discovery[None], game_shape)[0]
            proposal_weight = self.game.quality_prior_weight[ids].float().sigmoid()[:, None, None, None]
            reference_probability = torch.lerp(seed_logits.sigmoid(), discovery_map.detach().sigmoid(),
                                               proposal_weight)
            fields = dict(discovery_full=discovery, discovery=discovery_map,
                          quality_prior=torch.logit(reference_probability.clamp(1e-4, 1 - 1e-4)))
            lesion = CT_LESION_CONCEPT.get(dataset)
            if lesion in concepts:
                channel = self.concepts.index(lesion)
                heatmap = self.game.discovery_location(proposal_features)[:, channel:channel + 1]
                fields['lesion_location'] = self.interpolate(heatmap.float(), game_shape)[0, 0]
        else:
            fields = dict(discovery=torch.zeros_like(seed_logits), quality_prior=seed_logits)
        ctx_alpha_game = (self.interpolate(ctx_alpha_full, game_shape)
                          if ctx_alpha_full is not None else None)
        if self.calibrated_multiscale:
            padded_dims = features[0].shape[2:]
            grid_axes = [
                (2.0 * ((torch.arange(g, device=image.device, dtype=torch.float32) + 0.5) * d / g) / p - 1.0)
                if p > 1 else image.new_zeros(g, dtype=torch.float32)
                for g, d, p in zip(game_shape, dims, padded_dims)
            ]
            sample_grid = torch.stack(torch.meshgrid(*grid_axes, indexing='ij')[::-1], dim=-1)[None]
            ctx_sample_grid = None
            if context_features is not None:
                ctx_dims = context.shape[1:]
                ctx_padded_dims = context_features[0].shape[2:]
                ctx_grid_axes = [
                    (2.0 * ((torch.arange(g, device=image.device, dtype=torch.float32) + 0.5) * d / g) / p - 1.0)
                    if p > 1 else image.new_zeros(g, dtype=torch.float32)
                    for g, d, p in zip(game_shape, ctx_dims, ctx_padded_dims)
                ]
                ctx_sample_grid = torch.stack(torch.meshgrid(*ctx_grid_axes, indexing='ij')[::-1], dim=-1)[None]
            for index, feature in enumerate(features):
                values = F.grid_sample(feature.float(), sample_grid, mode='bilinear',
                                       padding_mode='border', align_corners=False)
                if context_features is not None:
                    ctx_values = F.grid_sample(context_features[index].float(), ctx_sample_grid, mode='bilinear',
                                               padding_mode='border', align_corners=False)
                    values = torch.lerp(ctx_values, values, ctx_alpha_game)
                values = values.to(feature.dtype)
                fields[f'resenc_{index}'] = torch.cat((values, torch.ones_like(values[:, :1])), dim=1)
        else:
            ctx_native_slice = ((slice(None), slice(None), *(slice(s) for s in context.shape[1:]))
                                if context_features is not None else None)
            for index, feature in enumerate(features):
                if index == 0:
                    projected = feature
                else:
                    scale = 2 ** index
                    projected = F.interpolate(feature, scale_factor=(scale, scale, 1 if rgb else scale),
                                              mode='trilinear', align_corners=False)
                values = self.interpolate(projected[native_slice].float(), game_shape)
                if context_features is not None:
                    ctx_feat = context_features[index]
                    if index == 0:
                        ctx_proj = ctx_feat
                    else:
                        scale = 2 ** index
                        ctx_proj = F.interpolate(ctx_feat, scale_factor=(scale, scale, scale),
                                                 mode='trilinear', align_corners=False)
                    ctx_values = self.interpolate(ctx_proj[ctx_native_slice].float(), game_shape)
                    values = torch.lerp(ctx_values, values, ctx_alpha_game)
                values = values.to(feature.dtype)
                fields[f'resenc_{index}'] = torch.cat((values, torch.ones_like(values[:, :1])), dim=1)
        if self.calibrated_multiscale:
            dec_values = self.interpolate(decoded, game_shape)
            fields['decoded'] = torch.cat((dec_values, torch.ones_like(dec_values[:, :1])), dim=1)
        if start is None:
            axes = [self.axis_positions(size, 0, size, image.device) if native_size > 1
                    else image.new_zeros(size) for size, native_size in zip(game_shape, native_shape)]
        else:
            span = ([int(b) - int(a) for a, b in zip(start, stop)] if stop is not None else dims)
            axes = [self.axis_positions(out, left, native, image.device, source)
                    for out, left, native, source in zip(game_shape, start, native_shape, span)]
        coordinates = torch.stack(torch.meshgrid(*axes, indexing='ij'))
        intensity = self.interpolate(image.mean(0)[None, None], game_shape)[0]
        fields['native_input'] = torch.cat((intensity, coordinates))[None]
        query = F.one_hot(ids, num_classes=len(self.concepts)).float()
        if text_pack is not None:
            query = query + text_pack['pooled_query'].to(query.dtype)
            fields['text_encoder_tokens'] = text_pack['encoder_tokens']
            fields['text_token_mask'] = text_pack['text_mask']
            fields['modality_tokens'] = self.text_prompt.modality_tokens
        size = len(ids)
        relations = image.new_zeros(size, size, len(RELATION_KINDS))
        off_diag = 1 - torch.eye(size, device=image.device)
        if dataset == 'msd_hippocampus':
            relations[:, :, RELATION_KINDS.index('exclusive')] = off_diag
            if self.calibrated_multiscale:
                relations[:, :, RELATION_KINDS.index('near')] = off_diag
        elif self.calibrated_multiscale and dataset == 'totalsegmentator':
            relations[:, :, RELATION_KINDS.index('exclusive')] = off_diag
            relations[:, :, RELATION_KINDS.index('near')] = off_diag
        elif self.calibrated_multiscale and dataset == 'msd_liver':
            relations[:, :, RELATION_KINDS.index('near')] = off_diag
            if 'liver' in concepts and 'liver_tumor' in concepts:
                li, ti = concepts.index('liver'), concepts.index('liver_tumor')
                relations[li, ti, RELATION_KINDS.index('contains')] = 1.0
                relations[ti, li, RELATION_KINDS.index('contains')] = 1.0
        else:
            relations[:, :, RELATION_KINDS.index('near')] = off_diag
        return full_logits, fields, query, relations, seed_logits

    def recheck_native(self, row, native, fields, seed):
        return recheck_native_crops(self, row, native, fields, seed)

    @staticmethod
    def axis_positions(size, start, native, device, source=None):
        view = source if source is not None else native
        return 2 * (start + (torch.arange(size, device=device) + .5) * view / size) / native - 1

    @staticmethod
    def interpolate(value, shape):
        return F.interpolate(value, size=shape, mode='trilinear', align_corners=False)

    def evolve(self, fields, query, relations, seed_logits, *, rounds=None, adaptive_stop=None):
        # All image voxels are eligible, including sites missed by the initial mask.
        seed = seed_logits.sigmoid()
        use_adaptive = (bool(self.game.config.get('adaptive_rounds', False))
                        if adaptive_stop is None else bool(adaptive_stop))
        if rounds is not None and adaptive_stop is None:
            use_adaptive = False
        adaptive_kw = {}
        if use_adaptive:
            cfg = self.game.config
            max_r = (cfg.get('train_max_rounds', cfg.get('max_rounds', cfg['rounds']))
                     if self.training
                     else cfg.get('max_rounds', cfg['rounds']))
            if rounds is not None:
                max_r = int(rounds)
            adaptive_kw = dict(
                adaptive_stop=True,
                min_rounds=int(cfg.get('min_rounds', 2)),
                max_rounds=int(max_r),
                stop_keep_streak=int(cfg.get('stop_keep_streak', 2)),
                stop_min_confidence=float(cfg.get('stop_min_confidence', 0.70)),
                stop_max_error=float(cfg.get('stop_max_error', 0.12)),
                stop_min_gain=float(cfg.get('stop_min_gain', 0.02)),
            )
        if self.game.method != 'Abl-NoGame':
            yield from self.game.evolve(fields, query, seed, relations,
                                        torch.ones_like(seed, dtype=torch.bool), initial_logits=seed_logits,
                                        rounds=rounds, **adaptive_kw)
            return
        # Per-concept recurrence isolates attention, competition, resources and even UNDO.
        streams = []
        stream_rounds = adaptive_kw['max_rounds'] if use_adaptive else rounds
        slice_keys = ('discovery', 'quality_prior', 'text_encoder_tokens', 'text_token_mask')
        for index in range(len(query)):
            channel = slice(index, index + 1)
            inputs = fields | {key: fields[key][channel] for key in slice_keys if key in fields}
            logits = seed_logits[channel]
            mask = seed[channel]
            streams.append(self.game.evolve(inputs, query[channel], mask,
                                           torch.zeros_like(relations[channel, channel]),
                                           torch.ones_like(mask, dtype=torch.bool), initial_logits=logits,
                                           interact=False, rounds=stream_rounds, adaptive_stop=False))
        names = ('mask', 'logits', 'previous', 'previous_logits', 'edit_scores', 'decision',
                 'predicted_gains', 'candidates', 'quality_evidence', 'cooperation',
                 'competition', 'population_correction')
        if self.game.region_reestimation:
            names += ('reestimation_logits',)
        optional_tensors = ('active_support', 'next_plan_logits', 'planned_next_action',
                            'predicted_remaining_error', 'mask_confidence', 'predicted_iou')
        keep_streak = 0
        horizon = int(stream_rounds if stream_rounds is not None else self.game.config['rounds'])
        for step_num, steps in enumerate(zip(*streams, strict=True), 1):
            merged = {name: torch.cat([step[name] for step in steps]) for name in names}
            for opt_key in optional_tensors:
                if all(opt_key in step for step in steps):
                    merged[opt_key] = torch.cat([step[opt_key] for step in steps])
            merged['step_index'] = step_num
            if all('hard_voxel_flips' in step for step in steps):
                merged['hard_voxel_flips'] = sum(int(step['hard_voxel_flips']) for step in steps)
            if all('prob_delta' in step for step in steps):
                merged['prob_delta'] = float(max(float(step['prob_delta']) for step in steps))
            stopped_early = False
            stop_reason = None
            if use_adaptive:
                all_keep = bool((merged['decision'] == 0).all().item())
                keep_streak = (keep_streak + 1) if all_keep else 0
                if step_num >= adaptive_kw['min_rounds']:
                    streak_done = keep_streak >= adaptive_kw['stop_keep_streak']
                    low_gain = float(merged['predicted_gains'].max().item()) <= adaptive_kw['stop_min_gain']
                    if 'predicted_remaining_error' in merged:
                        low_err = float(merged['predicted_remaining_error'].max().item()) <= adaptive_kw['stop_max_error']
                    else:
                        low_err = False
                    if 'mask_confidence' in merged:
                        high_conf = float(merged['mask_confidence'].min().item()) >= adaptive_kw['stop_min_confidence']
                    else:
                        high_conf = False
                    if low_err and low_gain and (high_conf or streak_done):
                        stopped_early, stop_reason = True, 'converged_confident'
                    elif streak_done:
                        stopped_early, stop_reason = True, 'keep_streak_stop'
                if not stopped_early and step_num == horizon:
                    stop_reason = 'max_rounds_reached'
            merged['stopped_early'] = stopped_early
            merged['stop_reason'] = stop_reason
            yield merged
            if stopped_early:
                break

    def combine(self, base_logits, seed_logits, after):
        if self.calibrated_multiscale:
            delta = self.interpolate(
                (after.clamp(-10.0, 10.0) - seed_logits.clamp(-10.0, 10.0))[None],
                base_logits.shape[1:],
            )[0]
            return (base_logits.clamp(-10.0, 10.0) + delta).clamp(-12.0, 12.0)
        delta = self.interpolate((after - seed_logits)[None], base_logits.shape[1:])[0]
        return base_logits + delta


def loss_inputs(target, known):
    target = target[:, None].float()
    valid = known[:, None, None, None, None].expand_as(target)
    return target, valid, boundary_mask(target, valid)


def mask_quality(logits, target):
    """Favor hard Dice while retaining a signal before logits cross the mask threshold."""
    probability = logits.float().sigmoid().flatten(1)
    foreground = target.flatten(1)
    positives = foreground.sum(1)
    negatives = foreground.shape[1] - positives
    intersection = (probability * foreground).sum(1)
    dice = 2 * intersection / (probability.sum(1) + positives).clamp_min(1e-6)
    dice = torch.where(positives > 0, dice, 1 - probability.mean(1))
    hard = probability >= .5
    hard_overlap = (hard & foreground).sum(1)
    hard_dice = 2 * hard_overlap / (hard.sum(1) + positives).clamp_min(1)
    hard_dice = torch.where(positives > 0, hard_dice, 1 - hard.float().mean(1))
    error = (probability - foreground.float()).square()
    positive_error = (error * foreground).sum(1) / positives.clamp_min(1)
    negative_error = (error * ~foreground).sum(1) / negatives.clamp_min(1)
    groups = (positives > 0).float() + (negatives > 0).float()
    balanced = 1 - (positive_error + negative_error) / groups.clamp_min(1)
    return .70 * hard_dice + .20 * dice + .10 * balanced


@torch.no_grad()
def candidate_quality_gains(model, base, seed, step, target):
    # Evaluate the previous segmentation and each proposed mask on the full training view.
    before = mask_quality(model.combine(base, seed, step['previous_logits']), target)
    after = [mask_quality(model.combine(base, seed, candidate), target)
             for candidate in step['candidates'].unbind(1)]
    return torch.stack((torch.zeros_like(before), *(score - before for score in after)), dim=1)


def quality_loss(predicted, gains, known):
    targets = gains * GAIN_SCALE
    regression = F.smooth_l1_loss(predicted, targets, reduction='none').mean(1)
    # Small but genuine gains from a single region should not disappear in a global mean.
    # Balance improving and harmful examples, and exclude exact ties from sign supervision.
    improving = targets > 1e-4
    harmful = targets < -1e-4
    positive = (F.softplus(-predicted) * improving).sum(1) / improving.sum(1).clamp_min(1)
    negative = (F.softplus(predicted) * harmful).sum(1) / harmful.sum(1).clamp_min(1)
    groups = improving.any(1).float() + 2.0 * harmful.any(1).float()
    signed = (positive + 2.0 * negative) / groups.clamp_min(1)
    best = targets.argmax(1, keepdim=True)
    margin = targets.gather(1, best) - targets
    relative = predicted.gather(1, best) - predicted
    ranking = F.relu(margin - relative) * (margin > 1e-6)
    per_concept = regression + .25 * signed + ranking.mean(1)
    return (per_concept * known).sum() / known.sum().clamp_min(1)


def downsample_target(target, shape):
    target = target[:, None].float()
    nearest = F.interpolate(target, size=shape, mode='nearest-exact')
    vanished = ~nearest.flatten(1).any(1)
    occupied = F.adaptive_max_pool3d(target, shape)
    return torch.where(vanished[:, None, None, None, None], occupied, nearest)[:, 0]


@torch.no_grad()
def corrupt_seed_logits(seed_logits, known, *, probability=0.65):
    """Inject realistic FP/FN error-manifold perturbations into the training seed logits.

    Training-only, GT-free morphological corruption prevents zero-residual collapse
    when B0 memorizes the training set while keeping inference strictly untouched.
    Returns (corrupted_seed, perturbed_mask).
    """
    corrupted = seed_logits.clone()
    num_concepts, dx, dy, dz = seed_logits.shape
    perturbed = torch.zeros(num_concepts, dtype=torch.bool, device=seed_logits.device)
    kernel = (3, 3, 1 if dz == 1 else 3)
    pad = (1, 1, 0 if dz == 1 else 1)
    for k in range(num_concepts):
        if not known[k] or torch.rand((), device=seed_logits.device).item() >= probability:
            continue
        vol = seed_logits[k:k + 1, None]  # [1, 1, D, H, W]
        mode = int(torch.randint(0, 4, (1,), device=seed_logits.device).item())
        if mode == 0:
            # Under-segmentation (FN erosion).
            steps = int(torch.randint(1, 3, (1,), device=seed_logits.device).item())
            out = vol
            for _ in range(steps):
                out = -F.max_pool3d(-out, kernel_size=kernel, stride=1, padding=pad)
            corrupted[k] = out[0, 0] - 0.75
        elif mode == 1:
            # Over-segmentation (FP dilation halo).
            steps = int(torch.randint(1, 3, (1,), device=seed_logits.device).item())
            out = vol
            for _ in range(steps):
                out = F.max_pool3d(out, kernel_size=kernel, stride=1, padding=pad)
            corrupted[k] = out[0, 0] + 0.75
        elif mode == 2:
            # Local dropout hole (missed foreground chunk).
            pos = (vol[0, 0] >= 0).nonzero()
            out = vol[0, 0].clone()
            if len(pos) > 0:
                center = pos[int(torch.randint(0, len(pos), (1,), device=seed_logits.device).item())]
                rx = max(2, dx // 6)
                ry = max(2, dy // 6)
                rz = 1 if dz == 1 else max(2, dz // 6)
                xs = slice(max(0, int(center[0]) - rx), min(dx, int(center[0]) + rx + 1))
                ys = slice(max(0, int(center[1]) - ry), min(dy, int(center[1]) + ry + 1))
                zs = slice(0, 1) if dz == 1 else slice(max(0, int(center[2]) - rz), min(dz, int(center[2]) + rz + 1))
                out[xs, ys, zs] = out[xs, ys, zs].clamp_max(-2.5)
            else:
                out = out - 1.0
            corrupted[k] = out
        else:
            # Spurious FP blob injection.
            out = vol[0, 0].clone()
            cx = int(torch.randint(0, dx, (1,), device=seed_logits.device).item())
            cy = int(torch.randint(0, dy, (1,), device=seed_logits.device).item())
            cz = 0 if dz == 1 else int(torch.randint(0, dz, (1,), device=seed_logits.device).item())
            rx = max(2, dx // 8)
            ry = max(2, dy // 8)
            rz = 1 if dz == 1 else max(2, dz // 8)
            xs = slice(max(0, cx - rx), min(dx, cx + rx + 1))
            ys = slice(max(0, cy - ry), min(dy, cy + ry + 1))
            zs = slice(0, 1) if dz == 1 else slice(max(0, cz - rz), min(dz, cz + rz + 1))
            out[xs, ys, zs] = out[xs, ys, zs].clamp_min(2.2)
            corrupted[k] = out
        perturbed[k] = True
    return corrupted, perturbed


def initial_harm_loss(initial_logits, current_logits, target, known):
    """Penalize newly wrong assignments relative to the fixed initial segmentation."""
    direction = target.float().mul(2).sub(1)
    initial = initial_logits.detach().float()
    correct = (initial >= 0) == target
    initial_margin = initial * direction
    current_margin = current_logits.float() * direction
    # Emphasize threshold crossings. Confidence-only changes far from the boundary
    # should not outweigh large spatial corrections elsewhere.
    harm = (torch.sigmoid(-4 * current_margin) - torch.sigmoid(-4 * initial_margin)).clamp_min(0)
    fg_or_pred = torch.maximum(target.flatten(1).sum(1), (initial >= 0).flatten(1).sum(1))
    total_correct = correct.flatten(1).sum(1).clamp_min(1)
    mass = torch.where(fg_or_pred > 0, fg_or_pred, total_correct).clamp_min(1)
    per_concept = (harm * correct).flatten(1).sum(1) / mass
    return (per_concept * known).sum() / known.sum().clamp_min(1)


def fit_view(model, image, target, known, row, start=None, context=None, lesion_occupancy=None,
             *, native_recheck_image=None, crop_coverage=None, initial_harm_weight=0.,
             seed_corruption_prob=0.65, stop=None, text_prompt_mix_prob=0.0):
    entity_prompts = None
    if (getattr(model, 'use_bioclinical_text', False) and model.training
            and text_prompt_mix_prob > 0.0 and known.any()):
        # CARE-style training-only prompt mix: randomly supply coarse [SIZE, POSITION, NAME] cues
        # so Proj_T aligns both bare clinical names and upstream VLM structured entity proposals.
        mixed = []
        used_structured = False
        for idx, name in enumerate(row['queries']):
            if known[idx] and torch.rand((), device=image.device).item() < float(text_prompt_mix_prob):
                size_h, pos_h = compute_mask_size_position_hint(target[idx])
                if size_h is not None or pos_h is not None:
                    mixed.append(format_structured_entity_prompt(name, size_hint=size_h, position_hint=pos_h))
                    used_structured = True
                    continue
            mixed.append(format_structured_entity_prompt(name))
        if used_structured:
            entity_prompts = mixed
    base, fields, query, relations, seed = model.inputs(
        image, row['queries'], row['dataset'], row['image']['shape'], start, context, stop=stop,
        entity_prompts=entity_prompts)
    if native_recheck_image is not None:
        if start is not None:
            raise ValueError('Native recheck requires a whole-image evolution state')
        model.recheck_native(row, native_recheck_image, fields, seed)

    cal = getattr(model, 'calibrated_multiscale', False)
    seg_loss = calibrated_mask_loss if cal else mask_loss
    corr_loss_fn = calibrated_correction_loss if cal else correction_loss
    bdry_loss_fn = calibrated_boundary_error_loss if cal else boundary_error_loss

    full, valid, boundary = loss_inputs(target, known)
    base_loss = seg_loss(base[:, None], full, valid, boundary)
    discovery_loss = (seg_loss(fields['discovery_full'][:, None], full, valid, boundary)
                      if model.game.has_discovery else base_loss.new_zeros(()))
    localization = base_loss.new_zeros(())
    if 'lesion_location' in fields:
        lesion_index = row['queries'].index(CT_LESION_CONCEPT[row['dataset']])
        if known[lesion_index]:
            score = fields['lesion_location']
            occupied = crop_coverage > 0 if crop_coverage is not None else lesion_occupancy
            if occupied is None:
                occupied = F.adaptive_max_pool3d(target[lesion_index:lesion_index + 1].float(),
                                                 score.shape)[0].bool()
            if occupied.shape != score.shape:
                raise ValueError('Lesion occupancy target is not aligned to the global proposal lattice')
            positive = F.softplus(-score[occupied])
            negative = F.softplus(score[~occupied])
            count = min(len(negative), max(32, 4 * len(positive)))
            terms = [part for part in (positive, negative.topk(count).values) if part.numel()]
            localization = torch.stack([part.mean() for part in terms]).mean()
            if crop_coverage is not None:
                # Prioritize boxes by native lesion mass while keeping background supervision.
                weights = crop_coverage.float().flatten()
                distribution = weights / weights.sum().clamp_min(1.)
                localization = localization - (distribution * score.float().flatten().log_softmax(0)).sum()

    # In v4 calibrated_multiscale mode, inject error-manifold perturbations into the
    # evolution seed so the dynamic head keeps learning strong recovery trajectories.
    if cal and model.training and seed_corruption_prob > 0:
        work_seed, perturbed = corrupt_seed_logits(seed, known, probability=seed_corruption_prob)
        if perturbed.any():
            delta_init = model.interpolate((work_seed - seed)[None], base.shape[1:])[0]
            corrupted_base = base.detach() + delta_init
            work_base = torch.where(perturbed[:, None, None, None], corrupted_base, base)
            # Recompute quality_prior from work_seed so quality_evidence cannot leak
            # the uncorrupted B0 logits during corrupted-seed training.
            fields = dict(fields)
            if model.game.has_discovery:
                ids = torch.tensor([model.concepts.index(name) for name in row['queries']],
                                   device=base.device)
                pw = model.game.quality_prior_weight[ids].float().sigmoid()[:, None, None, None]
                ref_prob = torch.lerp(work_seed.sigmoid(), fields['discovery'].detach().sigmoid(), pw)
                new_prior = torch.logit(ref_prob.clamp(1e-4, 1 - 1e-4))
            else:
                new_prior = work_seed
            fields['quality_prior'] = torch.where(
                perturbed[:, None, None, None], new_prior, fields['quality_prior'])
        else:
            work_base = base
    else:
        work_seed = seed
        work_base = base

    coarse, valid_coarse, boundary_coarse = loss_inputs(downsample_target(target, work_seed.shape[1:]), known)
    step_masks, directions, boundaries, protections, quality_terms, gains_taken = [], [], [], [], [], []
    initial_harm, reconstruction_terms, plan_terms, step_errors, step_improvements, step_confs = [], [], [], [], [], []
    iou_terms = []
    support = valid_coarse[:, 0]
    trial_indices = torch.as_tensor([QUALITY_ACTIONS.index(action) for action in model.game.directed_proposals],
                                    device=base.device)
    prev_step_error = 1.0 - mask_quality(work_base, target).detach()
    prev_plan_logits = None
    rounds_executed = 0
    stopped_early = False
    for step in model.evolve(fields, query, relations, work_seed):
        rounds_executed += 1
        if step.get('stopped_early'):
            stopped_early = True
        applied_loss = seg_loss(step['logits'][:, None], coarse, valid_coarse, boundary_coarse)
        gains = candidate_quality_gains(model, work_base, work_seed, step, target)
        with torch.no_grad():
            step_full = model.combine(work_base, work_seed, step['logits'])
            cur_error = 1.0 - mask_quality(step_full, target)
            improved_mask = (prev_step_error - cur_error) > 1e-6
            if known.any():
                step_errors.append(cur_error[known].mean())
                step_improvements.append(improved_mask[known].float().mean())
            if 'mask_confidence' in step and known.any():
                step_confs.append(step['mask_confidence'][known].mean())
            prev_step_error = cur_error
        if cal and prev_plan_logits is not None and known.any():
            oracle_action = gains.argmax(dim=1)
            plan_ce = F.cross_entropy(prev_plan_logits[known].float(), oracle_action[known])
            plan_terms.append(plan_ce)
        if cal and 'predicted_remaining_error' in step and known.any():
            err_reg = F.smooth_l1_loss(step['predicted_remaining_error'][known].float(), cur_error[known].detach())
            plan_terms.append(0.5 * err_reg)
        if 'predicted_iou' in step and known.any():
            with torch.no_grad():
                pred_fg = (step_full >= 0)
                tgt_fg = target.bool()
                inter = (pred_fg & tgt_fg).flatten(1).sum(1).float()
                union = (pred_fg | tgt_fg).flatten(1).sum(1).float()
                pos_tgt = tgt_fg.flatten(1).sum(1) > 0
                true_iou = torch.where(
                    pos_tgt,
                    inter / union.clamp_min(1.0),
                    1.0 - pred_fg.float().flatten(1).mean(1),
                )
            iou_terms.append(F.smooth_l1_loss(step['predicted_iou'][known].float(), true_iou[known]))
        prev_plan_logits = step.get('next_plan_logits')
        if model.game.region_reestimation:
            reconstruction_loss = seg_loss(step['reestimation_logits'][:, None],
                                           coarse, valid_coarse, boundary_coarse)
            reconstruction_terms.append(reconstruction_loss)
        # Improve the best corrective proposal even when the deployed action is keep or undo.
        preferred = trial_indices[gains.index_select(1, trial_indices).argmax(1)] - 1
        trial = step['candidates'][torch.arange(len(preferred), device=base.device), preferred]
        proposal_loss = seg_loss(trial[:, None], coarse, valid_coarse, boundary_coarse)
        step_masks.append(.5 * (applied_loss + proposal_loss))
        directions.append(corr_loss_fn(step, coarse[:, 0], support, support))
        boundaries.append(bdry_loss_fn(step, coarse[:, 0], support, boundary_coarse[:, 0]))
        if cal:
            protections.append(calibrated_preservation_loss(step, coarse[:, 0], support, support,
                                                            boundary_coarse[:, 0]))
        else:
            protections.append(preservation_loss(step, coarse[:, 0], support, support))
        if initial_harm_weight:
            initial_harm.append(initial_harm_loss(work_seed, step['logits'], coarse[:, 0].bool(), known))
        evidence = step['quality_evidence'][:, None]
        if cal:
            ev_loss = calibrated_mask_loss(evidence, coarse, valid_coarse, boundary_coarse)
            g_loss = (quality_loss(step['predicted_gains'], gains, known)
                      if model.game.has_quality_gate else ev_loss.new_zeros(()))
            quality_terms.append(0.85 * ev_loss + 0.10 * g_loss)
        else:
            evidence_error = F.binary_cross_entropy_with_logits(evidence, coarse, reduction='none')
            evidence_loss = class_balanced_mean(evidence_error, coarse, valid_coarse)
            calibration = (evidence_error * valid_coarse).sum() / valid_coarse.sum().clamp_min(1)
            evidence_supervision = .25 * (evidence_loss + calibration)
            if model.game.has_quality_gate:
                evidence_supervision = evidence_supervision + quality_loss(step['predicted_gains'], gains, known)
            quality_terms.append(evidence_supervision)
        gains_taken.append(gains.gather(1, step['decision'][:, None]).squeeze(1))
    final_logits = model.combine(work_base, work_seed, step['logits'])
    final_loss = seg_loss(final_logits[:, None], full, valid, boundary)
    correction = torch.stack(directions).mean()
    preservation = torch.stack(protections).mean()
    edge = torch.stack(boundaries).mean()
    recurrent = torch.stack(step_masks).mean()
    quality = torch.stack(quality_terms).mean()
    harm = base_loss.new_zeros(())
    if initial_harm:
        dynamic_only = model.combine(work_base.detach(), work_seed, step['logits'])
        harm = initial_harm_loss(work_base, dynamic_only, target, known) + torch.stack(initial_harm).mean()
    mean_gain = (torch.stack(gains_taken).mean(0) * known).sum() / known.sum().clamp_min(1)
    region_loss = base_loss.new_zeros(())
    if reconstruction_terms:
        reconstruction = model.combine(work_base.detach(), work_seed, step['reestimation_logits'])
        region_loss = .5 * (torch.stack(reconstruction_terms).mean()
                            + seg_loss(reconstruction[:, None], full, valid, boundary))
    plan_loss = torch.stack(plan_terms).mean() if plan_terms else base_loss.new_zeros(())
    iou_pred_loss = torch.stack(iou_terms).mean() if iou_terms else base_loss.new_zeros(())
    step_final_error = step_errors[-1] if step_errors else base_loss.new_zeros(())
    step_improved_frac = torch.stack(step_improvements).mean() if step_improvements else base_loss.new_zeros(())
    step_mean_conf = torch.stack(step_confs).mean() if step_confs else base_loss.new_zeros(())
    if cal:
        loss = (1.5 * base_loss + 1.5 * final_loss + 0.5 * discovery_loss + localization
                + 0.5 * recurrent + 0.15 * correction + 0.35 * preservation
                + 0.35 * edge + quality + initial_harm_weight * harm
                + region_loss + 0.05 * plan_loss + 0.25 * iou_pred_loss)
    else:
        loss = (base_loss + final_loss + discovery_loss + localization + .5 * recurrent
                + .15 * correction + .5 * preservation + edge + quality + initial_harm_weight * harm
                + region_loss + 0.25 * iou_pred_loss)
    return loss, dict(base=base_loss.detach(), final=final_loss.detach(), cycle=recurrent.detach(),
                      direction=correction.detach(), edge=edge.detach(), preservation=preservation.detach(),
                      quality=quality.detach(), discovery=discovery_loss.detach(), step_gain=mean_gain,
                      lesion_localization=localization.detach(), initial_harm=harm.detach(),
                      region_reestimation=region_loss.detach(), plan_loss=plan_loss.detach(),
                      iou_pred_loss=iou_pred_loss.detach(),
                      step_final_error=step_final_error.detach(),
                      step_improved_frac=step_improved_frac.detach(),
                      step_mean_confidence=step_mean_conf.detach(),
                      rounds_executed=base_loss.new_tensor(float(rounds_executed)),
                      stopped_early=base_loss.new_tensor(1.0 if stopped_early else 0.0)), (
                          work_base.detach(), final_logits.detach())
