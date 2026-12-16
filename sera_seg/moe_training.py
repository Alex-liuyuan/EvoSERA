"""Balanced multi-dataset training for one cooperative dynamic segmentation head."""

import math
import random

import torch
from torch.nn import functional as F

from .moe_head import EXPERTS
from .moe_spatial_head import SpatialDynamicMoEHead


FIVE_DATASETS = ('totalsegmentator', 'autopet', 'msd_liver', 'msd_hippocampus', 'kvasir')
LOSS_WEIGHTS = dict(mask=1.0, proposal=0.5, routing=0.25, cooperation=0.25,
                    update=0.25, regression=0.5, native=0.5)


def drop_expert_evidence(inputs, probability, *, generator=None):
    """Drop all expert channels together for a random subset of training cases."""
    image, heatmap, evidence, coverage = inputs
    keep = torch.rand((image.shape[0], 1, 1, 1, 1), device=image.device,
                      generator=generator) >= probability
    return image, heatmap, evidence, coverage & keep


def class_balanced_mean(values, target, valid):
    """Average over each present class in each case, including background-only cases."""
    support = torch.stack((valid & target.bool(), valid & ~target.bool()), dim=1)
    mass = support.flatten(2).sum(-1)
    terms = (values.unsqueeze(1) * support).flatten(2).sum(-1) / mass.clamp_min(1)
    present = mass > 0
    per_case = terms.sum(1) / present.sum(1).clamp_min(1)
    known = present.any(1)
    return (per_case * known).sum() / known.sum().clamp_min(1)


def region_error(logits, target, valid):
    """Per-case soft Dice error or false-positive probability on known-empty masks."""
    probability = (logits.float().sigmoid() * valid).flatten(1)
    reference = (target * valid).flatten(1)
    total = reference.sum(1)
    overlap = (probability * reference).sum(1)
    dice_error = 1 - 2 * overlap / (probability.sum(1) + total).clamp_min(1e-6)
    false_positive = probability.sum(1) / valid.flatten(1).sum(1).clamp_min(1)
    return torch.where(total > 0, dice_error, false_positive)


def boundary_mask(target, valid):
    foreground = target.bool() & valid
    dilate = F.max_pool3d(foreground.float(), 3, stride=1, padding=1).bool()
    background = ~target.bool() & valid
    nearby_background = F.max_pool3d(background.float(), 3, stride=1, padding=1).bool()
    return valid & dilate & nearby_background


def mask_loss(logits, target, valid, boundary):
    voxel_error = F.binary_cross_entropy_with_logits(logits.float(), target, reduction='none')
    known = valid.flatten(1).any(1)
    region = (region_error(logits, target, valid) * known).sum() / known.sum().clamp_min(1)
    return (class_balanced_mean(voxel_error, target, valid) + region
            + 0.25 * class_balanced_mean(voxel_error, target, boundary))


def _calibrated_mask_loss_impl(logits, target, valid, boundary, bce_weight, dice_weight,
                               boundary_weight, focal_gamma, hard_bce_weight):
    """Prior-calibrated composite proper scoring loss without 50/50 foreground inflation.

    Combines uniform-prior voxel BCE (strictly proper, Bayes threshold = 0.5),
    prior-preserving Top-K hard-voxel BCE (prevents million-voxel background tails from
    drowning sparse 3D organs/lesions without altering the 0.5 Bayes threshold),
    hybrid linear+squared-denominator Soft Dice / empty-mask FP control, and focal boundary BCE
    averaged over the narrow 1-voxel boundary band.
    """
    logits_f = logits.float()
    target_f = target.float()
    voxel_error = F.binary_cross_entropy_with_logits(logits_f, target_f, reduction='none')
    valid_mass = valid.flatten(1).sum(1)
    known = valid_mass > 0
    probability = (logits_f.sigmoid() * valid).flatten(1)
    reference = (target_f * valid).flatten(1)
    total = reference.sum(1)

    # Cap combined negative-concept share on multi-organ patches (>=2 empty organs alongside
    # present organs) so empty organs do not drown positive organ logits, while leaving
    # single-concept negatives, 2-concept liver patches, and all-empty scans unchanged.
    concept_w = known.float()
    is_pos = known & (total > 0)
    is_neg = known & (total == 0)
    if bool(is_pos.any().item()) and int(is_neg.sum().item()) >= 2:
        n_pos = is_pos.float().sum()
        n_neg = is_neg.float().sum()
        w_neg = torch.clamp(0.5 * n_pos / n_neg, max=1.0)
        concept_w = torch.where(is_neg, w_neg, concept_w)
    w_denom = concept_w.sum().clamp_min(1.0)

    uniform_bce = (voxel_error * valid).flatten(1).sum(1) / valid_mass.clamp_min(1)
    bce_term = (uniform_bce * concept_w).sum() / w_denom

    if hard_bce_weight > 0.0:
        flat_err = voxel_error.flatten(1)
        flat_valid = valid.flatten(1)
        flat_target = target_f.flatten(1)
        hard_vals = []
        for i in range(flat_err.shape[0]):
            if not bool(known[i].item()):
                hard_vals.append(bce_term.new_zeros(()))
                continue
            fg_i = int(flat_target[i].sum().item())
            valid_i = int(valid_mass[i].item())
            k = min(valid_i, max(64, 2 * fg_i) if fg_i > 0 else 256)
            masked_err = flat_err[i].masked_fill(~flat_valid[i], -1.0)
            hard_vals.append(masked_err.topk(k, sorted=False).values.mean())
        hard_bce_term = (torch.stack(hard_vals) * concept_w).sum() / w_denom
    else:
        hard_bce_term = bce_term.new_zeros(())

    # Truncate low-probability background tails (< 0.10) in region overlap / empty-mask sums
    # so millions of well-suppressed background voxels cannot flip Soft Dice gradients on tiny
    # 3D organs/lesions or saturate empty_err on multi-organ patches. Uniform/hard/boundary BCE
    # above keeps pulling background probabilities below 0.10 smoothly.
    bg_act = ((probability - 0.10) / 0.90).clamp_min(0.0)
    p_eff = torch.where(reference > 0.5, probability, bg_act)
    overlap = (probability * reference).sum(1)
    dice_linear = 1.0 - (2.0 * overlap + 1e-5) / (p_eff.sum(1) + total + 1e-5)
    dice_sq = 1.0 - (2.0 * overlap + 1e-5) / (p_eff.square().sum(1) + total + 1e-5)
    dice_err = 0.5 * dice_linear + 0.5 * dice_sq
    # Stronger gradient than plain mean on known-empty masks while staying bounded in [0, 1].
    fp_sum = bg_act.sum(1)
    empty_err = fp_sum / (fp_sum + 10.0)
    per_case_region = torch.where(total > 0, dice_err, empty_err)
    dice_term = (per_case_region * concept_w).sum() / w_denom

    bdry_valid = boundary & valid
    bdry_mass = bdry_valid.flatten(1).sum(1)
    has_bdry = bdry_mass > 0
    if has_bdry.any():
        pt = torch.exp(-voxel_error.clamp_max(50.0))
        focal = ((1.0 - pt) ** focal_gamma) * voxel_error
        per_case_bdry = (focal * bdry_valid).flatten(1).sum(1) / bdry_mass.clamp_min(1)
        bdry_term = (per_case_bdry * has_bdry).sum() / has_bdry.sum().clamp_min(1)
    else:
        bdry_term = bce_term.new_zeros(())

    return (bce_weight * bce_term + hard_bce_weight * hard_bce_term
            + dice_weight * dice_term + boundary_weight * bdry_term)


def calibrated_mask_loss(logits, target, valid, boundary, *, bce_weight=0.5, dice_weight=1.0,
                         boundary_weight=0.25, focal_gamma=2.0, hard_bce_weight=0.5):
    if logits.requires_grad and torch.is_grad_enabled() and logits.numel() >= 1_000_000:
        from torch.utils.checkpoint import checkpoint
        return checkpoint(_calibrated_mask_loss_impl, logits, target, valid, boundary,
                          bce_weight, dice_weight, boundary_weight, focal_gamma, hard_bce_weight,
                          use_reentrant=False, preserve_rng_state=False)
    return _calibrated_mask_loss_impl(logits, target, valid, boundary,
                                      bce_weight, dice_weight, boundary_weight, focal_gamma,
                                      hard_bce_weight)


def signed_gain(before, after, target):
    """Prioritize actual foreground decision changes, then confidence changes."""
    before, after = before.detach().float(), after.detach().float()
    correct_before = (before >= 0) == target.bool()
    correct_after = (after >= 0) == target.bool()
    hard_gain = correct_after.float() - correct_before.float()
    soft_gain = SpatialDynamicMoEHead.error_gain(before, after, target)
    return torch.where(hard_gain != 0, hard_gain, 0.25 * soft_gain)


def dynamic_losses(model, inputs, target, valid, rounds):
    """Supervise anatomy, expert selection, cooperation and recurrent decisions."""
    target = torch.where(valid, target.float(), 0)
    boundary = boundary_mask(target, valid)
    known = valid.flatten(1).any(1)
    core = (slice(None),) * 5
    intermediate, proposals, routing, cooperation, updates, regressions = [], [], [], [], [], []
    native = []
    native_logits = getattr(model, 'native_logits', None)
    for step, result in enumerate(model.evolve(*inputs, rounds, quality_details=True)):
        intermediate.append(mask_loss(result.mask, target, valid, boundary))
        if native_logits is not None:
            native.append(mask_loss(native_logits(result.hidden, result.prior), target, valid, boundary))
        routing.append(model.routing_objective(step, result, core, target, valid))
        if result.cooperation is not None:
            solo, joint, payoff, peers = result.cooperation
            eligible = valid & peers
            error = F.smooth_l1_loss(payoff.float(), signed_gain(solo, joint, target), reduction='none')
            joint_bce = F.binary_cross_entropy_with_logits(joint.float(), target, reduction='none')
            cooperation.append(class_balanced_mean(error + joint_bce, target, eligible))
        if step:
            proposals.append(mask_loss(result.proposal, target, valid, boundary))
            error = F.smooth_l1_loss(result.update_gain.float(),
                                     signed_gain(result.prior, result.proposal, target), reduction='none')
            updates.append(class_balanced_mean(error, target, valid))
            before = region_error(result.prior, target, valid).detach()
            after = region_error(result.mask, target, valid)
            regressions.append(((after - before).relu() * known).sum() / known.sum().clamp_min(1))
    zero = target.new_zeros(())
    return dict(mask=0.5 * intermediate[-1] + 0.5 * torch.stack(intermediate).mean(),
                proposal=torch.stack(proposals).mean(), routing=torch.stack(routing).mean(),
                cooperation=torch.stack(cooperation).mean() if cooperation else zero,
                update=torch.stack(updates).mean(), regression=torch.stack(regressions).mean(),
                native=torch.stack(native).mean() if native else zero)


def _batch_tensors(batch, device):
    image, heatmap, evidence, coverage, target, valid = (
        batch[name].to(device) for name in ('image', 'heatmap', 'evidence', 'coverage', 'target', 'valid'))
    if image.ndim != 5 or image.shape[1] != 1 or any(n == 0 for n in image.shape):
        raise ValueError('Expected image shape [B, 1, X, Y, Z]; use Z=1 for 2D')
    if any(t.shape != image.shape for t in (heatmap, target, valid)):
        raise ValueError('Heatmap, target and validity must share the image lattice')
    if evidence.shape != (image.shape[0], len(EXPERTS), *image.shape[2:]) or coverage.shape != evidence.shape:
        raise ValueError('Expert maps and coverage must follow moe_head.EXPERTS')
    if valid.dtype != torch.bool or coverage.dtype != torch.bool:
        raise ValueError('Label validity and expert coverage must be boolean')
    if not valid.any() or not ((target[valid] == 0) | (target[valid] == 1)).all():
        raise ValueError('Training batches require known binary supervision')
    return (image.float(), heatmap.float(), evidence.float(), coverage), target.float(), valid


def train_multidataset(model, loaders, optimizer, *, updates_per_dataset, rounds=3, seed=26,
                       log_every=20, expert_dropout=.25):
    """Update one head equally often on each registered training dataset.

    Pass five restartable training iterables. Batches are mappings with image, heatmap,
    evidence, coverage, target and valid tensors. Provide image-derived inputs on the
    same lattice, and set valid=False for unknown labels or an unscored tile halo.
    Normalize modality-specific inputs upstream. Spatial tiles need the head's
    required halo and alignment. The caller owns dataset selection and checkpoints.
    """
    if set(loaders) != set(FIVE_DATASETS):
        raise ValueError(f'Expected training iterables for {FIVE_DATASETS}')
    if updates_per_dataset < 1 or rounds < 2 or log_every < 0:
        raise ValueError('Require positive updates, at least two rounds and nonnegative log interval')
    if not 0 <= expert_dropout <= 1:
        raise ValueError('Expert dropout must be between zero and one')
    device = next(model.parameters()).device
    dropout_rng = torch.Generator(device=device).manual_seed(seed)
    amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    model.train()
    rng = random.Random(seed)
    streams = {name: iter(loaders[name]) for name in FIVE_DATASETS}
    totals = {name: dict.fromkeys((*LOSS_WEIGHTS, 'total'), 0.0) for name in FIVE_DATASETS}
    order = list(FIVE_DATASETS)
    for cycle in range(updates_per_dataset):
        rng.shuffle(order)
        # Materialize a complete dataset cycle before applying any of its updates.
        batches = {}
        for name in order:
            batch = next(streams[name], None)
            if batch is None:
                streams[name] = iter(loaders[name])
                batch = next(streams[name], None)
                if batch is None:
                    raise ValueError(f'Training iterable is empty or cannot restart: {name}')
            batches[name] = batch
        for name in order:
            inputs, target, valid = _batch_tensors(batches[name], device)
            if hasattr(model, 'native_logits') and expert_dropout:
                inputs = drop_expert_evidence(inputs, expert_dropout, generator=dropout_rng)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                losses = dynamic_losses(model, inputs, target, valid, rounds)
                total = sum(LOSS_WEIGHTS[key] * value for key, value in losses.items())
            metrics = torch.stack((*losses.values(), total)).detach().cpu().tolist()
            if not all(map(math.isfinite, metrics)):
                raise FloatingPointError(f'Non-finite loss on {name} at update {cycle + 1}')
            total.backward()
            optimizer.step()
            for key, value in zip(totals[name], metrics):
                totals[name][key] += value
            if log_every and (cycle == 0 or (cycle + 1) % log_every == 0 or cycle + 1 == updates_per_dataset):
                log = ' '.join(f'{key}={value:.5f}' for key, value in zip(totals[name], metrics))
                print(f'[{name}] {cycle + 1}/{updates_per_dataset} {log}', flush=True)
    return {name: dict(updates=updates_per_dataset,
                       **{key: value/updates_per_dataset for key, value in dataset.items()})
            for name, dataset in totals.items()}
