"""Binary-entropy mask confidence C(M_p) = 1 - Entropy(M_p) / log(2) and gating."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch


DEFAULT_CONFIDENCE_THRESHOLD = 0.70
# Aligns with official CARE evidence.py (entropy_threshold=0.4) so near-boundary
# foreground support is scored without low-probability background halos causing false drops.
DEFAULT_ENTROPY_SUPPORT_THRESHOLD = 0.40
_LOG2 = math.log(2.0)


def binary_entropy_torch(probabilities: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Voxelwise binary entropy H(p) in nats for probabilities in [0, 1]."""
    p = probabilities.float().clamp(eps, 1.0 - eps)
    return -(p * p.log() + (1.0 - p) * (1.0 - p).log())


def binary_entropy_numpy(probabilities: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Voxelwise binary entropy H(p) in nats for probabilities in [0, 1]."""
    p = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1.0 - eps)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def mask_entropy_confidence_torch(
    probabilities: torch.Tensor,
    *,
    support_threshold: float = DEFAULT_ENTROPY_SUPPORT_THRESHOLD,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor]:
    """Compute C(M_p) = 1 - Entropy(M_p) / log(2) per concept [C, ...].

    Returns both global_confidence (mean over all pixels/voxels) and
    confidence (mean over active/uncertain foreground support p >= support_threshold
    or predicted mask p >= 0.5; 0.0 when no predicted foreground exists).
    """
    probs = probabilities.float()
    if probs.ndim < 2:
        raise ValueError('Expected [C, ...] probability tensor')
    flat = probs.flatten(1)
    entropy = binary_entropy_torch(flat, eps=eps)
    mean_entropy_global = entropy.mean(dim=1)
    global_conf = (1.0 - mean_entropy_global / _LOG2).clamp(0.0, 1.0)

    pred_fg = flat >= 0.5
    has_fg = pred_fg.any(dim=1)
    active = (flat > support_threshold) | pred_fg
    active_count = active.sum(dim=1).clamp_min(1)
    active_entropy = (entropy * active.float()).sum(dim=1) / active_count
    active_conf = (1.0 - active_entropy / _LOG2).clamp(0.0, 1.0)
    confidence = torch.where(has_fg, active_conf, torch.zeros_like(active_conf))
    return {
        'confidence': confidence,
        'confidence_pct': (confidence * 100.0).clamp(0.0, 100.0),
        'global_confidence': global_conf,
        'mean_entropy_nats': torch.where(has_fg, active_entropy, mean_entropy_global),
        'global_entropy_nats': mean_entropy_global,
        'foreground_voxels': pred_fg.sum(dim=1),
    }


def mask_entropy_confidence(
    probabilities: np.ndarray | torch.Tensor,
    *,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    support_threshold: float = DEFAULT_ENTROPY_SUPPORT_THRESHOLD,
    use_global: bool = False,
    predicted_iou: float | None = None,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Compute single-mask entropy confidence C(M_p) = 1 - Entropy(M_p) / log(2),
    optionally combined conservatively with a learned IoU prediction head."""
    if isinstance(probabilities, torch.Tensor):
        arr = probabilities.detach().float().cpu().numpy()
    else:
        arr = np.asarray(probabilities, dtype=np.float64)
    if arr.size == 0:
        return {
            'confidence': 0.0,
            'confidence_pct': 0.0,
            'foreground_confidence': 0.0,
            'global_confidence': 0.0,
            'mean_entropy_nats': _LOG2,
            'global_entropy_nats': _LOG2,
            'foreground_voxels': 0,
            'tau_c': float(threshold),
            'passed': False,
            'reason': 'empty_array',
        }
    entropy = binary_entropy_numpy(arr, eps=eps)
    global_entropy = float(entropy.mean())
    global_conf = float(np.clip(1.0 - global_entropy / _LOG2, 0.0, 1.0))

    pred_fg = arr >= 0.5
    fg_voxels = int(pred_fg.sum())
    if fg_voxels == 0:
        fg_entropy = _LOG2
        fg_conf = 0.0
    else:
        active = (arr > support_threshold) | pred_fg
        fg_entropy = float(entropy[active].mean())
        fg_conf = float(np.clip(1.0 - fg_entropy / _LOG2, 0.0, 1.0))

    entropy_score = global_conf if use_global else fg_conf
    pred_iou_val = (
        float(np.clip(float(predicted_iou), 0.0, 1.0))
        if predicted_iou is not None and math.isfinite(float(predicted_iou))
        else None
    )
    score = min(entropy_score, pred_iou_val) if pred_iou_val is not None else entropy_score
    passed = bool(fg_voxels > 0 and score >= float(threshold))
    if passed:
        reason = None
    elif fg_voxels == 0:
        reason = 'empty_mask'
    elif pred_iou_val is not None and pred_iou_val < float(threshold) <= entropy_score:
        reason = 'below_predicted_iou_threshold'
    else:
        reason = 'below_confidence_threshold'
    out = {
        'confidence': score,
        'confidence_pct': round(score * 100.0, 2),
        'entropy_confidence': entropy_score,
        'foreground_confidence': fg_conf,
        'global_confidence': global_conf,
        'mean_entropy_nats': global_entropy if use_global else fg_entropy,
        'global_entropy_nats': global_entropy,
        'foreground_voxels': fg_voxels,
        'tau_c': float(threshold),
        'passed': passed,
        'reason': reason,
    }
    if pred_iou_val is not None:
        out['predicted_iou'] = pred_iou_val
    return out


def gate_masks_by_confidence(
    masks: Mapping[str, np.ndarray],
    probabilities: Mapping[str, np.ndarray] | None = None,
    confidence_records: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    support_threshold: float = DEFAULT_ENTROPY_SUPPORT_THRESHOLD,
    use_global: bool = False,
    confidence_metric: str = 'foreground_dual',
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
    """Filter out masks with C(M_p) < tau_c so poor segmentations fall back to Global view."""
    if confidence_metric not in ('foreground_dual', 'global', 'global_dual'):
        raise ValueError(f'Unsupported confidence_metric: {confidence_metric}')
    effective_use_global = bool(use_global or confidence_metric in ('global', 'global_dual'))
    accepted: dict[str, np.ndarray] = {}
    audit: dict[str, dict[str, Any]] = {}
    for concept, mask in masks.items():
        if confidence_records is not None and concept in confidence_records:
            rec = dict(confidence_records[concept])
            if effective_use_global and rec.get('global_confidence') is not None:
                entropy_score = float(rec['global_confidence'])
            else:
                entropy_score = float(rec.get('entropy_confidence', rec.get('confidence', 0.0)))
            pred_iou = rec.get('predicted_iou')
            if pred_iou is not None and math.isfinite(float(pred_iou)):
                pred_iou_val = float(np.clip(float(pred_iou), 0.0, 1.0))
                rec['predicted_iou'] = pred_iou_val
            else:
                pred_iou_val = None
            if confidence_metric == 'global':
                score = entropy_score
            elif pred_iou_val is not None:
                score = min(entropy_score, pred_iou_val)
            else:
                score = entropy_score
            fg_voxels = int(rec.get('foreground_voxels', int(np.asarray(mask).sum())))
            passed = bool(fg_voxels > 0 and score >= float(threshold))
            rec['confidence'] = score
            rec['confidence_metric'] = confidence_metric
            rec['tau_c'] = float(threshold)
            rec['passed'] = passed
            rec['confidence_pct'] = round(score * 100.0, 2)
            if passed:
                rec['reason'] = None
            else:
                if fg_voxels == 0:
                    rec['reason'] = 'empty_mask'
                elif (
                    confidence_metric != 'global'
                    and pred_iou_val is not None
                    and pred_iou_val < float(threshold) <= entropy_score
                ):
                    rec['reason'] = 'below_predicted_iou_threshold'
                else:
                    rec['reason'] = 'below_confidence_threshold'
        elif probabilities is not None and concept in probabilities:
            rec = mask_entropy_confidence(
                probabilities[concept],
                threshold=threshold,
                support_threshold=support_threshold,
                use_global=effective_use_global,
            )
            rec['confidence_metric'] = confidence_metric
        else:
            fg_voxels = int(np.asarray(mask, dtype=bool).sum())
            rec = {
                'confidence': None,
                'confidence_pct': None,
                'foreground_confidence': None,
                'global_confidence': None,
                'mean_entropy_nats': None,
                'global_entropy_nats': None,
                'foreground_voxels': fg_voxels,
                'confidence_metric': confidence_metric,
                'tau_c': float(threshold),
                'passed': bool(fg_voxels > 0),
                'reason': None if fg_voxels > 0 else 'empty_mask',
                'unscored_binary_fallback': True,
            }
        audit[concept] = rec
        if rec['passed']:
            accepted[concept] = mask
    return accepted, audit
