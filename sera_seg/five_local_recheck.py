"""Apply image-selected hypotheses using original-voxel and Stage-2 dynamic ROIs."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from sera_seg.five_data import (
    CT_LESION_CONCEPT,
    HIGHRES_PATCH_SHAPE,
    LIVER_ROI_SHAPE,
    PATCH_SHAPE,
    native_crop_starts,
    normalization,
    normalize_ct_input,
    resize,
)


def recheck_native_crops(model, row, native, fields, seed, *, max_crops=4):
    """Verify CT lesion discovery candidates with crops at original voxel spacing."""
    lesion = CT_LESION_CONCEPT.get(row['dataset'])
    if not model.game.has_discovery or lesion not in row['queries']:
        return []
    concept = row['queries'].index(lesion)
    discovery = fields['discovery'][concept]
    independent = getattr(model, 'independent_lesion_proposals', False)
    direct_fusion = getattr(model, 'native_direct_fusion', False)
    local_logits, checked, bounds, native_rois = collect_native_evidence(
        model, row, native, fields['lesion_location'], seed.device, lesion, max_crops,
        capture_native_rois=direct_fusion)

    # The heatmap prioritizes crops. Local native features provide the lesion mask.
    proposal = fields['discovery'].clone()
    verification = local_logits if independent else torch.minimum(discovery, local_logits)
    proposal[concept] = verification.masked_fill(~checked, 0)
    fields['discovery'] = proposal
    reference = fields['quality_prior'].clone()
    reference[concept] = torch.where(checked, (reference[concept] + local_logits) * .5,
                                     reference[concept])
    fields['quality_prior'] = reference
    if direct_fusion and native_rois:
        fields['native_roi_updates'] = [
            dict(kind='roi', concept_index=concept, start=start, stop=stop,
                 logits=roi_logits.half(), blend_alpha=0.75)
            for start, stop, roi_logits in native_rois
        ]
    return bounds


def _tukey_1d(u, taper=0.12):
    """Flat-top Tukey feathering in [0.05, 1.0]: 1.0 in interior, smooth cosine taper on border."""
    w = torch.ones_like(u)
    if taper > 0:
        left = u < taper
        right = u > (1.0 - taper)
        if left.any():
            w = torch.where(left, 0.5 * (1.0 - torch.cos(math.pi * (u / taper).clamp(0.0, 1.0))), w)
        if right.any():
            w = torch.where(right, 0.5 * (1.0 - torch.cos(math.pi * ((1.0 - u) / taper).clamp(0.0, 1.0))), w)
    return w.clamp(0.05, 1.0)


def apply_native_roi_refinement(slab_logits, native_roi_updates, z_left, z_right, *, blend_alpha=0.85):
    """Directly fuse native-resolution and resized Stage-2 ROI logits onto the native-grid slab.

    slab_logits: [C, X, Y, Z_slab] float tensor on device.
    native_roi_updates: list of dicts describing ROI updates or exterior suppression masks.
    """
    if not native_roi_updates:
        return slab_logits
    out = slab_logits.clone()
    device, dtype = out.device, out.dtype
    slab_depth = z_right - z_left
    for item in native_roi_updates:
        kind = item.get('kind', 'roi')
        concept = int(item['concept_index'])
        start = item['start']
        stop = item['stop']
        x0, y0, z0_box = int(start[0]), int(start[1]), int(start[2])
        x1, y1, z1_box = int(stop[0]), int(stop[1]), int(stop[2])

        if kind == 'exterior_suppress':
            clamp_max = float(item.get('clamp_max', -4.0))
            oz0 = max(z_left, z0_box)
            oz1 = min(z_right, z1_box)
            if oz0 >= oz1:
                out[concept] = out[concept].clamp_max(clamp_max)
            else:
                inside = torch.zeros(out.shape[1:], dtype=torch.bool, device=device)
                inside[x0:x1, y0:y1, (oz0 - z_left):(oz1 - z_left)] = True
                out[concept] = torch.where(inside, out[concept], out[concept].clamp_max(clamp_max))
            continue

        oz0 = max(z_left, z0_box)
        oz1 = min(z_right, z1_box)
        if oz0 >= oz1:
            continue
        box_x, box_y, box_z = x1 - x0, y1 - y0, z1_box - z0_box
        if box_x <= 0 or box_y <= 0 or box_z <= 0:
            continue
        roi_full = item['logits'].to(device=device, dtype=dtype).clamp(-10.0, 10.0)
        alpha = float(item.get('blend_alpha', blend_alpha))
        neg_alpha = item.get('neg_blend_alpha', None)

        ux = (torch.arange(box_x, device=device, dtype=dtype) + 0.5) / box_x
        uy = (torch.arange(box_y, device=device, dtype=dtype) + 0.5) / box_y
        uz = (torch.arange(oz0 - z0_box, oz1 - z0_box, device=device, dtype=dtype) + 0.5) / box_z
        wx = _tukey_1d(ux)
        wy = _tukey_1d(uy)
        wz = _tukey_1d(uz)
        weight_slice = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]

        if tuple(roi_full.shape) == (box_x, box_y, box_z):
            roi_slice = roi_full[:, :, (oz0 - z0_box):(oz1 - z0_box)]
        else:
            gx = 2.0 * ux - 1.0
            gy = 2.0 * uy - 1.0
            gz = 2.0 * uz - 1.0
            grid = torch.stack(torch.meshgrid(gx, gy, gz, indexing='ij')[::-1], dim=-1)[None]
            roi_slice = F.grid_sample(roi_full[None, None], grid, mode='bilinear',
                                      padding_mode='border', align_corners=False)[0, 0]

        w_slice = (alpha * weight_slice).clamp(0.0, 1.0)
        sz0, sz1 = oz0 - z_left, oz1 - z_left
        if 0 <= sz0 < sz1 <= slab_depth:
            base_slice = out[concept, x0:x1, y0:y1, sz0:sz1].clamp(-10.0, 10.0)
            if neg_alpha is not None:
                # Probability-space asymmetric fusion prevents extreme negative logits (-10..-26)
                # from narrow local crops from erasing broader-context positive detections, while
                # retaining full fusion strength for positive discovery and background FP suppression.
                w_neg = (float(neg_alpha) * weight_slice).clamp(0.0, 1.0)
                eff_w = torch.where((base_slice > 0.0) & (roi_slice < base_slice), w_neg, w_slice)
                fused_p = torch.lerp(base_slice.sigmoid(), roi_slice.sigmoid(), eff_w).clamp(1e-4, 1.0 - 1e-4)
                out[concept, x0:x1, y0:y1, sz0:sz1] = torch.logit(fused_p)
            else:
                out[concept, x0:x1, y0:y1, sz0:sz1] = torch.lerp(base_slice, roi_slice, w_slice)
    return out


@torch.no_grad()
def _evolve_roi(model, roi_np, queries, dataset, native_shape, start, stop, device):
    """Run full Stage-2 EvoSERA dynamic evolution on a high-resolution ROI."""
    roi_tensor = torch.as_tensor(roi_np, dtype=torch.float32, device=device)
    base, fields, query, relations, seed = model.inputs(
        roi_tensor, queries, dataset, native_shape, start=start, context=None, stop=stop)
    decisions = []
    step = None
    for step in model.evolve(fields, query, relations, seed):
        decisions.append(step['decision'])
    dynamic = model.combine(base, seed, step['logits'])
    return dynamic, decisions


@torch.no_grad()
def refine_native_dynamic_rois(model, row, native, whole_dynamic, fields, *, max_crops=6):
    """GT-free Stage-2 dynamic evolution on predicted tumor ROIs (msd_liver and autopet).

    - msd_liver: zooms into Stage-1 predicted liver bbox at (128,128,128) + optional 1:1 native
      (96,96,80) intra-liver tumor hotspot crops + exterior liver_tumor suppression.
    - autopet: zooms into up to max_crops Stage-1 PET/CT hotspot peaks at 1:1 native (96,96,80)
      spacing; produces 0 crops on lesion-free scans.
    """
    dataset = row['dataset']
    if dataset not in ('msd_liver', 'autopet'):
        return [], [], []
    device = whole_dynamic.device
    native_shape = tuple(int(v) for v in native.shape[1:])
    view_shape = tuple(int(v) for v in whole_dynamic.shape[1:])
    use_multi_window = getattr(model, 'ct_multi_window', False) and row['modality'] == 'CT'
    intensity_range = normalization(row, native)
    updates = []
    extra_decisions = []
    bounds = []

    if dataset == 'msd_liver' and 'liver' in row['queries'] and 'liver_tumor' in row['queries']:
        liver_idx = row['queries'].index('liver')
        tumor_idx = row['queries'].index('liver_tumor')
        liver_logits = whole_dynamic[liver_idx].float()
        liver_mask = liver_logits >= -0.5
        if not liver_mask.any():
            if float(liver_logits.max()) < -3.0:
                return [], [], []
            thresh = torch.quantile(liver_logits.flatten(), 0.94)
            liver_mask = liver_logits >= thresh
        coords = liver_mask.nonzero()
        margins = (24, 24, 20)
        start = []
        stop = []
        for axis, (nv, vv, margin) in enumerate(zip(native_shape, view_shape, margins)):
            lo_v = int(coords[:, axis].min().item())
            hi_v = int(coords[:, axis].max().item()) + 1
            a = max(0, int(math.floor(lo_v * nv / vv)) - margin)
            b = min(nv, int(math.ceil(hi_v * nv / vv)) + margin)
            if b - a < 16:
                center = (a + b) // 2
                a = max(0, center - 8)
                b = min(nv, a + 16)
            start.append(a)
            stop.append(b)
        start_t, stop_t = tuple(start), tuple(stop)
        region = tuple(slice(a, b) for a, b in zip(start_t, stop_t))
        raw_crop = native[(slice(None), *region)]
        resized = np.stack([resize(ch.astype(np.float32, copy=False), LIVER_ROI_SHAPE, 1)
                            for ch in raw_crop])
        roi_np = normalize_ct_input(row, resized, intensity_range, ct_multi_window=use_multi_window)
        roi_dyn, roi_dec = _evolve_roi(model, roi_np, row['queries'], dataset, native_shape,
                                       start_t, stop_t, device)
        extra_decisions.extend(roi_dec)
        bounds.append([[int(a), int(b)] for a, b in zip(start_t, stop_t)])

        # Suppress distant abdominal false positives outside the predicted liver box.
        updates.append(dict(kind='exterior_suppress', concept_index=tumor_idx,
                            start=start_t, stop=stop_t, clamp_max=-4.0))
        updates.append(dict(kind='roi', concept_index=liver_idx, start=start_t, stop=stop_t,
                            logits=roi_dyn[liver_idx].detach().half().cpu(), blend_alpha=0.88))
        updates.append(dict(kind='roi', concept_index=tumor_idx, start=start_t, stop=stop_t,
                            logits=roi_dyn[tumor_idx].detach().clamp(-10.0, 10.0).half().cpu(),
                            blend_alpha=0.85, neg_blend_alpha=0.30))

        # Optional 1:1 native (96,96,80) dynamic refinement on up to 2 intra-liver tumor peaks.
        tumor_prob = roi_dyn[tumor_idx].float().sigmoid().clone()
        # Combine Liver-ROI probability with Stage-1 whole-view tumor/location cues mapped into ROI.
        box_span = np.asarray([b - a for a, b in zip(start_t, stop_t)], dtype=np.float32)
        roi_dims = np.asarray(LIVER_ROI_SHAPE, dtype=np.float32)
        grid_axes = [
            torch.linspace(
                2.0 * (start_t[ax] + 0.5) / max(native_shape[ax], 1) - 1.0,
                2.0 * (stop_t[ax] - 0.5) / max(native_shape[ax], 1) - 1.0,
                LIVER_ROI_SHAPE[ax], device=device, dtype=torch.float32,
            )
            for ax in range(3)
        ]
        roi_grid = torch.stack(torch.meshgrid(*grid_axes, indexing='ij')[::-1], dim=-1)[None]
        stage1_tumor_roi = F.grid_sample(
            whole_dynamic[tumor_idx].float().sigmoid()[None, None],
            roi_grid, mode='bilinear', padding_mode='border', align_corners=False,
        )[0, 0]
        tumor_prob = torch.maximum(tumor_prob, 0.85 * stage1_tumor_roi)
        if 'lesion_location' in fields:
            loc_roi = F.grid_sample(
                fields['lesion_location'].float().sigmoid()[None, None],
                roi_grid, mode='bilinear', padding_mode='border', align_corners=False,
            )[0, 0]
            tumor_prob = torch.maximum(tumor_prob, 0.5 * loc_roi)

        patch_size = np.minimum(np.asarray(native_shape), HIGHRES_PATCH_SHAPE)
        for _ in range(min(2, max_crops)):
            peak_val = float(tumor_prob.max().item())
            if peak_val < 0.15:
                break
            flat_idx = int(tumor_prob.argmax().item())
            r_idx = np.unravel_index(flat_idx, LIVER_ROI_SHAPE)
            native_center = np.array([
                int(round(start_t[ax] + (r_idx[ax] + 0.5) * box_span[ax] / roi_dims[ax]))
                for ax in range(3)
            ], dtype=int)
            p_start = np.clip(native_center - patch_size // 2, 0, np.asarray(native_shape) - patch_size)
            p_stop = p_start + patch_size
            # Suppress the covered region in ROI coordinates for NMS.
            sup_slices = []
            for ax in range(3):
                r0 = max(0, int(math.floor((p_start[ax] - start_t[ax]) * roi_dims[ax] / max(box_span[ax], 1.0))))
                r1 = min(LIVER_ROI_SHAPE[ax], int(math.ceil((p_stop[ax] - start_t[ax]) * roi_dims[ax] / max(box_span[ax], 1.0))))
                sup_slices.append(slice(r0, max(r0 + 1, r1)))
            tumor_prob[tuple(sup_slices)] = 0.0

            p_region = tuple(slice(int(a), int(b)) for a, b in zip(p_start, p_stop))
            p_raw = native[(slice(None), *p_region)]
            p_np = normalize_ct_input(row, p_raw, intensity_range, ct_multi_window=use_multi_window)
            p_start_t = tuple(int(v) for v in p_start)
            p_stop_t = tuple(int(v) for v in p_stop)
            p_dyn, p_dec = _evolve_roi(model, p_np, row['queries'], dataset, native_shape,
                                       p_start_t, p_stop_t, device)
            extra_decisions.extend(p_dec)
            bounds.append([[int(a), int(b)] for a, b in zip(p_start_t, p_stop_t)])
            updates.append(dict(kind='roi', concept_index=tumor_idx, start=p_start_t, stop=p_stop_t,
                                logits=p_dyn[tumor_idx].detach().clamp(-10.0, 10.0).half().cpu(),
                                blend_alpha=0.85, neg_blend_alpha=0.15))
        return updates, extra_decisions, bounds

    if dataset == 'autopet' and 'lesion' in row['queries']:
        lesion_idx = row['queries'].index('lesion')
        score = whole_dynamic[lesion_idx].float().sigmoid().clone()
        if 'lesion_location' in fields:
            loc_prob = F.interpolate(fields['lesion_location'].float()[None, None].sigmoid(),
                                     size=view_shape, mode='trilinear', align_corners=False)[0, 0]
            score = torch.maximum(score, 0.5 * loc_prob)
        threshold = 0.15
        if float(score.max().item()) < threshold:
            return [], [], []
        patch_size = np.minimum(np.asarray(native_shape), HIGHRES_PATCH_SHAPE)
        for _ in range(max_crops):
            peak_val = float(score.max().item())
            if peak_val < threshold:
                break
            flat_idx = int(score.argmax().item())
            v_idx = np.unravel_index(flat_idx, view_shape)
            native_center = np.array([
                int(round((v_idx[ax] + 0.5) * native_shape[ax] / view_shape[ax]))
                for ax in range(3)
            ], dtype=int)
            p_start = np.clip(native_center - patch_size // 2, 0, np.asarray(native_shape) - patch_size)
            p_stop = p_start + patch_size
            # NMS: clear covered crop volume in Stage-1 view coordinates.
            sup_slices = []
            for ax in range(3):
                v0 = max(0, int(math.floor(p_start[ax] * view_shape[ax] / native_shape[ax])))
                v1 = min(view_shape[ax], int(math.ceil(p_stop[ax] * view_shape[ax] / native_shape[ax])))
                sup_slices.append(slice(v0, max(v0 + 1, v1)))
            score[tuple(sup_slices)] = 0.0

            p_region = tuple(slice(int(a), int(b)) for a, b in zip(p_start, p_stop))
            p_raw = native[(slice(None), *p_region)]
            p_np = normalize_ct_input(row, p_raw, intensity_range, ct_multi_window=use_multi_window)
            p_start_t = tuple(int(v) for v in p_start)
            p_stop_t = tuple(int(v) for v in p_stop)
            p_dyn, p_dec = _evolve_roi(model, p_np, row['queries'], dataset, native_shape,
                                       p_start_t, p_stop_t, device)
            extra_decisions.extend(p_dec)
            bounds.append([[int(a), int(b)] for a, b in zip(p_start_t, p_stop_t)])
            updates.append(dict(kind='roi', concept_index=lesion_idx, start=p_start_t, stop=p_stop_t,
                                logits=p_dyn[lesion_idx].detach().clamp(-10.0, 10.0).half().cpu(),
                                blend_alpha=0.90, neg_blend_alpha=0.25))
        return updates, extra_decisions, bounds

    return [], [], []


@torch.no_grad()
def collect_native_evidence(model, row, native, priority, device, lesion, max_crops, *,
                            capture_native_rois=False):
    model_channel = model.concepts.index(lesion)
    original = np.asarray(native.shape[1:])
    size = np.minimum(original, PATCH_SHAPE)
    search = priority.clone()
    crop_starts = [native_crop_starts(n, c, g) for n, c, g in zip(original, size, search.shape)]
    native_centers = [(torch.arange(n, device=device) + .5) * pixels / n - .5
                      for n, pixels in zip(search.shape, original)]
    use_multi_window = getattr(model, 'ct_multi_window', False) and row['modality'] == 'CT'
    low, high = normalization(row, native)
    checked = torch.zeros_like(search, dtype=torch.bool)
    local_logits = torch.full_like(search, -torch.inf)
    bounds = []
    native_rois = []
    for _ in range(max_crops):
        index = int(search.argmax())
        grid_index = np.unravel_index(index, search.shape)
        if not torch.isfinite(search[grid_index]):
            break
        start = np.asarray([axis[index] for axis, index in zip(crop_starts, grid_index)])
        stop = start + size
        slices = tuple(slice(a, b) for a, b in zip(start, stop))
        raw_crop = native[(slice(None), *slices)]
        crop = normalize_ct_input(row, raw_crop, (low, high), ct_multi_window=use_multi_window)
        crop = torch.as_tensor(crop, dtype=torch.float32, device=device)
        _, decoded = model.encode(crop, False)
        decoded = decoded[(slice(None), slice(None), *(slice(0, n) for n in size))]
        residual = model.game.discovery_mask(model.game.discovery_features(decoded))
        if getattr(model, 'independent_lesion_proposals', False):
            patch_logits = residual
        else:
            patch_logits = model.game.initial_mask(decoded) + residual
        patch_logits = patch_logits[:, model_channel:model_channel + 1].float()
        if capture_native_rois:
            native_rois.append((tuple(int(v) for v in start), tuple(int(v) for v in stop),
                                patch_logits[0, 0].detach().cpu()))
        covered = [(axis >= a - .5) & (axis < b - .5)
                   for axis, a, b in zip(native_centers, start, stop)]
        sampled = [(2 * (axis[valid] - a + .5) / n - 1)
                   for axis, valid, a, n in zip(native_centers, covered, start, size)]
        indices = tuple(slice(int(ids[0]), int(ids[-1]) + 1)
                        for valid in covered for ids in (valid.nonzero().flatten(),))
        grid = torch.stack(torch.meshgrid(*sampled, indexing='ij')[::-1], dim=-1)[None]
        local = F.grid_sample(patch_logits, grid, mode='bilinear', padding_mode='border',
                              align_corners=False)[0, 0]
        local_logits[indices] = torch.maximum(local_logits[indices], local)
        checked[indices] = True
        search[indices] = -torch.inf
        bounds.append([[int(a), int(b)] for a, b in zip(start, stop)])

    return local_logits, checked, bounds, native_rois
