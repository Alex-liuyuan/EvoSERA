"""Native annotations and bounded training views for the five-dataset cohort."""

import os
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import zoom

from .io import read_json, sha256


SPLITS = {
    'totalsegmentator': (74, 18),
    'autopet': (26, 6),
    'msd_liver': (95, 23),
    'msd_hippocampus': (188, 46),
    'kvasir': (721, 179),
}
VIEW_LIMITS = {'CT': (112, 112, 144), 'MRI': (64, 72, 64), 'RGB_endoscopy': (224, 224, 1)}
HIGHRES_VIEW_LIMITS = {'CT': (160, 160, 192), 'MRI': (64, 72, 64), 'RGB_endoscopy': (320, 320, 1)}
CT_CONTEXT_LIMITS = (64, 64, 96)
CT_MULTI_WINDOWS = ((-125.0, 275.0), (-50.0, 150.0), (-1000.0, 500.0))
PATCH_SHAPE = (48, 48, 40)
HIGHRES_PATCH_SHAPE = (96, 96, 80)
LIVER_ROI_SHAPE = (128, 128, 128)
CT_LESION_CONCEPT = {'autopet': 'lesion', 'msd_liver': 'liver_tumor'}


def read_scope(path):
    rows = read_json(path)
    keys, image_roles, counts = set(), {}, {}
    for row in rows:
        key, role = row['key'], row['split']
        original_roles = ('train',) if role == 'train' else ('train', 'val')
        if (row['dataset'] not in SPLITS or role not in ('train', 'val') or
                row['original_split'] not in original_roles or
                row['gradient_use_allowed'] != (role == 'train') or
                row.get('geometry_admitted') is False or key in keys):
            raise ValueError(f'Invalid fixed case binding: {key}')
        keys.add(key)
        image_hash = row['image']['sha256']
        if image_roles.setdefault(image_hash, role) != role:
            raise ValueError(f'Image crosses development roles: {key}')
        entry = (row['dataset'], role)
        counts[entry] = counts.get(entry, 0) + 1
    if counts != {(ds, role): n for ds, ns in SPLITS.items() for role, n in zip(('train', 'val'), ns)}:
        raise ValueError(f'Fixed cohort counts differ: {counts}')
    return rows


def read_image(row, *, include_pet=False):
    source = row['image']
    image_path = source['path']
    if sha256(image_path) != source['sha256']:
        raise ValueError(f'Image hash mismatch: {row["key"]}')
    if row['modality'] == 'RGB_endoscopy':
        with Image.open(image_path) as image:
            values = np.array(image.convert('RGB')).transpose(2, 1, 0)[..., None]
    else:
        volume = nib.load(image_path)
        if not np.allclose(volume.affine, source['affine'], atol=1e-5, rtol=0):
            raise ValueError(f'Image affine mismatch: {row["key"]}')
        values = np.asarray(volume.dataobj)[None]
        if include_pet and row['dataset'] == 'autopet':
            pet_path = Path(image_path).with_name('SUV.nii.gz')
            if not pet_path.exists():
                raise FileNotFoundError(f'Paired AutoPET SUV volume missing: {pet_path}')
            pet_volume = nib.load(str(pet_path))
            if pet_volume.shape != tuple(source['shape']) or not np.allclose(
                    pet_volume.affine, source['affine'], atol=1e-4, rtol=0):
                raise ValueError(f'Paired PET geometry mismatch: {row["key"]}')
            pet = np.asarray(pet_volume.dataobj)[None]
            values = np.concatenate((values, pet), axis=0)
    if values.shape[1:] != tuple(source['shape']):
        raise ValueError(f'Image shape mismatch: {row["key"]}')
    return values


def read_label(row):
    path = Path(row['prepared_directory']) / 'ground_truth.json'
    if sha256(path) != row['truth_receipt_sha256']:
        raise ValueError(f'Label receipt hash mismatch: {row["key"]}')
    receipt = read_json(path)
    label_path = receipt['labelmap']
    if sha256(label_path) != row['packed_label_sha256']:
        raise ValueError(f'Packed label hash mismatch: {row["key"]}')
    label = nib.load(label_path)
    affine = row['image']['affine']
    if label.shape != tuple(row['image']['shape']) or (affine is not None and
            not np.allclose(label.affine, affine, atol=1e-5, rtol=0)):
        raise ValueError(f'Native label geometry mismatch: {row["key"]}')
    concepts = receipt['concepts']
    bits = [int(receipt['bit_values'][name])
            if concepts.get(name, {}).get('status') == 'original_binary_annotation' else 0
            for name in row['queries']]
    packed = np.asarray(label.dataobj)
    if packed.dtype.kind not in 'ui' or not any(bits):
        raise ValueError(f'No usable independent annotations: {row["key"]}')
    if any(bit and (bit & (bit - 1) or bit > np.iinfo(packed.dtype).max) for bit in bits):
        raise ValueError(f'Invalid packed bit: {row["key"]}')
    return packed, np.asarray(bits, dtype=packed.dtype), concepts


def resize(array, shape, order):
    if array.shape == tuple(shape):
        return array.copy()
    return zoom(array, [out / size for out, size in zip(shape, array.shape)], order=order,
                mode='nearest', grid_mode=True, prefilter=False)


def normalization(row, values):
    if row['modality'] == 'RGB_endoscopy':
        return 0, 255
    if row['modality'] == 'CT':
        return (-125, 275) if row['dataset'] == 'msd_liver' else (-1000, 500)
    window = row['image'].get('preprocessing', {}).get('window_by_channel', {}).get('0')
    return window if window is not None else np.quantile(values, [.005, .995])


def normalize_ct_windows(values, windows=CT_MULTI_WINDOWS):
    """Stack soft-tissue, narrow-lesion, and wide body-context HU windows into 3 channels."""
    base = values[0] if values.ndim == 4 else values
    channels = [normalize(base, low, high) for low, high in windows]
    return np.stack(channels, axis=0)


def normalize_pet_ct(values):
    """Encode paired CT + PET SUV into 3 channels: soft-tissue CT, linear SUV [0,8], log SUV [0,50]."""
    if values.ndim != 4 or values.shape[0] < 2:
        return normalize_ct_windows(values)
    ct = normalize(values[0], -125.0, 275.0)
    suv_raw = np.nan_to_num(values[1].astype(np.float32, copy=False), nan=0.0, posinf=50.0, neginf=0.0)
    suv_lin = np.clip(suv_raw, 0.0, 8.0) / 8.0
    suv_log = np.log1p(np.clip(suv_raw, 0.0, 50.0)) / float(np.log1p(50.0))
    result = np.stack((ct, suv_lin, suv_log), axis=0).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite PET/CT image after normalization')
    return result


def normalize_ct_input(row, values, intensity_range, *, ct_multi_window=False):
    if ct_multi_window and row['modality'] == 'CT':
        if row['dataset'] == 'autopet' and values.ndim == 4 and values.shape[0] >= 2:
            return normalize_pet_ct(values)
        return normalize_ct_windows(values)
    return normalize(values, *intensity_range)


def image_view(row, values, limits=None, *, ct_multi_window=False, highres=False):
    shape = np.asarray(values.shape[1:])
    table = HIGHRES_VIEW_LIMITS if highres else VIEW_LIMITS
    limits = limits or table[row['modality']]
    scale = min(1., min(limit / size for limit, size in zip(limits, shape)))
    view_shape = np.maximum(1, np.rint(shape * scale)).astype(int)
    low, high = normalization(row, values)
    result = np.stack([resize(channel.astype(np.float32, copy=False), view_shape, 1)
                       for channel in values])
    if ct_multi_window and row['modality'] == 'CT':
        if row['dataset'] == 'autopet' and result.shape[0] >= 2:
            return normalize_pet_ct(result), CT_MULTI_WINDOWS[0]
        return normalize_ct_windows(result), CT_MULTI_WINDOWS[0]
    return normalize(result, low, high), (low, high)


def normalize(values, low, high):
    result = np.clip((values.astype(np.float32, copy=False) - low) / max(high - low, 1e-6), 0, 1)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite image after modality normalization')
    return result


def augment_training_view(image, target, modality, rng, *, context=None, spatial_locked=False, dataset=None):
    """Anatomy-safe online training augmentation.

    Never horizontally flips 3D CT because TotalSegmentator contains paired
    left/right organs (kidney_left/right, adrenal_gland_left/right).
    """
    image = image.astype(np.float32, copy=True)
    target = target.copy()
    ctx = context.astype(np.float32, copy=True) if context is not None else None

    if modality == 'RGB_endoscopy':
        # Endoscopy polyps are rotation/flip invariant in the 2D plane (axis 1, 2; Z=1).
        if not spatial_locked:
            if rng.random() < 0.5:
                image = image[:, ::-1, :, :].copy()
                target = target[::-1, :, :].copy()
            if rng.random() < 0.5:
                image = image[:, :, ::-1, :].copy()
                target = target[:, ::-1, :].copy()
            k = int(rng.integers(0, 4))
            if k:
                image = np.rot90(image, k, axes=(1, 2)).copy()
                target = np.rot90(target, k, axes=(0, 1)).copy()
            if rng.random() < 0.35:
                # Random zoom-in crop preserving aspect ratio and resizing back.
                h, w = image.shape[1], image.shape[2]
                frac = float(rng.uniform(0.82, 0.98))
                ch, cw = max(16, int(round(h * frac))), max(16, int(round(w * frac)))
                y0 = int(rng.integers(0, max(1, h - ch + 1)))
                x0 = int(rng.integers(0, max(1, w - cw + 1)))
                sub_img = image[:, y0:y0 + ch, x0:x0 + cw, :]
                sub_tgt = target[y0:y0 + ch, x0:x0 + cw, :]
                image = np.stack([resize(ch_arr, (h, w, 1), 1) for ch_arr in sub_img], axis=0)
                target = resize(sub_tgt, (h, w, 1), 0)
        if rng.random() < 0.6:
            scale = rng.uniform(0.85, 1.15, size=(image.shape[0], 1, 1, 1)).astype(np.float32)
            shift = rng.uniform(-0.06, 0.06, size=(image.shape[0], 1, 1, 1)).astype(np.float32)
            image = np.clip(image * scale + shift, 0.0, 1.0)
        if rng.random() < 0.3:
            gamma = float(rng.uniform(0.85, 1.18))
            image = np.clip(image, 1e-6, 1.0) ** gamma
    elif modality == 'MRI':
        # Hippocampus anterior/posterior separates along axes 1 and 2; axis 0 is L/R safe.
        if not spatial_locked:
            if rng.random() < 0.5:
                image = image[:, ::-1, :, :].copy()
                target = target[::-1, :, :].copy()
            if rng.random() < 0.45:
                # Border-padded translation avoids wrap-around artifacts.
                shifts = [int(rng.integers(-3, 4)) for _ in range(3)]
                if any(shifts):
                    d, h, w = target.shape
                    pad = tuple((max(0, s), max(0, -s)) for s in shifts)
                    img_p = np.pad(image, ((0, 0), *pad), mode='edge')
                    tgt_p = np.pad(target, pad, mode='constant', constant_values=0)
                    sl = tuple(slice(max(0, -s), max(0, -s) + sz) for s, sz in zip(shifts, (d, h, w)))
                    image = img_p[(slice(None), *sl)].copy()
                    target = tgt_p[sl].copy()
            if rng.random() < 0.35:
                # Mild isotropic zoom-in crop preserving anterior/posterior polarity.
                d, h, w = target.shape
                frac = float(rng.uniform(0.86, 0.98))
                cd, ch, cw = max(8, int(round(d * frac))), max(8, int(round(h * frac))), max(8, int(round(w * frac)))
                x0 = int(rng.integers(0, max(1, d - cd + 1)))
                y0 = int(rng.integers(0, max(1, h - ch + 1)))
                z0 = int(rng.integers(0, max(1, w - cw + 1)))
                sub_img = image[:, x0:x0 + cd, y0:y0 + ch, z0:z0 + cw]
                sub_tgt = target[x0:x0 + cd, y0:y0 + ch, z0:z0 + cw]
                image = np.stack([resize(c, (d, h, w), 1) for c in sub_img], axis=0)
                target = resize(sub_tgt, (d, h, w), 0)
        if rng.random() < 0.65:
            scale = float(rng.uniform(0.88, 1.12))
            shift = float(rng.uniform(-0.05, 0.05))
            image = np.clip(image * scale + shift, 0.0, 1.0)
        if rng.random() < 0.35:
            gamma = float(rng.uniform(0.85, 1.18))
            image = np.clip(image, 1e-6, 1.0) ** gamma
        if rng.random() < 0.4:
            noise = rng.normal(0.0, 0.02, size=image.shape).astype(np.float32)
            image = np.clip(image + noise, 0.0, 1.0)
    else:
        # 3D CT (or PET/CT): never flip L/R axes; apply modality-appropriate intensity jitter.
        if dataset == 'autopet' and image.shape[0] == 3:
            if rng.random() < 0.6:
                ct_scale = float(rng.uniform(0.93, 1.07))
                ct_shift = float(rng.uniform(-0.03, 0.03))
                suv_scale = float(rng.uniform(0.88, 1.12))
                image[0] = np.clip(image[0] * ct_scale + ct_shift, 0.0, 1.0)
                image[1:] = np.clip(image[1:] * suv_scale, 0.0, 1.0)
                if ctx is not None:
                    ctx[0] = np.clip(ctx[0] * ct_scale + ct_shift, 0.0, 1.0)
                    ctx[1:] = np.clip(ctx[1:] * suv_scale, 0.0, 1.0)
            if rng.random() < 0.4:
                noise = rng.normal(0.0, 0.012, size=image[0].shape).astype(np.float32)
                image[0] = np.clip(image[0] + noise, 0.0, 1.0)
                if ctx is not None:
                    cnoise = rng.normal(0.0, 0.012, size=ctx[0].shape).astype(np.float32)
                    ctx[0] = np.clip(ctx[0] + cnoise, 0.0, 1.0)
        else:
            if rng.random() < 0.6:
                scale = float(rng.uniform(0.93, 1.07))
                shift = float(rng.uniform(-0.03, 0.03))
                image = np.clip(image * scale + shift, 0.0, 1.0)
                if ctx is not None:
                    ctx = np.clip(ctx * scale + shift, 0.0, 1.0)
            if rng.random() < 0.4:
                noise = rng.normal(0.0, 0.015, size=image.shape).astype(np.float32)
                image = np.clip(image + noise, 0.0, 1.0)
                if ctx is not None:
                    cnoise = rng.normal(0.0, 0.015, size=ctx.shape).astype(np.float32)
                    ctx = np.clip(ctx + cnoise, 0.0, 1.0)
    return image, target, ctx


def resize_packed_target(packed, bits, shape, metadata, concepts):
    """Retain nearest-neighbor masks and rescue annotations with zero sampled voxels."""
    target = resize(packed, shape, 0)
    missing = [int(bit) for name, bit in zip(concepts, bits)
               if bit and metadata[name]['positive_voxels'] and not np.any(target & bit)]
    if missing:
        reduced = packed
        for axis, (source, destination) in enumerate(zip(packed.shape, shape)):
            if destination < source:
                starts = (np.arange(destination) * source + destination - 1) // destination
                reduced = np.bitwise_or.reduceat(reduced, starts, axis=axis)
        rescue = np.array(sum(set(missing)), dtype=packed.dtype)
        target |= reduced & rescue
        if any(not np.any(target & bit) for bit in missing):
            raise ValueError('Positive annotation vanished during target resampling')
    return target


def _furthest_points(coords, count, rng):
    """Select spatially diverse positive coordinates to cover multi-focal/satellite lesions."""
    n = len(coords)
    if n <= count:
        return [coords[i] for i in range(n)]
    if n > 12000:
        idx = rng.choice(n, size=12000, replace=False)
        pool = coords[idx]
    else:
        pool = coords
    chosen = [int(rng.integers(0, len(pool)))]
    min_dist = np.full(len(pool), np.inf, dtype=np.float32)
    for _ in range(1, count):
        diff = pool.astype(np.float32) - pool[chosen[-1]].astype(np.float32)
        dist = (diff * diff).sum(axis=1)
        min_dist = np.minimum(min_dist, dist)
        chosen.append(int(np.argmax(min_dist)))
    return [pool[i] for i in chosen]


def native_training_patches(row, values, packed, bits, metadata, intensity_range, *,
                            lesion_balanced=False, ct_multi_window=False, highres=False):
    """One reproducible positive crop per concept, plus lesion-diverse and hard-negative crops."""
    if row['modality'] != 'CT':
        return dict()
    rng = np.random.default_rng(int(row['image']['sha256'][:16], 16))
    shape = np.asarray(packed.shape)
    is_hr_ct = highres and (row['dataset'] in CT_LESION_CONCEPT or row['dataset'] == 'totalsegmentator')
    target_patch = HIGHRES_PATCH_SHAPE if is_hr_ct else PATCH_SHAPE
    patch_shape = np.minimum(shape, target_patch)
    centers = []
    for name, bit in zip(row['queries'], bits):
        if not bit:
            continue
        center = metadata[name].get('representative_native_indices')
        if center is not None and (np.asarray(center) >= 0).all() and (
                np.asarray(center) < shape).all() and packed[tuple(center)] & bit:
            centers.append(center)
            continue
        indices = np.flatnonzero(packed & bit)
        if len(indices):
            centers.append(np.unravel_index(rng.choice(indices), packed.shape))
    centers.extend(rng.integers(0, shape, size=(3, 3)))
    lesion = CT_LESION_CONCEPT.get(row['dataset'])
    use_lesion_sampling = (lesion_balanced or highres) and lesion in row['queries']
    lesion_bit = bits[row['queries'].index(lesion)] if use_lesion_sampling else 0
    if lesion_bit:
        points = np.flatnonzero(packed & lesion_bit)
        if len(points):
            pos_count = 6 if highres else 4
            if highres and len(points) > pos_count:
                coords = np.column_stack(np.unravel_index(points, packed.shape))
                centers.extend(_furthest_points(coords, pos_count, rng))
            else:
                for point in rng.choice(points, size=min(pos_count, len(points)), replace=False):
                    centers.append(np.asarray(np.unravel_index(point, packed.shape)))

        # Generate hard, label-negative tissue crops solely inside the supervised training loader.
        valid = []
        if row['dataset'] == 'autopet' and values.shape[0] >= 2:
            # Physiological high-SUV uptake (brain, heart, kidneys, bladder) without lesion annotation.
            high_suv = np.flatnonzero((values[1] >= 1.5) & ((packed & lesion_bit) == 0))
            if len(high_suv):
                sample_n = min(128, len(high_suv))
                for idx in rng.choice(high_suv, size=sample_n, replace=False):
                    center = np.asarray(np.unravel_index(idx, packed.shape))
                    start = np.clip(center - patch_shape // 2, 0, shape - patch_shape)
                    region = tuple(slice(left, left + size) for left, size in zip(start, patch_shape))
                    if not (packed[region] & lesion_bit).any():
                        valid.append(center)
                        if len(valid) == 4:
                            break
        elif row['dataset'] == 'msd_liver' and 'liver' in row['queries']:
            # Intra-liver parenchyma / vessel hard negatives without liver_tumor.
            liver_bit = bits[row['queries'].index('liver')]
            if liver_bit:
                normal_liver = np.flatnonzero(((packed & liver_bit) != 0) & ((packed & lesion_bit) == 0))
                if len(normal_liver):
                    sample_n = min(128, len(normal_liver))
                    for idx in rng.choice(normal_liver, size=sample_n, replace=False):
                        center = np.asarray(np.unravel_index(idx, packed.shape))
                        start = np.clip(center - patch_shape // 2, 0, shape - patch_shape)
                        region = tuple(slice(left, left + size) for left, size in zip(start, patch_shape))
                        if not (packed[region] & lesion_bit).any():
                            valid.append(center)
                            if len(valid) == 4:
                                break
        if len(valid) < 4:
            trials = rng.integers(0, shape, size=(96, 3))
            for center in trials[values[(0, *trials.T)] > -250]:
                start = np.clip(center - patch_shape // 2, 0, shape - patch_shape)
                region = tuple(slice(left, left + size) for left, size in zip(start, patch_shape))
                if not (packed[region] & lesion_bit).any() and (values[(0, *region)] > -250).mean() >= .25:
                    valid.append(center)
                    if len(valid) == 4:
                        break
        centers.extend(valid)
    locations = list(dict.fromkeys(tuple(np.clip(np.asarray(center) - patch_shape // 2,
                                                 0, shape - patch_shape)) for center in centers))
    images, labels, tissue = [], [], []
    for start in locations:
        region = tuple(slice(left, left + size) for left, size in zip(start, patch_shape))
        raw = values[(slice(None), *region)]
        images.append(normalize_ct_input(row, raw, intensity_range,
                                         ct_multi_window=ct_multi_window).astype(np.float16))
        labels.append(packed[region])
        if lesion_bit:
            is_hard = (raw[0] > -250).mean() >= .25
            if row['dataset'] == 'autopet' and raw.shape[0] >= 2:
                is_hard = is_hard or bool((raw[1] >= 1.5).any())
            tissue.append(is_hard)
    result = dict(patches=np.stack(images), patch_labels=np.stack(labels), starts=np.asarray(locations))
    if lesion_bit:
        positive = np.asarray([(target & lesion_bit).any() for target in labels])
        result['patch_lesion_positive'] = positive
        result['patch_tissue_negative'] = np.asarray(tissue) & ~positive
    return result


def liver_roi_training_view(row, values, packed, bits, metadata, intensity_range, *, ct_multi_window=False):
    """High-resolution Liver-ROI view resized to LIVER_ROI_SHAPE for training Stage-2 zoom evolution."""
    if row['dataset'] != 'msd_liver' or 'liver' not in row['queries']:
        return dict()
    liver_bit = bits[row['queries'].index('liver')]
    if not liver_bit:
        return dict()
    mask = (packed & liver_bit) != 0
    if not mask.any():
        return dict()
    coords = np.nonzero(mask)
    shape = np.asarray(packed.shape)
    margins = np.asarray([24, 24, 20])
    start = np.array([max(0, int(c.min()) - int(m)) for c, m in zip(coords, margins)], dtype=np.int64)
    stop = np.array([min(int(s), int(c.max()) + 1 + int(m)) for c, m, s in zip(coords, margins, shape)],
                    dtype=np.int64)
    region = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
    raw_crop = values[(slice(None), *region)]
    resized = np.stack([resize(channel.astype(np.float32, copy=False), LIVER_ROI_SHAPE, 1)
                        for channel in raw_crop])
    roi_image = normalize_ct_input(row, resized, intensity_range, ct_multi_window=ct_multi_window)
    roi_packed = packed[region]
    roi_meta = {
        name: {'positive_voxels': int(np.count_nonzero(roi_packed & bit))} if bit else {'positive_voxels': 0}
        for name, bit in zip(row['queries'], bits)
    }
    roi_target = resize_packed_target(roi_packed, bits, LIVER_ROI_SHAPE, roi_meta, row['queries'])
    return dict(roi_image=roi_image.astype(np.float16), roi_target=roi_target,
                roi_start=start, roi_stop=stop)


def lesion_occupancy(packed, bit, shape):
    """Mark native lesion occupancy in each coarse proposal cell, including tiny components."""
    occupied = (packed & bit) != 0
    for axis, (native, coarse) in enumerate(zip(packed.shape, shape)):
        if native != coarse:
            edges = (np.arange(coarse) * native + coarse - 1) // coarse
            occupied = np.logical_or.reduceat(occupied, edges, axis=axis)
    return occupied


def native_crop_starts(native, crop, lattice):
    centers = np.rint((np.arange(lattice) + .5) * native / lattice - .5).astype(int)
    return np.clip(centers - crop // 2, 0, native - crop)


def lesion_crop_coverage(packed, bit, shape, *, patch_shape=PATCH_SHAPE):
    """Count annotated voxels that would be seen by each deployable crop."""
    counts = (packed & bit) != 0
    for axis, (native, crop, lattice) in enumerate(zip(packed.shape, patch_shape, shape)):
        crop = min(native, crop)
        start = native_crop_starts(native, crop, lattice)
        stop = start + crop
        edges = np.unique(np.concatenate(([0, native], start, stop)))
        segments = np.add.reduceat(counts, edges[:-1], axis=axis, dtype=np.int32)
        prefix = segments.cumsum(axis=axis, dtype=np.int32)
        padding = [(0, 0)] * packed.ndim
        padding[axis] = (1, 0)
        prefix = np.pad(prefix, padding)
        counts = (np.take(prefix, edges.searchsorted(stop), axis=axis)
                  - np.take(prefix, edges.searchsorted(start), axis=axis))
    return counts


def cached_view(row, cache_root, *, train, lesion_balanced=False, crop_coverage=False,
                ct_multi_window=False, highres=False, game_down=None, include_pet=False):
    if train != (row['split'] == 'train'):
        raise ValueError('The loader role must match the fixed case split')
    use_coverage = crop_coverage and train and CT_LESION_CONCEPT.get(row['dataset']) in row['queries']
    use_pet = include_pet and row['dataset'] == 'autopet'
    is_lesion_hr = highres and row['dataset'] in CT_LESION_CONCEPT
    is_ts_hr = train and highres and row['dataset'] == 'totalsegmentator'
    parts = []
    if use_coverage:
        parts.append('crop_coverage')
    if ct_multi_window:
        parts.append('mw3')
    if highres:
        parts.append('hr')
    if use_pet:
        parts.append('pet')
    if is_lesion_hr:
        parts.append('v43')
    if is_ts_hr:
        parts.append('ts96')
    if game_down is not None:
        parts.append(f'gd{game_down}')
    suffix = ('_' + '_'.join(parts)) if parts else ''
    path = cache_root / f'{row["slot"]}{suffix}.npz'
    if not path.exists():
        native = read_image(row, include_pet=use_pet)
        image, intensity_range = image_view(row, native, ct_multi_window=ct_multi_window, highres=highres)
        result = dict(image=image.astype(np.float16))
        if row['modality'] == 'CT':
            context, _ = image_view(row, native, CT_CONTEXT_LIMITS, ct_multi_window=ct_multi_window)
            result['context'] = context.astype(np.float16)
        if train:
            packed, bits, metadata = read_label(row)
            target = resize_packed_target(packed, bits, image.shape[1:], metadata, row['queries'])
            result.update(target=target, bits=bits, global_known=bits != 0,
                          **native_training_patches(row, native, packed, bits, metadata, intensity_range,
                                                    lesion_balanced=lesion_balanced,
                                                    ct_multi_window=ct_multi_window,
                                                    highres=highres))
            if highres and row['dataset'] == 'msd_liver':
                result.update(liver_roi_training_view(row, native, packed, bits, metadata, intensity_range,
                                                      ct_multi_window=ct_multi_window))
            lesion = CT_LESION_CONCEPT.get(row['dataset'])
            if lesion in row['queries']:
                bit = bits[row['queries'].index(lesion)]
                if bit:
                    down = game_down if game_down is not None else 4
                    lattice = tuple(max(1, (size + down - 1) // down) for size in image.shape[1:])
                    result['lesion_occupancy'] = lesion_occupancy(packed, bit, lattice)
                    if use_coverage:
                        pshape = HIGHRES_PATCH_SHAPE if is_lesion_hr else PATCH_SHAPE
                        result['lesion_crop_coverage'] = lesion_crop_coverage(packed, bit, lattice,
                                                                              patch_shape=pshape)
        tmp = path.with_suffix(f'.{os.getpid()}.tmp')
        try:
            with tmp.open('wb') as stream:
                np.savez(stream, **result)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)
