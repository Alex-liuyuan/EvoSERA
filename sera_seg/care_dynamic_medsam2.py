"""EvoSERA multi-round game-theoretic dynamic segmentation over MedSAM2 (GT-free).

Provides:
1. CARE-aligned binary-entropy mask confidence C(M_p) = 1 - Entropy(M_p) / log(2)
   over support {p > 0.40 or p > 0.50} and conservative dual gating min(C, pred_iou).
2. Static single-pass MedSAM2 baseline (Round 0) vs. EvoSERA multi-round anchored
   dynamic game refinement over competing regional edit proposals
   {keep, add, remove, joint, discover, undo} with GT-free quality gating and
   adaptive early STOP.
3. Non-overlaid 3-view CARE visual evidence builder (Global, standalone Mask,
   Zoom-in ROI crop) with explicit low-confidence fallback to Global.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_ENTROPY_SUPPORT = 0.40
DEFAULT_CONFIDENCE_THRESHOLD = 0.70


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    pos = arr >= 0.0
    out = np.empty_like(arr, dtype=np.float64)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    exp_neg = np.exp(arr[~pos])
    out[~pos] = exp_neg / (1.0 + exp_neg)
    return out


def care_entropy_confidence(
    logits: np.ndarray,
    *,
    support_threshold: float = DEFAULT_ENTROPY_SUPPORT,
) -> float:
    """CARE binary-entropy confidence in [0, 1] over foreground/support pixels."""
    probs = sigmoid_np(logits)
    pred_fg = probs > 0.5
    selected = (probs > support_threshold) | pred_fg
    if not np.any(pred_fg) or not np.any(selected):
        return 0.0
    p = np.clip(probs[selected], 1e-6, 1.0 - 1e-6)
    entropy = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    conf = 1.0 - float(entropy.mean()) / math.log(2.0)
    return float(max(0.0, min(1.0, conf)))


def _resize_logits(logits_lowres: np.ndarray, height: int, width: int) -> np.ndarray:
    arr = np.asarray(logits_lowres, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape == (height, width):
        return arr
    pil = Image.fromarray(arr, mode="F").resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(pil, dtype=np.float32)


def _gray_and_grad(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rgb = np.asarray(image_rgb, dtype=np.float32)
    if rgb.ndim == 2:
        gray = rgb
    else:
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if gray.max() > 1.5:
        gray = gray / 255.0
    gy = np.zeros_like(gray)
    gx = np.zeros_like(gray)
    gy[1:-1, :] = 0.5 * (gray[2:, :] - gray[:-2, :])
    gx[:, 1:-1] = 0.5 * (gray[:, 2:] - gray[:, :-2])
    grad = np.hypot(gx, gy)
    p95 = float(np.percentile(grad, 95)) if grad.size else 1.0
    grad_norm = np.clip(grad / max(p95, 1e-4), 0.0, 1.0)
    return gray, grad_norm


def _binary_dilate3(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    p = np.pad(m, 1, mode="constant", constant_values=False)
    out = np.zeros_like(m)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
    return out


def _binary_erode3(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(bool)
    p = np.pad(m, 1, mode="constant", constant_values=False)
    out = np.ones_like(m)
    for dy in range(3):
        for dx in range(3):
            out &= p[dy:dy + m.shape[0], dx:dx + m.shape[1]]
    return out


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _clip_box(box: np.ndarray, height: int, width: int) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = max(0.0, min(float(width - 2), x1))
    y1 = max(0.0, min(float(height - 2), y1))
    x2 = max(x1 + 2.0, min(float(width - 1), x2))
    y2 = max(y1 + 2.0, min(float(height - 1), y2))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _anchor_box_clamp(
    box: np.ndarray,
    anchor_box: np.ndarray,
    height: int,
    width: int,
    max_expand_ratio: float = 1.40,
) -> np.ndarray:
    ax1, ay1, ax2, ay2 = [float(v) for v in anchor_box]
    aw = max(4.0, ax2 - ax1)
    ah = max(4.0, ay2 - ay1)
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    half_w = 0.5 * aw * max_expand_ratio
    half_h = 0.5 * ah * max_expand_ratio
    lim_x1, lim_y1 = acx - half_w, acy - half_h
    lim_x2, lim_y2 = acx + half_w, acy + half_h
    bx1, by1, bx2, by2 = [float(v) for v in box]
    clamped = np.array(
        [
            max(lim_x1, min(lim_x2 - 2.0, bx1)),
            max(lim_y1, min(lim_y2 - 2.0, by1)),
            max(lim_x1 + 2.0, min(lim_x2, bx2)),
            max(lim_y1 + 2.0, min(lim_y2, by2)),
        ],
        dtype=np.float32,
    )
    return _clip_box(clamped, height, width)


def gt_free_mask_quality(
    gray: np.ndarray,
    grad_norm: np.ndarray,
    logits_full: np.ndarray,
    pred_iou: float,
    anchor_mask: np.ndarray,
    anchor_box: np.ndarray,
) -> dict[str, float]:
    """Compute GT-free EvoSERA quality score combining IoU, entropy confidence, and geometry."""
    probs = sigmoid_np(logits_full)
    mask = probs > 0.5
    area = int(mask.sum())
    conf = care_entropy_confidence(logits_full)
    iou_c = float(max(0.0, min(1.0, pred_iou)))
    if area == 0:
        return dict(
            quality=0.0,
            pred_iou=iou_c,
            confidence=0.0,
            dual_confidence=0.0,
            boundary_contrast=0.0,
            anchor_consistency=0.0,
            area=0,
        )

    inner = _binary_erode3(mask)
    outer = _binary_dilate3(mask)
    border = mask & ~inner
    ring_out = outer & ~mask

    edge_score = float(grad_norm[border].mean()) if np.any(border) else 0.0
    if np.any(ring_out):
        in_mean = float(gray[mask].mean())
        out_mean = float(gray[ring_out].mean())
        contrast = min(1.0, abs(in_mean - out_mean) * 3.0)
    else:
        contrast = 0.0
    boundary_contrast = 0.6 * edge_score + 0.4 * contrast

    anchor_area = int(anchor_mask.sum())
    if anchor_area > 0:
        inter = int((mask & anchor_mask).sum())
        union = int((mask | anchor_mask).sum())
        anchor_iou = inter / max(1, union)
        area_ratio = area / max(1, anchor_area)
        if 0.25 <= area_ratio <= 3.0:
            size_ok = 1.0
        else:
            size_ok = max(0.0, 1.0 - abs(math.log(max(area_ratio, 1e-3))) * 0.35)
        anchor_consistency = 0.5 * anchor_iou + 0.5 * size_ok
    else:
        bx1, by1, bx2, by2 = [int(round(v)) for v in anchor_box]
        box_mask = np.zeros_like(mask)
        box_mask[max(0, by1):min(mask.shape[0], by2), max(0, bx1):min(mask.shape[1], bx2)] = True
        in_box = int((mask & box_mask).sum()) / max(1, area)
        anchor_consistency = float(in_box)

    perim = int(border.sum())
    expected_perim = 2.0 * math.sqrt(math.pi * max(1, area))
    compactness = min(1.0, expected_perim / max(1.0, float(perim)))

    geo_score = 0.45 * boundary_contrast + 0.35 * anchor_consistency + 0.20 * compactness
    quality = 0.50 * iou_c + 0.30 * conf + 0.20 * geo_score
    return dict(
        quality=float(quality),
        pred_iou=iou_c,
        confidence=float(conf),
        dual_confidence=float(min(conf, iou_c)),
        boundary_contrast=float(boundary_contrast),
        anchor_consistency=float(anchor_consistency),
        area=area,
    )


def _select_best_sam_output(
    masks: np.ndarray,
    scores: np.ndarray,
    logits: np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    idx = int(np.argmax(scores))
    lowres = np.asarray(logits[idx], dtype=np.float32)
    full = _resize_logits(lowres, height, width)
    binary = (full > 0.0) if np.any(full > 0.0) else (np.asarray(masks[idx]) > 0.5)
    return binary.astype(bool), full, lowres, float(scores[idx])


def _sample_interior_point(probs: np.ndarray, mask: np.ndarray, anchor_box: np.ndarray) -> np.ndarray:
    h, w = probs.shape
    if np.any(mask):
        core = _binary_erode3(mask)
        region = core if np.any(core) else mask
        masked_p = np.where(region, probs, -1.0)
        flat_idx = int(np.argmax(masked_p))
        y, x = divmod(flat_idx, w)
        return np.array([float(x), float(y)], dtype=np.float32)
    x1, y1, x2, y2 = [float(v) for v in anchor_box]
    return np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float32)


def _sample_add_point(
    gray: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray | None:
    if not np.any(mask):
        return None
    outer = _binary_dilate3(_binary_dilate3(mask)) & ~mask
    band = outer & (probs > 0.22) & (probs <= 0.52)
    if not np.any(band):
        band = outer & (probs > 0.10)
    if not np.any(band):
        return None
    in_med = float(np.median(gray[mask]))
    in_std = float(np.std(gray[mask])) + 0.05
    ys, xs = np.where(band)
    sim = np.exp(-0.5 * ((gray[ys, xs] - in_med) / in_std) ** 2)
    score = probs[ys, xs] * (0.4 + 0.6 * sim)
    best = int(np.argmax(score))
    return np.array([float(xs[best]), float(ys[best])], dtype=np.float32)


def _sample_remove_point(
    gray: np.ndarray,
    probs: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray | None:
    if int(mask.sum()) < 25:
        return None
    inner = _binary_erode3(mask)
    border = mask & ~inner
    fringe = border & (probs < 0.85)
    if not np.any(fringe):
        fringe = border
    if not np.any(fringe):
        return None
    core_vals = gray[inner] if np.any(inner) else gray[mask]
    in_med = float(np.median(core_vals))
    ys, xs = np.where(fringe)
    dev = np.abs(gray[ys, xs] - in_med)
    uncertainty = 1.0 - probs[ys, xs]
    score = 0.55 * dev + 0.45 * uncertainty
    best = int(np.argmax(score))
    return np.array([float(xs[best]), float(ys[best])], dtype=np.float32)


@dataclass
class DynamicMedSAM2Result:
    entity: str
    input_box: list[float]
    static_mask: np.ndarray = field(repr=False)
    dynamic_mask: np.ndarray = field(repr=False)
    static_logits: np.ndarray = field(repr=False)
    dynamic_logits: np.ndarray = field(repr=False)
    static_metrics: dict[str, float] = field(default_factory=dict)
    dynamic_metrics: dict[str, float] = field(default_factory=dict)
    actions: list[str] = field(default_factory=list)
    rounds_used: int = 0
    early_stopped: bool = False
    stop_reason: str = "max_rounds_reached"
    changed_pixels: int = 0
    round_trace: list[dict[str, Any]] = field(default_factory=list)

    def summary_dict(self) -> dict[str, Any]:
        return dict(
            entity=self.entity,
            input_box=self.input_box,
            static_metrics=self.static_metrics,
            dynamic_metrics=self.dynamic_metrics,
            actions=self.actions,
            rounds_used=self.rounds_used,
            early_stopped=self.early_stopped,
            stop_reason=self.stop_reason,
            changed_pixels=self.changed_pixels,
            round_trace=self.round_trace,
        )


def run_static_and_dynamic_medsam2(
    predictor: Any,
    image_rgb: np.ndarray,
    box: np.ndarray | list[float],
    *,
    entity: str = "roi",
    max_rounds: int = 4,
    min_rounds: int = 1,
    min_quality_gain: float = 0.018,
    keep_streak_stop: int = 1,
    image_already_set: bool = False,
) -> DynamicMedSAM2Result:
    """Run paired Static (Round 0) and EvoSERA Dynamic (multi-round) MedSAM2 segmentation."""
    img = np.ascontiguousarray(np.asarray(image_rgb, dtype=np.uint8))
    h, w = img.shape[:2]
    box0 = _clip_box(np.asarray(box, dtype=np.float32), h, w)
    gray, grad_norm = _gray_and_grad(img)

    if not image_already_set:
        predictor.set_image(img)

    # Round 0: Static MedSAM2 single-pass baseline
    masks0, scores0, logits0 = predictor.predict(box=box0[None, :], multimask_output=True)
    m0, l0_full, l0_low, iou0 = _select_best_sam_output(masks0, scores0, logits0, h, w)
    q0 = gt_free_mask_quality(gray, grad_norm, l0_full, iou0, m0, box0)

    cur_m, cur_l_full, cur_l_low, cur_q = m0.copy(), l0_full.copy(), l0_low.copy(), dict(q0)
    best_m, best_l_full, best_l_low, best_q = m0.copy(), l0_full.copy(), l0_low.copy(), dict(q0)
    cur_box = box0.copy()

    actions: list[str] = []
    round_trace: list[dict[str, Any]] = []
    keep_streak = 0
    early_stopped = False
    stop_reason = "max_rounds_reached"

    for r in range(1, max_rounds + 1):
        probs = sigmoid_np(cur_l_full)
        pos_pt = _sample_interior_point(probs, cur_m, cur_box)
        add_pt = _sample_add_point(gray, probs, cur_m)
        rem_pt = _sample_remove_point(gray, probs, cur_m)

        candidates: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], np.ndarray]] = {
            "keep": (cur_m, cur_l_full, cur_l_low, cur_q, cur_box),
        }

        if add_pt is not None:
            pts = np.stack([pos_pt, add_pt], axis=0)
            lbls = np.array([1, 1], dtype=np.int32)
            cm, cs, cl = predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                box=cur_box[None, :],
                mask_input=cur_l_low[None, :, :],
                multimask_output=True,
            )
            bm, bl_full, bl_low, biou = _select_best_sam_output(cm, cs, cl, h, w)
            bq = gt_free_mask_quality(gray, grad_norm, bl_full, biou, m0, box0)
            candidates["add"] = (bm, bl_full, bl_low, bq, cur_box)

        if rem_pt is not None:
            pts = np.stack([pos_pt, rem_pt], axis=0)
            lbls = np.array([1, 0], dtype=np.int32)
            cm, cs, cl = predictor.predict(
                point_coords=pts,
                point_labels=lbls,
                box=cur_box[None, :],
                mask_input=cur_l_low[None, :, :],
                multimask_output=True,
            )
            bm, bl_full, bl_low, biou = _select_best_sam_output(cm, cs, cl, h, w)
            bq = gt_free_mask_quality(gray, grad_norm, bl_full, biou, m0, box0)
            candidates["remove"] = (bm, bl_full, bl_low, bq, cur_box)

        tight = _mask_bbox(cur_m)
        if tight is not None:
            tx1, ty1, tx2, ty2 = tight
            pw = max(3.0, 0.12 * (tx2 - tx1))
            ph = max(3.0, 0.12 * (ty2 - ty1))
            tight_box = _anchor_box_clamp(
                np.array([tx1 - pw, ty1 - ph, tx2 + pw, ty2 + ph], dtype=np.float32),
                box0,
                h,
                w,
                max_expand_ratio=1.35,
            )
            pt_list = [pos_pt]
            lb_list = [1]
            if add_pt is not None:
                pt_list.append(add_pt)
                lb_list.append(1)
            if rem_pt is not None:
                pt_list.append(rem_pt)
                lb_list.append(0)
            cm, cs, cl = predictor.predict(
                point_coords=np.stack(pt_list, axis=0),
                point_labels=np.array(lb_list, dtype=np.int32),
                box=tight_box[None, :],
                mask_input=cur_l_low[None, :, :],
                multimask_output=True,
            )
            bm, bl_full, bl_low, biou = _select_best_sam_output(cm, cs, cl, h, w)
            bq = gt_free_mask_quality(gray, grad_norm, bl_full, biou, m0, box0)
            candidates["joint"] = (bm, bl_full, bl_low, bq, tight_box)

        scale_factor = 1.18 if (r % 2 == 1) else 0.88
        ax1, ay1, ax2, ay2 = [float(v) for v in cur_box]
        bw = max(4.0, ax2 - ax1)
        bh = max(4.0, ay2 - ay1)
        cx, cy = float(pos_pt[0]), float(pos_pt[1])
        ocx, ocy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        ncx, ncy = 0.65 * cx + 0.35 * ocx, 0.65 * cy + 0.35 * ocy
        nw, nh = bw * scale_factor, bh * scale_factor
        disc_box = _anchor_box_clamp(
            np.array([ncx - 0.5 * nw, ncy - 0.5 * nh, ncx + 0.5 * nw, ncy + 0.5 * nh], dtype=np.float32),
            box0,
            h,
            w,
            max_expand_ratio=1.40,
        )
        cm, cs, cl = predictor.predict(
            point_coords=pos_pt[None, :],
            point_labels=np.array([1], dtype=np.int32),
            box=disc_box[None, :],
            multimask_output=True,
        )
        bm, bl_full, bl_low, biou = _select_best_sam_output(cm, cs, cl, h, w)
        bq = gt_free_mask_quality(gray, grad_norm, bl_full, biou, m0, box0)
        candidates["discover"] = (bm, bl_full, bl_low, bq, disc_box)

        if cur_q["quality"] + 1e-6 < best_q["quality"]:
            candidates["undo"] = (best_m, best_l_full, best_l_low, best_q, cur_box)

        cand_scores = {name: val[3]["quality"] for name, val in candidates.items()}
        best_action = max(cand_scores, key=cand_scores.get)
        gain = cand_scores[best_action] - cur_q["quality"]
        if best_action != "keep" and gain < min_quality_gain:
            best_action = "keep"
            gain = 0.0

        prev_m = cur_m
        cur_m, cur_l_full, cur_l_low, cur_q, cur_box = candidates[best_action]
        if cur_q["quality"] > best_q["quality"]:
            best_m, best_l_full, best_l_low, best_q = cur_m.copy(), cur_l_full.copy(), cur_l_low.copy(), dict(cur_q)

        actions.append(best_action)
        round_trace.append(
            dict(
                round=r,
                action=best_action,
                quality=cur_q["quality"],
                gain=float(gain),
                pred_iou=cur_q["pred_iou"],
                confidence=cur_q["confidence"],
                dual_confidence=cur_q["dual_confidence"],
                changed_pixels=int(np.count_nonzero(cur_m != prev_m)),
                candidate_qualities={k: round(v, 5) for k, v in cand_scores.items()},
            )
        )

        if best_action == "keep":
            keep_streak += 1
        else:
            keep_streak = 0

        if r >= min_rounds:
            if keep_streak >= keep_streak_stop:
                early_stopped = True
                stop_reason = "keep_streak_stop"
                break
            if (
                r >= 2
                and cur_q["confidence"] >= 0.90
                and cur_q["pred_iou"] >= 0.90
                and gain < 0.004
            ):
                early_stopped = True
                stop_reason = "high_confidence_converged"
                break

    return DynamicMedSAM2Result(
        entity=entity,
        input_box=[float(v) for v in box0],
        static_mask=m0,
        dynamic_mask=cur_m,
        static_logits=l0_full,
        dynamic_logits=cur_l_full,
        static_metrics=q0,
        dynamic_metrics=cur_q,
        actions=actions,
        rounds_used=len(actions),
        early_stopped=early_stopped,
        stop_reason=stop_reason,
        changed_pixels=int(np.count_nonzero(cur_m != m0)),
        round_trace=round_trace,
    )


def build_care_three_views(
    image_path: str | Path,
    mask: np.ndarray,
    *,
    confidence: float,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    out_dir: str | Path,
    prefix: str = "view",
) -> dict[str, Any]:
    """Build CARE non-overlaid 3 visual evidence views (Global, Mask, Zoom-in) with fallback."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    img = Image.open(image_path).convert("RGB")
    w, h = img.size

    global_img_path = out / f"{prefix}_global_img.png"
    global_mask_path = out / f"{prefix}_global_mask.png"
    if not global_img_path.exists():
        img.save(global_img_path)
    if not global_mask_path.exists():
        Image.new("L", (w, h), 255).save(global_mask_path)

    mask_bool = np.asarray(mask, dtype=bool)
    passed = bool(confidence >= threshold and np.any(mask_bool))
    if not passed:
        reason = (
            "empty_mask"
            if not np.any(mask_bool)
            else f"below_threshold ({confidence*100:.1f}% < {threshold*100:.1f}%)"
        )
        return dict(
            passed=False,
            fallback=reason,
            global_image=str(global_img_path),
            global_mask=str(global_mask_path),
            mask_image=None,
            zoom_image=None,
        )

    mask_path = out / f"{prefix}_mask.png"
    Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L").save(mask_path)

    ys, xs = np.where(mask_bool)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad_x = max(8, int(round((x2 - x1) * 0.15)))
    pad_y = max(8, int(round((y2 - y1) * 0.15)))
    crop_box = (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(w, x2 + pad_x),
        min(h, y2 + pad_y),
    )
    zoom = img.crop(crop_box)
    if min(zoom.size) < 128:
        scale = 128.0 / max(1, min(zoom.size))
        zoom = zoom.resize(
            (max(1, int(round(zoom.width * scale))), max(1, int(round(zoom.height * scale)))),
            Image.Resampling.BICUBIC,
        )
    zoom_path = out / f"{prefix}_zoom.png"
    zoom.save(zoom_path)
    return dict(
        passed=True,
        fallback=None,
        global_image=str(global_img_path),
        global_mask=str(global_mask_path),
        mask_image=str(mask_path),
        zoom_image=str(zoom_path),
        crop_box=list(crop_box),
    )
