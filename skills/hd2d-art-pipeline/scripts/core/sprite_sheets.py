#!/usr/bin/env python3
"""Offline high-density HD-2D sprite sheet toolkit (zero cloud/network calls).

Capabilities:
1. Grid packing/splitting (2x2, 4x2, 4x4, 4x5) with 2K resolution gating.
2. Vectorized multi-background cutout (chroma_green #00B140, twilight_purple #6A359C, white #FFFFFF, gray #808080)
   with logical-grid B2 edge despill (separate from 2K cutout for twilight_purple to protect green garments).
3. Zero-cost 4-frame micro-breath idle synthesis (locks neutral stance column and boot sole baseline).
4. Localized bad-cell patching with SHA-256 untouched-cell verification, foot baseline alignment,
   height-drift checking, and CIELAB palette matching.
5. Stride vs. idle-breath lazy duplicate frame detection and VFX hue shifting with bright-core preservation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

BG_PRESETS: Dict[str, Tuple[int, int, int]] = {
    "white": (255, 255, 255),
    "chroma_green": (0, 177, 64),       # #00B140 matte chroma green (default for pale/silver costumes)
    "twilight_purple": (106, 53, 156),  # #6A359C twilight purple (for vivid green robes/props)
    "gray": (128, 128, 128),            # #808080 neutral gray (avoid for unoutlined bright blades)
}

MIN_2K_LONG_EDGE_PX = 2048
MIN_2K_TOTAL_PIXELS = 2_300_000
MIN_2K_CELL_SIDE_PX = 384


@dataclass
class PatchedCellMetric:
    cell_index: Tuple[int, int]  # (row, col)
    orig_neighbor_height_px: float
    patched_height_px: int
    height_diff_px: float
    applied_foot_shift_y: int
    residual_foot_drift_px: float
    mean_lab_delta: float
    passed: bool
    reasons: List[str] = field(default_factory=list)


@dataclass
class PatchAuditReport:
    untouched_sha256_ok: bool
    all_cells_passed: bool
    cell_metrics: List[PatchedCellMetric] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.untouched_sha256_ok and self.all_cells_passed


def _sha256_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def measure_foreground_bbox(cell_rgba: np.ndarray, alpha_min: int = 16) -> Optional[Tuple[int, int, int, int]]:
    """Return inclusive (x_min, y_min, x_max, y_max) or None if fully transparent."""
    ys, xs = np.where(cell_rgba[:, :, 3] >= alpha_min)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def pack_grid_sheet(
    cells: Sequence[np.ndarray],
    cols: int,
    rows: int,
    bg_rgba: Tuple[int, int, int, int] = (255, 255, 255, 255),
) -> np.ndarray:
    """Pack cols*rows equal-sized RGBA/RGB cells row-major into a single sheet."""
    if cols <= 0 or rows <= 0:
        raise ValueError(f"invalid grid shape: cols={cols}, rows={rows}")
    if len(cells) != cols * rows:
        raise ValueError(f"expected {cols * rows} cells for {cols}x{rows}, got {len(cells)}")
    first = np.asarray(cells[0], dtype=np.uint8)
    ch, cw = first.shape[:2]
    sheet = np.empty((rows * ch, cols * cw, 4), dtype=np.uint8)
    sheet[:, :] = np.array(bg_rgba, dtype=np.uint8)
    for idx, raw_c in enumerate(cells):
        c = np.asarray(raw_c, dtype=np.uint8)
        if c.shape[:2] != (ch, cw):
            raise ValueError(f"cell {idx} shape {c.shape[:2]} != {(ch, cw)}")
        if c.ndim == 2:
            rgba = np.stack([c, c, c, np.full_like(c, 255)], axis=-1)
        elif c.shape[2] == 3:
            rgba = np.concatenate([c, np.full((ch, cw, 1), 255, dtype=np.uint8)], axis=-1)
        else:
            rgba = c
        r, col = divmod(idx, cols)
        sheet[r * ch : (r + 1) * ch, col * cw : (col + 1) * cw] = rgba
    return sheet


def split_grid_sheet(
    sheet: np.ndarray | Image.Image,
    cols: int,
    rows: int,
    *,
    enforce_2k: bool = True,
) -> List[np.ndarray]:
    """Split a high-density grid sheet row-major into RGBA cell arrays.

    When enforce_2k=True, enforces long_edge >= 2048, total_px >= 2.3M, and cell_side >= 384px.
    """
    if isinstance(sheet, Image.Image):
        arr = np.array(sheet.convert("RGBA"), dtype=np.uint8)
    else:
        arr = np.asarray(sheet, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = np.concatenate([arr, np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
    h, w = arr.shape[:2]
    if cols <= 0 or rows <= 0:
        raise ValueError(f"invalid grid: {cols}x{rows}")
    cw, ch = w // cols, h // rows
    if enforce_2k:
        total_px = w * h
        long_edge = max(w, h)
        if (
            long_edge < MIN_2K_LONG_EDGE_PX
            or total_px < MIN_2K_TOTAL_PIXELS
            or cw < MIN_2K_CELL_SIDE_PX
            or ch < MIN_2K_CELL_SIDE_PX
        ):
            raise ValueError(
                f"high-density {cols}x{rows} sheet rejected (<2K resolution): sheet={w}x{h} ({total_px} px), "
                f"cell={cw}x{ch} (require long_edge>={MIN_2K_LONG_EDGE_PX}, total>={MIN_2K_TOTAL_PIXELS}, cell>={MIN_2K_CELL_SIDE_PX}px)"
            )
    cells: List[np.ndarray] = []
    for r in range(rows):
        for c in range(cols):
            cells.append(arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw].copy())
    return cells


def build_masked_patch_sheet(
    orig_sheet: np.ndarray,
    cols: int,
    rows: int,
    target_cells: Sequence[Tuple[int, int]],
    guide_sheet: Optional[np.ndarray] = None,
    mask_bg_rgba: Tuple[int, int, int, int] = (196, 196, 196, 255),
) -> np.ndarray:
    """Build a localized patch input sheet preserving all passing cells as visual anchors."""
    out = np.asarray(orig_sheet, dtype=np.uint8).copy()
    if out.shape[2] == 3:
        out = np.concatenate([out, np.full((*out.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
    h, w = out.shape[:2]
    cw, ch = w // cols, h // rows
    g_arr: Optional[np.ndarray] = None
    if guide_sheet is not None:
        g_im = Image.fromarray(np.asarray(guide_sheet, dtype=np.uint8)).convert("RGBA")
        if g_im.size != (w, h):
            g_im = g_im.resize((w, h), Image.Resampling.NEAREST)
        g_arr = np.array(g_im, dtype=np.uint8)

    for r, c in target_cells:
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"target cell {(r, c)} out of bounds for {rows}x{cols}")
        y0, y1 = r * ch, (r + 1) * ch
        x0, x1 = c * cw, (c + 1) * cw
        if g_arr is not None:
            out[y0:y1, x0:x1] = g_arr[y0:y1, x0:x1]
        else:
            out[y0:y1, x0:x1] = np.array(mask_bg_rgba, dtype=np.uint8)
    return out


def match_palette_cielab(
    src_rgba: np.ndarray,
    ref_rgba: np.ndarray,
    *,
    max_palette_colors: int = 64,
    blend: float = 0.85,
) -> np.ndarray:
    """Pull opaque pixels of src_rgba toward ref_rgba dominant colors in CIELAB space."""
    src = np.asarray(src_rgba, dtype=np.uint8).copy()
    ref = np.asarray(ref_rgba, dtype=np.uint8)
    src_mask = src[:, :, 3] >= 32
    ref_mask = ref[:, :, 3] >= 32
    if not np.any(src_mask) or not np.any(ref_mask):
        return src

    ref_rgb = ref[:, :, :3][ref_mask]
    if len(ref_rgb) > 4096:
        step = max(1, len(ref_rgb) // 4096)
        ref_rgb = ref_rgb[::step]
    uniq_rgb = np.unique(ref_rgb, axis=0)
    if len(uniq_rgb) > max_palette_colors:
        idx = np.linspace(0, len(uniq_rgb) - 1, max_palette_colors, dtype=int)
        uniq_rgb = uniq_rgb[idx]

    pal_lab = cv2.cvtColor(uniq_rgb.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    src_fg_rgb = src[:, :, :3][src_mask]
    src_lab = cv2.cvtColor(src_fg_rgb.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)

    diffs = src_lab[:, None, :] - pal_lab[None, :, :]
    dist2 = np.sum(diffs * diffs, axis=-1)
    nearest_idx = np.argmin(dist2, axis=1)
    matched_rgb = uniq_rgb[nearest_idx].astype(np.float32)
    blended = np.clip(src_fg_rgb.astype(np.float32) * (1.0 - blend) + matched_rgb * blend, 0, 255).astype(np.uint8)
    src[:, :, :3][src_mask] = blended
    return src


def _mean_foreground_lab_delta(a_rgba: np.ndarray, b_rgba: np.ndarray) -> float:
    ma = a_rgba[:, :, 3] >= 32
    mb = b_rgba[:, :, 3] >= 32
    if not np.any(ma) or not np.any(mb):
        return 0.0
    la = cv2.cvtColor(a_rgba[:, :, :3][ma].reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    lb = cv2.cvtColor(b_rgba[:, :, :3][mb].reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return float(np.linalg.norm(la.mean(axis=0) - lb.mean(axis=0)))


def _shift_cell_y(cell_rgba: np.ndarray, dy: int) -> np.ndarray:
    if dy == 0:
        return cell_rgba.copy()
    h, w = cell_rgba.shape[:2]
    out = np.zeros_like(cell_rgba)
    if dy > 0:
        if dy < h:
            out[dy:, :] = cell_rgba[: h - dy, :]
    else:
        s = -dy
        if s < h:
            out[: h - s, :] = cell_rgba[s:, :]
    return out


def stitch_patched_cells(
    orig_cutout_sheet: np.ndarray,
    regen_cutout_sheet: np.ndarray,
    cols: int,
    rows: int,
    target_cells: Sequence[Tuple[int, int]],
    *,
    align_foot_y: bool = True,
    apply_palette_match: bool = False,
    max_height_diff_px: float = 4.0,
    max_foot_drift_px: float = 2.0,
    max_lab_delta: float = 8.0,
) -> Tuple[np.ndarray, PatchAuditReport]:
    """Splice only target_cells from regen_cutout_sheet into orig_cutout_sheet with SHA-256 & alignment audits."""
    orig = np.asarray(orig_cutout_sheet, dtype=np.uint8)
    regen = np.asarray(regen_cutout_sheet, dtype=np.uint8)
    if orig.shape != regen.shape:
        regen = np.array(
            Image.fromarray(regen, "RGBA").resize((orig.shape[1], orig.shape[0]), Image.Resampling.NEAREST),
            dtype=np.uint8,
        )
    orig_cells = split_grid_sheet(orig, cols, rows, enforce_2k=False)
    regen_cells = split_grid_sheet(regen, cols, rows, enforce_2k=False)
    target_set = set(target_cells)

    row_good_boxes: Dict[int, List[Tuple[int, int, int, int]]] = {r: [] for r in range(rows)}
    row_good_cells: Dict[int, List[np.ndarray]] = {r: [] for r in range(rows)}
    all_good_boxes: List[Tuple[int, int, int, int]] = []
    all_good_cells: List[np.ndarray] = []

    for r in range(rows):
        for c in range(cols):
            if (r, c) in target_set:
                continue
            cell = orig_cells[r * cols + c]
            bb = measure_foreground_bbox(cell)
            if bb is not None:
                row_good_boxes[r].append(bb)
                row_good_cells[r].append(cell)
                all_good_boxes.append(bb)
                all_good_cells.append(cell)

    out_cells = [c.copy() for c in orig_cells]
    metrics: List[PatchedCellMetric] = []

    for r, c in target_cells:
        idx = r * cols + c
        cand = regen_cells[idx].copy()
        ref_boxes = row_good_boxes[r] if row_good_boxes[r] else all_good_boxes
        ref_cells = row_good_cells[r] if row_good_cells[r] else all_good_cells

        if apply_palette_match and ref_cells:
            ref_concat = np.concatenate(ref_cells, axis=1)
            cand = match_palette_cielab(cand, ref_concat)

        bb = measure_foreground_bbox(cand)
        reasons: List[str] = []
        applied_dy = 0
        if bb is None:
            metrics.append(
                PatchedCellMetric((r, c), 0.0, 0, 999.0, 0, 999.0, 999.0, False, ["patched cell is empty"])
            )
            out_cells[idx] = cand
            continue

        cand_h = bb[3] - bb[1] + 1
        cand_foot = bb[3]
        if ref_boxes:
            ref_h = float(np.median([b[3] - b[1] + 1 for b in ref_boxes]))
            ref_foot = float(np.median([b[3] for b in ref_boxes]))
            if align_foot_y:
                applied_dy = int(round(ref_foot - cand_foot))
                cand = _shift_cell_y(cand, applied_dy)
                bb2 = measure_foreground_bbox(cand)
                cand_foot = bb2[3] if bb2 is not None else cand_foot
                cand_h = (bb2[3] - bb2[1] + 1) if bb2 is not None else cand_h
            h_diff = abs(cand_h - ref_h)
            foot_drift = abs(cand_foot - ref_foot)
            lab_delta = _mean_foreground_lab_delta(cand, np.concatenate(ref_cells, axis=1))
        else:
            ref_h = float(cand_h)
            h_diff = 0.0
            foot_drift = 0.0
            lab_delta = 0.0

        if h_diff > max_height_diff_px:
            reasons.append(f"height_diff={h_diff:.1f}px > {max_height_diff_px}px")
        if foot_drift > max_foot_drift_px:
            reasons.append(f"foot_drift={foot_drift:.1f}px > {max_foot_drift_px}px")
        if lab_delta > max_lab_delta:
            reasons.append(f"mean_lab_delta={lab_delta:.2f} > {max_lab_delta}")

        out_cells[idx] = cand
        metrics.append(
            PatchedCellMetric(
                cell_index=(r, c),
                orig_neighbor_height_px=ref_h,
                patched_height_px=cand_h,
                height_diff_px=h_diff,
                applied_foot_shift_y=applied_dy,
                residual_foot_drift_px=foot_drift,
                mean_lab_delta=lab_delta,
                passed=(len(reasons) == 0),
                reasons=reasons,
            )
        )

    stitched = pack_grid_sheet(out_cells, cols, rows, bg_rgba=(0, 0, 0, 0))
    recheck_cells = split_grid_sheet(stitched, cols, rows, enforce_2k=False)
    sha_ok = True
    for r in range(rows):
        for c in range(cols):
            if (r, c) not in target_set:
                if _sha256_arr(recheck_cells[r * cols + c]) != _sha256_arr(orig_cells[r * cols + c]):
                    sha_ok = False
                    break

    report = PatchAuditReport(
        untouched_sha256_ok=sha_ok,
        all_cells_passed=all(m.passed for m in metrics),
        cell_metrics=metrics,
    )
    return stitched, report


def synthesize_zero_credit_idle_breath(
    standing_rgba: np.ndarray,
    *,
    neutral_col: int = 3,
) -> List[np.ndarray]:
    """Generate a deterministic 4-frame staggered micro-breath idle cycle from one standing frame.

    Locks the neutral column (col 3 or col 0) with 0px displacement, locks boot soles at 0px drift,
    and avoids distorting eyes/face while breathing shoulders, hair crest, and lower hem by 1px.
    """
    if neutral_col not in (0, 3):
        raise ValueError(f"neutral_col must be 0 or 3, got {neutral_col}")
    base = np.asarray(standing_rgba, dtype=np.uint8).copy()
    bb = measure_foreground_bbox(base)
    if bb is None:
        return [base.copy() for _ in range(4)]

    _, y_top, _, y_bot = bb
    h = y_bot - y_top + 1
    if h < 16 or y_top < 2:
        return [base.copy() for _ in range(4)]

    y_hair_tip = y_top + max(3, int(round(h * 0.10)))
    y_chin = y_top + int(round(h * 0.20))
    y_waist = y_top + int(round(h * 0.58))
    y_ankle = min(y_bot - 4, y_top + int(round(h * 0.88)))

    f_neutral = base.copy()

    f_inhale_half = base.copy()
    f_inhale_half[y_chin - 1, :] = np.where(
        base[y_chin, 3:4] > 0,
        base[y_chin, :],
        f_inhale_half[y_chin - 1, :],
    )
    if y_waist - 1 > y_chin:
        f_inhale_half[y_chin : y_waist - 1, :] = base[y_chin + 1 : y_waist, :]

    f_crest = base.copy()
    f_crest[y_top - 1, :] = np.where(
        base[y_top, 3:4] > 0,
        base[y_top, :],
        f_crest[y_top - 1, :],
    )
    if y_hair_tip - 1 > y_top:
        f_crest[y_top : y_hair_tip - 1, :] = base[y_top + 1 : y_hair_tip, :]
    f_crest[y_chin - 1, :] = np.where(
        base[y_chin, 3:4] > 0,
        base[y_chin, :],
        f_crest[y_chin - 1, :],
    )
    if y_ankle > y_chin:
        f_crest[y_chin:y_ankle, :] = base[y_chin + 1 : y_ankle + 1, :]

    f_exhale = base.copy()
    f_exhale[y_waist - 1, :] = np.where(
        base[y_waist, 3:4] > 0,
        base[y_waist, :],
        f_exhale[y_waist - 1, :],
    )
    if y_ankle > y_waist:
        f_exhale[y_waist:y_ankle, :] = base[y_waist + 1 : y_ankle + 1, :]

    if neutral_col == 3:
        return [f_inhale_half, f_crest, f_exhale, f_neutral]
    return [f_neutral, f_inhale_half, f_crest, f_exhale]


def detect_lazy_duplicate_frames(
    frames: Sequence[np.ndarray],
    *,
    mode: str = "stride",
    iou_thresh: float = 0.985,
    l1_thresh: float = 2.5,
    min_leg_xor: float = 0.10,
    min_breath_changed_px: int = 16,
) -> List[str]:
    """Detect frozen/lazy adjacent frames and same-foot hopping without false positives on micro-breath idles."""
    issues: List[str] = []
    if len(frames) < 2:
        return issues

    bboxes = [measure_foreground_bbox(np.asarray(f, dtype=np.uint8)) for f in frames]
    for i in range(len(frames) - 1):
        a = np.asarray(frames[i], dtype=np.uint8)
        b = np.asarray(frames[i + 1], dtype=np.uint8)
        ma = a[:, :, 3] >= 32
        mb = b[:, :, 3] >= 32
        union = int(np.logical_or(ma, mb).sum())
        if union == 0:
            issues.append(f"frame {i}->{i+1}: empty foreground")
            continue
        diff_rgb = np.abs(a[:, :, :3].astype(np.int16) - b[:, :, :3].astype(np.int16)).max(axis=-1)
        diff_a = np.abs(a[:, :, 3].astype(np.int16) - b[:, :, 3].astype(np.int16))
        changed_px = int(((diff_rgb >= 8) | (diff_a >= 16)).sum())
        if changed_px == 0:
            issues.append(f"frame {i}->{i+1}: exact duplicate frame (changed_px=0)")
            continue

        if mode == "stride":
            inter = int(np.logical_and(ma, mb).sum())
            iou = inter / float(union)
            fg_union = np.logical_or(ma, mb)
            mean_l1 = float(np.abs(a[:, :, :3][fg_union].astype(np.float32) - b[:, :, :3][fg_union].astype(np.float32)).mean())
            if iou >= iou_thresh and mean_l1 < l1_thresh:
                issues.append(f"frame {i}->{i+1}: lazy near-static frame (IoU={iou:.4f}, L1={mean_l1:.2f})")
        elif mode == "idle_breath":
            if changed_px < min_breath_changed_px:
                issues.append(f"frame {i}->{i+1}: breath motion too weak (changed_px={changed_px} < {min_breath_changed_px})")

    if mode == "idle_breath":
        valid_feets = [bb[3] for bb in bboxes if bb is not None]
        if valid_feets and (max(valid_feets) - min(valid_feets)) > 0:
            issues.append(f"idle_breath boot sole drifted vertically: y_max={valid_feets}")
    elif mode == "stride" and len(frames) >= 4 and bboxes[0] is not None and bboxes[2] is not None:
        f0 = np.asarray(frames[0], dtype=np.uint8)
        f2 = np.asarray(frames[2], dtype=np.uint8)
        y_top = min(bboxes[0][1], bboxes[2][1])
        y_bot = max(bboxes[0][3], bboxes[2][3])
        y_leg = y_top + int(round((y_bot - y_top + 1) * 0.70))
        m0 = f0[y_leg : y_bot + 1, :, 3] >= 32
        m2 = f2[y_leg : y_bot + 1, :, 3] >= 32
        leg_union = int(np.logical_or(m0, m2).sum())
        if leg_union > 0:
            leg_xor = int(np.logical_xor(m0, m2).sum()) / float(leg_union)
            if leg_xor < min_leg_xor:
                issues.append(f"F0 vs F2 same-foot stride hop detected (leg_xor={leg_xor:.3f} < {min_leg_xor})")

    return issues


def measure_outer_rim_contamination(
    rgba: np.ndarray,
    *,
    rim_px: int = 2,
    white_speck_min: int = 230,
    white_speck_chroma: int = 14,
    green_excess_min: int = 10,
) -> Dict[str, int | float]:
    """Measure residual white JPEG specks and green chroma spill on the outer silhouette ring."""
    arr = np.asarray(rgba, dtype=np.uint8)
    fg = (arr[:, :, 3] > 0).astype(np.uint8)
    total_fg = int(fg.sum())
    if total_fg == 0:
        return {"rim_px_count": 0, "white_speck_px": 0, "green_fringe_px": 0, "green_fringe_ratio": 0.0}

    k3 = np.ones((3, 3), dtype=np.uint8)
    k_cross4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    er1 = cv2.erode(fg, k_cross4, iterations=1)
    rim1 = (fg == 1) & (er1 == 0)
    rim1[0, :] = False
    rim1[-1, :] = False
    rim1[:, 0] = False
    rim1[:, -1] = False
    er_n = cv2.erode(fg, k3, iterations=max(1, rim_px))
    rim_n = (fg == 1) & (er_n == 0)

    rgb1 = arr[:, :, :3][rim1].astype(np.int16)
    if len(rgb1) > 0:
        cmin = rgb1.min(axis=1)
        cmax = rgb1.max(axis=1)
        white_specks = int(((cmin >= white_speck_min) & ((cmax - cmin) <= white_speck_chroma)).sum())
    else:
        white_specks = 0

    rgbn = arr[:, :, :3][rim_n].astype(np.int16)
    if len(rgbn) > 0:
        g_exc = rgbn[:, 1] - np.maximum(rgbn[:, 0], rgbn[:, 2])
        green_fringe = int((g_exc >= green_excess_min).sum())
    else:
        green_fringe = 0

    rim_cnt = int(rim_n.sum())
    return {
        "rim_px_count": rim_cnt,
        "white_speck_px": white_specks,
        "green_fringe_px": green_fringe,
        "green_fringe_ratio": round(green_fringe / float(max(rim_cnt, 1)), 4),
    }


def save_true_lossless_png(rgba: np.ndarray, out_path: str | Path) -> Path:
    """Encode an HxWx4 RGBA array as a verified lossless PNG (rejects disguised JPEG streams)."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"save_true_lossless_png requires HxWx4 RGBA uint8 array, got {arr.shape}")
    Image.fromarray(arr, mode="RGBA").save(p, format="PNG", optimize=False)
    head = p.read_bytes()[:8]
    if head != b"\x89PNG\r\n\x1a\n":
        raise RuntimeError(f"failed PNG magic verification for {p}: {head!r}")
    return p


def logical_rim(rgba: np.ndarray, radius: int) -> np.ndarray:
    fg = (rgba[..., 3] > 0).astype("uint8")
    if not fg.size or radius <= 0:
        return np.zeros_like(fg, bool)
    eroded = cv2.erode(
        fg,
        cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
        iterations=radius,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return fg > eroded


def strip_strong_green_alpha_fringe(rgba: np.ndarray) -> int:
    """Green screen only. Clear outer strong-green fringe pixels in place, tracked separately from RGB despill."""
    r, g, b, _ = rgba.astype(np.int16).transpose(2, 0, 1)
    remove = logical_rim(rgba, 1) & (g > 75) & (g - np.maximum(r, b) > 18)
    rgba[remove] = 0
    return int(remove.sum())


def purple_spill(rgba: np.ndarray, rim_px: int = 2) -> np.ndarray:
    r, g, b, _ = rgba.astype(np.int16).transpose(2, 0, 1)
    # 258..288 degrees around #6A359C (271 degrees), in the B > R > G sector.
    return (
        logical_rim(rgba, rim_px)
        & (r > g + 10)
        & (b > g + 10)
        & (10 * (r - g) >= 3 * (b - g))
        & (10 * (r - g) <= 8 * (b - g))
    )


def despill_logical_chroma_edge(
    rgba: np.ndarray,
    *,
    bg_mode: str = "chroma_green",
    rim_px: int = 2,
    despill: float = 1.0,
) -> np.ndarray:
    """Apply pure RGB B2 despill to the outer logical silhouette ring without altering Alpha or interior pixels."""
    if not 0 <= despill <= 1:
        raise ValueError("despill outside [0,1]")
    out = rgba.copy()
    r, g, b, _ = rgba.astype(np.int16).transpose(2, 0, 1)
    if bg_mode == "chroma_green":
        cap = np.maximum(r, b)
        edge = logical_rim(rgba, rim_px) & (g > cap)
        out[edge, 1] = np.rint(g[edge] * (1 - despill) + cap[edge] * despill)
    elif bg_mode == "twilight_purple":
        edge = purple_spill(rgba, rim_px)
        for ch in (0, 2):
            old = rgba[edge, ch].astype(float)
            out[edge, ch] = np.rint(old + despill * (g[edge] + 8 - old))
    else:
        raise ValueError(bg_mode)
    return out


def finish_logical_cell(cell: np.ndarray, bg_mode: str) -> tuple[np.ndarray, int]:
    """Run logical-grid post-downscale cleanup: green strips outer strong-green alpha + B2; twilight_purple runs RGB-only B2."""
    out = cell.copy()
    removed = strip_strong_green_alpha_fringe(out) if bg_mode == "chroma_green" else 0
    if bg_mode in ("chroma_green", "twilight_purple"):
        out = despill_logical_chroma_edge(out, bg_mode=bg_mode)
    return out, removed


def cutout_multi_bg(
    img: np.ndarray,
    *,
    bg_mode: str = "white",
    tol: float = 44.0,
    despill: float = 0.85,
    white_defringe_passes: int = 2,
    white_defringe_min: int = 230,
    white_defringe_chroma: int = 14,
    clear_enclosed_chroma_pockets: bool = True,
    min_enclosed_pocket_px: int = 16,
) -> np.ndarray:
    """Fast vectorized multi-background cutout with JPEG 4:2:0 chroma-bleed & 4-neighbor halo cleanup."""
    if bg_mode not in BG_PRESETS:
        raise ValueError(f"unsupported bg_mode={bg_mode!r}, valid={list(BG_PRESETS)}")
    arr = np.asarray(img, dtype=np.uint8)
    if arr.shape[2] == 3:
        rgba = np.concatenate([arr, np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
    else:
        rgba = arr.copy()

    bg_rgb = np.array(BG_PRESETS[bg_mode], dtype=np.float32)
    rgb_f = rgba[:, :, :3].astype(np.float32)
    if bg_mode == "white":
        is_bg_cand = (
            (rgba[:, :, 0] >= 246)
            & (rgba[:, :, 1] >= 246)
            & (rgba[:, :, 2] >= 246)
            & ((np.max(rgba[:, :, :3], axis=-1).astype(np.int16) - np.min(rgba[:, :, :3], axis=-1).astype(np.int16)) <= 10)
        )
    elif bg_mode == "chroma_green":
        dist = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=-1)
        g_dom = rgba[:, :, 1].astype(np.int16) - np.maximum(rgba[:, :, 0], rgba[:, :, 2]).astype(np.int16)
        is_bg_cand = (dist <= tol) | ((g_dom >= 42) & (rgba[:, :, 1] >= 90))
    else:
        dist = np.linalg.norm(rgb_f - bg_rgb[None, None, :], axis=-1)
        is_bg_cand = dist <= tol

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(is_bg_cand.astype(np.uint8), connectivity=4)
    kill_ids = (
        set(labels[0, :].tolist())
        | set(labels[-1, :].tolist())
        | set(labels[:, 0].tolist())
        | set(labels[:, -1].tolist())
    )
    kill_ids.discard(0)
    if clear_enclosed_chroma_pockets and bg_mode in ("chroma_green", "twilight_purple"):
        for cid in range(1, num_labels):
            if cid not in kill_ids and int(stats[cid, cv2.CC_STAT_AREA]) >= min_enclosed_pocket_px:
                kill_ids.add(cid)
    ext_bg = np.isin(labels, list(kill_ids))
    rgba[ext_bg] = 0

    k3 = np.ones((3, 3), dtype=np.uint8)
    k_cross4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    if bg_mode == "white" and white_defringe_passes > 0:
        for _ in range(white_defringe_passes):
            fg = (rgba[:, :, 3] > 0).astype(np.uint8)
            if not np.any(fg):
                break
            er = cv2.erode(fg, k_cross4, iterations=1)
            rim1 = (fg == 1) & (er == 0)
            rgb16 = rgba[:, :, :3].astype(np.int16)
            cmin = rgb16.min(axis=-1)
            cmax = rgb16.max(axis=-1)
            speck = rim1 & (cmin >= white_defringe_min) & ((cmax - cmin) <= white_defringe_chroma)
            if not np.any(speck):
                break
            rgba[speck] = 0
    elif bg_mode != "white" and despill > 0.0:
        fg_mask = (rgba[:, :, 3] > 0).astype(np.uint8)
        eroded = cv2.erode(fg_mask, k3, iterations=2)
        rim2 = (fg_mask == 1) & (eroded == 0)
        if np.any(rim2):
            rim_rgb = rgba[:, :, :3][rim2].astype(np.float32)
            if bg_mode == "chroma_green":
                rb_cap = np.maximum(rim_rgb[:, 0], rim_rgb[:, 2])
                over = rim_rgb[:, 1] > rb_cap
                rim_rgb[over, 1] = rim_rgb[over, 1] * (1.0 - despill) + rb_cap[over] * despill
            elif bg_mode == "twilight_purple":
                g_floor = rim_rgb[:, 1]
                for ch_i in (0, 2):
                    over = rim_rgb[:, ch_i] > g_floor + 12.0
                    rim_rgb[over, ch_i] = rim_rgb[over, ch_i] * (1.0 - despill) + (g_floor[over] + 8.0) * despill
            else:
                d_rim = np.linalg.norm(rim_rgb - bg_rgb[None, :], axis=-1, keepdims=True)
                w = np.clip(1.0 - d_rim / max(tol * 2.4, 1.0), 0.0, 1.0) * despill
                lum = np.mean(rim_rgb, axis=-1, keepdims=True)
                rim_rgb = rim_rgb * (1.0 - w) + lum * w
            rgba[:, :, :3][rim2] = np.clip(rim_rgb, 0.0, 255.0).astype(np.uint8)

    fg_final = (rgba[:, :, 3] > 0).astype(np.uint8)
    n_fg, fg_labels, stats, _ = cv2.connectedComponentsWithStats(fg_final, connectivity=8)
    if n_fg > 1:
        tiny_ids = [i for i in range(1, n_fg) if stats[i, cv2.CC_STAT_AREA] <= 6]
        if tiny_ids:
            rgba[np.isin(fg_labels, tiny_ids)] = 0

    return rgba


def close_narrow_chroma_seams(
    rgba: np.ndarray,
    *,
    max_width: int = 3,
    max_area: int = 16,
    head_protect_ratio: float = 0.40,
    ink_search_radius: int = 24,
) -> tuple[np.ndarray, list[list[int]]]:
    """Close narrow enclosed lower-body transparent seams (<=3px wide, <=16px area) with same-frame ink.

    Never modifies the upper head/face protection band (`head_protect_ratio`) and never touches existing
    opaque foreground pixels. Returns `(repaired_rgba, filled_xy_list)`.
    """
    out = np.asarray(rgba, dtype=np.uint8).copy()
    fg = out[:, :, 3] >= 128
    ys_fg = np.where(fg)[0]
    if ys_fg.size == 0:
        return out, []
    y_top, y_bot = int(ys_fg.min()), int(ys_fg.max())
    head_limit = y_top + int(round((y_bot - y_top + 1) * head_protect_ratio))

    bg = (~fg).astype(np.uint8)
    h, w = bg.shape
    flood = bg.copy()
    mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x in range(w):
        if flood[0, x] == 1:
            cv2.floodFill(flood, mask, (x, 0), 2, flags=4)
        if flood[h - 1, x] == 1:
            cv2.floodFill(flood, mask, (x, h - 1), 2, flags=4)
    for y in range(h):
        if flood[y, 0] == 1:
            cv2.floodFill(flood, mask, (0, y), 2, flags=4)
        if flood[y, w - 1] == 1:
            cv2.floodFill(flood, mask, (w - 1, y), 2, flags=4)

    enclosed = (flood == 1).astype(np.uint8)
    if not enclosed.any():
        return out, []

    rgb = out[:, :, :3]
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    ink_candidates = fg & (luma <= 60.0)
    if not ink_candidates.any():
        ink_candidates = fg & (luma <= 64.0)
    iy, ix = np.where(ink_candidates)

    n_comp, labels, stats, _ = cv2.connectedComponentsWithStats(enclosed, connectivity=4)
    filled_xy: list[list[int]] = []
    for cid in range(1, n_comp):
        x0, y0, cw, ch, area = (int(stats[cid, k]) for k in range(5))
        if area > max_area or min(cw, ch) > max_width or y0 <= head_limit:
            continue
        py, px = np.where(labels == cid)
        for y, x in zip(py.tolist(), px.tolist()):
            if iy.size > 0:
                d2 = (iy - y) ** 2 + (ix - x) ** 2
                j = int(np.argmin(d2))
                if d2[j] <= ink_search_radius * ink_search_radius:
                    fill_rgb = rgb[iy[j], ix[j]]
                else:
                    fill_rgb = np.array([28, 30, 36], dtype=np.uint8)
            else:
                fill_rgb = np.array([28, 30, 36], dtype=np.uint8)
            out[y, x, :3] = fill_rgb
            out[y, x, 3] = 255
            filled_xy.append([x, y])
    return out, filled_xy


def clamp_residual_green_edge(
    rgba: np.ndarray,
    *,
    bg_mode: str = "chroma_green",
    head_protect_ratio: float = 0.40,
    max_edge_px: int = 4,
) -> tuple[np.ndarray, list[list[int]]]:
    """Clamp <=4 residual lower-body green edge pixels on chroma_green cells (strict no-op on twilight_purple).

    Modifies RGB only (G <= max(R, B)), leaving Alpha and upper head/face band untouched.
    """
    out = np.asarray(rgba, dtype=np.uint8).copy()
    if bg_mode != "chroma_green":
        return out, []
    fg = out[:, :, 3] >= 128
    ys_fg = np.where(fg)[0]
    if ys_fg.size == 0:
        return out, []
    y_top, y_bot = int(ys_fg.min()), int(ys_fg.max())
    head_limit = y_top + int(round((y_bot - y_top + 1) * head_protect_ratio))

    k_cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    eroded = cv2.erode(fg.astype(np.uint8), k_cross, iterations=1) > 0
    rim = fg & (~eroded)
    r, g, b = (out[:, :, c].astype(np.int16) for c in range(3))
    strong_green = rim & (g > 75) & ((g - np.maximum(r, b)) > 18)
    strong_green[: head_limit + 1, :] = False
    gy, gx = np.where(strong_green)
    if gy.size == 0 or gy.size > max_edge_px:
        return out, []
    changed: list[list[int]] = []
    for y, x in zip(gy.tolist(), gx.tolist()):
        cap = int(max(out[y, x, 0], out[y, x, 2]))
        out[y, x, 1] = cap
        changed.append([x, y])
    return out, changed


def shift_vfx_hue_preserve_core(
    vfx_rgba: np.ndarray,
    hue_shift_deg: float,
    *,
    low_sat_protect: float = 0.12,
) -> np.ndarray:
    """Rotate VFX hue in degrees while keeping bright low-saturation cores (S <= low_sat_protect) pure."""
    src = np.asarray(vfx_rgba, dtype=np.uint8).copy()
    fg = src[:, :, 3] > 0
    if not np.any(fg):
        return src
    hsv = cv2.cvtColor(src[:, :, :3], cv2.COLOR_RGB2HSV).astype(np.float32)
    sat_norm = hsv[:, :, 1] / 255.0
    rot_mask = fg & (sat_norm > low_sat_protect)
    hsv[:, :, 0][rot_mask] = np.mod(hsv[:, :, 0][rot_mask] + (hue_shift_deg * 0.5), 180.0)
    src[:, :, :3] = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return src


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cut out and optionally split an HD-2D sprite sheet.")
    parser.add_argument("input", type=Path, help="Input image path")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output PNG path (or directory with --grid)")
    parser.add_argument("--bg-mode", choices=tuple(BG_PRESETS), default="chroma_green")
    parser.add_argument("--grid", default="", help="Optional grid layout, e.g. 2x2, 4x2, 4x4")
    parser.add_argument("--no-enforce-2k", action="store_true", help="Disable 2K resolution guard when splitting grids")
    parser.add_argument("--despill", type=float, default=None, help="Override 2K despill (defaults to 0.0 for twilight_purple, 0.85 otherwise)")
    parser.add_argument("--logical-finish", action="store_true", help="Also run logical-grid B2 edge finish")
    args = parser.parse_args(argv)

    despill = (0.0 if args.bg_mode == "twilight_purple" else 0.85) if args.despill is None else args.despill
    arr = np.asarray(Image.open(args.input).convert("RGBA"), dtype=np.uint8)

    if args.grid:
        cols, rows = map(int, args.grid.lower().split("x"))
        cells = split_grid_sheet(arr, cols, rows, enforce_2k=not args.no_enforce_2k)
        args.output.mkdir(parents=True, exist_ok=True)
        for i, cell in enumerate(cells):
            out = cutout_multi_bg(cell, bg_mode=args.bg_mode, despill=despill)
            if args.logical_finish:
                out, _ = finish_logical_cell(out, args.bg_mode)
            save_true_lossless_png(out, args.output / f"cell_{i:02d}.png")
        print(f"CUTOUT_GRID_OK cells={len(cells)} out={args.output}")
    else:
        out = cutout_multi_bg(arr, bg_mode=args.bg_mode, despill=despill)
        if args.logical_finish:
            out, _ = finish_logical_cell(out, args.bg_mode)
        save_true_lossless_png(out, args.output)
        print(f"CUTOUT_OK out={args.output} rim={measure_outer_rim_contamination(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
