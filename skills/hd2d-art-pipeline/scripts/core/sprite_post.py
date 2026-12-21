"""Deterministic 2D sprite post-processing for HD-2D characters.

Provides:
- Single-source WHITE_MIN = 246 exterior BFS flood-fill cutout;
- Head/neck zone protection (eye-whites and white inner collars never punched out);
- Single-pass gentle white-halo defringing (preserves pale robes & silver blades);
- Head-contour horizontal anchor centering (eliminates ponytail/leg centroid twitch);
- Fixed-PPU uniform scaling with 0px boot-baseline lock;
- Contour-preserving multi-tier downscaler (256 -> 128 / 64px with intact 1px dark ink);
- Deterministic interior-hole, magenta-leak, and neon guide-color bleed detectors.
"""

from __future__ import annotations

from collections import deque
from typing import Sequence

import numpy as np
from PIL import Image

from .thresholds import (
    BOOT_BASELINE_MAX_ERR_PX,
    CANONICAL_DIRECTIONS,
    DEFRINGE_BRIGHT_CUTOFF,
    DEFRINGE_CHROMA_CUTOFF,
    ENCLOSED_MAX_CHROMA,
    ENCLOSED_WHITE_MIN,
    FACE_SKIN_W_MAX_DRIFT_PX,
    HEAD_NECK_PROTECT_RATIO,
    MAGENTA_B_MIN,
    MAGENTA_G_MAX,
    MAGENTA_R_MIN,
    MASTER_CELL_SIZE_PX,
    MASTER_GROUND_Y_PX,
    MASTER_STANDARD_HEIGHT_PX,
    MAX_CHROMA,
    MAX_INTERIOR_HOLE_PX,
    NEON_BLEED_MAX_RATIO,
    PHYSICAL_HEIGHT_M,
    WHITE_MIN,
)

__all__ = [
    "WHITE_MIN",
    "MAX_CHROMA",
    "DEFRINGE_BRIGHT_CUTOFF",
    "DEFRINGE_CHROMA_CUTOFF",
    "ENCLOSED_WHITE_MIN",
    "ENCLOSED_MAX_CHROMA",
    "HEAD_NECK_PROTECT_RATIO",
    "NEON_BLEED_MAX_RATIO",
    "FACE_SKIN_W_MAX_DRIFT_PX",
    "BOOT_BASELINE_MAX_ERR_PX",
    "MAX_INTERIOR_HOLE_PX",
    "MASTER_CELL_SIZE_PX",
    "MASTER_STANDARD_HEIGHT_PX",
    "MASTER_GROUND_Y_PX",
    "PHYSICAL_HEIGHT_M",
    "CANONICAL_DIRECTIONS",
    "flood_exterior_white",
    "strip_enclosed_pockets_safe",
    "defringe_outer_halo",
    "cutout_sprite_cell",
    "find_head_anchor_x",
    "normalize_frames_fixed_ppu",
    "downscale_contour_preserving",
    "measure_interior_holes",
    "detect_magenta_leak",
    "detect_neon_guide_bleed",
    "measure_face_skin_width",
]


def _to_rgba_u8(img_or_arr: Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(img_or_arr, Image.Image):
        return np.array(img_or_arr.convert("RGBA"), dtype=np.uint8)
    arr = np.asarray(img_or_arr)
    if arr.dtype != np.uint8:
        if arr.max() <= 1.0 + 1e-5:
            arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 3:
        alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
        return np.concatenate([arr, alpha], axis=2)
    return arr.copy()


def _adj4(mask: np.ndarray) -> np.ndarray:
    pad = np.pad(mask, 1, mode="constant", constant_values=True)
    return pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:]


def flood_exterior_white(
    rgb_u8: np.ndarray,
    white_min: int = WHITE_MIN,
    max_chroma: int = MAX_CHROMA,
    alpha_u8: np.ndarray | None = None,
) -> np.ndarray:
    """4-connected BFS flood-fill from all 4 image borders for pure-white background."""
    h, w, _ = rgb_u8.shape
    c_min = np.min(rgb_u8, axis=2)
    c_max = np.max(rgb_u8, axis=2)
    is_bg_cand = (c_min >= white_min) & ((c_max - c_min) <= max_chroma)
    if alpha_u8 is not None:
        is_bg_cand = is_bg_cand | (alpha_u8 <= 16)

    bg = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_bg_cand[y, x] and not bg[y, x]:
                bg[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg_cand[y, x] and not bg[y, x]:
                bg[y, x] = True
                q.append((y, x))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not bg[ny, nx] and is_bg_cand[ny, nx]:
                bg[ny, nx] = True
                q.append((ny, nx))
    return bg


def strip_enclosed_pockets_safe(
    rgb_u8: np.ndarray,
    bg_mask: np.ndarray,
    white_min: int = ENCLOSED_WHITE_MIN,
    max_chroma: int = ENCLOSED_MAX_CHROMA,
    neck_ratio: float = HEAD_NECK_PROTECT_RATIO,
    min_pocket_px: int = 24,
) -> np.ndarray:
    """Remove enclosed pure-white pockets (armpits/between legs) while protecting head/neck & silver blades."""
    h, w, _ = rgb_u8.shape
    bg = bg_mask.copy()
    c_min = np.min(rgb_u8, axis=2)
    c_max = np.max(rgb_u8, axis=2)
    chroma = c_max - c_min
    is_white = (c_min >= white_min) & (chroma <= max_chroma)
    cand = (~bg) & is_white
    if not np.any(cand):
        return bg

    fg_ys = np.where(~bg)[0]
    if fg_ys.size == 0:
        return bg
    y_top, y_bot = int(fg_ys.min()), int(fg_ys.max())
    neck_limit_y = y_top + int(neck_ratio * max(1, y_bot - y_top))

    rf = rgb_u8[:, :, 0].astype(np.float32) / 255.0
    gf = rgb_u8[:, :, 1].astype(np.float32) / 255.0
    bf = rgb_u8[:, :, 2].astype(np.float32) / 255.0
    lum = 0.299 * rf + 0.587 * gf + 0.114 * bf

    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(cand)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if visited[sy, sx]:
            continue
        comp: list[tuple[int, int]] = []
        border_dark = 0
        border_skin = 0
        border_cool_cloth = 0
        border_bright_cloth = 0
        border_total = 0
        core_pure = 0
        cq = deque([(sy, sx)])
        visited[sy, sx] = True
        while cq:
            cy, cx = cq.popleft()
            comp.append((cy, cx))
            if c_min[cy, cx] >= 250 and chroma[cy, cx] <= 6:
                core_pure += 1
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w:
                    if cand[ny, nx]:
                        if not visited[ny, nx]:
                            visited[ny, nx] = True
                            cq.append((ny, nx))
                    else:
                        border_total += 1
                        if lum[ny, nx] < 0.35:
                            border_dark += 1
                        if lum[ny, nx] > 0.50:
                            border_bright_cloth += 1
                        if rf[ny, nx] > 0.58 and (rf[ny, nx] - bf[ny, nx]) > 0.16:
                            border_skin += 1
                        if int(rgb_u8[ny, nx, 2]) >= int(rgb_u8[ny, nx, 0]) + 4 and lum[ny, nx] > 0.62:
                            border_cool_cloth += 1

        min_cy = min(p[0] for p in comp)
        if min_cy < neck_limit_y:
            continue
        n = len(comp)
        if n < min_pocket_px or border_total == 0:
            continue
        dark_ratio = border_dark / float(border_total)
        skin_ratio = border_skin / float(border_total)
        cool_ratio = border_cool_cloth / float(border_total)
        bright_ratio = border_bright_cloth / float(border_total)
        pure_ratio = core_pure / float(n)
        is_dark_enclosed_bg = (
            dark_ratio >= 0.58
            and bright_ratio < 0.38
            and skin_ratio < 0.08
            and cool_ratio < 0.20
            and core_pure >= 10
            and pure_ratio >= 0.45
        )
        is_large_pure_gap = (
            n >= 64
            and pure_ratio >= 0.85
            and dark_ratio >= 0.56
            and bright_ratio < 0.38
            and cool_ratio < 0.12
        )
        if is_dark_enclosed_bg or is_large_pure_gap:
            for cy, cx in comp:
                bg[cy, cx] = True

    return bg


def defringe_outer_halo(
    rgba_u8: np.ndarray,
    bright_cutoff: int = DEFRINGE_BRIGHT_CUTOFF,
    chroma_cutoff: int = DEFRINGE_CHROMA_CUTOFF,
) -> np.ndarray:
    """Single-pass exterior white-halo cleanup (never erodes ink or light robes)."""
    out = rgba_u8.copy()
    alpha = out[:, :, 3]
    fg = alpha > 128
    bg = ~fg
    adj_bg = _adj4(bg)

    rgb = out[:, :, :3]
    c_min = np.min(rgb, axis=2)
    c_max = np.max(rgb, axis=2)
    chroma = c_max - c_min

    fringe = fg & adj_bg & (c_min >= bright_cutoff) & (chroma <= chroma_cutoff)
    out[fringe, 3] = 0

    h, w, _ = out.shape
    fg2 = out[:, :, 3] > 128
    seen = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(fg2)
    comps: list[tuple[list[tuple[int, int]], bool]] = []
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        comp = []
        touches_border = False
        q = deque([(sy, sx)])
        seen[sy, sx] = True
        while q:
            cy, cx = q.popleft()
            comp.append((cy, cx))
            if cy <= 1 or cy >= h - 2 or cx <= 1 or cx >= w - 2:
                touches_border = True
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w and fg2[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        comps.append((comp, touches_border))
    if comps:
        main_area = max(len(c) for c, _ in comps)
        border_debris_cap = max(8, int(round(main_area * 0.03)))
        tiny_dust_cap = max(4, int(round(main_area * 0.0005)))
        for comp, touches_border in comps:
            n_c = len(comp)
            if n_c == main_area:
                continue
            if n_c <= tiny_dust_cap or (touches_border and n_c <= border_debris_cap):
                for py, px in comp:
                    out[py, px, 3] = 0

    bg_final = out[:, :, 3] <= 128
    out[bg_final] = 0
    out[~bg_final, 3] = 255
    return out


def cutout_sprite_cell(
    cell_img_or_arr: Image.Image | np.ndarray,
    white_min: int = WHITE_MIN,
    max_chroma: int = MAX_CHROMA,
    protect_head_neck: bool = True,
    clean_enclosed: bool = True,
) -> np.ndarray:
    """Full safe white-background cutout returning crisp RGBA uint8 array."""
    rgba = _to_rgba_u8(cell_img_or_arr)
    rgb = rgba[:, :, :3]
    bg = flood_exterior_white(rgb, white_min=white_min, max_chroma=max_chroma, alpha_u8=rgba[:, :, 3])
    if clean_enclosed:
        neck_ratio = HEAD_NECK_PROTECT_RATIO if protect_head_neck else 0.0
        bg = strip_enclosed_pockets_safe(
            rgb,
            bg,
            white_min=max(white_min, ENCLOSED_WHITE_MIN),
            max_chroma=min(max_chroma, ENCLOSED_MAX_CHROMA),
            neck_ratio=neck_ratio,
        )
    rgba[bg, 3] = 0
    rgba[~bg, 3] = 255
    return defringe_outer_halo(
        rgba,
        bright_cutoff=min(DEFRINGE_BRIGHT_CUTOFF, white_min),
        chroma_cutoff=min(DEFRINGE_CHROMA_CUTOFF, max_chroma),
    )


def find_head_anchor_x(rgba_u8: np.ndarray, facing_dir: str = "S") -> int:
    """Compute head-contour horizontal anchor X, immune to trailing ponytail & swinging limbs."""
    h, w, _ = rgba_u8.shape
    fg = rgba_u8[:, :, 3] > 128
    ys, xs = np.where(fg)
    if ys.size == 0:
        return w // 2
    y_top, y_bot = int(ys.min()), int(ys.max())
    body_h = max(12, y_bot - y_top + 1)

    hy0 = y_top + int(body_h * 0.13)
    hy1 = min(h, max(hy0 + 2, y_top + int(body_h * 0.33)))
    band_fg = fg[hy0:hy1, :]
    band_rgb = rgba_u8[hy0:hy1, :, :3].astype(np.float32) / 255.0

    skin = (
        band_fg
        & (band_rgb[:, :, 0] > 0.56)
        & (band_rgb[:, :, 1] > 0.34)
        & (band_rgb[:, :, 2] < 0.58)
        & ((band_rgb[:, :, 0] - band_rgb[:, :, 2]) > 0.14)
    )
    _, hxs = np.where(band_fg)
    if hxs.size == 0:
        return int(round(float(np.median(xs))))

    d = facing_dir.upper()
    skull_est_half = max(6, int(round(body_h * 0.145)))

    if d in ("S", "N"):
        return int(round(float(np.median(hxs))))

    if d in ("SE", "E", "NE"):
        _, sxs = np.where(skin)
        if sxs.size >= 8 and d != "NE":
            face_front = int(np.percentile(sxs, 90))
            return int(round(face_front - skull_est_half * 0.55))
        head_span = int(hxs.max() - hxs.min() + 1)
        if head_span > int(body_h * 0.33):
            return int(hxs.max()) - skull_est_half
        return int(round(float(np.median(hxs))))

    if d in ("SW", "W", "NW"):
        _, sxs = np.where(skin)
        if sxs.size >= 8 and d != "NW":
            face_front = int(np.percentile(sxs, 10))
            return int(round(face_front + skull_est_half * 0.55))
        head_span = int(hxs.max() - hxs.min() + 1)
        if head_span > int(body_h * 0.33):
            return int(hxs.min()) + skull_est_half
        return int(round(float(np.median(hxs))))

    return int(round(float(np.median(hxs))))


def _resample_supersampled_crisp(rgba_u8: np.ndarray, nh: int, nw: int) -> np.ndarray:
    sh, sw, _ = rgba_u8.shape
    if sh == nh and sw == nw:
        return rgba_u8.copy()
    arr = rgba_u8.astype(np.float32) / 255.0
    scale_y = nh / float(sh)
    scale_x = nw / float(sw)
    yc = (np.arange(nh, dtype=np.float32) + 0.5) / scale_y
    xc = (np.arange(nw, dtype=np.float32) + 0.5) / scale_x
    offs_y = (-0.25 / scale_y, 0.25 / scale_y)
    offs_x = (-0.25 / scale_x, 0.25 / scale_x)
    acc_rgb = np.zeros((nh, nw, 3), dtype=np.float32)
    acc_a = np.zeros((nh, nw), dtype=np.float32)
    for oy in offs_y:
        yi = np.clip(np.round(yc + oy).astype(np.int32), 0, sh - 1)
        for ox in offs_x:
            xi = np.clip(np.round(xc + ox).astype(np.int32), 0, sw - 1)
            samp = arr[yi[:, None], xi[None, :]]
            sa = samp[:, :, 3]
            acc_rgb += samp[:, :, :3] * sa[:, :, None]
            acc_a += sa
    alpha = acc_a * 0.25
    rgb = np.where(acc_a[:, :, None] > 1e-4, acc_rgb / np.maximum(acc_a[:, :, None], 1e-4), 0.0)
    out = np.zeros((nh, nw, 4), dtype=np.uint8)
    fg = alpha >= 0.45
    out[fg, :3] = np.clip(np.rint(rgb[fg] * 255.0), 0, 255).astype(np.uint8)
    out[fg, 3] = 255
    return out


def normalize_frames_fixed_ppu(
    cut_cells: Sequence[np.ndarray],
    facing_dir: str = "S",
    target_stand_px: int = MASTER_STANDARD_HEIGHT_PX,
    cell_size: int = MASTER_CELL_SIZE_PX,
    ground_y: int = MASTER_GROUND_Y_PX,
    scale_ratio: float = 1.0,
    min_top_pad: int = 6,
    ref_src_height: float | None = None,
) -> tuple[list[np.ndarray], dict[str, float]]:
    """Fixed-PPU scale normalization + head-contour X anchor + exact 0px boot baseline lock."""
    hs: list[int] = []
    ws: list[int] = []
    for c in cut_cells:
        ys, xs = np.where(c[:, :, 3] > 128)
        if ys.size > 0:
            hs.append(int(ys.max() - ys.min() + 1))
            ws.append(int(xs.max() - xs.min() + 1))

    src_h = float(ref_src_height) if ref_src_height is not None else (float(np.median(hs)) if hs else 400.0)
    max_h = float(max(hs)) if hs else src_h
    max_w = float(max(ws)) if ws else src_h

    desired_h = float(target_stand_px) * float(scale_ratio)
    scale = desired_h / max(1.0, src_h)
    max_allowed_h = float(ground_y - min_top_pad)
    if max_h * scale > max_allowed_h:
        scale = max_allowed_h / max_h
    max_allowed_w = float(cell_size - 8)
    if max_w * scale > max_allowed_w:
        scale = min(scale, max_allowed_w / max_w)

    out_cells: list[np.ndarray] = []
    for c in cut_cells:
        sh, sw, _ = c.shape
        nh = max(1, int(round(sh * scale)))
        nw = max(1, int(round(sw * scale)))
        resized = _resample_supersampled_crisp(c, nh, nw)

        canvas = np.zeros((cell_size, cell_size, 4), dtype=np.uint8)
        rys, rxs = np.where(resized[:, :, 3] > 128)
        if rys.size > 0:
            foot_y = int(rys.max())
            anchor_cx = find_head_anchor_x(resized, facing_dir=facing_dir)
            dy = ground_y - foot_y
            dx = (cell_size // 2) - anchor_cx
            min_x, max_x = int(rxs.min()), int(rxs.max())
            if min_x + dx < 2:
                dx = 2 - min_x
            if max_x + dx > cell_size - 3:
                dx = (cell_size - 3) - max_x
            sy0, sy1 = max(0, -dy), min(nh, cell_size - dy)
            sx0, sx1 = max(0, -dx), min(nw, cell_size - dx)
            dy0, dy1 = sy0 + dy, sy1 + dy
            dx0, dx1 = sx0 + dx, sx1 + dx
            if dy1 > dy0 and dx1 > dx0:
                canvas[dy0:dy1, dx0:dx1] = resized[sy0:sy1, sx0:sx1]
            c_trans = canvas[:, :, 3] <= 128
            if np.any(c_trans):
                ext = np.zeros((cell_size, cell_size), dtype=bool)
                eq: deque[tuple[int, int]] = deque()
                for cx_i in range(cell_size):
                    for cy_i in (0, cell_size - 1):
                        if c_trans[cy_i, cx_i] and not ext[cy_i, cx_i]:
                            ext[cy_i, cx_i] = True
                            eq.append((cy_i, cx_i))
                for cy_i in range(cell_size):
                    for cx_i in (0, cell_size - 1):
                        if c_trans[cy_i, cx_i] and not ext[cy_i, cx_i]:
                            ext[cy_i, cx_i] = True
                            eq.append((cy_i, cx_i))
                while eq:
                    cy_i, cx_i = eq.popleft()
                    for ny_i, nx_i in ((cy_i - 1, cx_i), (cy_i + 1, cx_i), (cy_i, cx_i - 1), (cy_i, cx_i + 1)):
                        if 0 <= ny_i < cell_size and 0 <= nx_i < cell_size and c_trans[ny_i, nx_i] and not ext[ny_i, nx_i]:
                            ext[ny_i, nx_i] = True
                            eq.append((ny_i, nx_i))
                enc = c_trans & (~ext)
                if np.any(enc):
                    seen_e = np.zeros((cell_size, cell_size), dtype=bool)
                    ey_i, ex_i = np.where(enc)
                    for sy_e, sx_e in zip(ey_i.tolist(), ex_i.tolist()):
                        if seen_e[sy_e, sx_e]:
                            continue
                        comp_e: list[tuple[int, int]] = []
                        cq_e = deque([(sy_e, sx_e)])
                        seen_e[sy_e, sx_e] = True
                        while cq_e:
                            cy_e, cx_e = cq_e.popleft()
                            comp_e.append((cy_e, cx_e))
                            for ny_e, nx_e in ((cy_e - 1, cx_e), (cy_e + 1, cx_e), (cy_e, cx_e - 1), (cy_e, cx_e + 1)):
                                if 0 <= ny_e < cell_size and 0 <= nx_e < cell_size and enc[ny_e, nx_e] and not seen_e[ny_e, nx_e]:
                                    seen_e[ny_e, nx_e] = True
                                    cq_e.append((ny_e, nx_e))
                        if len(comp_e) <= 2:
                            nb_rgb = []
                            for cy_e, cx_e in comp_e:
                                for ny_e, nx_e in ((cy_e - 1, cx_e), (cy_e + 1, cx_e), (cy_e, cx_e - 1), (cy_e, cx_e + 1)):
                                    if 0 <= ny_e < cell_size and 0 <= nx_e < cell_size and canvas[ny_e, nx_e, 3] > 128:
                                        nb_rgb.append(canvas[ny_e, nx_e, :3].astype(np.float32))
                            if nb_rgb:
                                fill_rgb = np.clip(np.rint(np.mean(nb_rgb, axis=0)), 0, 255).astype(np.uint8)
                                for cy_e, cx_e in comp_e:
                                    canvas[cy_e, cx_e, :3] = fill_rgb
                                    canvas[cy_e, cx_e, 3] = 255
        out_cells.append(canvas)

    meta = {"scale": round(scale, 6), "ref_src_height": round(src_h, 2), "ground_y": float(ground_y)}
    return out_cells, meta


def downscale_contour_preserving(
    master_256: np.ndarray,
    target_cell_size: int,
    target_stand_px: int,
    target_ground_y: int,
    master_stand_px: int = MASTER_STANDARD_HEIGHT_PX,
    master_ground_y: int = MASTER_GROUND_Y_PX,
) -> np.ndarray:
    """Contour-preserving downscaler from 256px master to 128px / 64px tiers."""
    src = _to_rgba_u8(master_256)
    sh, sw, _ = src.shape
    if target_cell_size == sh and target_stand_px == master_stand_px and target_ground_y == master_ground_y:
        return src

    scale = float(target_stand_px) / float(master_stand_px)
    fg = src[:, :, 3] > 128
    if not np.any(fg):
        return np.zeros((target_cell_size, target_cell_size, 4), dtype=np.uint8)

    lum = (
        0.299 * src[:, :, 0].astype(np.float32)
        + 0.587 * src[:, :, 1].astype(np.float32)
        + 0.114 * src[:, :, 2].astype(np.float32)
    ) / 255.0
    outer_ring = fg & _adj4(~fg)
    is_dark_ink = fg & ((lum < 0.18) | (outer_ring & (lum < 0.28)))

    dst = np.zeros((target_cell_size, target_cell_size, 4), dtype=np.uint8)
    dst_cx = target_cell_size * 0.5
    src_cx = sw * 0.5
    inv_s = 1.0 / scale
    half_win = max(0.5, inv_s * 0.5)

    fg_i = fg.astype(np.int32)
    ink_i = is_dark_ink.astype(np.int32)
    rgb_f = src[:, :, :3].astype(np.float64)
    rgb_fg_i = rgb_f * fg_i[:, :, None]
    rgb_ink_i = rgb_f * ink_i[:, :, None]

    def _integral(arr_2d: np.ndarray) -> np.ndarray:
        out_i = np.zeros((arr_2d.shape[0] + 1, arr_2d.shape[1] + 1) + arr_2d.shape[2:], dtype=arr_2d.dtype)
        out_i[1:, 1:] = np.cumsum(np.cumsum(arr_2d, axis=0), axis=1)
        return out_i

    ii_fg = _integral(fg_i)
    ii_ink = _integral(ink_i)
    ii_rgb_fg = _integral(rgb_fg_i)
    ii_rgb_ink = _integral(rgb_ink_i)

    dy_arr = np.arange(target_cell_size, dtype=np.float64)
    dx_arr = np.arange(target_cell_size, dtype=np.float64)
    sy_c = master_ground_y + (dy_arr - target_ground_y) * inv_s
    sx_c = src_cx + (dx_arr - dst_cx) * inv_s
    sy0 = np.clip(np.floor(sy_c - half_win).astype(np.int32), 0, sh)
    sy1 = np.clip(np.ceil(sy_c + half_win).astype(np.int32), 0, sh)
    sx0 = np.clip(np.floor(sx_c - half_win).astype(np.int32), 0, sw)
    sx1 = np.clip(np.ceil(sx_c + half_win).astype(np.int32), 0, sw)

    def _box_sum(ii: np.ndarray) -> np.ndarray:
        return (
            ii[sy1[:, None], sx1[None, :]]
            - ii[sy0[:, None], sx1[None, :]]
            - ii[sy1[:, None], sx0[None, :]]
            + ii[sy0[:, None], sx0[None, :]]
        )

    area = np.maximum(1, (sy1 - sy0)[:, None] * (sx1 - sx0)[None, :])
    valid_box = ((sy1 - sy0)[:, None] > 0) & ((sx1 - sx0)[None, :] > 0)
    fg_cnt = _box_sum(ii_fg)
    ink_cnt = _box_sum(ii_ink)
    cov = fg_cnt.astype(np.float64) / area.astype(np.float64)

    keep = valid_box & (fg_cnt > 0) & ((cov >= 0.42) | ((ink_cnt > 0) & (cov >= 0.25)))
    use_ink = keep & (ink_cnt >= np.maximum(1, (fg_cnt * 0.40).astype(np.int32)))
    use_fg = keep & (~use_ink)

    sum_rgb_ink = _box_sum(ii_rgb_ink)
    sum_rgb_fg = _box_sum(ii_rgb_fg)
    if np.any(use_ink):
        col_ink = sum_rgb_ink[use_ink] / np.maximum(1, ink_cnt[use_ink])[:, None]
        dst[use_ink, :3] = np.clip(np.rint(col_ink), 0, 255).astype(np.uint8)
        dst[use_ink, 3] = 255
    if np.any(use_fg):
        col_fg = sum_rgb_fg[use_fg] / np.maximum(1, fg_cnt[use_fg])[:, None]
        dst[use_fg, :3] = np.clip(np.rint(col_fg), 0, 255).astype(np.uint8)
        dst[use_fg, 3] = 255

    d_trans = dst[:, :, 3] <= 128
    if np.any(d_trans):
        ext_d = np.zeros((target_cell_size, target_cell_size), dtype=bool)
        qd: deque[tuple[int, int]] = deque()
        for dx_i in range(target_cell_size):
            for dy_i in (0, target_cell_size - 1):
                if d_trans[dy_i, dx_i] and not ext_d[dy_i, dx_i]:
                    ext_d[dy_i, dx_i] = True
                    qd.append((dy_i, dx_i))
        for dy_i in range(target_cell_size):
            for dx_i in (0, target_cell_size - 1):
                if d_trans[dy_i, dx_i] and not ext_d[dy_i, dx_i]:
                    ext_d[dy_i, dx_i] = True
                    qd.append((dy_i, dx_i))
        while qd:
            cy_d, cx_d = qd.popleft()
            for ny_d, nx_d in (
                (cy_d - 1, cx_d), (cy_d + 1, cx_d), (cy_d, cx_d - 1), (cy_d, cx_d + 1),
                (cy_d - 1, cx_d - 1), (cy_d - 1, cx_d + 1), (cy_d + 1, cx_d - 1), (cy_d + 1, cx_d + 1),
            ):
                if 0 <= ny_d < target_cell_size and 0 <= nx_d < target_cell_size and d_trans[ny_d, nx_d] and not ext_d[ny_d, nx_d]:
                    ext_d[ny_d, nx_d] = True
                    qd.append((ny_d, nx_d))
        enc_d = d_trans & (~ext_d)
        if np.any(enc_d):
            seen_d = np.zeros((target_cell_size, target_cell_size), dtype=bool)
            ey_d, ex_d = np.where(enc_d)
            for sy_d, sx_d in zip(ey_d.tolist(), ex_d.tolist()):
                if seen_d[sy_d, sx_d]:
                    continue
                comp_d: list[tuple[int, int]] = []
                cqd = deque([(sy_d, sx_d)])
                seen_d[sy_d, sx_d] = True
                while cqd:
                    cy_d, cx_d = cqd.popleft()
                    comp_d.append((cy_d, cx_d))
                    for ny_d, nx_d in ((cy_d - 1, cx_d), (cy_d + 1, cx_d), (cy_d, cx_d - 1), (cy_d, cx_d + 1)):
                        if 0 <= ny_d < target_cell_size and 0 <= nx_d < target_cell_size and enc_d[ny_d, nx_d] and not seen_d[ny_d, nx_d]:
                            seen_d[ny_d, nx_d] = True
                            cqd.append((ny_d, nx_d))
                if len(comp_d) <= 3:
                    nb_rgb = []
                    for cy_d, cx_d in comp_d:
                        for ny_d, nx_d in ((cy_d - 1, cx_d), (cy_d + 1, cx_d), (cy_d, cx_d - 1), (cy_d, cx_d + 1)):
                            if 0 <= ny_d < target_cell_size and 0 <= nx_d < target_cell_size and dst[ny_d, nx_d, 3] > 128:
                                nb_rgb.append(dst[ny_d, nx_d, :3].astype(np.float32))
                    if nb_rgb:
                        fill_rgb = np.clip(np.rint(np.mean(nb_rgb, axis=0)), 0, 255).astype(np.uint8)
                        for cy_d, cx_d in comp_d:
                            dst[cy_d, cx_d, :3] = fill_rgb
                            dst[cy_d, cx_d, 3] = 255

    dys, _ = np.where(dst[:, :, 3] > 128)
    if dys.size > 0:
        cur_foot = int(dys.max())
        shift_y = target_ground_y - cur_foot
        if shift_y != 0 and abs(shift_y) <= 2:
            snapped = np.zeros_like(dst)
            s0 = max(0, -shift_y)
            s1 = min(target_cell_size, target_cell_size - shift_y)
            d0 = s0 + shift_y
            d1 = s1 + shift_y
            snapped[d0:d1, :] = dst[s0:s1, :]
            dst = snapped

    dst_fg = dst[:, :, 3] > 128
    dst_outer = dst_fg & _adj4(~dst_fg)
    dst_cmin = np.min(dst[:, :, :3], axis=2)
    dst_chroma = np.max(dst[:, :, :3], axis=2) - dst_cmin
    bad_white_rim = dst_outer & (dst_cmin >= DEFRINGE_BRIGHT_CUTOFF) & (dst_chroma <= DEFRINGE_CHROMA_CUTOFF)
    if np.any(bad_white_rim):
        dst[bad_white_rim, :3] = np.array([28, 32, 38], dtype=np.uint8)
    return dst


def measure_interior_holes(
    rgba_u8: np.ndarray,
    max_hole_area: int = 80,
    head_protect_ratio: float = HEAD_NECK_PROTECT_RATIO,
) -> int:
    """Count unintended transparent puncture holes inside sprite body/face/clothes/weapon."""
    arr = _to_rgba_u8(rgba_u8)
    h, w, _ = arr.shape
    trans = arr[:, :, 3] <= 128
    fg = ~trans
    if not np.any(fg) or not np.any(trans):
        return 0

    rgb = arr[:, :, :3].astype(np.float32) / 255.0
    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    ys_fg = np.where(fg)[0]
    y_top, y_bot = int(ys_fg.min()), int(ys_fg.max())
    neck_y = y_top + int(head_protect_ratio * max(1, y_bot - y_top))

    ext = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if trans[y, x] and not ext[y, x]:
                ext[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if trans[y, x] and not ext[y, x]:
                ext[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for ny, nx in (
            (cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1),
            (cy - 1, cx - 1), (cy - 1, cx + 1), (cy + 1, cx - 1), (cy + 1, cx + 1),
        ):
            if 0 <= ny < h and 0 <= nx < w and trans[ny, nx] and not ext[ny, nx]:
                ext[ny, nx] = True
                q.append((ny, nx))

    enclosed = trans & (~ext)
    if not np.any(enclosed):
        return 0

    hole_px = 0
    seen = np.zeros((h, w), dtype=bool)
    ey, ex = np.where(enclosed)
    for sy, sx in zip(ey.tolist(), ex.tolist()):
        if seen[sy, sx]:
            continue
        comp = []
        border_dark = 0
        border_skin_or_bright = 0
        border_total = 0
        cq = deque([(sy, sx)])
        seen[sy, sx] = True
        while cq:
            cy, cx = cq.popleft()
            comp.append((cy, cx))
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h and 0 <= nx < w:
                    if enclosed[ny, nx]:
                        if not seen[ny, nx]:
                            seen[ny, nx] = True
                            cq.append((ny, nx))
                    elif fg[ny, nx]:
                        border_total += 1
                        if lum[ny, nx] < 0.36:
                            border_dark += 1
                        if lum[ny, nx] > 0.48:
                            border_skin_or_bright += 1
        if border_total == 0:
            continue
        dark_ratio = border_dark / float(border_total)
        bright_ratio = border_skin_or_bright / float(border_total)
        scale_sq = (h / 256.0) ** 2
        if dark_ratio >= 0.50 and bright_ratio < 0.48:
            continue
        if len(comp) > max(16, int(round(max_hole_area * scale_sq))):
            if bright_ratio < 0.60:
                continue
        min_cy = min(p[0] for p in comp)
        if min_cy < neck_y or len(comp) <= max(8, int(round(max_hole_area * scale_sq))):
            hole_px += len(comp)
    return hole_px


def detect_magenta_leak(rgba_u8: np.ndarray) -> int:
    """Count opaque #FF00FF magenta pixels leaked into sprite foreground."""
    arr = _to_rgba_u8(rgba_u8)
    r = arr[:, :, 0].astype(np.int16)
    g = arr[:, :, 1].astype(np.int16)
    b = arr[:, :, 2].astype(np.int16)
    a = arr[:, :, 3].astype(np.int16)
    return int(((a > 128) & (r > MAGENTA_R_MIN) & (g < MAGENTA_G_MAX) & (b > MAGENTA_B_MIN)).sum())


def detect_neon_guide_bleed(rgba_u8: np.ndarray) -> float:
    """Return ratio (0..1) of opaque pixels polluted by Blender orange (#F97316) or sky-cyan (#06B6D4) guide colors."""
    arr = _to_rgba_u8(rgba_u8)
    fg = arr[:, :, 3] > 128
    n_fg = int(fg.sum())
    if n_fg == 0:
        return 0.0
    r = arr[fg, 0].astype(np.float32) / 255.0
    g = arr[fg, 1].astype(np.float32) / 255.0
    b = arr[fg, 2].astype(np.float32) / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.maximum(mx, 1e-4)
    is_neon_cyan = (sat > 0.65) & (b > 0.62) & ((b - g) >= 0.04) & (g > 0.45) & (r < 0.22)
    is_neon_orange = (sat > 0.72) & (r > 0.80) & (g > 0.30) & (g < 0.65) & (b < 0.22)
    return float((is_neon_cyan | is_neon_orange).sum()) / float(n_fg)


def measure_face_skin_width(rgba_u8: np.ndarray) -> int:
    """Measure horizontal pixel span of facial skin in the head band (15%..31% height)."""
    arr = _to_rgba_u8(rgba_u8)
    fg = arr[:, :, 3] > 128
    ys, _ = np.where(fg)
    if ys.size == 0:
        return 0
    y0, y1 = int(ys.min()), int(ys.max())
    h_sp = max(1, y1 - y0 + 1)
    hy0 = y0 + int(h_sp * 0.15)
    hy1 = min(arr.shape[0], max(hy0 + 1, y0 + int(h_sp * 0.31)))
    sub = arr[hy0:hy1, :, :].astype(np.float32) / 255.0
    skin = (
        (sub[:, :, 3] > 0.5)
        & (sub[:, :, 0] > 0.60)
        & (sub[:, :, 1] > 0.38)
        & (sub[:, :, 2] < 0.55)
        & ((sub[:, :, 0] - sub[:, :, 2]) > 0.15)
    )
    _, sxs = np.where(skin)
    return int(sxs.max() - sxs.min() + 1) if sxs.size > 0 else 0
