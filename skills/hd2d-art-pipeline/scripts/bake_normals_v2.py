#!/usr/bin/env python3
"""Offline HD-2D per-cell volumetric soft normal map baker (V2, zero cloud cost).

Features:
1. Exact per-cell 2D Euclidean Distance Transform (never bleeds across adjacent atlas cells).
2. Three-layer normal synthesis: hemispherical bevel dome + anatomical macro volume
   (head crown, torso/sleeves cylinder, lower hem) + interior luminance cloth/hair relief
   (outer 1px dark outline stripped before relief gradient).
3. Lossless packed Alpha channel bitmask (paired with NEAREST sampling):
   `A = 128 + (rim_q << 3) + spec_q` (128..248 for foreground; (128, 128, 255, 0) for background),
   keeping foreground alpha >= 128 so image tools never discard RGB channels.
4. Cloth specular protection (`--cloth-protect auto|none|brass|steel|both`) prevents broad yellow
   or pale robes from glowing like plastic metal under strong sunlight while preserving small
   clasps/ornaments and protruding silver/brass blades.
5. V2 additions: automatic 2x2 pixel-doubled normal alignment, dual-threshold weapon exemption
   mask, bright cloth shoe sole clamping, and isolated outer-edge metallic fleck removal.
"""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PNG_SIG = bytes([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A])
UID_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


def edt_1d(f: np.ndarray) -> np.ndarray:
    """Felzenszwalb & Huttenlocher exact 1D squared distance envelope."""
    rows, n = f.shape
    d = np.empty_like(f)
    for r in range(rows):
        fr = f[r]
        v = np.zeros(n, dtype=np.int32)
        z = np.zeros(n + 1, dtype=np.float64)
        k = 0
        v[0] = 0
        z[0] = -1e20
        z[1] = 1e20
        for q in range(1, n):
            vk = v[k]
            s = ((fr[q] + q * q) - (fr[vk] + vk * vk)) / (2.0 * (q - vk))
            while s <= z[k]:
                k -= 1
                vk = v[k]
                s = ((fr[q] + q * q) - (fr[vk] + vk * vk)) / (2.0 * (q - vk))
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = 1e20
        k = 0
        dr = d[r]
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            vk = v[k]
            dr[q] = (q - vk) * (q - vk) + fr[vk]
    return d


def edt_2d_exact(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy exact 2D Euclidean distance transform to nearest transparent pixel."""
    inf = 1e12
    f = np.where(mask, inf, 0.0).astype(np.float64)
    d_cols = edt_1d(f.T).T
    d_sq = edt_1d(d_cols)
    return np.sqrt(np.maximum(0.0, d_sq))


def edt_2d(mask: np.ndarray) -> np.ndarray:
    """Fast exact 2D EDT using OpenCV precise distanceTransform with integer squared-distance recovery."""
    if mask.all():
        return np.full(mask.shape, 1e6)
    d = cv2.distanceTransform(mask.astype("uint8"), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return np.sqrt(np.rint(d.astype(float) ** 2))


def strip_isolated_edge_metal_spec(
    norm_cell: np.ndarray,
    fg_mask: np.ndarray,
    *,
    spec_min: int = 3,
    max_area: int = 3,
    max_edge_dist: float = 1.5,
    protect_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Remove tiny 8-connected metallic flecks touching the outer silhouette."""
    out = norm_cell.copy()
    fg = np.asarray(fg_mask, bool)
    out[~fg] = (128, 128, 255, 0)
    a = out[..., 3]
    n, ids, stats, _ = cv2.connectedComponentsWithStats(((a & 7) >= spec_min).astype("uint8"))
    dist = cv2.distanceTransform(np.pad(fg.astype("uint8"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    edge = np.zeros(n, bool)
    edge[ids[dist <= max_edge_dist]] = True
    edge[0] = False
    remove = (edge & (stats[:, cv2.CC_STAT_AREA] <= max_area))[ids]
    if protect_mask is not None:
        remove &= ~np.asarray(protect_mask, bool)
    a[remove] &= 248
    return out


def bake_cell_normal(rgba: np.ndarray, *, distance=edt_2d) -> np.ndarray:
    """Bake volumetric normal + packed rim/specular Alpha bitmask for one (H, W, 4) sprite cell."""
    h, w, _ = rgba.shape
    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[:, :, 0] = 128
    out[:, :, 1] = 128
    out[:, :, 2] = 255
    out[:, :, 3] = 0

    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    alpha = rgba[:, :, 3].astype(np.float32) / 255.0
    mask = alpha > 0.42
    if not np.any(mask):
        return out

    dist = distance(mask)

    bevel_r = 7.2
    u = np.clip(dist / bevel_r, 0.0, 1.0)
    h_bevel = np.sqrt(np.maximum(0.0, 1.0 - (1.0 - u) ** 2)) * bevel_r

    hp = np.pad(h_bevel, 1, mode="edge")
    dh_dx = (hp[1:-1, 2:] - hp[1:-1, :-2]) * 0.5
    dh_dy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) * 0.5
    nx_bevel = -dh_dx * 0.92
    ny_bevel = +dh_dy * 0.92

    ys, xs = np.where(mask)
    y_top, y_bot = int(ys.min()), int(ys.max())
    body_h = max(12.0, float(y_bot - y_top))

    nx_macro = np.zeros((h, w), dtype=np.float32)
    ny_macro = np.zeros((h, w), dtype=np.float32)

    for y in range(y_top, y_bot + 1):
        row_xs = np.where(mask[y])[0]
        if row_xs.size == 0:
            continue
        x0, x1 = float(row_xs.min()), float(row_xs.max())
        x_mid = 0.5 * (x0 + x1)
        half_w = max(4.5, 0.5 * (x1 - x0))
        vy = float(y - y_top) / body_h

        cols = row_xs
        cx = np.clip((cols.astype(np.float32) - x_mid) / half_w, -1.0, 1.0)
        if vy < 0.36:
            crown_t = 1.0 - (vy / 0.36)
            nx_macro[y, cols] = cx * 0.62
            ny_macro[y, cols] = 0.22 + 0.48 * crown_t * np.sqrt(np.maximum(0.0, 1.0 - 0.55 * cx * cx))
        elif vy < 0.74:
            nx_macro[y, cols] = cx * 0.68
            ny_macro[y, cols] = 0.18 - 0.10 * ((vy - 0.36) / 0.38)
        else:
            hem_t = (vy - 0.74) / 0.26
            nx_macro[y, cols] = cx * 0.54
            ny_macro[y, cols] = 0.06 - 0.24 * hem_t

    lum = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    interior = dist > 1.65
    lum_clean = lum.copy()
    for _ in range(2):
        lp = np.pad(lum_clean, 1, mode="edge")
        avg_nb = 0.25 * (lp[:-2, 1:-1] + lp[2:, 1:-1] + lp[1:-1, :-2] + lp[1:-1, 2:])
        lum_clean = np.where(interior, lum_clean, avg_nb)

    lp = np.pad(lum_clean, 1, mode="edge")
    dl_dx = (lp[1:-1, 2:] - lp[1:-1, :-2]) * 0.5
    dl_dy = (lp[2:, 1:-1] - lp[:-2, 1:-1]) * 0.5
    detail_weight = np.clip((dist - 1.3) / 1.5, 0.0, 1.0)
    nx_detail = -dl_dx * 1.65 * detail_weight
    ny_detail = +dl_dy * 1.65 * detail_weight

    nx = 0.52 * nx_bevel + 0.54 * nx_macro + 0.34 * nx_detail
    ny = 0.52 * ny_bevel + 0.54 * ny_macro + 0.34 * ny_detail
    nz = np.ones_like(nx, dtype=np.float32)

    norm_len = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nx /= norm_len
    ny /= norm_len
    nz /= norm_len

    is_dark_outline = (dist <= 1.35) & (lum < 0.18)
    y_grid = np.broadcast_to(np.arange(h, dtype=np.float32)[:, None], (h, w))
    vy_grid = np.clip((y_grid - y_top) / body_h, 0.0, 1.0)
    upper_weight = np.clip(1.18 - vy_grid * 1.05, 0.15, 1.0)
    rim_band = np.where(
        mask & (~is_dark_outline) & (dist >= 1.15) & (dist <= 2.85),
        (1.0 - np.abs(dist - 1.95) / 1.15) * upper_weight,
        0.0,
    )
    rim_band = np.clip(rim_band, 0.0, 1.0)

    r_c, g_c, b_c = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    max_c = np.maximum(np.maximum(r_c, g_c), b_c)
    min_c = np.minimum(np.minimum(r_c, g_c), b_c)
    sat = (max_c - min_c) / (max_c + 1e-4)
    is_skin_tone = (
        (r_c > 0.44)
        & (g_c > 0.22)
        & (b_c > 0.16)
        & (b_c < 0.85)
        & ((r_c - b_c) > 0.08)
        & ((r_c - g_c) > 0.04)
        & ((g_c - b_c) < (r_c - g_c) * 0.65)
    )
    is_brass = (
        (~is_skin_tone)
        & (r_c > 0.42)
        & (g_c > 0.28)
        & (b_c < 0.36)
        & (r_c > b_c * 1.45)
        & (sat > 0.32)
        & ((g_c - b_c) >= (r_c - g_c) * 0.65)
        & (vy_grid > 0.35)
    )
    is_steel = (~is_skin_tone) & (lum > 0.58) & (sat < 0.14) & (b_c >= r_c - 0.02) & (vy_grid > 0.30)
    metal_spec = np.where(mask & (~is_dark_outline) & (is_brass | is_steel), 0.85, 0.08)

    rim_q = np.clip(np.rint(rim_band * 15.0), 0, 15).astype(np.uint8)
    spec_q = np.clip(np.rint(metal_spec * 7.0), 0, 7).astype(np.uint8)
    packed_a = (np.uint8(128) + (rim_q << 3) + spec_q).astype(np.uint8)

    out_r = np.clip(np.rint((nx * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out_g = np.clip(np.rint((ny * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    out_b = np.clip(np.rint((nz * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    out[mask, 0] = out_r[mask]
    out[mask, 1] = out_g[mask]
    out[mask, 2] = out_b[mask]
    out[mask, 3] = packed_a[mask]
    return out


def make_godot_uid(res_path: str) -> str:
    n = int.from_bytes(hashlib.sha256(res_path.encode("utf-8")).digest()[:8], "big")
    chars = []
    for _ in range(13):
        chars.append(UID_ALPHABET[n % 36])
        n //= 36
    return "uid://" + "".join(reversed(chars))


def _find_godot_root(path: Path) -> Path | None:
    cur = path.resolve().parent
    for candidate in (cur, *cur.parents):
        if (candidate / "project.godot").is_file():
            return candidate
    return None


def write_normal_import(png_path: Path, project_root: Path, fix_alpha_border: bool = False) -> Path | None:
    try:
        rel_posix = png_path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return None
    res_path = f"res://{rel_posix}"
    md5_hex = hashlib.md5(res_path.encode("utf-8")).hexdigest()
    ctex = f"res://.godot/imported/{png_path.name}-{md5_hex}.ctex"
    imp = png_path.with_name(png_path.name + ".import")
    existing = re.search(r'^uid="([^"]+)"', imp.read_text("utf-8"), re.M) if imp.exists() else None
    uid = existing[1] if existing else make_godot_uid(res_path)
    content = f"""[remap]

importer="texture"
type="CompressedTexture2D"
uid="{uid}"
path="{ctex}"
metadata={{
"vram_texture": false
}}

[deps]

source_file="{res_path}"
dest_files=["{ctex}"]

[params]

compress/mode=0
compress/high_quality=false
compress/lossy_quality=0.7
compress/uastc_level=0
compress/rdo_quality_loss=0.0
compress/hdr_compression=1
compress/normal_map=0
compress/channel_pack=0
mipmaps/generate=false
mipmaps/limit=-1
roughness/mode=0
roughness/src_normal=""
process/channel_remap/red=0
process/channel_remap/green=1
process/channel_remap/blue=2
process/channel_remap/alpha=3
process/fix_alpha_border={str(fix_alpha_border).lower()}
process/premult_alpha=false
process/normal_map_invert_y=false
process/hdr_as_srgb=false
process/hdr_clamp_exposure=false
process/size_limit=0
detect_3d/compress_to=0
"""
    imp_path = png_path.with_name(png_path.name + ".import")
    imp_path.write_text(content, encoding="utf-8", newline="\n")
    return imp_path


def _dilate_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    return edt_2d(~mask) <= float(radius)


def _compute_torso_core(fg: np.ndarray, dist_bg: np.ndarray, core_min_dist: float = 5.5, expand_px: int = 5) -> np.ndarray:
    core = fg & (dist_bg >= core_min_dist)
    return fg & _dilate_mask(core, expand_px)


def _classify_colors(src_cell: np.ndarray) -> dict[str, np.ndarray]:
    rgb = src_cell[:, :, :3].astype(np.float32) / 255.0
    r_c, g_c, b_c = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
    max_c = np.maximum(np.maximum(r_c, g_c), b_c)
    min_c = np.minimum(np.minimum(r_c, g_c), b_c)
    sat = (max_c - min_c) / (max_c + 1e-4)
    is_skin = (
        (r_c > 0.44)
        & (g_c > 0.22)
        & (b_c > 0.16)
        & (b_c < 0.85)
        & ((r_c - b_c) > 0.08)
        & ((r_c - g_c) > 0.04)
        & ((g_c - b_c) < (r_c - g_c) * 0.65)
    )
    is_brass_color = (
        (~is_skin)
        & (r_c > 0.42)
        & (g_c > 0.28)
        & (b_c < 0.36)
        & (r_c > b_c * 1.45)
        & (sat > 0.32)
        & ((g_c - b_c) >= (r_c - g_c) * 0.65)
    )
    is_steel_color = (~is_skin) & (lum > 0.52) & (sat < 0.16) & (b_c >= r_c - 0.03)
    return {
        "lum": lum,
        "sat": sat,
        "is_skin": is_skin,
        "is_brass_color": is_brass_color,
        "is_steel_color": is_steel_color,
    }


def _keep_small_components(mask: np.ndarray, max_area: int) -> np.ndarray:
    h, w = mask.shape
    vis = np.zeros((h, w), dtype=bool)
    keep = np.zeros((h, w), dtype=bool)
    ys, xs = np.where(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if vis[sy, sx]:
            continue
        vis[sy, sx] = True
        q = deque([(sy, sx)])
        comp = [(sy, sx)]
        while q:
            cy, cx = q.popleft()
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx))
                        comp.append((ny, nx))
        if len(comp) <= max_area:
            for py, px in comp:
                keep[py, px] = True
    return keep


def _apply_cell_cloth_protection(
    src_cell: np.ndarray,
    norm_cell: np.ndarray,
    *,
    protect_brass: bool,
    protect_steel: bool,
    small_accent_max_px: int = 24,
    cloth_spec_cap: int = 1,
    restore_protruding_weapon_spec: bool = True,
) -> np.ndarray:
    fg = norm_cell[:, :, 3] >= 128
    if not np.any(fg) or (not protect_brass and not protect_steel and not restore_protruding_weapon_spec):
        return norm_cell

    out = norm_cell.copy()
    pa = out[:, :, 3].astype(np.int16)
    rim_q = (pa - 128) >> 3
    spec_q = (pa - 128) & 7

    cls = _classify_colors(src_cell)
    dist_bg = edt_2d(fg)
    is_dark_outline = (dist_bg <= 1.35) & (cls["lum"] < 0.18)
    torso_core = _compute_torso_core(fg, dist_bg, core_min_dist=5.5, expand_px=4)
    protruding = fg & (~torso_core) & (~is_dark_outline)
    non_outline_fg = fg & (~is_dark_outline)

    new_spec = spec_q.copy()

    if protect_brass:
        raw_brass_hi = non_outline_fg & (spec_q >= 4) & cls["is_brass_color"]
        broad_yellow = _dilate_mask(
            non_outline_fg & cls["is_brass_color"] & (~_keep_small_components(non_outline_fg & cls["is_brass_color"], 40)),
            2,
        )
        small_brass_clasp = _keep_small_components(raw_brass_hi & (~broad_yellow), small_accent_max_px)
        new_spec = np.where(raw_brass_hi & (~protruding) & (~small_brass_clasp), np.minimum(new_spec, cloth_spec_cap), new_spec)
        if restore_protruding_weapon_spec:
            finial_brass = protruding & (
                cls["is_brass_color"]
                | ((~cls["is_skin"]) & (cls["lum"] > 0.56) & (src_cell[:, :, 0] > src_cell[:, :, 2] + 28))
            )
            new_spec = np.where(finial_brass, np.maximum(new_spec, 5), new_spec)

    if protect_steel:
        raw_steel_hi = non_outline_fg & (spec_q >= 4) & cls["is_steel_color"]
        broad_white = _dilate_mask(
            non_outline_fg & cls["is_steel_color"] & (~_keep_small_components(non_outline_fg & cls["is_steel_color"], 45)),
            2,
        )
        small_steel_accent = _keep_small_components(raw_steel_hi & (~broad_white) & (~torso_core), small_accent_max_px)
        new_spec = np.where(raw_steel_hi & (~protruding) & (~small_steel_accent), np.minimum(new_spec, cloth_spec_cap), new_spec)

    if restore_protruding_weapon_spec:
        ys_fg = np.where(fg)[0]
        y_top, y_bot = int(ys_fg.min()), int(ys_fg.max())
        body_h = max(12.0, float(y_bot - y_top))
        vy = (np.arange(src_cell.shape[0], dtype=np.float32)[:, None] - y_top) / body_h
        rgb_f = src_cell[:, :, :3].astype(np.float32) / 255.0
        not_jade = (rgb_f[:, :, 1] - np.maximum(rgb_f[:, :, 0], rgb_f[:, :, 2])) < 0.035
        blade_steel = protruding & cls["is_steel_color"] & not_jade & (vy < 0.90) & (cls["sat"] < 0.14)
        new_spec = np.where(blade_steel, np.maximum(new_spec, 6), new_spec)

    out[:, :, 3] = np.where(fg, 128 + (rim_q << 3) + np.clip(new_spec, 0, 7), 0).astype(np.uint8)
    return out


def align_2x2_normal_cell(src_cell: np.ndarray, norm_cell: np.ndarray) -> np.ndarray:
    """Detect strict 2x2 pixel-doubled art across 4 phases and average/renormalize normals per 2x2 block."""
    h, w = src_cell.shape[:2]
    for y in range(2):
        for x in range(2):
            pad = ((y, (h + y) % 2), (x, (w + x) % 2), (0, 0))
            src = np.pad(src_cell, pad)
            if not np.array_equal(src, src[::2, ::2].repeat(2, 0).repeat(2, 1)):
                continue
            tiles = np.pad(norm_cell, pad).reshape(len(src) // 2, 2, src.shape[1] // 2, 2, 4)
            v = tiles[..., :3].mean((1, 3)) / 127.5 - 1.0
            v /= np.maximum(1e-8, np.linalg.norm(v, axis=-1, keepdims=True))
            a = tiles[..., 3]
            packed = np.rint((a >> 3).mean((1, 3))) * 8 + np.rint((a & 7).mean((1, 3)))
            avg = np.dstack((np.rint((v + 1.0) * 127.5), packed)).astype("uint8")
            out = avg.repeat(2, 0).repeat(2, 1)[y : y + h, x : x + w].copy()
            out[src_cell[..., 3] < 128] = (128, 128, 255, 0)
            return out
    return norm_cell.copy()


def weapon_exempt_mask(src: np.ndarray, norm: np.ndarray, weapon_mask=None) -> np.ndarray:
    """Protect true weapon blades and adjacent narrow tips from shoe-sole and edge-fleck suppression."""
    fg = src[..., 3] >= 128
    if weapon_mask is not None:
        if weapon_mask.shape != fg.shape:
            raise ValueError("unaligned weapon mask")
        return fg & weapon_mask.astype(bool)
    keep = np.zeros_like(fg)
    if not fg.any():
        return keep
    ys, xs = np.where(fg)
    vy = (np.arange(len(fg)) - ys.min()) / max(1, int(np.ptp(ys)))
    left, right = np.percentile(xs, [10, 90])
    a = norm[..., 3]
    n, ids, stats, centers = cv2.connectedComponentsWithStats(((a & 7) >= 3).astype("uint8"))
    outside = (centers[:, 0] < left) | (centers[:, 0] > right)
    top = vy[stats[:, cv2.CC_STAT_TOP].clip(0, len(vy) - 1)]
    main = (stats[:, 4] >= 4) & ((top < 0.85) | outside)
    main[0] = False
    keep = main[ids]
    near = cv2.dilate(keep.astype("uint8"), np.ones((5, 5), "uint8"))
    tip = outside & (top > 0.25) & (stats[:, 4] <= 3)
    touching = np.zeros(n, bool)
    touching[ids[near != 0]] = True
    touching[0] = False
    return keep | (tip & touching)[ids]


def bake_character_normal_v2(
    src_cell: np.ndarray,
    raw: np.ndarray | None = None,
    *,
    weapon_mask=None,
    align_2x2: str = "auto",
    protect_brass: bool = True,
    protect_steel: bool = True,
    **options,
) -> np.ndarray:
    """Unified V2 character normal baker for a single sprite cell."""
    src = src_cell.copy()
    fg = src[..., 3] >= 128
    src[~fg] = 0
    src[fg, 3] = 255
    if raw is None:
        raw = bake_cell_normal(src, distance=edt_2d)
    norm = _apply_cell_cloth_protection(
        src,
        raw,
        protect_brass=protect_brass,
        protect_steel=protect_steel,
        **options,
    )
    if align_2x2 == "auto":
        norm = align_2x2_normal_cell(src, norm)
    elif align_2x2 != "off":
        raise ValueError(align_2x2)
    keep = weapon_exempt_mask(src, norm, weapon_mask)
    if fg.any():
        ys, xs = np.where(fg)
        left, right = np.percentile(xs, [10, 90])
        a = norm[..., 3]
        n, ids, stats, centers = cv2.connectedComponentsWithStats(((a & 7) >= 3).astype("uint8"))
        foot = (
            (stats[:, 1] >= ys.min() + 0.86 * np.ptp(ys))
            & (centers[:, 0] >= left)
            & (centers[:, 0] <= right)
        )
        foot[0] = False
        colors = _classify_colors(src)
        sole = foot[ids] & ~keep & (colors["sat"] < 0.16) & (colors["lum"] > 0.52)
        a[sole] = (a[sole] & 248) | 1
    norm = strip_isolated_edge_metal_spec(norm, fg, protect_mask=keep)
    norm[~fg] = (128, 128, 255, 0)
    if not np.array_equal(fg, norm[..., 3] >= 128):
        raise AssertionError("alpha_mismatch")
    return norm


def compute_stats(src_arr: np.ndarray, norm_arr: np.ndarray) -> dict[str, Any]:
    fg = src_arr[:, :, 3] >= 128
    fg_n = int(fg.sum())
    na = norm_arr[:, :, 3].astype(np.int16)
    rim_q = np.where(fg, (na - 128) >> 3, 0)
    spec_q = np.where(fg, (na - 128) & 7, 0)
    cls = _classify_colors(src_arr)
    hi_spec = fg & (spec_q >= 4)
    hi_brass = hi_spec & (cls["sat"] > 0.25)
    hi_steel = hi_spec & (cls["sat"] <= 0.25)
    rim_nz = fg & (rim_q > 0)
    nz_vals = (norm_arr[fg, 2].astype(np.float32) / 255.0) * 2.0 - 1.0
    nx_vals = (norm_arr[fg, 0].astype(np.float32) / 255.0) * 2.0 - 1.0
    ny_vals = (norm_arr[fg, 1].astype(np.float32) / 255.0) * 2.0 - 1.0
    lens = np.sqrt(nx_vals * nx_vals + ny_vals * ny_vals + nz_vals * nz_vals)
    return {
        "fg_px": fg_n,
        "spec_hi_px": int(hi_spec.sum()),
        "spec_hi_pct": round(100.0 * float(hi_spec.sum()) / max(1, fg_n), 2),
        "spec_brass_pct": round(100.0 * float(hi_brass.sum()) / max(1, fg_n), 2),
        "spec_steel_pct": round(100.0 * float(hi_steel.sum()) / max(1, fg_n), 2),
        "rim_nz_px": int(rim_nz.sum()),
        "rim_nz_pct": round(100.0 * float(rim_nz.sum()) / max(1, fg_n), 2),
        "rim_nz_mean": round(float(rim_q[rim_nz].mean()), 2) if rim_nz.any() else 0.0,
        "nz_min": round(float(nz_vals.min()), 4) if nz_vals.size else 0.0,
        "norm_len_min": round(float(lens.min()), 4) if lens.size else 0.0,
        "norm_len_max": round(float(lens.max()), 4) if lens.size else 0.0,
    }


def verify_normal_contract(src_arr: np.ndarray, norm_arr: np.ndarray, out_path: Path) -> None:
    if src_arr.shape != norm_arr.shape:
        raise AssertionError(f"{out_path.name}: shape mismatch {norm_arr.shape} != {src_arr.shape}")
    with open(out_path, "rb") as f:
        if f.read(8) != PNG_SIG:
            raise AssertionError(f"{out_path.name}: invalid PNG magic signature")
    reloaded = np.array(Image.open(out_path), dtype=np.uint8)
    if reloaded.ndim != 3 or reloaded.shape[2] != 4:
        raise AssertionError(f"{out_path.name}: expected RGBA, got {reloaded.shape}")
    if not np.array_equal(reloaded, norm_arr):
        raise AssertionError(f"{out_path.name}: saved PNG differs from in-memory array")

    albedo_fg = src_arr[:, :, 3] >= 128
    normal_fg = reloaded[:, :, 3] >= 128
    mismatch = int(np.sum(albedo_fg != normal_fg))
    if mismatch != 0:
        raise AssertionError(f"{out_path.name}: alpha mismatch={mismatch}")

    bg = ~albedo_fg
    if np.any(bg):
        bg_px = reloaded[bg]
        expected_bg = np.array([128, 128, 255, 0], dtype=np.uint8)
        if not np.all(bg_px == expected_bg):
            bad = int(np.sum(np.any(bg_px != expected_bg, axis=1)))
            raise AssertionError(f"{out_path.name}: {bad} background pixels != (128,128,255,0)")

    if not albedo_fg.any():
        return
    fg_a = reloaded[albedo_fg, 3].astype(np.int16)
    rim_q = (fg_a - 128) >> 3
    spec_q = (fg_a - 128) & 7
    if int(fg_a.min()) < 128 or int(fg_a.max()) > 255:
        raise AssertionError(f"{out_path.name}: fg alpha out of [128,255]")
    if not np.all((128 + (rim_q << 3) + spec_q) == fg_a):
        raise AssertionError(f"{out_path.name}: packed alpha bit layout error")
    if int(rim_q.max()) > 15 or int(spec_q.max()) > 7:
        raise AssertionError(f"{out_path.name}: rim_q/spec_q range violation")

    nx = (reloaded[albedo_fg, 0].astype(np.float32) / 255.0) * 2.0 - 1.0
    ny = (reloaded[albedo_fg, 1].astype(np.float32) / 255.0) * 2.0 - 1.0
    nz = (reloaded[albedo_fg, 2].astype(np.float32) / 255.0) * 2.0 - 1.0
    if float(nz.min()) <= 0.0:
        raise AssertionError(f"{out_path.name}: non-positive nz min={float(nz.min())}")
    lens = np.sqrt(nx * nx + ny * ny + nz * nz)
    if float(lens.min()) < 0.96 or float(lens.max()) > 1.04:
        raise AssertionError(
            f"{out_path.name}: tangent normal length out of [0.96,1.04]: {float(lens.min()):.4f}..{float(lens.max()):.4f}"
        )


def bake_one_sheet(
    src_path: Path,
    *,
    out_path: Path | None = None,
    cell_size: int = 192,
    cell_w: int | None = None,
    cell_h: int | None = None,
    align_2x2: str = "auto",
    cloth_protect: str = "auto",
    auto_threshold_pct: float = 6.0,
    small_accent_max_px: int = 24,
    cloth_spec_cap: int = 1,
    write_imports: bool = False,
    godot_project_root: Path | None = None,
) -> dict[str, Any]:
    im = Image.open(src_path)
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    src_arr = np.array(im, dtype=np.uint8)
    h, w, _ = src_arr.shape
    cw = cell_w if cell_w is not None else cell_size
    ch = cell_h if cell_h is not None else cell_size
    if min(cw, ch) <= 0 or w % cw or h % ch:
        raise ValueError(f"Invalid grid {cw}x{ch} for {src_path} ({w}x{h})")
    src_arr[src_arr[..., 3] < 128] = 0
    src_arr[..., 3] = np.where(src_arr[..., 3] >= 128, 255, 0)
    cols, rows = w // cw, h // ch
    raw_out = np.zeros_like(src_arr)
    for r in range(rows):
        for c in range(cols):
            ys = slice(r * ch, (r + 1) * ch)
            xs = slice(c * cw, (c + 1) * cw)
            raw_out[ys, xs] = bake_cell_normal(src_arr[ys, xs], distance=edt_2d)

    raw_stats = compute_stats(src_arr, raw_out)
    protect_brass = cloth_protect in ("brass", "both") or (
        cloth_protect == "auto" and raw_stats["spec_brass_pct"] > auto_threshold_pct
    )
    protect_steel = cloth_protect in ("steel", "both") or (
        cloth_protect == "auto" and raw_stats["spec_steel_pct"] > auto_threshold_pct
    )

    final_out = np.zeros_like(src_arr)
    for r in range(rows):
        for c in range(cols):
            ys = slice(r * ch, (r + 1) * ch)
            xs = slice(c * cw, (c + 1) * cw)
            final_out[ys, xs] = bake_character_normal_v2(
                src_arr[ys, xs],
                raw_out[ys, xs],
                align_2x2=align_2x2,
                protect_brass=protect_brass,
                protect_steel=protect_steel,
                small_accent_max_px=small_accent_max_px,
                cloth_spec_cap=cloth_spec_cap,
                restore_protruding_weapon_spec=(cloth_protect != "none"),
            )

    dst_path = out_path if out_path is not None else src_path.with_name(f"{src_path.stem}_normal.png")
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final_out, mode="RGBA").save(dst_path, optimize=True)
    verify_normal_contract(src_arr, final_out, dst_path)

    imp_path = None
    if write_imports:
        groot = godot_project_root or _find_godot_root(dst_path)
        if groot is not None:
            imp_path = write_normal_import(dst_path, groot)
    final_stats = compute_stats(src_arr, final_out)
    return {
        "src": str(src_path),
        "normal": str(dst_path),
        "import_file": str(imp_path) if imp_path else "",
        "size": [w, h],
        "grid": [cols, rows],
        "bytes": dst_path.stat().st_size,
        "protect_applied": {"brass": protect_brass, "steel": protect_steel},
        "raw": raw_stats,
        "final": final_stats,
    }


def _load_font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _render_cell_channel(src_cell: np.ndarray, norm_cell: np.ndarray, mode: str) -> Image.Image:
    h, w, _ = src_cell.shape
    fg = norm_cell[:, :, 3] >= 128
    pa = norm_cell[:, :, 3].astype(np.int16)
    rim_q = np.where(fg, (pa - 128) >> 3, 0).astype(np.float32) / 15.0
    spec_q = np.where(fg, (pa - 128) & 7, 0)
    bg = np.full((h, w, 3), (32, 36, 42), dtype=np.uint8)
    if mode == "albedo":
        bg[fg] = src_cell[fg, :3]
    elif mode == "normal_rgb":
        bg = np.full((h, w, 3), (48, 48, 72), dtype=np.uint8)
        bg[fg] = norm_cell[fg, :3]
    elif mode == "rim":
        lum = (0.299 * src_cell[:, :, 0] + 0.587 * src_cell[:, :, 1] + 0.114 * src_cell[:, :, 2]) * 0.25
        for ch in range(3):
            bg[fg, ch] = lum[fg].astype(np.uint8)
        bg[fg, 0] = np.clip(bg[fg, 0] + rim_q[fg] * 255.0, 0, 255).astype(np.uint8)
        bg[fg, 1] = np.clip(bg[fg, 1] + rim_q[fg] * 185.0, 0, 255).astype(np.uint8)
        bg[fg, 2] = np.clip(bg[fg, 2] + (rim_q[fg] ** 2) * 80.0, 0, 255).astype(np.uint8)
    elif mode in ("spec_raw", "spec_final"):
        lum = (0.299 * src_cell[:, :, 0] + 0.587 * src_cell[:, :, 1] + 0.114 * src_cell[:, :, 2]) * 0.42
        bg[fg, 0] = np.clip(lum[fg] * 0.85, 0, 255).astype(np.uint8)
        bg[fg, 1] = np.clip(lum[fg] * 0.92, 0, 255).astype(np.uint8)
        bg[fg, 2] = np.clip(lum[fg] * 1.05, 0, 255).astype(np.uint8)
        cls = _classify_colors(src_cell)
        hi_brass = fg & (spec_q >= 4) & (cls["sat"] > 0.25)
        hi_steel = fg & (spec_q >= 4) & (cls["sat"] <= 0.25)
        bg[hi_brass] = (255, 196, 36)
        bg[hi_steel] = (64, 244, 255)
    return Image.fromarray(bg, mode="RGB")


def build_qa_preview(
    entries: Sequence[tuple[str, Path, Sequence[int], dict[str, Any]]],
    out_path: Path,
    cell_size: int = 192,
) -> None:
    """Render a 5-row diagnostic board: Albedo / Normal RGB / Raw spec_q / Final spec_q / rim_q heatmap."""
    tile = 112
    pad = 4
    label_w = 186
    block_hdr = 30
    top_h = 46
    row_specs = [
        ("Albedo", "albedo"),
        ("Normal RGB", "normal_rgb"),
        ("Raw spec_q (pre)", "spec_raw"),
        ("Final spec_q (post)", "spec_final"),
        ("Rim band rim_q", "rim"),
    ]
    max_cols = max(len(idxs) for _, _, idxs, _ in entries)
    total_w = label_w + max_cols * (tile + pad) + pad * 2
    block_h = block_hdr + len(row_specs) * (tile + pad) + 10
    total_h = top_h + len(entries) * block_h + 32

    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 26))
    dr = ImageDraw.Draw(canvas)
    ft_title = _load_font(16)
    ft_hdr = _load_font(12)
    ft_lbl = _load_font(12)
    dr.rectangle([0, 0, total_w, top_h - 1], fill=(22, 29, 34))
    dr.line([(0, top_h - 1), (total_w, top_h - 1)], fill=(196, 162, 101), width=2)
    dr.text(
        (14, 14),
        "V2 Per-Cell Soft Normal QA Board (Gold=Brass Spec | Cyan=Steel Blade | Slate=Cloth spec_q=1)",
        font=ft_title,
        fill=(246, 236, 208),
    )

    y_cur = top_h + 6
    for title, src_path, indices, info in entries:
        nrm_path = Path(info["normal"])
        src_arr = np.array(Image.open(src_path).convert("RGBA"), dtype=np.uint8)
        nrm_arr = np.array(Image.open(nrm_path).convert("RGBA"), dtype=np.uint8)
        grid_cols, grid_rows = info["grid"]
        cw, ch = src_arr.shape[1] // grid_cols, src_arr.shape[0] // grid_rows
        dr.rectangle([pad, y_cur, total_w - pad, y_cur + block_hdr - 2], fill=(30, 38, 44))
        raw_s = info["raw"]
        fin_s = info["final"]
        prot = info["protect_applied"]
        prot_tag = "+".join(k for k, v in prot.items() if v) or "blade_only"
        hdr_txt = (
            f"{title} | raw spec>=4: {raw_s['spec_hi_pct']:.2f}% (B={raw_s['spec_brass_pct']:.2f}%/S={raw_s['spec_steel_pct']:.2f}%)"
            f" -> final: {fin_s['spec_hi_pct']:.2f}% (B={fin_s['spec_brass_pct']:.2f}%/S={fin_s['spec_steel_pct']:.2f}%)"
            f" | rim>0: {fin_s['rim_nz_pct']:.2f}% (mean {fin_s['rim_nz_mean']:.2f}) | clamp:{prot_tag}"
        )
        dr.text((12, y_cur + 7), hdr_txt, font=ft_hdr, fill=(238, 228, 198))
        y_row = y_cur + block_hdr

        raw_cache = {}
        for fi in indices:
            r, c = divmod(fi, grid_cols)
            sc = src_arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            raw_cache[fi] = bake_cell_normal(sc, distance=edt_2d)

        for r_lbl, r_mode in row_specs:
            dr.text((14, y_row + tile // 2 - 8), r_lbl, font=ft_lbl, fill=(204, 212, 218))
            for k, fi in enumerate(indices):
                r, c = divmod(fi, grid_cols)
                sc = src_arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
                nc = raw_cache[fi] if r_mode == "spec_raw" else nrm_arr[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
                crop_box = (24, 28, 168, 184) if (cw, ch) == (192, 192) else (0, 0, cw, ch)
                cell_img = _render_cell_channel(sc, nc, r_mode).crop(crop_box).resize((tile, tile), Image.Resampling.NEAREST)
                ox = label_w + k * (tile + pad)
                canvas.paste(cell_img, (ox, y_row))
            y_row += tile + pad
        y_cur += block_h

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print(f"QA_PREVIEW saved: {out_path} ({canvas.size[0]}x{canvas.size[1]}, {out_path.stat().st_size} B)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bake per-cell V2 soft volumetric normal maps for HD-2D sprite sheets.")
    parser.add_argument("sheets", nargs="+", help="One or more RGBA sprite sheet PNG paths.")
    parser.add_argument("--out", type=Path, default=None, help="Optional explicit output path (only when passing 1 sheet).")
    parser.add_argument("--cell-size", type=int, default=192)
    parser.add_argument("--cell-w", type=int, default=None)
    parser.add_argument("--cell-h", type=int, default=None)
    parser.add_argument("--align-2x2", choices=("auto", "off"), default="auto")
    parser.add_argument("--cloth-protect", choices=("auto", "none", "brass", "steel", "both"), default="auto")
    parser.add_argument("--auto-threshold-pct", type=float, default=6.0)
    parser.add_argument("--small-accent-max-px", type=int, default=24)
    parser.add_argument("--cloth-spec-cap", type=int, default=1)
    parser.add_argument("--write-godot-import", action="store_true", help="Write companion Godot 4 lossless .png.import files.")
    parser.add_argument("--godot-project-root", type=Path, default=None, help="Godot project root for res:// paths.")
    parser.add_argument("--qa-preview", type=str, default="", help="Optional output PNG path for visual QA sheet.")
    parser.add_argument("--report-json", type=str, default="", help="Optional output JSON summary path.")
    parsed = parser.parse_args(argv)

    if parsed.out is not None and len(parsed.sheets) != 1:
        print("ERROR: --out can only be used with a single input sheet.", file=sys.stderr)
        return 2

    results: list[dict[str, Any]] = []
    qa_entries: list[tuple[str, Path, Sequence[int], dict[str, Any]]] = []

    for rp in parsed.sheets:
        p = Path(rp)
        if not p.is_file():
            print(f"ERROR: missing sheet {p}", file=sys.stderr)
            return 2
        info = bake_one_sheet(
            p,
            out_path=parsed.out,
            cell_size=parsed.cell_size,
            cell_w=parsed.cell_w,
            cell_h=parsed.cell_h,
            align_2x2=parsed.align_2x2,
            cloth_protect=parsed.cloth_protect,
            auto_threshold_pct=parsed.auto_threshold_pct,
            small_accent_max_px=parsed.small_accent_max_px,
            cloth_spec_cap=parsed.cloth_spec_cap,
            write_imports=parsed.write_godot_import,
            godot_project_root=parsed.godot_project_root,
        )
        results.append(info)
        r_s, f_s = info["raw"], info["final"]
        print(
            f"PASS {p.name} -> {Path(info['normal']).name} ({info['size'][0]}x{info['size'][1]}, {info['bytes']} B, "
            f"protect={info['protect_applied']}) | "
            f"spec>=4: {r_s['spec_hi_pct']:.2f}% (B={r_s['spec_brass_pct']:.2f}%/S={r_s['spec_steel_pct']:.2f}%) -> "
            f"{f_s['spec_hi_pct']:.2f}% (B={f_s['spec_brass_pct']:.2f}%/S={f_s['spec_steel_pct']:.2f}%) | "
            f"rim>0: {f_s['rim_nz_pct']:.2f}% (mean={f_s['rim_nz_mean']:.2f}) | "
            f"nz_min={f_s['nz_min']} len={f_s['norm_len_min']}..{f_s['norm_len_max']}"
        )
        total_cells = info["grid"][0] * info["grid"][1]
        if total_cells <= 8:
            qa_entries.append((p.stem, p, list(range(total_cells)), info))
        else:
            step = max(1, total_cells // 8)
            qa_entries.append((p.stem, p, list(range(0, total_cells, step))[:8], info))

    if parsed.qa_preview and qa_entries:
        build_qa_preview(qa_entries, Path(parsed.qa_preview), cell_size=parsed.cell_size)

    if parsed.report_json:
        rp_out = Path(parsed.report_json)
        rp_out.parent.mkdir(parents=True, exist_ok=True)
        rp_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
