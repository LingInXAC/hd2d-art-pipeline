#!/usr/bin/env python3
"""Deterministic modular character depth & material mask (`_mat_mask.png`) baker (zero cloud cost).

Converts whole-body sprite sheets into lossless RGBA8 or 2-channel LA8 `*_mat_mask.png` textures:

RGBA8 channel contract:
  - R = mat_id * 32:
      0 = fixed_exempt (face, skin, hands, hair, eyes, dark ink outlines, blades/weapons)
      1 (32) = main_cloth
      2 (64) = sub_cloth / trim
      3 (96) = belt
      4 (128) = leather
      5 (160) = metal
  - G = depth_slot * 20:
      0 = transparent
      body_slot (default 7 -> G=140) = whole-body torso/limbs/head
      ponytail_slot (default 10 -> G=200) = upper dark hair/ponytail zone so back-slung
          polearms (slot=9 -> G=180) sit over the back while a high ponytail drapes over the shaft.
      front_hand_slot (slot=12 -> G=240, via `--front-hand-mask`) = foreground hand/fingers
          wrapping in front of held weapon layer (slot=11 -> G=220).
  - B = tone (0..255): piecewise-linear cloth luminance remapping onto a 5-stop ramp.
  - A = 255 where `albedo.a >= 128`, else 0.

Pure depth mode (`--depth-only`) & P4 LA8 contract (`--la8`):
  - `--depth-only` skips cloth LUT material channels and writes pure depth slots.
  - `--la8` (requires `--depth-only`) writes a 2-channel lossless `LA` PNG (`L=depth_slot*20`, `A in {0, 255}`),
    halving VRAM. Note: GPUs/Godot expand 2-channel LA8 to `(L, L, L, A)` so `msk.r == L`;
    therefore LA8 is ONLY legal when palette LUT recoloring is disabled (`palette_enabled=false`).
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAT_ID_STEP = 32
DEPTH_SLOT_STEP = 20

DEFAULT_BODY_SLOT = 7
DEFAULT_PONYTAIL_SLOT = 10
DEFAULT_FRONT_HAND_SLOT = 12
DEFAULT_CELL_SIZE = 192
DEFAULT_HAIR_GUARD_Y = 116
DEFAULT_INK_LIN_LUM_MAX = 0.022

TONE_ANCHOR_TARGETS = (48.0, 102.0, 166.0, 224.0)
TONE_ANCHOR_PERCENTILES = (2.0, 15.0, 50.0, 98.0)


def _srgb_u8_to_linear_lum(rgb_u8: np.ndarray) -> np.ndarray:
    c = rgb_u8.astype(np.float32) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))
    return 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]


def _srgb_u8_to_luma255(rgb_u8: np.ndarray) -> np.ndarray:
    rgb_f = rgb_u8.astype(np.float32)
    return 0.2126 * rgb_f[:, :, 0] + 0.7152 * rgb_f[:, :, 1] + 0.0722 * rgb_f[:, :, 2]


def _rgb_to_hsv_deg(rgb_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = rgb_u8.astype(np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    hue = np.zeros_like(cmax)
    nz = delta > 1e-5
    r_dom = nz & (cmax == r)
    g_dom = nz & (cmax == g) & (~r_dom)
    b_dom = nz & (~r_dom) & (~g_dom)

    hue[r_dom] = 60.0 * (((g[r_dom] - b[r_dom]) / delta[r_dom]) % 6.0)
    hue[g_dom] = 60.0 * (((b[g_dom] - r[g_dom]) / delta[g_dom]) + 2.0)
    hue[b_dom] = 60.0 * (((r[b_dom] - g[b_dom]) / delta[b_dom]) + 4.0)

    sat = np.where(cmax > 1e-5, delta / np.maximum(cmax, 1e-5), 0.0)
    return hue, sat, cmax


def _detect_chroma_id_mat_ids(
    albedo_rgba: np.ndarray,
    fg: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    hair_guard_y: int = 68,
) -> np.ndarray:
    """Recover mat_id (1=cobalt blue ~215 deg, 2=orchid purple ~296 deg) from Chroma-ID art."""
    h, w = albedo_rgba.shape[:2]
    hue, sat, val = _rgb_to_hsv_deg(albedo_rgba[:, :, :3])
    mat_id = np.zeros((h, w), dtype=np.uint8)

    local_y = (np.arange(h) % max(1, cell_size))[:, None]
    not_hair_guard = (local_y >= hair_guard_y) | (sat >= 0.42)

    valid = fg & not_hair_guard & (sat >= 0.24) & (val >= 0.16)
    is_main = valid & (hue >= 188.0) & (hue <= 252.0)
    is_sub = valid & (hue >= 258.0) & (hue <= 338.0)

    mat_id[is_main] = 1
    mat_id[is_sub] = 2
    return mat_id


def _detect_cloth_mask_mat_ids(
    cloth_mask_rgba: np.ndarray,
    fg: np.ndarray,
    threshold: int = 128,
) -> np.ndarray:
    """Map dual-channel `_cloth_mask.png` (R=main_cloth, G=sub_cloth) to mat_id {0, 1, 2}."""
    r = cloth_mask_rgba[:, :, 0].astype(np.int16)
    g = cloth_mask_rgba[:, :, 1].astype(np.int16)
    mat_id = np.zeros(fg.shape, dtype=np.uint8)

    has_r = fg & (r >= threshold)
    has_g = fg & (g >= threshold)

    mat_id[has_r & (~has_g | (r >= g))] = 1
    mat_id[has_g & (g > r)] = 2
    return mat_id


def compute_material_tone_anchors(
    albedo_rgba: np.ndarray,
    mat_ids: np.ndarray,
    fg: np.ndarray,
) -> Dict[int, Tuple[float, float, float, float]]:
    """Compute per-material (p02, p15, p50, p98) luminance anchors in 0..255."""
    luma = _srgb_u8_to_luma255(albedo_rgba[:, :, :3])
    anchors: Dict[int, Tuple[float, float, float, float]] = {}
    for mid in (1, 2, 3, 4, 5):
        sel = fg & (mat_ids == mid)
        if int(sel.sum()) < 16:
            continue
        vals = luma[sel]
        qs = [float(x) for x in np.percentile(vals, TONE_ANCHOR_PERCENTILES)]
        p02 = max(8.0, min(qs[0], 210.0))
        p15 = max(p02 + 8.0, min(qs[1], 226.0))
        p50 = max(p15 + 8.0, min(qs[2], 240.0))
        p98 = max(p50 + 6.0, min(qs[3], 252.0))
        anchors[mid] = (p02, p15, p50, p98)
    return anchors


def _remap_luma_to_tone_u8(
    luma: np.ndarray,
    anchors: Tuple[float, float, float, float],
) -> np.ndarray:
    p02, p15, p50, p98 = anchors
    xp = np.array([0.0, p02, p15, p50, p98, 255.0], dtype=np.float32)
    fp = np.array([0.0, *TONE_ANCHOR_TARGETS, 255.0], dtype=np.float32)
    mapped = np.interp(luma, xp, fp)
    return np.clip(np.rint(mapped), 0.0, 255.0).astype(np.uint8)


def _detect_upper_ponytail_mask(
    albedo_rgba: np.ndarray,
    mat_ids: np.ndarray,
    fg: np.ndarray,
    cell_size: int = DEFAULT_CELL_SIZE,
    hair_guard_y: int = DEFAULT_HAIR_GUARD_Y,
) -> np.ndarray:
    """Identify head-connected dark neutral hair/ponytail pixels per cell for high-ponytail slot."""
    h, w = albedo_rgba.shape[:2]
    rgb = albedo_rgba[:, :, :3].astype(np.int16)
    luma = _srgb_u8_to_luma255(albedo_rgba[:, :, :3])
    chroma = rgb.max(axis=2) - rgb.min(axis=2)
    cand_all = fg & (mat_ids == 0) & (luma < 72.0) & (chroma < 38)

    out = np.zeros((h, w), dtype=bool)
    cs = max(1, int(cell_size))
    rows = max(1, (h + cs - 1) // cs)
    cols = max(1, (w + cs - 1) // cs)

    for r in range(rows):
        y0 = r * cs
        y1 = min(h, y0 + cs)
        for c in range(cols):
            x0 = c * cs
            x1 = min(w, x0 + cs)
            cell_fg = fg[y0:y1, x0:x1]
            if not cell_fg.any():
                continue
            fys, _ = np.where(cell_fg)
            head_top = int(fys.min())
            ch = y1 - y0
            cw = x1 - x0
            seed_y_max = min(ch, head_top + 24)
            head_band = cell_fg[:seed_y_max, :]
            if not head_band.any():
                continue
            _, hxs = np.where(head_band)
            head_cx = float(np.median(hxs))

            max_pony_y = min(ch, min(hair_guard_y, head_top + 54))
            cell_cand = cand_all[y0:y1, x0:x1]
            visited = np.zeros((ch, cw), dtype=bool)
            q: deque[Tuple[int, int]] = deque()

            sy, sx = np.where(cell_cand[:seed_y_max, :])
            for py, px in zip(sy.tolist(), sx.tolist()):
                if abs(px - head_cx) <= 26.0:
                    visited[py, px] = True
                    q.append((py, px))

            while q:
                py, px = q.popleft()
                for dy in (-1, 0, 1):
                    ny = py + dy
                    if ny < 0 or ny >= max_pony_y:
                        continue
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        nx = px + dx
                        if nx < 0 or nx >= cw or visited[ny, nx]:
                            continue
                        if abs(nx - head_cx) > 26.0:
                            continue
                        if cell_cand[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))

            out[y0:y1, x0:x1] = visited
    return out


def save_true_lossless_png(arr: np.ndarray, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 3 and arr.shape[2] == 4:
        mode = "RGBA"
    elif arr.ndim == 3 and arr.shape[2] == 2:
        mode = "LA"
    else:
        raise ValueError(f"Unsupported PNG array shape for lossless save: {arr.shape}")
    img = Image.fromarray(arr.astype(np.uint8), mode=mode)
    img.save(out_path, format="PNG", compress_level=6)
    head = out_path.read_bytes()[:8]
    if head != PNG_SIGNATURE:
        raise RuntimeError(f"Output file is not a true lossless PNG: {out_path} (head={head!r})")
    return out_path


def _load_binary_mask_png(path: Path, expected_hw: Tuple[int, int]) -> np.ndarray:
    head = path.read_bytes()[:8]
    if head != PNG_SIGNATURE:
        raise ValueError(f"Front-hand mask is not a true lossless PNG (missing \\x89PNG header): {path}")
    with Image.open(path) as im:
        mode = im.mode
        if mode in ("1", "L"):
            arr = np.asarray(im.convert("L"), dtype=np.uint8)
            mask = arr >= 128
        elif mode == "LA":
            arr = np.asarray(im, dtype=np.uint8)
            if (arr[:, :, 1] < 128).any():
                mask = (arr[:, :, 1] >= 128) & (arr[:, :, 0] > 0)
            else:
                mask = arr[:, :, 0] >= 128
        elif mode == "RGB":
            arr = np.asarray(im, dtype=np.uint8)
            mask = arr.max(axis=2) >= 128
        else:
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8)
            if (arr[:, :, 3] < 128).any():
                mask = arr[:, :, 3] >= 128
            else:
                mask = arr[:, :, :3].max(axis=2) >= 128
    if mask.shape != expected_hw:
        raise ValueError(f"front_hand_mask size mismatch: {mask.shape} vs albedo {expected_hw}")
    return mask


def bake_mat_mask_from_arrays(
    albedo_rgba: np.ndarray,
    cloth_mask_rgba: Optional[np.ndarray] = None,
    *,
    chroma_id: bool = False,
    depth_only: bool = False,
    la8: bool = False,
    front_hand_mask: Optional[np.ndarray] = None,
    body_slot: int = DEFAULT_BODY_SLOT,
    ponytail_slot: int = DEFAULT_PONYTAIL_SLOT,
    front_hand_slot: int = DEFAULT_FRONT_HAND_SLOT,
    cell_size: int = DEFAULT_CELL_SIZE,
    hair_guard_y: int = DEFAULT_HAIR_GUARD_Y,
    ink_lin_lum_max: float = DEFAULT_INK_LIN_LUM_MAX,
    fixed_anchors: Optional[Dict[int, Tuple[float, float, float, float]]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Bake RGBA8 or LA8 `_mat_mask` array from a whole-body sprite sheet + optional masks."""
    if albedo_rgba.ndim != 3 or albedo_rgba.shape[2] != 4:
        raise ValueError(f"Expected HxWx4 RGBA albedo array, got shape={albedo_rgba.shape}")
    if la8 and not depth_only:
        raise ValueError(
            "la8=True requires depth_only=True (P4: GPU expands LA8 to (L,L,L,A) so msk.r == L, "
            "which is only legal when palette LUT recoloring is disabled)."
        )
    h, w = albedo_rgba.shape[:2]
    fg = albedo_rgba[:, :, 3] >= 128

    fh_bool: Optional[np.ndarray] = None
    if front_hand_mask is not None:
        if front_hand_mask.ndim == 2:
            if front_hand_mask.shape != (h, w):
                raise ValueError(f"front_hand_mask size mismatch: {front_hand_mask.shape} vs albedo {(h, w)}")
            fh_bool = front_hand_mask.astype(bool) if front_hand_mask.dtype == bool else (front_hand_mask >= 128)
        elif front_hand_mask.ndim == 3 and front_hand_mask.shape[:2] == (h, w):
            if front_hand_mask.shape[2] == 4 and (front_hand_mask[:, :, 3] < 128).any():
                fh_bool = front_hand_mask[:, :, 3] >= 128
            elif front_hand_mask.shape[2] == 2 and (front_hand_mask[:, :, 1] < 128).any():
                fh_bool = (front_hand_mask[:, :, 1] >= 128) & (front_hand_mask[:, :, 0] > 0)
            else:
                fh_bool = front_hand_mask[:, :, : min(3, front_hand_mask.shape[2])].max(axis=2) >= 128
        else:
            raise ValueError(f"Unsupported front_hand_mask shape: {front_hand_mask.shape} for albedo {(h, w)}")

    if depth_only:
        mat_ids = np.zeros((h, w), dtype=np.uint8)
        anchors: Dict[int, Tuple[float, float, float, float]] = {}
        tone = np.zeros((h, w), dtype=np.uint8)
    else:
        if cloth_mask_rgba is not None:
            if cloth_mask_rgba.shape[:2] != (h, w):
                raise ValueError(
                    f"cloth_mask size mismatch: {cloth_mask_rgba.shape[:2]} vs albedo {(h, w)}"
                )
            mat_ids = _detect_cloth_mask_mat_ids(cloth_mask_rgba, fg)
        elif chroma_id:
            mat_ids = _detect_chroma_id_mat_ids(albedo_rgba, fg, cell_size=cell_size)
        else:
            mat_ids = np.zeros((h, w), dtype=np.uint8)

        lin_lum = _srgb_u8_to_linear_lum(albedo_rgba[:, :, :3])
        ink_mask = fg & (lin_lum < ink_lin_lum_max)
        mat_ids[ink_mask] = 0
        if fh_bool is not None:
            mat_ids[fg & fh_bool] = 0

        anchors = dict(fixed_anchors) if fixed_anchors else compute_material_tone_anchors(albedo_rgba, mat_ids, fg)
        luma = _srgb_u8_to_luma255(albedo_rgba[:, :, :3])
        tone = np.zeros((h, w), dtype=np.uint8)
        tone[fg] = np.clip(np.rint(luma[fg]), 0.0, 255.0).astype(np.uint8)
        for mid, knot in anchors.items():
            sel = fg & (mat_ids == mid)
            if sel.any():
                tone[sel] = _remap_luma_to_tone_u8(luma[sel], knot)

    clamped_body_slot = max(1, min(12, int(body_slot)))
    slot_arr = np.zeros((h, w), dtype=np.uint8)
    slot_arr[fg] = clamped_body_slot
    ponytail_px = 0
    if ponytail_slot > clamped_body_slot:
        clamped_pony = min(12, int(ponytail_slot))
        pony_mask = _detect_upper_ponytail_mask(
            albedo_rgba, mat_ids, fg, cell_size=cell_size, hair_guard_y=hair_guard_y
        )
        slot_arr[pony_mask] = clamped_pony
        ponytail_px = int(pony_mask.sum())

    front_hand_px = 0
    clamped_fh_slot = max(1, min(12, int(front_hand_slot)))
    if fh_bool is not None:
        fh_active = fg & fh_bool
        slot_arr[fh_active] = clamped_fh_slot
        front_hand_px = int(fh_active.sum())

    depth_byte = (slot_arr.astype(np.uint16) * DEPTH_SLOT_STEP).clip(0, 255).astype(np.uint8)

    if la8:
        out = np.zeros((h, w, 2), dtype=np.uint8)
        out[fg, 0] = depth_byte[fg]
        out[fg, 1] = 255
        fmt_tag = "LA8"
    else:
        out = np.zeros((h, w, 4), dtype=np.uint8)
        out[fg, 0] = (mat_ids[fg].astype(np.uint16) * MAT_ID_STEP).clip(0, 255).astype(np.uint8)
        out[fg, 1] = depth_byte[fg]
        out[fg, 2] = tone[fg]
        out[fg, 3] = 255
        fmt_tag = "RGBA8"

    stats: Dict[str, object] = {
        "width": w,
        "height": h,
        "format": fmt_tag,
        "depth_only": bool(depth_only),
        "la8": bool(la8),
        "fg_px": int(fg.sum()),
        "mat0_exempt_px": int((fg & (mat_ids == 0)).sum()),
        "mat1_main_cloth_px": int((fg & (mat_ids == 1)).sum()),
        "mat2_sub_cloth_px": int((fg & (mat_ids == 2)).sum()),
        "body_slot": clamped_body_slot,
        "ponytail_slot": int(ponytail_slot) if ponytail_slot > clamped_body_slot else 0,
        "ponytail_px": ponytail_px,
        "front_hand_slot": clamped_fh_slot if fh_bool is not None else 0,
        "front_hand_px": front_hand_px,
        "anchors": {str(k): [round(v, 2) for v in vals] for k, vals in anchors.items()},
    }
    return out, stats


def _load_rgba_png(path: Path) -> np.ndarray:
    head = path.read_bytes()[:8]
    if head != PNG_SIGNATURE:
        raise ValueError(f"Input is not a true lossless PNG (missing \\x89PNG header): {path}")
    return np.array(Image.open(path).convert("RGBA"), dtype=np.uint8)


def bake_mat_mask_file(
    albedo_path: Path,
    out_path: Path,
    cloth_mask_path: Optional[Path] = None,
    *,
    chroma_id: bool = False,
    depth_only: bool = False,
    la8: bool = False,
    front_hand_mask_path: Optional[Path] = None,
    body_slot: int = DEFAULT_BODY_SLOT,
    ponytail_slot: int = DEFAULT_PONYTAIL_SLOT,
    front_hand_slot: int = DEFAULT_FRONT_HAND_SLOT,
    cell_size: int = DEFAULT_CELL_SIZE,
    hair_guard_y: int = DEFAULT_HAIR_GUARD_Y,
    fixed_anchors: Optional[Dict[int, Tuple[float, float, float, float]]] = None,
) -> Dict[str, object]:
    albedo_rgba = _load_rgba_png(albedo_path)
    cloth_rgba = (
        _load_rgba_png(cloth_mask_path)
        if (cloth_mask_path is not None and not depth_only)
        else None
    )
    fh_mask = (
        _load_binary_mask_png(front_hand_mask_path, albedo_rgba.shape[:2])
        if front_hand_mask_path is not None
        else None
    )
    mask_arr, stats = bake_mat_mask_from_arrays(
        albedo_rgba,
        cloth_rgba,
        chroma_id=chroma_id,
        depth_only=depth_only,
        la8=la8,
        front_hand_mask=fh_mask,
        body_slot=body_slot,
        ponytail_slot=ponytail_slot,
        front_hand_slot=front_hand_slot,
        cell_size=cell_size,
        hair_guard_y=hair_guard_y,
        fixed_anchors=fixed_anchors,
    )
    save_true_lossless_png(mask_arr, out_path)
    stats["albedo_path"] = albedo_path.as_posix()
    stats["out_path"] = out_path.as_posix()
    return stats


def bake_directory_bundle(
    src_dir: Path,
    out_dir: Path,
    *,
    depth_only: bool = False,
    la8: bool = False,
    body_slot: int = DEFAULT_BODY_SLOT,
    ponytail_slot: int = DEFAULT_PONYTAIL_SLOT,
    front_hand_slot: int = DEFAULT_FRONT_HAND_SLOT,
    cell_size: int = DEFAULT_CELL_SIZE,
    hair_guard_y: int = DEFAULT_HAIR_GUARD_Y,
) -> List[Dict[str, object]]:
    """Batch-bake all primary RGBA sprite PNGs in src_dir into out_dir/*_mat_mask.png."""
    if la8 and not depth_only:
        raise ValueError("la8=True requires depth_only=True (P4 contract).")
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_anchors: Optional[Dict[int, Tuple[float, float, float, float]]] = None
    if not depth_only:
        idle_alb_p = src_dir / "idle.png"
        idle_cm_p = src_dir / "idle_cloth_mask.png"
        if idle_alb_p.is_file() and idle_cm_p.is_file():
            idle_alb = _load_rgba_png(idle_alb_p)
            idle_cm = _load_rgba_png(idle_cm_p)
            idle_fg = idle_alb[:, :, 3] >= 128
            idle_mids = _detect_cloth_mask_mat_ids(idle_cm, idle_fg)
            idle_mids[idle_fg & (_srgb_u8_to_linear_lum(idle_alb[:, :, :3]) < DEFAULT_INK_LIN_LUM_MAX)] = 0
            shared_anchors = compute_material_tone_anchors(idle_alb, idle_mids, idle_fg)

    results: List[Dict[str, object]] = []
    for alb_p in sorted(src_dir.glob("*.png")):
        if alb_p.stem.endswith(("_normal", "_cloth_mask", "_mat_mask")):
            continue
        cm_p = src_dir / f"{alb_p.stem}_cloth_mask.png"
        out_p = out_dir / f"{alb_p.stem}_mat_mask.png"
        st = bake_mat_mask_file(
            alb_p,
            out_p,
            cm_p if (cm_p.is_file() and not depth_only) else None,
            depth_only=depth_only,
            la8=la8,
            body_slot=body_slot,
            ponytail_slot=ponytail_slot,
            front_hand_slot=front_hand_slot,
            cell_size=cell_size,
            hair_guard_y=hair_guard_y,
            fixed_anchors=shared_anchors,
        )
        results.append(st)
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Bake deterministic lossless RGBA8 or 2-channel LA8 `_mat_mask.png` for modular "
            "2D/HD-2D character compositors (LA8 requires --depth-only and palette_enabled=false)."
        )
    )
    p.add_argument("--albedo", type=Path, default=None, help="Single input whole-body RGBA PNG path.")
    p.add_argument("--cloth-mask", type=Path, default=None, help="Optional paired dual-channel `_cloth_mask.png`.")
    p.add_argument("--out", type=Path, default=None, help="Single output `_mat_mask.png` path.")
    p.add_argument("--chroma-id", action="store_true", help="Recover mat_id 1/2 from Chroma-ID colored albedo.")
    p.add_argument("--depth-only", action="store_true", help="Pure depth-slot mode (skips cloth LUT channels).")
    p.add_argument("--la8", action="store_true", help="Output 2-channel lossless LA8 PNG (requires --depth-only).")
    p.add_argument("--front-hand-mask", type=Path, default=None, help="Optional binary mask PNG written to slot 12 (G/L=240).")
    p.add_argument("--batch-dir", type=Path, default=None, help="Batch-bake all primary sprite PNGs in a directory.")
    p.add_argument("--out-dir", type=Path, default=None, help="Output directory for --batch-dir.")
    p.add_argument("--body-slot", type=int, default=DEFAULT_BODY_SLOT)
    p.add_argument("--ponytail-slot", type=int, default=DEFAULT_PONYTAIL_SLOT)
    p.add_argument("--cell-size", type=int, default=DEFAULT_CELL_SIZE)
    p.add_argument("--hair-guard-y", type=int, default=DEFAULT_HAIR_GUARD_Y)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.la8 and not args.depth_only:
        print("FAIL: --la8 requires --depth-only (P4 contract).", file=sys.stderr)
        return 2

    if args.batch_dir is not None:
        if args.out_dir is None:
            print("FAIL: --batch-dir requires --out-dir", file=sys.stderr)
            return 2
        results = bake_directory_bundle(
            args.batch_dir,
            args.out_dir,
            depth_only=args.depth_only,
            la8=args.la8,
            body_slot=args.body_slot,
            ponytail_slot=args.ponytail_slot,
            cell_size=args.cell_size,
            hair_guard_y=args.hair_guard_y,
        )
        if not results:
            print(f"FAIL: no PNG sheets found in {args.batch_dir}", file=sys.stderr)
            return 1
        print(f"BAKE_MAT_MASK_BATCH_PASS count={len(results)}")
        return 0

    if args.albedo is None or args.out is None:
        print("FAIL: specify either --batch-dir + --out-dir or both --albedo and --out", file=sys.stderr)
        return 2

    cloth_mask = args.cloth_mask
    if cloth_mask is None and not args.chroma_id and not args.depth_only:
        auto_cm = args.albedo.with_name(args.albedo.stem + "_cloth_mask.png")
        if auto_cm.is_file():
            cloth_mask = auto_cm

    st = bake_mat_mask_file(
        args.albedo,
        args.out,
        cloth_mask,
        chroma_id=args.chroma_id,
        depth_only=args.depth_only,
        la8=args.la8,
        front_hand_mask_path=args.front_hand_mask,
        body_slot=args.body_slot,
        ponytail_slot=args.ponytail_slot,
        cell_size=args.cell_size,
        hair_guard_y=args.hair_guard_y,
    )
    print(
        f"OK {Path(str(st['out_path'])).name}: {st['width']}x{st['height']} fmt={st['format']} "
        f"fg={st['fg_px']} pony={st['ponytail_px']} fh={st['front_hand_px']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
