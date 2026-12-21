#!/usr/bin/env python3
"""Deterministic per-frame head anchor & offset extractor for HD-2D headwear/accessory overlays.

Extracts `head_offsets[anim][dir][frame] = [dx, dy]` (in pixels relative to each direction's
neutral anchor frame) while staying immune to raised weapons and flying ponytails.
"""

from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from core.sprite_post import CANONICAL_DIRECTIONS, find_head_anchor_x

_LOW_PRONE_ANIMS: frozenset[str] = frozenset({"roll", "death"})
_CROUCH_ANIMS: frozenset[str] = frozenset({"interact"})


def _resolve_pose_profile(anim_name: str | None, anim_meta: dict[str, Any] | None = None) -> str:
    if isinstance(anim_meta, dict) and anim_meta.get("pose_profile"):
        return str(anim_meta["pose_profile"]).lower()
    if not anim_name:
        return "auto"
    if anim_name in _LOW_PRONE_ANIMS:
        return "low_prone"
    if anim_name in _CROUCH_ANIMS:
        return "crouch"
    return "standing"


def _erode_cross(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    p = np.pad(mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    return (
        p[1 : h + 1, 1 : w + 1]
        & p[0:h, 1 : w + 1]
        & p[2 : h + 2, 1 : w + 1]
        & p[1 : h + 1, 0:w]
        & p[1 : h + 1, 2 : w + 2]
    )


def _dilate_box(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not np.any(mask):
        return mask.copy()
    h, w = mask.shape
    p = np.pad(mask, ((radius, radius), (radius, radius)), mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy in range(2 * radius + 1):
        row_or = np.zeros((h, w), dtype=bool)
        for dx in range(2 * radius + 1):
            row_or |= p[dy : dy + h, dx : dx + w]
        out |= row_or
    return out


def _connected_components_8(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    h, w = mask.shape
    seen = np.zeros((h, w), dtype=bool)
    comps: list[tuple[np.ndarray, np.ndarray]] = []
    ys, xs = np.where(mask)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if seen[sy, sx]:
            continue
        q = deque([(sy, sx)])
        seen[sy, sx] = True
        cys: list[int] = []
        cxs: list[int] = []
        while q:
            cy, cx = q.popleft()
            cys.append(cy)
            cxs.append(cx)
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        q.append((ny, nx))
        comps.append((np.array(cys, dtype=np.int32), np.array(cxs, dtype=np.int32)))
    return comps


def _extract_low_prone_head_center(
    fg: np.ndarray,
    r_c: np.ndarray,
    g_c: np.ndarray,
    b_c: np.ndarray,
    lum: np.ndarray,
    facing_dir: str = "S",
) -> tuple[int, int]:
    h, w = fg.shape
    ys, xs = np.where(fg)
    if ys.size == 0:
        return w // 2, h // 3

    skin_full = fg & (r_c > 0.52) & (g_c > 0.30) & (b_c < 0.60) & ((r_c - b_c) > 0.12)
    hair_full = fg & (lum < 0.24) & ((g_c - r_c) <= 0.028) & ((b_c - r_c) <= 0.040) & ((r_c - b_c) <= 0.035)
    hair_inner = hair_full & _erode_cross(fg)
    hair_cand = hair_inner if int(hair_inner.sum()) >= max(4, int(round(w * 0.03))) else hair_full

    min_skin_px = max(3, int(round(w * 0.025)))
    min_hair_px = max(5, int(round(w * 0.04)))
    skin_comps = [c for c in _connected_components_8(skin_full) if c[0].size >= min_skin_px]
    hair_comps = [c for c in _connected_components_8(hair_cand) if c[0].size >= min_hair_px]

    adj_rad = max(3, int(round(w * 0.045)))
    best_face: tuple[float, int, int] | None = None
    if skin_comps and hair_comps:
        hair_id_map = np.full((h, w), -1, dtype=np.int32)
        for idx, (hy_c, hx_c) in enumerate(hair_comps):
            hair_id_map[hy_c, hx_c] = idx
        for sy_c, sx_c in skin_comps:
            smask = np.zeros((h, w), dtype=bool)
            smask[sy_c, sx_c] = True
            dil = _dilate_box(smask, adj_rad)
            hit_ids = np.unique(hair_id_map[dil & (hair_id_map >= 0)])
            if hit_ids.size == 0:
                continue
            adj_hair_px = sum(int(hair_comps[int(hid)][0].size) for hid in hit_ids.tolist())
            score = float(sy_c.size) + 0.5 * float(adj_hair_px)
            cx = int(round(float(np.median(sx_c))))
            cy = int(round(float(np.median(sy_c))))
            if best_face is None or score > best_face[0]:
                best_face = (score, cx, cy)
    if best_face is not None:
        return int(np.clip(best_face[1], 0, w - 1)), int(np.clip(best_face[2], 0, h - 1))

    if hair_comps:
        best_hair: tuple[float, int, int] | None = None
        for hy_c, hx_c in hair_comps:
            mean_rb = float(np.mean(r_c[hy_c, hx_c] - b_c[hy_c, hx_c]))
            neutral_bonus = 1.30 if mean_rb <= 0.018 else 0.75
            score = float(hy_c.size) * neutral_bonus
            cx = int(round(float(np.median(hx_c))))
            cy = int(round(float(np.median(hy_c))))
            if best_hair is None or score > best_hair[0]:
                best_hair = (score, cx, cy)
        if best_hair is not None:
            return int(np.clip(best_hair[1], 0, w - 1)), int(np.clip(best_hair[2], 0, h - 1))

    if skin_comps:
        sy_c, sx_c = max(skin_comps, key=lambda c: int(c[0].size))
        return (
            int(np.clip(round(float(np.median(sx_c))), 0, w - 1)),
            int(np.clip(round(float(np.median(sy_c))), 0, h - 1)),
        )

    return (
        int(np.clip(round(float(np.median(xs))), 0, w - 1)),
        int(np.clip(round(float(np.median(ys))), 0, h - 1)),
    )


def extract_frame_head_center(
    cell_rgba: np.ndarray,
    facing_dir: str = "S",
    pose_profile: str = "auto",
) -> tuple[int, int]:
    """Locate skull/face center (hx, hy) inside a single RGBA sprite cell."""
    h, w, _ = cell_rgba.shape
    fg = cell_rgba[:, :, 3] > 128
    ys, xs = np.where(fg)
    if ys.size == 0:
        return w // 2, h // 3

    rgb = cell_rgba[:, :, :3].astype(np.float32) / 255.0
    r_c, g_c, b_c = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c

    y_bot = int(ys.max())
    row_widths = fg.sum(axis=1)
    min_head_row_w = max(4, int(round(w * 0.08)))
    solid_rows = np.where(row_widths >= min_head_row_w)[0]
    y_top = int(solid_rows.min()) if solid_rows.size > 0 else int(ys.min())
    body_h = max(12, y_bot - y_top + 1)

    col_heights = fg.sum(axis=0)
    min_solid_col_h = max(4, int(round(h * 0.08)))
    solid_cols = np.where(col_heights >= min_solid_col_h)[0]
    solid_bw = int(solid_cols.max() - solid_cols.min() + 1) if solid_cols.size > 0 else int(xs.max() - xs.min() + 1)

    pprof = str(pose_profile or "auto").lower()
    if pprof == "low_prone":
        is_curled_or_fallen = (body_h < h * 0.50) or (solid_bw > body_h * 1.08)
    elif pprof == "auto":
        is_curled_or_fallen = (body_h < h * 0.42) or ((solid_bw > body_h * 1.25) and (body_h < h * 0.52))
    else:
        is_curled_or_fallen = False

    if is_curled_or_fallen:
        return _extract_low_prone_head_center(fg, r_c, g_c, b_c, lum, facing_dir=facing_dir)

    hy0 = max(0, y_top)
    hy1 = min(h, y_top + int(round(body_h * 0.42)))
    band_fg = fg[hy0:hy1, :]
    band_r = r_c[hy0:hy1, :]
    band_g = g_c[hy0:hy1, :]
    band_b = b_c[hy0:hy1, :]
    band_lum = lum[hy0:hy1, :]

    skin = (
        band_fg
        & (band_r > 0.52)
        & (band_g > 0.30)
        & (band_b < 0.60)
        & ((band_r - band_b) > 0.12)
    )
    hair = band_fg & (band_lum < 0.24)

    hx = find_head_anchor_x(cell_rgba, facing_dir=facing_dir)
    skull_r = max(6, int(round(body_h * 0.18)))
    _, xx_b = np.mgrid[hy0:hy1, 0:w]
    near_skull = np.abs(xx_b - hx) <= skull_r

    skin_near = skin & near_skull
    hair_near = hair & near_skull
    sy, sx = np.where(skin_near)
    if sy.size >= max(4, int(w * 0.04)):
        face_cy = int(round(float(np.median(sy)))) + hy0
        face_cx = int(round(float(np.median(sx))))
        if facing_dir.upper() == "S":
            hx = face_cx
        hy = face_cy
        return int(np.clip(hx, 0, w - 1)), int(np.clip(hy, 0, h - 1))

    hy_idx, hx_idx = np.where(hair_near)
    if hy_idx.size >= 4:
        return (
            int(np.clip(round(float(np.median(hx_idx))), 0, w - 1)),
            int(np.clip(round(float(np.median(hy_idx))) + hy0, 0, h - 1)),
        )

    if pprof in ("crouch", "low_prone"):
        return _extract_low_prone_head_center(fg, r_c, g_c, b_c, lum, facing_dir=facing_dir)

    return int(np.clip(hx, 0, w - 1)), int(np.clip(y_top + round(body_h * 0.22), 0, h - 1))


def extract_sheet_head_offsets(
    sheet_rgba: np.ndarray,
    cell_size: int,
    n_cols: int,
    ref_anchors: dict[str, tuple[int, int]] | None = None,
    anim_name: str | None = None,
    pose_profile: str | None = None,
) -> tuple[dict[str, list[list[int]]], dict[str, list[list[int]]]]:
    """Extract per-direction [dx, dy] head offsets and absolute [hx, hy] centers from an 8-row sheet."""
    if sheet_rgba.shape != (8 * cell_size, n_cols * cell_size, 4):
        raise ValueError(f"Invalid {anim_name} sheet dimensions {sheet_rgba.shape}")
    eff_pose = pose_profile if pose_profile else _resolve_pose_profile(anim_name)
    offsets: dict[str, list[list[int]]] = {}
    anchors: dict[str, list[list[int]]] = {}
    for r, d in enumerate(CANONICAL_DIRECTIONS):
        dir_centers: list[tuple[int, int]] = []
        for c in range(n_cols):
            cell = sheet_rgba[r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size]
            dir_centers.append(extract_frame_head_center(cell, facing_dir=d, pose_profile=eff_pose))
        base_x, base_y = ref_anchors[d] if (ref_anchors and d in ref_anchors) else dir_centers[0]
        offsets[d] = [[int(cx - base_x), int(cy - base_y)] for cx, cy in dir_centers]
        anchors[d] = [[int(cx), int(cy)] for cx, cy in dir_centers]
    return offsets, anchors


def _pick_reference_anim(animations: dict[str, Any]) -> str | None:
    if "walk" in animations:
        return "walk"
    if "idle" in animations:
        return "idle"
    return next(iter(animations.keys()), None)


def build_head_offsets_payload(
    tiers_root: Path,
    primary_tier: str = "tier_128",
    character_id: str = "hero",
) -> dict[str, Any]:
    """Build head_offsets JSON from a tier directory containing tier_meta.json."""
    if (tiers_root / "tier_meta.json").is_file():
        if tiers_root.name != primary_tier:
            raise ValueError("Direct tier directory must match --primary-tier")
        tiers_root = tiers_root.parent
    p_dir = tiers_root / primary_tier
    p_meta = json.loads((p_dir / "tier_meta.json").read_text(encoding="utf-8"))
    p_cell = int(p_meta["cell_size_px"])
    if primary_tier == "tier_128" and (p_cell, p_meta["standard_height_px"], p_meta["ground_y_px"]) != (192, 128, 180):
        raise ValueError("Expected tier_128 cell=192, height=128, ground_y=180")
    p_anims: dict[str, Any] = p_meta.get("animations", {})

    head_offsets: dict[str, dict[str, list[list[int]]]] = {}
    head_anchors: dict[str, dict[str, list[list[int]]]] = {}

    ref_anim = _pick_reference_anim(p_anims)
    neutral_ref: dict[str, tuple[int, int]] | None = None
    if ref_anim is not None:
        ref_meta = p_anims[ref_anim]
        ref_arr = np.array(Image.open(p_dir / ref_meta["file"]).convert("RGBA"), dtype=np.uint8)
        ref_off, ref_anc = extract_sheet_head_offsets(
            ref_arr,
            p_cell,
            int(ref_meta["cols"]),
            anim_name=ref_anim,
            pose_profile=_resolve_pose_profile(ref_anim, ref_meta),
        )
        neutral_ref = {d: (ref_anc[d][0][0], ref_anc[d][0][1]) for d in CANONICAL_DIRECTIONS}
        head_offsets[ref_anim] = ref_off
        head_anchors[ref_anim] = ref_anc

    for anim_name, ainfo in p_anims.items():
        if anim_name == ref_anim:
            continue
        arr = np.array(Image.open(p_dir / ainfo["file"]).convert("RGBA"), dtype=np.uint8)
        off, anc = extract_sheet_head_offsets(
            arr,
            p_cell,
            int(ainfo["cols"]),
            ref_anchors=neutral_ref,
            anim_name=anim_name,
            pose_profile=_resolve_pose_profile(anim_name, ainfo),
        )
        head_offsets[anim_name] = off
        head_anchors[anim_name] = anc

    tier_offsets: dict[str, Any] = {
        primary_tier: dict(
            cell_size_px=p_cell,
            standard_height_px=p_meta["standard_height_px"],
            head_offsets=head_offsets,
        )
    }

    source_tier = primary_tier
    if primary_tier == "tier_128":
        # Ground-relative projection into canonical 256/240 master coordinate space:
        # Forward (master -> tier_128): hcx = 96 + (ax - 128) * (2/3), hcy = 180 - (240 - ay) * (2/3)
        head_anchors = {
            a: {d: [[128 + (x - 96) * 1.5, 240 - (180 - y) * 1.5] for x, y in pairs] for d, pairs in dirs.items()}
            for a, dirs in head_anchors.items()
        }
        head_offsets = {
            a: {d: [[x * 1.5, y * 1.5] for x, y in pairs] for d, pairs in dirs.items()}
            for a, dirs in head_offsets.items()
        }
        primary_tier, p_cell = "tier_192", 256

    return {
        "schema_version": "hd2d_head_offsets_v1",
        "source_tier": source_tier,
        "character_id": character_id,
        "primary_tier": primary_tier,
        "cell_size_px": p_cell,
        "standard_height_px": 192 if source_tier == "tier_128" else int(p_meta["standard_height_px"]),
        "directions": list(CANONICAL_DIRECTIONS),
        "head_offsets": head_offsets,
        "head_anchors": head_anchors,
        "tiers": tier_offsets,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract per-frame headwear [dx, dy] offsets for 8-direction HD-2D sprites.")
    parser.add_argument("--tiers-root", type=Path, required=True, help="Directory containing <primary_tier>/tier_meta.json or the tier directory itself.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--primary-tier", default="tier_128")
    parser.add_argument("--character-id", default="hero")
    args = parser.parse_args(argv)

    payload = build_head_offsets_payload(args.tiers_root, primary_tier=args.primary_tier, character_id=args.character_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[HEAD_OFFSETS] Extracted {list(payload['head_offsets'].keys())} x 8 dirs -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
