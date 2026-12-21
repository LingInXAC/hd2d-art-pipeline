#!/usr/bin/env python3
"""Reusable Plan-B (Google Flow omni-1.2 video i2v) sprite interpolation pipeline.

Turns a small set of canonical pixel-art keyframes (e.g., 4 cardinal views for a
360-degree turntable, or 3 combat keyframes start/impact/recovery for a fluid
signature attack) into lossless transparent RGBA SpriteSheets with soft pixel-grid
locking, chroma-green keying, outer-contour preservation, optional anchor-aligned
monotonic arc-length sampling, and magenta-backdrop QA outputs.

Subcommands:
    prepare        Pack transparent PNG keyframes into 1280x720 #00B140 green-screen canvases
                   with automatic top-margin headroom checks (prevents raised weapon clipping).
    prep-v2v-base  Offline zero-credit timeline preprocessor for green-screen V2V base videos:
                   compresses overlong final-strike freeze holds so sword retraction finishes
                   <= 5.15s with >= 0.55s static ready-stance tail buffer (prevents V2V lag
                   from clipping the ending retraction) and exports a before/after strip.
    run            Serially execute video runner CLI video i2v jobs from a JSON manifest.
                   Defaults to safe dry-run; pass --confirm-spend to run billed generations.
                   Stops immediately on non-zero return codes (including rc=27 consent gate).
    video-edit     Official N4 V2V outfit-swap wrapper around video runner CLI video edit
                   (defaults to dry-run; enforces duration-indexed credit hard caps).
    compile        Resample extracted frames (or extract via ffmpeg), lock to pixel grid,
                   key green screen (with jade-ornament hole protection and gentle light-tint
                   ribbon despill), and export lossless RGBA SpriteSheets + QA GIF + report JSON.

Only requires Pillow and NumPy (uses scipy.spatial.cKDTree automatically if installed).

Empirically validated HD-2D production guidelines:
    1. Free 180-deg S->N / N->S beats handcuffed 90-deg hand-pasted side anchors for
       back-slung polearms on long-hair/ponytail silhouettes: costs half as many credits
       (2 x 9 = 18 vs 4 x 9 = 36 per 360-deg loop) and avoids locking omni-1.2 onto an
       artificial green-screen slit behind the shoulder. Extract the resulting flush
       E/W side frame first when later building walk/run anchors.
    2. Depth rule for hair vs rigid shaft: hair is soft and drapes OUTSIDE the weapon;
       keep the rigid shaft tucked tightly flush (0px gap) against the shoulder blade
       and rear sleeve edge, with a subtle 1px grounded contact drop-shadow on N 180-deg.
    3. Clean endpoints beat post-hoc patching: strip waist scabbards symmetrically before
       running i2v and never trust mask.G blindly when scabbard pixels overlap trim masks.
    4. Palette trade-off: natural colors achieved 7/7 pass rate with zero input-image IP
       rejections. Cobalt-blue (mask.R, hue ~215) + orchid-violet (mask.G, hue ~296)
       chroma-ID dyeing enables clean automatic _cloth_mask recovery (0 crimson-tassel
       misclassification in verified 8f walk test), but showed occasional 0-charged
       PUBLIC_ERROR_IP_INPUT_IMAGE blocks (2/6 clips); use hair_guard_y to block tiny
       hair-tie clasps from leaking into mask.R.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from core.sanitize import redact_secrets, reject_windows_cmd_metachars, safe_report_path

try:
    from scipy.spatial import cKDTree as _cKDTree
except ImportError:  # pragma: no cover - optional acceleration
    _cKDTree = None


DEFAULT_GREEN_RGB = (0, 177, 64)
DEFAULT_MAGENTA_RGB = (255, 0, 255)
STATIC_PURPLE_BACKDROP_RGB = (106, 53, 156)  # #6A359C static 2K backdrop (FORBIDDEN in Omni video, R3)
DEFAULT_DARK_BG = (24, 26, 32)
DEFAULT_CANVAS_SIZE = (1280, 720)
COMBAT_RECOMMENDED_MIN_TOP_MARGIN = 210
DEFAULT_MIN_SIDE_MARGIN = 180
COMBAT_RECOMMENDED_MIN_SIDE_MARGIN = 220
WEAPON_TIP_MAX_AREA_DIFF_PCT = 12.0
WEAPON_TIP_MAX_LEN_DIFF_PX = 2.5
WEAPON_TIP_MAX_LUM_DIFF = 18.0
WEAPON_TIP_MAX_POS_DIFF_PX = 4.0
WEAPON_BUTT_MAX_AREA_DIFF_PCT = 35.0
WEAPON_BUTT_MAX_POS_DIFF_PX = 5.0
WEAPON_SEAM_MAX_AREA_JUMP_PCT = 20.0
WEAPON_SEAM_MAX_LUM_JUMP = 20.0
# N4: Duration-indexed per-clip Flow credit hard caps (3s=9, 6s=18, 7s=21)
DURATION_CREDIT_CAPS: dict[int, int] = {3: 9, 6: 18, 7: 21}
VIDEO_EDIT_MAX_REFS = 5
# P1: G1 #7 segment-end return-to-stance consistency gates
G1_RETURN_STANCE_MIN_IOU = 0.85
G1_RETURN_STANCE_MAX_SHIFT_PX = 4.0
# Q9: Audio cleanliness clause appended strictly at the END of prompts (zero edits to visual text)
Q9_AUDIO_FOLEY_CLAUSE = (
    "Audio: dry close-up martial arts foley whoosh only, silent foley studio, "
    "zero BGM, zero music, zero vocal grunts or shouts, zero ambient reverb."
)
DEFAULT_RUNNER_ENV = "HD2D_VIDEO_RUNNER_CMD"
DEFAULT_GFLOW_CMD = ""
DEFAULT_FFMPEG_ENV = "FFMPEG_BIN"

_PALETTE_CACHE: dict[tuple[int, int, bytes], object] = {}


@dataclass(frozen=True)
class KeyingPreset:
    name: str
    lock_mode: str  # "center" | "median"
    hole_gdom: float
    hole_g: float
    snap_hard: float
    snap_soft: float
    min_speck: int
    despill_light_tint: float
    smear_mode: str  # "clean" | "keep"
    green_qa_threshold: int
    align_foot_y: int | None
    align_center_x: int = 96


PRESETS: dict[str, KeyingPreset] = {
    # Default for wuxia combat attacks (user sign-off 2B: clean blade by default for procedural VFX).
    "wuxia_clean": KeyingPreset(
        name="wuxia_clean",
        lock_mode="center",
        hole_gdom=66.0,
        hole_g=134.0,
        snap_hard=12.0,
        snap_soft=22.0,
        min_speck=4,
        despill_light_tint=0.72,
        smear_mode="clean",
        green_qa_threshold=42,
        align_foot_y=None,
    ),
    # Alias highlighting low-saturation pine-celadon / jade ornament protection.
    "jade": KeyingPreset(
        name="jade",
        lock_mode="center",
        hole_gdom=66.0,
        hole_g=134.0,
        snap_hard=12.0,
        snap_soft=22.0,
        min_speck=4,
        despill_light_tint=0.72,
        smear_mode="clean",
        green_qa_threshold=42,
        align_foot_y=None,
    ),
    # Default for 4-quadrant / free-180 character 360-degree turntables (hollow weapon finials + tier_128 ground_y=180).
    "turntable": KeyingPreset(
        name="turntable",
        lock_mode="median",
        hole_gdom=46.0,
        hole_g=106.0,
        snap_hard=14.0,
        snap_soft=26.0,
        min_speck=5,
        despill_light_tint=0.0,
        smear_mode="keep",
        green_qa_threshold=28,
        align_foot_y=180,
    ),
}


def parse_ranges(spec: str | Sequence[Sequence[int]] | None) -> list[tuple[int, int]]:
    """Parse inclusive frame intervals like '66-68,41-47' or [[66, 68]]."""
    if not spec:
        return []
    if not isinstance(spec, str):
        out: list[tuple[int, int]] = []
        for pair in spec:
            lo, hi = int(pair[0]), int(pair[1])
            out.append((min(lo, hi), max(lo, hi)))
        return sorted(out)
    out = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            a, b = token.split("-", 1)
            lo, hi = int(a.strip()), int(b.strip())
        else:
            lo = hi = int(token)
        out.append((min(lo, hi), max(lo, hi)))
    return sorted(out)


def parse_anchors(spec: str | Sequence[Sequence[int]] | None) -> list[tuple[int, int]]:
    """Parse output-slot -> source-frame anchors like '6:40' or [[6, 40]]."""
    if not spec:
        return []
    if not isinstance(spec, str):
        return sorted((int(p[0]), int(p[1])) for p in spec)
    out: list[tuple[int, int]] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        slot_s, frame_s = token.split(":", 1)
        out.append((int(slot_s.strip()), int(frame_s.strip())))
    return sorted(out)


def _in_ranges(idx: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any(lo <= idx <= hi for lo, hi in ranges)


def pack_keyframe_canvas(
    src_rgba: Image.Image,
    canvas_size: tuple[int, int] = DEFAULT_CANVAS_SIZE,
    scale: int = 3,
    min_top_margin: int = 160,
    bottom_margin: int = 90,
    bg_rgb: tuple[int, int, int] = DEFAULT_GREEN_RGB,
    auto_fit: bool = True,
    alpha_threshold: int = 16,
    min_side_margin: int = DEFAULT_MIN_SIDE_MARGIN,
    warn_combat_margins: bool = False,
) -> tuple[Image.Image, dict]:
    """Place a transparent pixel-art keyframe onto a uniform chroma-green 16:9 canvas.

    Protects head/raised-weapon headroom so omni-1.2 overhead lifts do not graze y=0.
    If the requested integer scale violates min_top_margin, shifts downward within the
    canvas (keeping at least min(48, bottom_margin) px below the feet) and, when
    auto_fit is enabled, lowers the integer scale before emitting a warning. Also
    records left/right opaque-bbox margins and emits warnings when horizontal (or
    recommended combat) clearance is too tight.
    """
    rgba = src_rgba.convert("RGBA")
    cw, ch = canvas_size
    sw, sh = rgba.size
    alpha = np.asarray(rgba)[:, :, 3]
    ys, xs = np.where(alpha >= alpha_threshold)
    bbox_top = int(ys.min()) if len(ys) else 0
    bbox_bot = int(ys.max()) + 1 if len(ys) else sh
    bbox_left = int(xs.min()) if len(xs) else 0
    bbox_right = int(xs.max()) + 1 if len(xs) else sw

    chosen_scale = max(1, int(scale))
    warnings: list[str] = []

    def _compute_y(sc: int) -> tuple[int, int, int]:
        scaled_h = sh * sc
        y_base = ch - bottom_margin - scaled_h
        actual_top = y_base + bbox_top * sc
        if actual_top < min_top_margin:
            min_foot_pad = min(48, bottom_margin)
            max_y = ch - min_foot_pad - bbox_bot * sc
            y_base = min(max_y, min_top_margin - bbox_top * sc)
            actual_top = y_base + bbox_top * sc
        actual_bot_margin = ch - (y_base + bbox_bot * sc)
        return y_base, actual_top, actual_bot_margin

    y0, top_margin, bot_margin = _compute_y(chosen_scale)
    if auto_fit:
        while chosen_scale > 1 and (sw * chosen_scale > cw or top_margin < min_top_margin):
            chosen_scale -= 1
            y0, top_margin, bot_margin = _compute_y(chosen_scale)

    if chosen_scale != scale:
        warnings.append(
            f"Reduced integer scale {scale}x -> {chosen_scale}x to preserve top headroom."
        )
    if top_margin < min_top_margin:
        warnings.append(
            f"Top margin {top_margin}px is still below requested min_top_margin={min_top_margin}px."
        )
    if warn_combat_margins and top_margin < COMBAT_RECOMMENDED_MIN_TOP_MARGIN:
        warnings.append(
            f"Top margin {top_margin}px is below recommended combat headroom "
            f"{COMBAT_RECOMMENDED_MIN_TOP_MARGIN}px for raised weapons; pass "
            f"--min-top-margin {COMBAT_RECOMMENDED_MIN_TOP_MARGIN} to prevent y=0 clipping."
        )

    scaled_w, scaled_h = sw * chosen_scale, sh * chosen_scale
    x0 = (cw - scaled_w) // 2
    left_margin = int(x0 + bbox_left * chosen_scale)
    right_margin = int(cw - (x0 + bbox_right * chosen_scale))
    if left_margin < min_side_margin or right_margin < min_side_margin:
        warnings.append(
            f"Side margin (left={left_margin}px, right={right_margin}px) is below "
            f"min_side_margin={min_side_margin}px; lower --scale or widen padding to avoid "
            "horizontal slash clipping."
        )
    elif warn_combat_margins and (
        left_margin < COMBAT_RECOMMENDED_MIN_SIDE_MARGIN
        or right_margin < COMBAT_RECOMMENDED_MIN_SIDE_MARGIN
    ):
        warnings.append(
            f"Side margin (left={left_margin}px, right={right_margin}px) is below recommended "
            f"combat side margin {COMBAT_RECOMMENDED_MIN_SIDE_MARGIN}px; lower --scale or widen "
            "padding to avoid horizontal slash clipping."
        )

    canvas = Image.new("RGB", (cw, ch), bg_rgb)
    up = rgba.resize((scaled_w, scaled_h), Image.Resampling.NEAREST)
    canvas.paste(up, (x0, y0), up)

    meta = {
        "src_size": [sw, sh],
        "canvas_size": [cw, ch],
        "scale": chosen_scale,
        "crop_box": [x0, y0, x0 + scaled_w, y0 + scaled_h],
        "content_top_margin_px": int(top_margin),
        "content_bottom_margin_px": int(bot_margin),
        "left_margin": left_margin,
        "right_margin": right_margin,
        "min_side_margin": int(min_side_margin),
        "warnings": warnings,
    }
    return canvas, meta


def compute_motion_arc(
    frame_paths: Sequence[pathlib.Path],
    crop_box: tuple[int, int, int, int],
    probe_size: int = 96,
    step_floor: float = 0.05,
) -> list[float]:
    """Compute cumulative L1 motion arc-length inside crop_box to remove i2v ease-in/out."""
    x0, y0, x1, y1 = crop_box
    small: list[np.ndarray] = []
    for p in frame_paths:
        with Image.open(p) as raw:
            rgb = raw.convert("RGB")
            cropped = _crop_with_edge_pad(np.asarray(rgb), (x0, y0, x1, y1))
            thumb = Image.fromarray(cropped, "RGB").resize(
                (probe_size, probe_size), Image.Resampling.BILINEAR
            )
            small.append(np.asarray(thumb, dtype=np.float32))
    diffs = [0.0]
    for i in range(1, len(small)):
        delta = float(np.mean(np.abs(small[i] - small[i - 1])))
        diffs.append(diffs[-1] + max(delta, step_floor))
    return diffs


class InsufficientValidFramesError(ValueError):
    """Raised when avoid_ranges leaves fewer valid frames than requested."""


def _solve_strict_monotonic(
    cum_diffs: Sequence[float],
    valid: Sequence[int],
    targets: Sequence[float],
) -> list[int]:
    """Globally optimal strictly-increasing assignment of targets onto sorted valid indices."""
    k_cnt = len(targets)
    m_cnt = len(valid)
    if k_cnt == 0:
        return []
    if k_cnt > m_cnt:
        raise InsufficientValidFramesError(
            f"Requested {k_cnt} unique frames, but only {m_cnt} valid frames remain after avoid_ranges."
        )
    if k_cnt == 1:
        best = min(valid, key=lambda idx: abs(cum_diffs[idx] - targets[0]))
        return [int(best)]

    inf = float("inf")
    dp = np.full((k_cnt, m_cnt), inf, dtype=np.float64)
    parent = np.full((k_cnt, m_cnt), -1, dtype=np.int32)
    v_diffs = np.array([cum_diffs[i] for i in valid], dtype=np.float64)

    for j in range(m_cnt - k_cnt + 1):
        dp[0, j] = abs(v_diffs[j] - targets[0])

    for k in range(1, k_cnt):
        best_prev_cost = inf
        best_prev_j = -1
        hi = m_cnt - (k_cnt - k)
        for j in range(k, hi + 1):
            cand_prev = dp[k - 1, j - 1]
            if cand_prev < best_prev_cost:
                best_prev_cost = cand_prev
                best_prev_j = j - 1
            dp[k, j] = best_prev_cost + abs(v_diffs[j] - targets[k])
            parent[k, j] = best_prev_j

    end_j = int(np.argmin(dp[k_cnt - 1]))
    chosen_pos = [0] * k_cnt
    cur = end_j
    for k in range(k_cnt - 1, -1, -1):
        chosen_pos[k] = valid[cur]
        cur = int(parent[k, cur])
    return chosen_pos


def select_monotonic_indices(
    cum_diffs: Sequence[float],
    count: int,
    drop_last: bool = True,
    avoid_ranges: Sequence[tuple[int, int]] = (),
    anchors: Sequence[tuple[int, int]] = (),
    start_idx: int = 0,
    end_idx: int | None = None,
) -> list[int]:
    """Sample `count` strictly increasing frames spaced evenly by cumulative motion arc.

    Guarantees zero duplicate adjacent frames, skips all inclusive intervals in
    `avoid_ranges`, and honors exact `(output_slot, source_frame)` anchors piecewise.
    """
    if count <= 0:
        raise ValueError("count must be >= 1")
    total_len = len(cum_diffs)
    hi_exclusive = total_len - (1 if drop_last else 0) if end_idx is None else min(total_len, end_idx + 1)
    if start_idx < 0 or start_idx >= hi_exclusive:
        raise ValueError(f"Invalid frame span [{start_idx}, {hi_exclusive}).")

    sorted_anchors = sorted(anchors)
    for slot, frame in sorted_anchors:
        if not (0 <= slot < count):
            raise ValueError(f"Anchor slot {slot} out of bounds for count={count}.")
        if not (start_idx <= frame < hi_exclusive):
            raise ValueError(f"Anchor frame {frame} out of bounds for span [{start_idx}, {hi_exclusive}).")

    if sorted_anchors:
        result = [-1] * count
        segments: list[tuple[int, int, int, int, bool, bool]] = []
        prev_slot, prev_frame = 0, start_idx
        has_prev_anchor = False
        for slot, frame in sorted_anchors:
            if slot > prev_slot:
                segments.append((prev_slot, slot, prev_frame, frame, has_prev_anchor, True))
            result[slot] = frame
            prev_slot, prev_frame = slot, frame
            has_prev_anchor = True
        if prev_slot < count - 1:
            end_frame = hi_exclusive - 1
            segments.append((prev_slot, count - 1, prev_frame, end_frame, True, not drop_last))
        for s0, s1, f0, f1, pin_start, pin_end in segments:
            inner_start_slot = s0 + (1 if pin_start else 0)
            inner_end_slot = s1 - (1 if pin_end else 0)
            inner_count = inner_end_slot - inner_start_slot + 1
            if inner_count <= 0:
                continue
            lo_f = f0 + (1 if pin_start else 0)
            hi_f = f1 - (1 if pin_end else 0)
            valid = [i for i in range(lo_f, hi_f + 1) if not _in_ranges(i, avoid_ranges)]
            span_targets = np.linspace(
                cum_diffs[f0],
                cum_diffs[f1 if (pin_end or f1 >= total_len - 1) else f1 + 1],
                s1 - s0 + 1,
                endpoint=True,
            )
            inner_targets = span_targets[(1 if pin_start else 0) : len(span_targets) - (1 if pin_end else 0)]
            picked = _solve_strict_monotonic(cum_diffs, valid, inner_targets)
            for offset, frame_idx in enumerate(picked):
                result[inner_start_slot + offset] = frame_idx
        if any(result[i] >= result[i + 1] for i in range(len(result) - 1)):
            raise ValueError(f"Anchors produced non-monotonic sequence: {result}")
        return result

    valid = [i for i in range(start_idx, hi_exclusive) if not _in_ranges(i, avoid_ranges)]
    ref_end_diff = cum_diffs[min(total_len - 1, hi_exclusive)] if drop_last else cum_diffs[hi_exclusive - 1]
    targets = np.linspace(cum_diffs[start_idx], ref_end_diff, count, endpoint=(not drop_last))
    return _solve_strict_monotonic(cum_diffs, valid, targets)


def verify_g1_contact_columns(
    picked_indices: Sequence[int],
    contact_frames: Sequence[int],
    *,
    segment_frames: int = 8,
    contact_offset: int = 3,
) -> dict[str, object]:
    """G1 #6 hard gate: verify combo contact frames land strictly on columns 3, 11, 19 [, 27]."""
    seg_cnt = len(contact_frames)
    expected_len = seg_cnt * int(segment_frames)
    expected_cols = [k * int(segment_frames) + int(contact_offset) for k in range(seg_cnt)]
    failures: list[str] = []
    if seg_cnt <= 0:
        failures.append("contact_frames must be non-empty (expected 3 or 4 segments).")
    if len(picked_indices) != expected_len:
        failures.append(
            f"Retimed frame count {len(picked_indices)} != expected {expected_len} ({seg_cnt}x{segment_frames})."
        )
    for i in range(len(picked_indices) - 1):
        if int(picked_indices[i]) >= int(picked_indices[i + 1]):
            failures.append(
                f"Non-monotonic retimed sequence at col {i}->{i + 1}: {picked_indices[i]} >= {picked_indices[i + 1]}."
            )
            break
    actual_cols: list[int | None] = []
    for k, (col, target_f) in enumerate(zip(expected_cols, contact_frames)):
        actual_f = int(picked_indices[col]) if col < len(picked_indices) else None
        if actual_f == int(target_f):
            actual_cols.append(col)
        else:
            found = [idx for idx, v in enumerate(picked_indices) if int(v) == int(target_f)]
            actual_cols.append(found[0] if found else None)
            failures.append(
                f"Segment {k + 1} contact frame {target_f} missed target col {col} (got frame={actual_f} at col {col})."
            )
    return {
        "passed": len(failures) == 0,
        "segment_count": seg_cnt,
        "expected_contact_cols": expected_cols,
        "actual_contact_cols": actual_cols,
        "contact_frames": [int(t) for t in contact_frames],
        "failures": failures,
    }


def retime_combo_phase_anchors(
    cum_diffs: Sequence[float],
    contact_frames: Sequence[int],
    segment_valleys: Sequence[int] | None = None,
    *,
    segment_frames: int = 8,
    contact_offset: int = 3,
    avoid_ranges: Sequence[tuple[int, int]] = (),
    hard_avoid_ranges: Sequence[tuple[int, int]] = (),
    soft_avoid_ranges: Sequence[tuple[int, int]] = (),
) -> dict[str, object]:
    """N1 deterministic phase-anchor retiming for 3-hit (24f: 3/11/19) or 4-hit (32f: 3/11/19/27) combos.

    Pins each hit contact frame strictly onto column `k * segment_frames + contact_offset`
    (3, 11, 19 [, 27]), and resamples windup `0..2` and recovery `4..7` monotonically by
    cumulative motion arc within each segment's `[valley_k, contact_k)` and `(contact_k, valley_{k+1}]`.
    """
    n_total = len(cum_diffs)
    hard_avoid_ranges = (*avoid_ranges, *hard_avoid_ranges)
    seg_cnt = len(contact_frames)
    if seg_cnt not in (3, 4):
        raise ValueError(f"Expected 3 or 4 combo segments (contact_frames), got {seg_cnt}.")
    contacts = [int(t) for t in contact_frames]
    if any(contacts[i] >= contacts[i + 1] for i in range(seg_cnt - 1)):
        raise ValueError(f"contact_frames must be strictly increasing, got {contacts}.")
    if contacts[0] < contact_offset or contacts[-1] >= n_total - (segment_frames - 1 - contact_offset):
        raise ValueError(
            f"contact_frames {contacts} leave insufficient headroom/tail in {n_total}-frame clip."
        )

    # Normalize segment boundaries into (seg_cnt + 1) valley indices [v0, v1, ..., vS]
    if segment_valleys is None:
        valleys = [0]
        for k in range(seg_cnt - 1):
            lo = contacts[k] + (segment_frames - 1 - contact_offset)
            hi = contacts[k + 1] - contact_offset - 1
            if lo > hi:
                mid = (contacts[k] + contacts[k + 1]) // 2
                valleys.append(mid)
            else:
                # Pick minimum single-step motion valley between consecutive strikes
                best_v = min(
                    range(lo, hi + 1),
                    key=lambda idx: (cum_diffs[idx] - cum_diffs[max(0, idx - 1)]),
                )
                valleys.append(int(best_v))
        valleys.append(n_total - 1)
    else:
        raw_v = [int(v) for v in segment_valleys]
        if len(raw_v) == seg_cnt - 1:
            valleys = [0, *raw_v, n_total - 1]
        elif len(raw_v) == seg_cnt + 1:
            valleys = raw_v
        else:
            raise ValueError(
                f"segment_valleys must have {seg_cnt - 1} internal valleys or {seg_cnt + 1} boundaries, got {len(raw_v)}."
            )

    for k in range(seg_cnt):
        if not (0 <= valleys[k] < contacts[k] < valleys[k + 1] < n_total):
            raise ValueError(
                f"Invalid valley/contact ordering for segment {k}: "
                f"v0={valleys[k]}, contact={contacts[k]}, v1={valleys[k + 1]}, total={n_total}."
            )

    pre_cnt = int(contact_offset)
    post_cnt = int(segment_frames) - 1 - pre_cnt
    picked: list[int] = []
    prev_end_frame = -1

    for k in range(seg_cnt):
        v_start = max(valleys[k], prev_end_frame + 1)
        t_c = contacts[k]
        v_end = valleys[k + 1]

        if _in_ranges(t_c, hard_avoid_ranges):
            raise ValueError(f"Segment {k}: contact {t_c} intersects hard_avoid_ranges")

        def candidates(span: range, count: int) -> list[int]:
            valid = [i for i in span if not _in_ranges(i, hard_avoid_ranges)]
            if len(valid) < count:
                raise ValueError(f"Segment {k}: {len(valid)} < {count} after hard_avoid_ranges in {span}")
            clean = [i for i in valid if not _in_ranges(i, soft_avoid_ranges)]
            return clean if len(clean) >= count else valid

        pre_valid = candidates(range(v_start, t_c), pre_cnt)
        pre_targets = np.linspace(cum_diffs[v_start], cum_diffs[t_c], pre_cnt + 1, endpoint=True)[:-1]
        pre_picked = _solve_strict_monotonic(cum_diffs, pre_valid, pre_targets)

        post_valid = candidates(range(t_c + 1, v_end + 1), post_cnt)
        post_targets = np.linspace(cum_diffs[t_c], cum_diffs[v_end], post_cnt + 1, endpoint=True)[1:]
        post_picked = _solve_strict_monotonic(cum_diffs, post_valid, post_targets)

        picked.extend(pre_picked)
        picked.append(t_c)
        picked.extend(post_picked)
        prev_end_frame = post_picked[-1]

    g1_check = verify_g1_contact_columns(
        picked, contacts, segment_frames=segment_frames, contact_offset=contact_offset
    )
    if not g1_check["passed"]:
        raise ValueError(f"G1 #6 contact column verification failed: {g1_check['failures']}")

    return {
        "picked_indices": picked,
        "segment_count": seg_cnt,
        "segment_valleys": valleys,
        "contact_frames": contacts,
        "g1_contact_columns": g1_check,
    }


def check_g1_return_to_stance_consistency(
    frames: Sequence[np.ndarray | Image.Image],
    stance_ref_rgba: np.ndarray | Image.Image,
    *,
    segment_frames: int = 8,
    min_iou: float = G1_RETURN_STANCE_MIN_IOU,
    max_shift_px: float = G1_RETURN_STANCE_MAX_SHIFT_PX,
    grip_points: Sequence[Sequence[float] | None] | None = None,
    ref_grip_px: Sequence[float] | None = None,
    alpha_threshold: int = 128,
) -> dict[str, object]:
    """P1 / G1 #7 machine gate: compare each segment's final frame `f7` (cols 7, 15, 23 [, 31])
    against the combat stance reference silhouette (`IoU >= 0.85` and grip/centroid shift `<= 4.0 px`).
    """
    ref_arr = np.asarray(stance_ref_rgba.convert("RGBA") if isinstance(stance_ref_rgba, Image.Image) else stance_ref_rgba, dtype=np.uint8)
    ref_fg = ref_arr[:, :, 3] >= int(alpha_threshold)
    rys, rxs = np.where(ref_fg)
    if len(rys) == 0:
        raise ValueError("stance_ref_rgba has 0 opaque foreground pixels.")
    ref_anchor = (
        (float(ref_grip_px[0]), float(ref_grip_px[1]))
        if ref_grip_px is not None
        else (float(rxs.mean()), float(rys.mean()))
    )

    total = len(frames)
    seg_f7_cols = [col for col in range(int(segment_frames) - 1, total, int(segment_frames))]
    per_segment: list[dict[str, object]] = []
    failures: list[str] = []
    min_seen_iou = 1.0
    max_seen_shift = 0.0

    for seg_idx, col in enumerate(seg_f7_cols):
        fr = frames[col]
        arr = np.asarray(fr.convert("RGBA") if isinstance(fr, Image.Image) else fr, dtype=np.uint8)
        fg = arr[:, :, 3] >= int(alpha_threshold)
        inter = int((fg & ref_fg).sum())
        union = int((fg | ref_fg).sum())
        iou = float(inter) / float(max(1, union))

        fys, fxs = np.where(fg)
        if grip_points is not None and col < len(grip_points) and grip_points[col] is not None and ref_grip_px is not None:
            gp = grip_points[col]
            anchor = (float(gp[0]), float(gp[1]))  # type: ignore[index]
            anchor_kind = "grip_px"
        elif len(fys) > 0:
            anchor = (float(fxs.mean()), float(fys.mean()))
            anchor_kind = "centroid_px"
        else:
            anchor = (0.0, 0.0)
            anchor_kind = "empty"

        shift_px = float(math.hypot(anchor[0] - ref_anchor[0], anchor[1] - ref_anchor[1]))
        min_seen_iou = min(min_seen_iou, iou)
        max_seen_shift = max(max_seen_shift, shift_px)

        seg_ok = (iou >= float(min_iou)) and (shift_px <= float(max_shift_px))
        if iou < float(min_iou):
            failures.append(
                f"Segment {seg_idx + 1} col {col} (f7): silhouette IoU {iou:.4f} < {min_iou:.2f}."
            )
        if shift_px > float(max_shift_px):
            failures.append(
                f"Segment {seg_idx + 1} col {col} (f7): {anchor_kind} shift {shift_px:.2f}px > {max_shift_px:.2f}px."
            )
        per_segment.append(
            {
                "segment": seg_idx + 1,
                "col": col,
                "iou": round(iou, 4),
                "shift_px": round(shift_px, 2),
                "anchor_kind": anchor_kind,
                "passed": seg_ok,
            }
        )

    if not seg_f7_cols:
        failures.append(f"Frame sequence length {total} has no complete {segment_frames}-frame segments.")

    return {
        "passed": len(failures) == 0,
        "checked_cols": seg_f7_cols,
        "min_iou": round(min_seen_iou if seg_f7_cols else 0.0, 4),
        "max_shift_px": round(max_seen_shift, 2),
        "per_segment": per_segment,
        "thresholds": {
            "min_iou": float(min_iou),
            "max_shift_px": float(max_shift_px),
        },
        "failures": failures,
    }


def check_green_screen_canvas(
    image: np.ndarray | Image.Image,
    *,
    expected_rgb: tuple[int, int, int] = DEFAULT_GREEN_RGB,
    max_rgb_tol: int = 16,
    min_border_green_ratio: float = 0.95,
    border_px: int = 6,
) -> dict[str, object]:
    """R3 mandatory check: verify Omni input frame has a pure `#00B140` green screen and zero `#6A359C` purple backdrop."""
    arr = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image[:, :, :3], dtype=np.int16)
    h, w = arr.shape[:2]
    b = max(1, min(int(border_px), h // 4, w // 4))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True

    b_px = arr[border_mask]
    er, eg, eb = expected_rgb
    green_ok = (
        (np.abs(b_px[:, 0] - er) <= max_rgb_tol)
        & (np.abs(b_px[:, 1] - eg) <= max_rgb_tol)
        & (np.abs(b_px[:, 2] - eb) <= max_rgb_tol)
    )
    green_ratio = float(green_ok.mean()) if len(b_px) else 0.0

    pr, pg, pb = STATIC_PURPLE_BACKDROP_RGB
    purple_dist = np.sqrt(
        (b_px[:, 0].astype(np.float32) - pr) ** 2
        + (b_px[:, 1].astype(np.float32) - pg) ** 2
        + (b_px[:, 2].astype(np.float32) - pb) ** 2
    )
    purple_border_px = int((purple_dist <= 28.0).sum())

    failures: list[str] = []
    if purple_border_px > 0:
        failures.append(
            f"Detected {purple_border_px} #6A359C static purple-backdrop pixel(s) on canvas border (R3 forbids purple backdrop in Omni video)."
        )
    if green_ratio < float(min_border_green_ratio):
        failures.append(
            f"Border #00B140 green-screen ratio {green_ratio:.4f} < {min_border_green_ratio:.2f} (R3 requires pure #00B140 green screen)."
        )
    return {
        "passed": len(failures) == 0,
        "border_green_ratio": round(green_ratio, 4),
        "purple_backdrop_border_px": purple_border_px,
        "failures": failures,
    }


def check_input_no_purple_backdrop(image: Image.Image) -> dict[str, object]:
    """R3 pre-pack check: reject opaque inputs carrying `#6A359C` purple backdrop before packing onto green screen."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.int16)
    h, w = rgba.shape[:2]
    b = max(1, min(4, h // 4, w // 4))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:b, :] = True
    border_mask[-b:, :] = True
    border_mask[:, :b] = True
    border_mask[:, -b:] = True
    opaque_border = rgba[border_mask & (rgba[:, :, 3] >= 128)]
    if len(opaque_border) == 0:
        return {"passed": True, "purple_backdrop_border_px": 0, "failures": []}
    pr, pg, pb = STATIC_PURPLE_BACKDROP_RGB
    dist = np.sqrt(
        (opaque_border[:, 0].astype(np.float32) - pr) ** 2
        + (opaque_border[:, 1].astype(np.float32) - pg) ** 2
        + (opaque_border[:, 2].astype(np.float32) - pb) ** 2
    )
    cnt = int((dist <= 28.0).sum())
    failures = (
        [f"Input has {cnt} opaque #6A359C purple-backdrop border pixel(s); cut out transparency first before packing onto #00B140 green screen (R3)."]
        if cnt > 0
        else []
    )
    return {"passed": cnt == 0, "purple_backdrop_border_px": cnt, "failures": failures}


def append_q9_audio_clause(visual_prompt: str, clause: str = Q9_AUDIO_FOLEY_CLAUSE) -> str:
    """Q9 helper: append the dry foley audio constraint STRICTLY at the end with zero edits to visual text."""
    if not isinstance(visual_prompt, str):
        raise TypeError("visual_prompt must be a string")
    if visual_prompt.endswith(clause):
        return visual_prompt
    if not visual_prompt:
        return clause
    sep = "" if visual_prompt[-1].isspace() else " "
    out = f"{visual_prompt}{sep}{clause}"
    assert out.startswith(visual_prompt), "Q9 invariant violated: visual prompt prefix was altered"
    return out


def resolve_credit_cap_for_duration(
    duration_s: int,
    requested_cap: int | None = None,
    dry_run_quote: int | None = None,
) -> int:
    """N4 duration-indexed per-clip Flow credit hard cap (`3s->9, 6s->18, 7s->21`) bounded by `--dry-run` quote."""
    dur = int(duration_s)
    if dur not in DURATION_CREDIT_CAPS:
        raise ValueError(
            f"Unsupported Omni clip duration {dur}s; allowed durations and credit caps: {DURATION_CREDIT_CAPS}."
        )
    table_cap = DURATION_CREDIT_CAPS[dur]
    cap = table_cap if requested_cap is None else int(requested_cap)
    if cap <= 0:
        raise ValueError(f"--max-credits-per-clip must be > 0, got {cap}.")
    if cap > table_cap:
        raise ValueError(
            f"Requested max_credits_per_clip={cap} exceeds N4 duration table hard cap {table_cap} for {dur}s clip "
            f"(3s=9, 6s=18, 7s=21)."
        )
    if dry_run_quote is not None:
        q = int(dry_run_quote)
        if q < 0:
            raise ValueError(f"dry_run_quote must be >= 0, got {q}.")
        if cap > q:
            raise ValueError(
                f"Requested max_credits_per_clip={cap} exceeds --dry-run quoted credits {q} (N4 hard cap)."
            )
    return cap


def _validate_gflow_safe_cmd(gflow_cmd: str) -> str:
    """Forbid direct bare `gflow` / `gflow.exe` invocations; require `video runner CLI` wrapper."""
    p = pathlib.Path(gflow_cmd)
    lname = p.name.lower()
    if lname in ("gflow", "gflow.exe"):
        raise ValueError(
            f"Direct invocation of bare '{gflow_cmd}' is strictly forbidden; use video runner CLI."
        )
    return str(gflow_cmd)


def build_video_edit_command(
    job: dict[str, object],
    *,
    gflow_cmd: str,
    project: str,
    per_clip_cap: int,
    extra_refs: Sequence[str] = (),
    profile: str | None = None,
) -> list[str]:
    """N4: construct official `video runner CLI video edit` CLI invocation with `--ref` list (max 5)."""
    safe_cmd = _validate_gflow_safe_cmd(gflow_cmd)
    source = str(job.get("source_video") or job.get("source") or "").strip()
    if not source:
        raise ValueError(f"video-edit job {job.get('tag', '')!r} missing required 'source_video'.")
    prompt = str(job.get("prompt") or "").strip()
    if not prompt:
        raise ValueError(f"video-edit job {job.get('tag', '')!r} missing required 'prompt'.")
    out_file = str(job.get("out_file") or "").strip()
    if not out_file:
        raise ValueError(f"video-edit job {job.get('tag', '')!r} missing required 'out_file'.")

    refs: list[str] = [str(r) for r in (job.get("refs") or ())]  # type: ignore[union-attr]
    for r in extra_refs:
        if str(r) not in refs:
            refs.append(str(r))
    if len(refs) > VIDEO_EDIT_MAX_REFS:
        raise ValueError(
            f"video runner CLI video edit allows at most {VIDEO_EDIT_MAX_REFS} --ref images, got {len(refs)}."
        )

    is_win_batch = os.name == "nt" and safe_cmd.lower().endswith((".cmd", ".bat"))
    base_args = [
        "video",
        "edit",
        "--model",
        str(job.get("model", "omni-1.2")),
        "--aspect",
        str(job.get("aspect", "16:9")),
        "--resolution",
        str(job.get("resolution", "720p")),
        "--max-credits",
        str(int(per_clip_cap)),
        "--project",
        str(project),
        "--out-file",
        out_file,
        "--json",
    ]
    for ref_p in refs:
        base_args.extend(["--ref", ref_p])
    eff_profile = profile or job.get("profile")
    if eff_profile:
        base_args.extend(["--profile", str(eff_profile)])
    base_args.extend([source, prompt])
    if is_win_batch:
        reject_windows_cmd_metachars([safe_cmd, *base_args])
        return ["cmd.exe", "/c", safe_cmd, *base_args]
    return [safe_cmd, *base_args]


def detect_smear_candidates(
    frame_paths: Sequence[pathlib.Path],
    crop_box: tuple[int, int, int, int],
    spike_ratio: float = 1.18,
) -> list[int]:
    """Flag frame indices whose bright low-chroma non-green pixel area spikes (typical AI smear arc)."""
    if len(frame_paths) < 5:
        return []
    counts = np.zeros(len(frame_paths), dtype=np.float32)
    for i, p in enumerate(frame_paths):
        with Image.open(p) as raw:
            arr = _crop_with_edge_pad(np.asarray(raw.convert("RGB")), crop_box)
        arr = arr[::2, ::2].astype(np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        mrb = np.maximum(r, b)
        not_bg = ~(((g - mrb) > 38.0) & (g > 92.0))
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        chroma = np.maximum(g, mrb) - np.minimum(g, np.minimum(r, b))
        bright_streak = not_bg & (lum >= 165.0) & (chroma <= 75.0)
        counts[i] = float(bright_streak.sum())
    baseline = float(np.median(counts))
    mad = float(np.median(np.abs(counts - baseline)))
    thresh = max(baseline * spike_ratio, baseline + 3.0 * max(mad, 8.0), 40.0)
    return [int(i) for i, val in enumerate(counts) if val >= thresh]


def collapse_to_ranges(indices: Sequence[int], pad: int = 0, limit: int | None = None) -> list[tuple[int, int]]:
    """Collapse sorted integer indices into merged inclusive (lo, hi) spans."""
    if not indices:
        return []
    s = sorted(set(int(i) for i in indices))
    spans: list[list[int]] = []
    for i in s:
        lo = max(0, i - pad)
        hi = i + pad if limit is None else min(limit - 1, i + pad)
        if spans and lo <= spans[-1][1] + 1:
            spans[-1][1] = max(spans[-1][1], hi)
        else:
            spans.append([lo, hi])
    return [(a, b) for a, b in spans]


def _crop_with_edge_pad(rgb: np.ndarray, crop_box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop [x0, y0, x1, y1], filling any out-of-bounds strip using corner chroma pixel."""
    h, w, _ = rgb.shape
    x0, y0, x1, y1 = crop_box
    cw, ch = x1 - x0, y1 - y0
    if x0 >= 0 and y0 >= 0 and x1 <= w and y1 <= h:
        return rgb[y0:y1, x0:x1]
    pad_color = rgb[min(12, h - 1), min(12, w - 1)]
    out = np.empty((ch, cw, 3), dtype=np.uint8)
    out[:, :] = pad_color
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x1), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return out


def lock_pixel_grid(
    rgb_frame: np.ndarray,
    crop_box: tuple[int, int, int, int],
    cell_size: int = 192,
    mode: str = "center",
    bg_gdom: float = 36.0,
    bg_g: float = 92.0,
) -> np.ndarray:
    """Downsample an integer-upscaled video crop back onto its crisp pixel grid.

    Applies dark outer-outline preservation ONLY within 2px of chroma-green background
    so interior facial features (brows, nose, forehead dots) never thicken artificially.
    """
    crop = _crop_with_edge_pad(rgb_frame, crop_box)
    ch, cw, _ = crop.shape
    if ch != cw or cw % cell_size != 0:
        # Clean fallback when a custom non-integer crop is supplied.
        resized = Image.fromarray(crop, "RGB").resize((cell_size, cell_size), Image.Resampling.NEAREST)
        return np.asarray(resized, dtype=np.uint8)

    scale = cw // cell_size
    if scale == 1:
        return crop.copy()

    blk = crop.reshape(cell_size, scale, cell_size, scale, 3).transpose(0, 2, 1, 3, 4)
    if mode == "median" and scale >= 4:
        lo = (scale - 2) // 2
        core = blk[:, :, lo : lo + 2, lo : lo + 2, :].reshape(cell_size, cell_size, 4, 3)
        base = np.median(core, axis=2)
        dark_pool = core
        dark_min_cnt = 2
        dark_lum = 50.0
    elif mode == "median":
        flat = blk.reshape(cell_size, cell_size, scale * scale, 3)
        base = np.median(flat, axis=2)
        dark_pool = flat
        dark_min_cnt = max(2, (scale * scale) // 2)
        dark_lum = 50.0
    else:
        mid = scale // 2
        base = blk[:, :, mid, mid, :].astype(np.float32)
        dark_pool = blk.reshape(cell_size, cell_size, scale * scale, 3)
        dark_min_cnt = max(2, int(math.ceil(scale * scale * 0.44)))
        dark_lum = 48.0

    r, g, b = base[:, :, 0], base[:, :, 1], base[:, :, 2]
    rbg = ((g - np.maximum(r, b)) > bg_gdom) & (g > bg_g)
    band = rbg.copy()
    for _ in range(2):
        nb = band.copy()
        nb[1:, :] |= band[:-1, :]
        nb[:-1, :] |= band[1:, :]
        nb[:, 1:] |= band[:, :-1]
        nb[:, :-1] |= band[:, 1:]
        band = nb
    rim = band & (~rbg)

    lum = 0.2126 * dark_pool[:, :, :, 0] + 0.7152 * dark_pool[:, :, :, 1] + 0.0722 * dark_pool[:, :, :, 2]
    dc = (lum < dark_lum).sum(axis=2)
    di = np.argmin(lum, axis=2)
    ys, xs = np.indices((cell_size, cell_size))
    merged = np.where((rim & (dc >= dark_min_cnt))[:, :, None], dark_pool[ys, xs, di], base)
    return np.clip(np.round(merged), 0, 255).astype(np.uint8)


def _nearest_palette(pxs: np.ndarray, palette: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted perceptual RGB nearest neighbor (cKDTree when installed, BLAS chunking fallback)."""
    w = np.sqrt(np.array([2.0, 4.0, 3.0], dtype=np.float32) / 9.0)
    cache_key = (id(palette), palette.shape[0], palette[:4].tobytes())
    if _cKDTree is not None:
        tree = _PALETTE_CACHE.get(cache_key)
        if tree is None:
            tree = _cKDTree(palette * w)
            _PALETTE_CACHE[cache_key] = tree
        nd, ni = tree.query(pxs * w, workers=-1)
        return nd.astype(np.float32), ni.astype(np.int32)

    cached = _PALETTE_CACHE.get(cache_key)
    if cached is None:
        pw = (palette * w).astype(np.float32)
        p_norm = np.sum(pw * pw, axis=1)
        cached = (pw, p_norm)
        _PALETTE_CACHE[cache_key] = cached
    pw, p_norm = cached
    xw = pxs * w
    nd = np.empty(len(xw), dtype=np.float32)
    ni = np.empty(len(xw), dtype=np.int32)
    for s in range(0, len(xw), 1024):
        chunk = xw[s : s + 1024]
        d2 = np.sum(chunk * chunk, axis=1, keepdims=True) + p_norm[None, :] - 2.0 * (chunk @ pw.T)
        idx = np.argmin(d2, axis=1)
        ni[s : s + 1024] = idx
        nd[s : s + 1024] = np.sqrt(np.maximum(0.0, d2[np.arange(len(chunk)), idx]))
    return nd, ni


def key_and_despill(
    rgb: np.ndarray,
    palette: np.ndarray | None = None,
    hole_gdom: float = 66.0,
    hole_g: float = 134.0,
    snap_hard: float = 12.0,
    snap_soft: float = 22.0,
    min_speck: int = 4,
    despill_light_tint: float = 0.0,
) -> np.ndarray:
    """Remove #00B140 green screen via border 4-neighbor BFS + strict interior hole cutout."""
    h, w, _ = rgb.shape
    rf = rgb[:, :, 0].astype(np.float32)
    gf = rgb[:, :, 1].astype(np.float32)
    bf = rgb[:, :, 2].astype(np.float32)
    max_rb = np.maximum(rf, bf)
    min_rb = np.minimum(rf, bf)
    g_dom = gf - max_rb
    is_bg = ((g_dom > 38.0) & (gf > 92.0)) | ((g_dom > 19.0) & (gf > 70.0) & (max_rb < 118.0))

    bgm = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if is_bg[y, x] and not bgm[y, x]:
                bgm[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_bg[y, x] and not bgm[y, x]:
                bgm[y, x] = True
                q.append((y, x))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and not bgm[ny, nx] and is_bg[ny, nx]:
                bgm[ny, nx] = True
                q.append((ny, nx))

    bgm |= (g_dom > hole_gdom) & (gf > hole_g)
    dil = bgm.copy()
    dil[1:, :] |= bgm[:-1, :]
    dil[:-1, :] |= bgm[1:, :]
    dil[:, 1:] |= bgm[:, :-1]
    dil[:, :-1] |= bgm[:, 1:]
    bgm |= dil & (g_dom > 22.0) & (gf > 76.0) & (max_rb < 112.0)

    fg = ~bgm
    r1 = np.zeros((h, w), dtype=bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.zeros_like(bgm)
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        shifted[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = bgm[sy0:sy1, sx0:sx1]
        r1 |= shifted & fg
    r2 = r1.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        shifted = np.zeros_like(r1)
        sy0, sy1 = max(0, -dy), min(h, h - dy)
        sx0, sx1 = max(0, -dx), min(w, w - dx)
        shifted[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = r1[sy0:sy1, sx0:sx1]
        r2 |= shifted & fg

    out_rgb = rgb.astype(np.float32).copy()
    cap = np.maximum(out_rgb[:, :, 0], out_rgb[:, :, 2])
    sm = r2 & (out_rgb[:, :, 1] > cap)
    out_rgb[sm, 1] = cap[sm]
    fo = r1 & (g_dom > 8.0) & (max_rb < 85.0)
    out_rgb[fo] *= 0.68

    # Optional bright low-chroma ribbon despill (softens pale mint bounce on trailing white silk
    # without touching darker muted pine-celadon jade accessories).
    if despill_light_tint > 0.0:
        strength = float(np.clip(despill_light_tint, 0.0, 1.0))
        lum = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf
        light_mint = fg & (~r2) & (lum >= 162.0) & (min_rb >= 128.0) & (g_dom > 4.0) & (g_dom <= 44.0)
        out_rgb[light_mint, 1] = (
            out_rgb[light_mint, 1] * (1.0 - strength) + cap[light_mint] * strength
        )

    if palette is not None and len(palette) > 0:
        fys, fxs = np.where(fg)
        if len(fys):
            pxs = out_rgb[fys, fxs]
            nd, ni = _nearest_palette(pxs, palette)
            sn = nd <= snap_hard
            pxs[sn] = palette[ni[sn]]
            if snap_soft > snap_hard:
                sf = (nd > snap_hard) & (nd <= snap_soft)
                ab = ((snap_soft - nd[sf]) / (snap_soft - snap_hard))[:, None] * 0.55
                pxs[sf] = pxs[sf] * (1.0 - ab) + palette[ni[sf]] * ab
            out_rgb[fys, fxs] = pxs

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(np.round(out_rgb), 0, 255).astype(np.uint8)
    rgba[fg, 3] = 255

    if min_speck > 1:
        vis = np.zeros((h, w), dtype=bool)
        for y in range(h):
            for x in range(w):
                if fg[y, x] and not vis[y, x]:
                    comp: list[tuple[int, int]] = []
                    qq: deque[tuple[int, int]] = deque([(y, x)])
                    vis[y, x] = True
                    while qq:
                        cy, cx = qq.popleft()
                        comp.append((cy, cx))
                        for dy in (-1, 0, 1):
                            for dx in (-1, 0, 1):
                                if dy or dx:
                                    ny, nx = cy + dy, cx + dx
                                    if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and not vis[ny, nx]:
                                        vis[ny, nx] = True
                                        qq.append((ny, nx))
                    if len(comp) < min_speck:
                        for cy, cx in comp:
                            rgba[cy, cx] = (0, 0, 0, 0)
    return rgba


def detect_sprite_foot_row(
    rgba: np.ndarray,
    center_x: int = 96,
    center_half_width: int | None = None,
    min_opaque_px: int = 3,
    alpha_threshold: int = 128,
) -> int | None:
    """Detect inclusive bottom foot row as the lowest row with >=min_opaque_px pixels (alpha>=alpha_threshold) in the center X band."""
    h, w, _ = rgba.shape
    opaque = rgba[:, :, 3] >= alpha_threshold
    if not np.any(opaque):
        any_fg = np.where(rgba[:, :, 3] > 0)[0]
        return int(any_fg.max()) if len(any_fg) else None
    cx_ref = center_x if 0 <= center_x < w else (w // 2)
    half_w = max(8, w // 4) if center_half_width is None else max(1, int(center_half_width))
    x0 = max(0, cx_ref - half_w)
    x1 = min(w, cx_ref + half_w + 1)
    band_counts = opaque[:, x0:x1].sum(axis=1)
    valid_rows = np.where(band_counts >= min_opaque_px)[0]
    if len(valid_rows):
        return int(valid_rows.max())
    full_counts = opaque.sum(axis=1)
    valid_full = np.where(full_counts >= min_opaque_px)[0]
    if len(valid_full):
        return int(valid_full.max())
    return int(np.where(opaque)[0].max())


def align_sprite_anchor(
    rgba: np.ndarray,
    foot_y: int = 180,
    center_x: int = 96,
    max_dy: int = 6,
    max_dx: int = 8,
    *,
    center_half_width: int | None = None,
    min_opaque_px: int = 3,
    alpha_threshold: int = 128,
    diagnostics: dict[str, Any] | None = None,
    frame_label: str = "",
    emit_stdout_warning: bool = True,
) -> np.ndarray:
    """Shift RGBA sprite by bounded integer pixels to lock inclusive 0-indexed ground foot line (tier_128 y=180) and head/body axis."""
    h, w, _ = rgba.shape
    foot = detect_sprite_foot_row(
        rgba,
        center_x=center_x,
        center_half_width=center_half_width,
        min_opaque_px=min_opaque_px,
        alpha_threshold=alpha_threshold,
    )
    if foot is None:
        return rgba
    fg = rgba[:, :, 3] >= alpha_threshold
    if not np.any(fg):
        fg = rgba[:, :, 3] > 0
    band = fg[max(0, foot - 119) : max(0, foot - 81), :]
    row_centers: list[float] = []
    for row in band:
        ix = np.where(row)[0]
        if len(ix) >= 14:
            longest = max(np.split(ix, np.where(np.diff(ix) > 1)[0] + 1), key=len)
            if len(longest) >= 14:
                row_centers.append(0.5 * float(longest[0] + longest[-1]))
    cx = int(round(float(np.median(row_centers)))) if row_centers else center_x
    raw_dy = foot_y - foot
    dy = max(-max_dy, min(max_dy, raw_dy))
    dx = max(-max_dx, min(max_dx, center_x - cx))
    clamped = abs(raw_dy) > max_dy
    warn_msg: str | None = None
    if clamped:
        prefix = f"{frame_label}: " if frame_label else ""
        warn_msg = (
            f"[ALIGN_CLAMP_WARN] {prefix}foot_y shift clamped: detected foot={foot}, "
            f"target={foot_y}, raw_dy={raw_dy} exceeds max_dy={max_dy} "
            f"(applied dy={dy}, residual={raw_dy - dy}px)"
        )
        if emit_stdout_warning:
            print(warn_msg)
    if diagnostics is not None:
        diagnostics.update(
            {
                "detected_foot_y": foot,
                "target_foot_y": foot_y,
                "raw_dy": raw_dy,
                "applied_dy": dy,
                "max_dy": max_dy,
                "clamped": clamped,
                "residual_dy": raw_dy - dy,
            }
        )
        if warn_msg is not None:
            diagnostics["warning"] = warn_msg
    if dx == 0 and dy == 0:
        return rgba
    shifted = np.zeros_like(rgba)
    sy0, sy1 = max(0, -dy), min(h, h - dy)
    sx0, sx1 = max(0, -dx), min(w, w - dx)
    shifted[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = rgba[sy0:sy1, sx0:sx1]
    return shifted


def load_palette(paths: Sequence[str | pathlib.Path]) -> np.ndarray | None:
    """Extract unique opaque RGB colors from canonical input keyframes only."""
    chunks: list[np.ndarray] = []
    for p in paths:
        with Image.open(p) as im:
            arr = np.asarray(im.convert("RGBA"))
        opaque = arr[arr[:, :, 3] >= 200][:, :3]
        if len(opaque):
            chunks.append(opaque)
    if not chunks:
        return None
    return np.unique(np.concatenate(chunks, axis=0), axis=0).astype(np.float32)


def inspect_frames_qa(frames: Sequence[Image.Image], green_thr: int = 30) -> dict:
    """Compute residual green counts, border clipping touches, and adjacent duplicate checks."""
    per_green: list[int] = []
    top_touch: list[int] = []
    bot_touch: list[int] = []
    left_touch: list[int] = []
    right_touch: list[int] = []
    dup_pairs: list[list[int]] = []
    prev_arr: np.ndarray | None = None

    for idx, im in enumerate(frames):
        arr = np.asarray(im.convert("RGBA"))
        alpha = arr[:, :, 3] > 0
        fg = arr[alpha]
        if len(fg):
            g_dom = fg[:, 1].astype(np.int32) - np.maximum(fg[:, 0].astype(np.int32), fg[:, 2].astype(np.int32))
            per_green.append(int((g_dom > green_thr).sum()))
        else:
            per_green.append(0)
        if np.any(alpha[0, :]):
            top_touch.append(idx)
        if np.any(alpha[-1, :]):
            bot_touch.append(idx)
        if np.any(alpha[:, 0]):
            left_touch.append(idx)
        if np.any(alpha[:, -1]):
            right_touch.append(idx)
        if prev_arr is not None and np.array_equal(arr, prev_arr):
            dup_pairs.append([idx - 1, idx])
        prev_arr = arr

    total_g = int(sum(per_green))
    n = len(frames)
    return {
        "frame_count": n,
        "green_threshold": green_thr,
        "total_strong_green_px": total_g,
        "avg_strong_green_px": round(total_g / n, 3) if n else 0.0,
        "per_frame_strong_green": per_green,
        "top_edge_touch_frames": top_touch,
        "bottom_edge_touch_frames": bot_touch,
        "left_edge_touch_frames": left_touch,
        "right_edge_touch_frames": right_touch,
        "adjacent_duplicate_pairs": dup_pairs,
        "has_adjacent_duplicate": bool(dup_pairs),
    }


def save_spritesheet(frames: Sequence[Image.Image], out_path: pathlib.Path, cols: int) -> tuple[int, int]:
    """Save equal-sized RGBA frames onto a lossless transparent PNG grid."""
    if not frames:
        raise ValueError("Cannot save empty spritesheet.")
    cw, ch = frames[0].size
    cols = max(1, min(int(cols), len(frames)))
    rows = int(math.ceil(len(frames) / cols))
    sheet = Image.new("RGBA", (cw * cols, ch * rows), (0, 0, 0, 0))
    for k, im in enumerate(frames):
        sheet.paste(im, ((k % cols) * cw, (k // cols) * ch))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")
    return sheet.size


def _load_font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def save_qa_gif(
    frames: Sequence[Image.Image],
    out_path: pathlib.Path,
    zoom: int = 2,
    crop_box: tuple[int, int, int, int] | None = None,
    duration_ms: int = 65,
    end_hold_ms: int = 0,
    title: str = "Plan-B QA (Green | Magenta)",
) -> None:
    """Save a 2-column integer-NEAREST green|magenta QA animation."""
    if not frames:
        raise ValueError("Cannot save empty QA GIF.")
    font = _load_font(13)
    sample = frames[0].crop(crop_box) if crop_box else frames[0]
    tw, th = sample.size[0] * zoom, sample.size[1] * zoom
    header = 34
    gif_frames: list[Image.Image] = []
    for i, im in enumerate(frames):
        cropped = im.crop(crop_box) if crop_box else im
        up = cropped.resize((tw, th), Image.Resampling.NEAREST)
        panel = Image.new("RGB", (tw * 2 + 2, header + th), DEFAULT_DARK_BG)
        gb = Image.new("RGB", (tw, th), DEFAULT_GREEN_RGB)
        mb = Image.new("RGB", (tw, th), DEFAULT_MAGENTA_RGB)
        gb.paste(up, (0, 0), up)
        mb.paste(up, (0, 0), up)
        panel.paste(gb, (0, header))
        panel.paste(mb, (tw + 2, header))
        dr = ImageDraw.Draw(panel)
        dr.text((10, 8), f"{title}   #{i + 1:02d}/{len(frames):02d}", fill=(240, 244, 250), font=font)
        gif_frames.append(panel)
    durations = [duration_ms] * len(gif_frames)
    if end_hold_ms > 0:
        durations[-1] = duration_ms + end_hold_ms
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gif_frames[0].save(
        out_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=durations,
        loop=0,
        disposal=2,
    )


def find_ffmpeg(explicit: str | None = None) -> str:
    if explicit and pathlib.Path(explicit).is_file():
        return explicit
    env_bin = os.environ.get(DEFAULT_FFMPEG_ENV, "").strip()
    if env_bin and pathlib.Path(env_bin).is_file():
        return env_bin
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    raise FileNotFoundError("ffmpeg not found; pass --ffmpeg, set FFMPEG_BIN, or add ffmpeg to PATH.")


def find_ffprobe(explicit: str | None = None, ffmpeg_path: str | None = None) -> str | None:
    if explicit and pathlib.Path(explicit).is_file():
        return explicit
    on_path = shutil.which("ffprobe")
    if on_path:
        return on_path
    ref_ffmpeg = ffmpeg_path or os.environ.get(DEFAULT_FFMPEG_ENV, "").strip()
    if ref_ffmpeg:
        fp = pathlib.Path(ref_ffmpeg)
        for name in ("ffprobe.exe", "ffprobe"):
            sib = fp.with_name(name)
            if sib.is_file():
                return str(sib)
    return None


def probe_video_metadata(
    video_path: pathlib.Path,
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Probe resolution, fps, duration, pixel format, and color tags via ffprobe or ffmpeg -i."""
    vp = pathlib.Path(video_path)
    if not vp.is_file():
        raise FileNotFoundError(f"Video file not found: {vp}")
    ffp = find_ffprobe(ffprobe_path, ffmpeg_path=ffmpeg_path)
    if ffp:
        cmd = [ffp, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(vp)]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            vstreams = [s for s in data.get("streams", []) if s.get("codec_type") == "video"]
            astreams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
            vs = vstreams[0] if vstreams else {}
            fmt = data.get("format", {})
            rate_str = str(vs.get("avg_frame_rate") or vs.get("r_frame_rate") or "24/1")
            if "/" in rate_str:
                num, den = rate_str.split("/", 1)
                fps = float(num) / max(1.0, float(den))
            else:
                fps = float(rate_str)
            dur = float(vs.get("duration") or fmt.get("duration") or 0.0)
            nb_raw = vs.get("nb_frames")
            nb_frames = int(nb_raw) if (nb_raw is not None and str(nb_raw).isdigit()) else int(round(dur * fps))
            return {
                "probe_backend": "ffprobe",
                "width": int(vs.get("width", 0)),
                "height": int(vs.get("height", 0)),
                "fps": round(fps, 4),
                "duration_sec": round(dur, 4),
                "nb_frames": nb_frames,
                "codec": str(vs.get("codec_name", "")),
                "pix_fmt": str(vs.get("pix_fmt", "yuv420p")),
                "color_range": str(vs.get("color_range", "")),
                "color_space": str(vs.get("color_space", "")),
                "color_primaries": str(vs.get("color_primaries", "")),
                "color_transfer": str(vs.get("color_transfer", "")),
                "has_audio": bool(astreams),
            }

    exe = find_ffmpeg(ffmpeg_path)
    proc = subprocess.run(
        [exe, "-hide_banner", "-i", str(vp)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
        check=False,
    )
    info = proc.stderr or ""
    dur = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))
    v_line = ""
    has_audio = False
    for line in info.splitlines():
        if "Stream #" in line and "Video:" in line and not v_line:
            v_line = line
        if "Stream #" in line and "Audio:" in line:
            has_audio = True
    if not v_line:
        raise RuntimeError(f"ffmpeg_probe_failed: unable to parse video stream metadata (rc={proc.returncode})")
    m_res = re.search(r",\s*(\d{2,5})x(\d{2,5})(?:\s|\[|,)", v_line)
    width = int(m_res.group(1)) if m_res else 0
    height = int(m_res.group(2)) if m_res else 0
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", v_line)
    fps = float(m_fps.group(1)) if m_fps else 24.0
    m_codec = re.search(r"Video:\s*([A-Za-z0-9_]+)", v_line)
    codec = m_codec.group(1) if m_codec else ""
    m_pix = re.search(r"Video:[^,]+,\s*([a-z0-9_]+)(?:\(([^)]*)\))?", v_line)
    pix_fmt = m_pix.group(1) if m_pix else "yuv420p"
    color_range = ""
    color_space = ""
    color_primaries = ""
    color_transfer = ""
    if m_pix and m_pix.group(2):
        parts = [p.strip() for p in m_pix.group(2).split(",")]
        for tok in parts:
            if tok in ("tv", "pc", "mpeg", "jpeg"):
                color_range = tok
            elif "/" in tok:
                cparts = [c.strip() for c in tok.split("/")]
                if len(cparts) >= 1:
                    color_space = cparts[0]
                if len(cparts) >= 2:
                    color_primaries = cparts[1]
                if len(cparts) >= 3:
                    color_transfer = cparts[2]
    return {
        "probe_backend": "ffmpeg_parse",
        "width": width,
        "height": height,
        "fps": round(fps, 4),
        "duration_sec": round(dur, 4),
        "nb_frames": int(round(dur * fps)),
        "codec": codec,
        "pix_fmt": pix_fmt,
        "color_range": color_range,
        "color_space": color_space,
        "color_primaries": color_primaries,
        "color_transfer": color_transfer,
        "has_audio": has_audio,
    }


def _foreground_mask_green_rgb(rgb: np.ndarray, *, gdom_thr: int = 38, g_thr: int = 95) -> np.ndarray:
    """Fast deterministic non-green foreground mask for #00B140 green-screen video frames."""
    arr = rgb.astype(np.int16)
    h, w = arr.shape[:2]
    gdom = arr[:, :, 1] - np.maximum(arr[:, :, 0], arr[:, :, 2])
    fg = ~((gdom > gdom_thr) & (arr[:, :, 1] > g_thr))
    b = max(1, min(4, h // 16, w // 16))
    fg[:b, :] = False
    fg[-b:, :] = False
    fg[:, :b] = False
    fg[:, -b:] = False
    return fg


def _sample_corner_bg_rgb(rgb: np.ndarray) -> list[int]:
    h, w = rgb.shape[:2]
    p = max(2, min(20, h // 8, w // 8))
    corners = np.concatenate(
        [
            rgb[:p, :p].reshape(-1, 3),
            rgb[:p, -p:].reshape(-1, 3),
            rgb[-p:, :p].reshape(-1, 3),
            rgb[-p:, -p:].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(corners, axis=0)
    return [int(round(float(v))) for v in med]


def analyze_v2v_base_timeline(
    frames: Sequence[np.ndarray | pathlib.Path],
    *,
    fps: float = 24.0,
    stance_iou_thresh: float = 0.92,
    stance_lock_iou_thresh: float = 0.98,
    action_iou_max: float = 0.65,
) -> dict[str, Any]:
    """Analyze a green-screen base combat video to detect the final-strike freeze plateau & retraction ramp."""
    n = len(frames)
    if n < 12:
        raise ValueError(f"Expected at least 12 frames for V2V base timeline analysis, got {n}.")

    def _load_rgb(item: np.ndarray | pathlib.Path) -> np.ndarray:
        if isinstance(item, np.ndarray):
            return item[:, :, :3].astype(np.uint8)
        with Image.open(item) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    first_full = _load_rgb(frames[0])
    h_full, w_full = first_full.shape[:2]
    stride = max(1, w_full // 320)
    bg_f0 = _sample_corner_bg_rgb(first_full)
    fg0_full = _foreground_mask_green_rgb(first_full)
    fg0_small = _foreground_mask_green_rgb(first_full[::stride, ::stride])
    proc_h, proc_w = fg0_small.shape

    iou_curve: list[float] = []
    delta_curve: list[float] = []
    tip_curve: list[int] = []
    prev_small: np.ndarray | None = None
    last_full = first_full

    for idx, item in enumerate(frames):
        rgb = first_full if idx == 0 else _load_rgb(item)
        if idx == n - 1:
            last_full = rgb
        small = rgb[::stride, ::stride]
        fg = fg0_small if idx == 0 else _foreground_mask_green_rgb(small)
        inter = int((fg & fg0_small).sum())
        union = int((fg | fg0_small).sum())
        iou_curve.append(round(float(inter) / float(max(1, union)), 4))

        sf = small.astype(np.float32)
        delta_curve.append(0.0 if prev_small is None else round(float(np.abs(sf - prev_small).mean()), 4))
        prev_small = sf

        _, xs = np.where(fg)
        tip_curve.append(int(xs.max()) if len(xs) else 0)

    fg_last_full = _foreground_mask_green_rgb(last_full)
    iou_f0_flast_full = round(
        float((fg0_full & fg_last_full).sum()) / float(max(1, (fg0_full | fg_last_full).sum())),
        4,
    )
    bg_flast = _sample_corner_bg_rgb(last_full)

    # Locate the final active action segment and subsequent retraction back to ready stance.
    low_indices = [i for i, v in enumerate(iou_curve) if v < float(action_iou_max)]
    last_low_iou = low_indices[-1] if low_indices else max(1, int(0.75 * n))

    retract_end = n - 1
    for i in range(last_low_iou + 1, n):
        if iou_curve[i] >= float(stance_iou_thresh):
            retract_end = i
            break

    stance_lock_idx: int | None = None
    for i in range(retract_end, n):
        if iou_curve[i] >= float(stance_lock_iou_thresh):
            stance_lock_idx = i
            break

    # Detect the longest contiguous low-motion freeze plateau near the final strike's deepest lunge.
    search_lo = max(1, min(last_low_iou - 2, int(0.45 * n)))
    fin_slice = iou_curve[search_lo : last_low_iou + 1]
    min_iou = min(fin_slice)
    max_tip = max(tip_curve[search_lo : last_low_iou + 1])

    retract_deltas = delta_curve[last_low_iou : min(n, retract_end + 1)]
    active_med = float(np.median(retract_deltas)) if retract_deltas else 2.0
    low_motion_thr = max(1.35, 0.65 * active_med)
    tip_tol = max(4, int(round(0.015 * proc_w)))

    best_run = (-1, -1)
    cur_start = -1
    for i in range(search_lo, last_low_iou + 1):
        is_hold = (
            (iou_curve[i] <= min_iou + 0.05)
            and (abs(tip_curve[i] - max_tip) <= tip_tol)
            and (delta_curve[i] <= low_motion_thr)
        )
        if is_hold:
            if cur_start < 0:
                cur_start = i
            if (i - cur_start) > (best_run[1] - best_run[0]):
                best_run = (cur_start, i)
        else:
            cur_start = -1

    if best_run[0] < 0 or (best_run[1] - best_run[0] + 1) < 3:
        # Fallback: longest run near minimum IoU regardless of motion threshold.
        cur_start = -1
        best_run = (-1, -1)
        for i in range(search_lo, last_low_iou + 1):
            if iou_curve[i] <= min_iou + 0.05:
                if cur_start < 0:
                    cur_start = i
                if (i - cur_start) > (best_run[1] - best_run[0]):
                    best_run = (cur_start, i)
            else:
                cur_start = -1

    if best_run[0] < 0:
        peak_i = search_lo + int(np.argmin(fin_slice))
        best_run = (peak_i, min(last_low_iou, peak_i + 1))

    fs, fe = best_run
    retract_start = min(n - 1, fe + 1)
    tail_hold_start = stance_lock_idx if stance_lock_idx is not None else retract_end
    tail_hold_frames = max(0, n - tail_hold_start) if iou_curve[tail_hold_start] >= float(stance_iou_thresh) else 0

    return {
        "n_frames": n,
        "fps": float(fps),
        "width": w_full,
        "height": h_full,
        "duration_sec": round(n / float(fps), 4),
        "freeze_start": int(fs),
        "freeze_end": int(fe),
        "freeze_frames": int(fe - fs + 1),
        "retract_start": int(retract_start),
        "retract_end": int(retract_end),
        "retract_end_sec": round(retract_end / float(fps), 4),
        "stance_lock_idx": int(stance_lock_idx) if stance_lock_idx is not None else None,
        "stance_lock_sec": round(stance_lock_idx / float(fps), 4) if stance_lock_idx is not None else None,
        "tail_hold_frames": int(tail_hold_frames),
        "tail_hold_sec": round(tail_hold_frames / float(fps), 4),
        "iou_f0_flast": iou_f0_flast_full,
        "bg_f0_rgb": bg_f0,
        "bg_flast_rgb": bg_flast,
        "low_motion_threshold": round(low_motion_thr, 4),
        "iou_curve": iou_curve,
        "delta_curve": delta_curve,
        "tip_curve": tip_curve,
    }


def build_v2v_base_frame_plan(
    timeline: dict[str, Any],
    *,
    fps: float | None = None,
    freeze_start: int | None = None,
    freeze_end: int | None = None,
    keep_freeze_frames: int | None = None,
    min_freeze_keep: int = 4,
    target_retract_end_sec: float = 5.0,
    min_tail_hold_sec: float = 0.70,
    max_settle_frames: int = 4,
    tail_stance_source: str = "best",
) -> dict[str, Any]:
    """Compute a length-preserving source-frame index plan that shortens the final-strike freeze hold
    so retraction finishes around `target_retract_end_sec` (<= 5.15s) with `>= min_tail_hold_sec`
    of static ready stance at the tail.
    """
    n = int(timeline["n_frames"])
    eff_fps = float(fps if fps is not None else timeline.get("fps", 24.0))
    iou_curve: list[float] = list(timeline["iou_curve"])
    delta_curve: list[float] = list(timeline["delta_curve"])

    fs = int(timeline["freeze_start"] if freeze_start is None else freeze_start)
    fe = int(timeline["freeze_end"] if freeze_end is None else freeze_end)
    if not (0 < fs <= fe < n - 1):
        raise ValueError(f"Invalid freeze window [{fs}, {fe}] for {n}-frame clip.")
    freeze_len = fe - fs + 1

    retract_end = int(timeline["retract_end"])
    if retract_end <= fe:
        retract_end = min(n - 1, fe + 1)

    # Pick the cleanest ready-stance frame for the tail hold (IoU >= 0.985, or f0 fallback).
    if tail_stance_source not in ("best", "f0"):
        raise ValueError("tail_stance_source must be 'best' or 'f0'.")
    if tail_stance_source == "f0":
        tail_stance_idx = 0
        settle_end_idx = retract_end
    else:
        tail_candidates = range(retract_end, n)
        best_tail = max(tail_candidates, key=lambda idx: iou_curve[idx])
        if iou_curve[best_tail] >= 0.985:
            tail_stance_idx = int(best_tail)
            # First frame reaching >= 0.985 lets us settle briskly without late idle micro-jitter.
            first_lock = next((idx for idx in range(retract_end, n) if iou_curve[idx] >= 0.985), best_tail)
            settle_end_idx = int(first_lock)
        else:
            tail_stance_idx = 0
            settle_end_idx = retract_end

    # Build smooth post-retraction settle frames `(retract_end .. settle_end_idx]`.
    settle_raw_span = max(0, settle_end_idx - retract_end)
    if settle_raw_span == 0:
        settle_frames: list[int] = []
    elif settle_raw_span <= max(1, int(max_settle_frames)):
        settle_frames = list(range(retract_end + 1, settle_end_idx + 1))
    else:
        grid = np.linspace(retract_end + 1, settle_end_idx, int(max_settle_frames), endpoint=True)
        settle_frames = sorted({int(round(v)) for v in grid})
        if settle_frames[-1] != settle_end_idx:
            settle_frames[-1] = settle_end_idx
    if tail_stance_idx == 0 and (not settle_frames or settle_frames[-1] != 0):
        settle_frames.append(0)
    elif tail_stance_idx != settle_end_idx and iou_curve[tail_stance_idx] > iou_curve[settle_end_idx]:
        settle_frames.append(tail_stance_idx)

    prefix_frames = list(range(0, fs))
    retract_frames = list(range(fe + 1, retract_end + 1))

    # Determine how many frames to retain inside [fs, fe].
    min_tail_frames = max(1, int(math.ceil(float(min_tail_hold_sec) * eff_fps)))
    target_complete_idx = min(int(round(float(target_retract_end_sec) * eff_fps)), n - min_tail_frames)
    fixed_non_freeze = len(prefix_frames) + len(retract_frames) + len(settle_frames)
    budget_for_freeze = target_complete_idx - fixed_non_freeze

    if keep_freeze_frames is not None:
        k_keep = max(1, min(freeze_len, int(keep_freeze_frames)))
    else:
        k_keep = max(int(min_freeze_keep), min(freeze_len, budget_for_freeze))
        if fixed_non_freeze + k_keep > n - min_tail_frames:
            k_keep = max(1, min(freeze_len, (n - min_tail_frames) - fixed_non_freeze))

    if fixed_non_freeze + k_keep > n:
        raise ValueError(
            f"Cannot fit {fixed_non_freeze} non-freeze frames + {k_keep} freeze frames into {n}-frame total budget."
        )

    # Select `k_keep` strictly increasing frames across [fs, fe] weighted by cumulative motion arc
    # so subtle settling (e.g. ponytail drop) is preserved while dead-static duplicate frames are dropped.
    if k_keep >= freeze_len:
        kept_freeze = list(range(fs, fe + 1))
    elif k_keep == 1:
        kept_freeze = [fs]
    else:
        local_arc = [0.0]
        for idx in range(fs + 1, fe + 1):
            local_arc.append(local_arc[-1] + max(float(delta_curve[idx]), 0.05))
        targets = np.linspace(0.0, local_arc[-1], k_keep, endpoint=True)
        local_picked = _solve_strict_monotonic(local_arc, list(range(freeze_len)), targets)
        kept_freeze = [fs + offset for offset in local_picked]

    active_seq = prefix_frames + kept_freeze + retract_frames + settle_frames
    retract_complete_idx = len(active_seq) - 1
    tail_pad_count = n - len(active_seq)
    frame_plan = active_seq + [tail_stance_idx] * tail_pad_count
    assert len(frame_plan) == n

    # Find earliest frame in the new sequence where retraction has reached >= 0.92 and >= 0.98.
    new_ious = [1.0 if src_i == 0 else float(iou_curve[src_i]) for src_i in frame_plan]
    new_retract_start_idx = len(prefix_frames) + len(kept_freeze)
    new_retract_92_idx = next(
        (i for i in range(new_retract_start_idx, n) if new_ious[i] >= 0.92),
        retract_complete_idx,
    )
    new_retract_98_idx = next(
        (i for i in range(new_retract_start_idx, n) if new_ious[i] >= 0.98),
        retract_complete_idx,
    )
    static_tail_frames = n - new_retract_98_idx

    return {
        "n_frames": n,
        "fps": eff_fps,
        "freeze_window_src": [fs, fe],
        "freeze_frames_before": freeze_len,
        "freeze_frames_after": len(kept_freeze),
        "freeze_frames_removed": freeze_len - len(kept_freeze),
        "kept_freeze_src_indices": kept_freeze,
        "retract_src_window": [fe + 1, retract_end],
        "settle_src_indices": settle_frames,
        "tail_stance_src_index": int(tail_stance_idx),
        "tail_pad_frames": int(tail_pad_count),
        "new_retract_start_idx": int(new_retract_start_idx),
        "new_retract_92_idx": int(new_retract_92_idx),
        "new_retract_92_sec": round(new_retract_92_idx / eff_fps, 4),
        "new_retract_complete_idx": int(new_retract_98_idx),
        "new_retract_complete_sec": round(new_retract_98_idx / eff_fps, 4),
        "new_tail_hold_frames": int(static_tail_frames),
        "new_tail_hold_sec": round(static_tail_frames / eff_fps, 4),
        "expected_iou_f0_flast": round(new_ious[-1], 4),
        "frame_plan": frame_plan,
    }


def render_v2v_base_trim_strip(
    orig_frame_paths: Sequence[pathlib.Path],
    frame_plan: Sequence[int],
    plan_meta: dict[str, Any],
    timeline: dict[str, Any],
    out_path: pathlib.Path,
    *,
    start_sec: float = 4.0,
    num_samples: int = 12,
) -> pathlib.Path:
    """Render a side-by-side timeline strip comparing original vs trimmed V2V base across [start_sec..end]."""
    n = len(orig_frame_paths)
    fps = float(plan_meta["fps"])
    f_start = max(0, min(n - 2, int(round(start_sec * fps))))
    sample_indices = sorted({int(round(v)) for v in np.linspace(f_start, n - 1, num_samples, endpoint=True)})

    # Compute tight character crop box from frame 0 + peak freeze frame for crisp comparison panels.
    with Image.open(orig_frame_paths[0]) as im0:
        arr0 = np.asarray(im0.convert("RGB"))
    h_full, w_full = arr0.shape[:2]
    fg_union = _foreground_mask_green_rgb(arr0)
    fs = int(plan_meta["freeze_window_src"][0])
    with Image.open(orig_frame_paths[min(n - 1, fs)]) as im_fs:
        fg_union |= _foreground_mask_green_rgb(np.asarray(im_fs.convert("RGB")))
    ys, xs = np.where(fg_union)
    if len(xs):
        pad_x = max(32, int(0.08 * w_full))
        pad_y = max(24, int(0.08 * h_full))
        cx0 = max(0, int(xs.min()) - pad_x)
        cy0 = max(0, int(ys.min()) - pad_y)
        cx1 = min(w_full, int(xs.max()) + pad_x)
        cy1 = min(h_full, int(ys.max()) + pad_y)
    else:
        cx0, cy0, cx1, cy1 = 0, 0, w_full, h_full

    tw = 196
    th = max(124, int(round(tw * (cy1 - cy0) / max(1, cx1 - cx0))))
    pad = 10
    header_h = 66
    row_lbl_h = 24
    footer_h = 34
    cols = len(sample_indices)
    cw = pad + cols * (tw + pad)
    ch = header_h + 2 * (row_lbl_h + th + 24) + footer_h

    canvas = Image.new("RGB", (cw, ch), (18, 20, 26))
    dr = ImageDraw.Draw(canvas)
    f_hdr = _load_font(16)
    f_lbl = _load_font(13)
    f_sm = _load_font(11)

    fs0, fe0 = plan_meta["freeze_window_src"]
    dr.text(
        (pad, 10),
        f"prep-v2v-base 零积分预处理前后对比 ({start_sec:.1f}s ~ {n / fps:.1f}s 末段收剑窗口)",
        fill=(250, 238, 202),
        font=f_hdr,
    )
    dr.text(
        (pad, 36),
        f"压短第3段前刺定格 [f={fs0}..{fe0}] ({plan_meta['freeze_frames_before']}f -> {plan_meta['freeze_frames_after']}f)，"
        f"收剑提前至 {plan_meta['new_retract_complete_sec']:.2f}s 完成，片尾补齐 {plan_meta['new_tail_hold_sec']:.2f}s 静止起手架势",
        fill=(158, 226, 192),
        font=f_lbl,
    )

    rows = [
        (
            f"Source clip ({n / fps:.1f}s, freeze ends at {fe0 / fps:.2f}s, retract ends at {timeline.get('stance_lock_sec') or timeline['retract_end_sec']:.2f}s)",
            (255, 165, 130),
            False,
        ),
        (
            f"Trimmed V2V base (retract {plan_meta['new_retract_complete_sec']:.2f}s <= 5.15s, tail hold {plan_meta['new_tail_hold_sec']:.2f}s >= 0.55s)",
            (130, 240, 175),
            True,
        ),
    ]
    iou_curve = timeline["iou_curve"]

    for r_i, (r_title, r_col, is_new) in enumerate(rows):
        ry = header_h + r_i * (row_lbl_h + th + 24)
        dr.text((pad, ry + 2), r_title, fill=r_col, font=f_lbl)
        py = ry + row_lbl_h
        for c_i, out_idx in enumerate(sample_indices):
            px = pad + c_i * (tw + pad)
            src_idx = frame_plan[out_idx] if is_new else out_idx
            with Image.open(orig_frame_paths[src_idx]) as im_s:
                tile = im_s.convert("RGB").crop((cx0, cy0, cx1, cy1)).resize((tw, th), Image.Resampling.BOX)
            canvas.paste(tile, (px, py))
            iou_v = 1.0 if src_idx == 0 else float(iou_curve[src_idx])
            if not is_new and fs0 <= src_idx <= fe0:
                outline = (240, 82, 82)
                tag = "FREEZE"
            elif is_new and out_idx >= plan_meta["new_retract_complete_idx"]:
                outline = (64, 224, 132)
                tag = "HOLD"
            elif iou_v >= 0.92:
                outline = (92, 198, 245)
                tag = "STANCE"
            else:
                outline = (110, 118, 130)
                tag = "ACT"
            dr.rectangle([px, py, px + tw - 1, py + th - 1], outline=outline, width=2)
            dr.text(
                (px + 2, py + th + 3),
                f"{out_idx / fps:.2f}s #{out_idx:03d}(s{src_idx:03d}) {tag} {iou_v:.2f}",
                fill=(215, 222, 232),
                font=f_sm,
            )

    dr.text(
        (pad, ch - 24),
        f"Resolution: {timeline['width']}x{timeline['height']} @ {fps:.2f}fps ({n}f = {n / fps:.2f}s)  |  "
        f"IoU(f0,f_last)={plan_meta['expected_iou_f0_flast']:.4f}  |  "
        f"Green BG median={timeline['bg_f0_rgb']}",
        fill=(195, 206, 218),
        font=f_lbl,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def _encode_frames_to_mp4(
    frame_paths: Sequence[pathlib.Path],
    frame_plan: Sequence[int],
    out_mp4: pathlib.Path,
    *,
    fps: float,
    src_meta: dict[str, Any],
    ffmpeg_path: str | None = None,
    crf: int = 14,
    timeout_s: int = 120,
) -> None:
    """Re-sequence extracted RGB frames into a clean H.264 yuv420p MP4 matching source fps/res/green screen."""
    exe = find_ffmpeg(ffmpeg_path)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="p2_v2v_seq_") as td:
        seq_dir = pathlib.Path(td)
        for out_i, src_i in enumerate(frame_plan):
            dst = seq_dir / f"seq_{out_i:04d}.png"
            shutil.copy2(frame_paths[int(src_i)], dst)

        c_space = str(src_meta.get("color_space") or "")
        c_prim = str(src_meta.get("color_primaries") or "")
        c_trc = str(src_meta.get("color_transfer") or "")
        c_range = str(src_meta.get("color_range") or "tv")
        matrix_map = {
            "bt709": "bt709",
            "smpte170m": "bt601",
            "bt470bg": "bt601",
            "fcc": "fcc",
        }
        out_matrix = matrix_map.get(c_space, "bt709")
        vf = f"scale=in_range=full:out_range={'pc' if c_range in ('pc', 'jpeg') else 'tv'}:out_color_matrix={out_matrix}"

        cmd = [
            exe,
            "-y",
            "-v",
            "error",
            "-framerate",
            f"{fps:.6g}",
            "-i",
            str(seq_dir / "seq_%04d.png"),
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-crf",
            str(int(crf)),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-r",
            f"{fps:.6g}",
        ]
        if c_space in ("bt709", "smpte170m", "bt470bg", "bt2020nc"):
            cmd.extend(["-colorspace", c_space])
        if c_prim in ("bt709", "smpte170m", "bt470bg", "bt2020"):
            cmd.extend(["-color_primaries", c_prim])
        if c_trc in ("bt709", "smpte170m", "iec61966-2-1", "linear"):
            cmd.extend(["-color_trc", c_trc])
        cmd.extend(["-color_range", "pc" if c_range in ("pc", "jpeg") else "tv", "-an", "-movflags", "+faststart", str(out_mp4)])

        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_s, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed (rc={proc.returncode})")


def prepare_v2v_base_video(
    input_video: pathlib.Path,
    out_video: pathlib.Path,
    *,
    out_strip: pathlib.Path | None = None,
    out_report: pathlib.Path | None = None,
    frames_dir: pathlib.Path | None = None,
    freeze_start: int | None = None,
    freeze_end: int | None = None,
    keep_freeze_frames: int | None = None,
    min_freeze_keep: int = 4,
    target_retract_end_sec: float = 5.0,
    min_tail_hold_sec: float = 0.70,
    max_retract_end_sec: float = 5.15,
    min_verified_tail_hold_sec: float = 0.55,
    min_verified_iou: float = 0.98,
    tail_stance_source: str = "best",
    crf: int = 14,
    ffmpeg_path: str | None = None,
) -> dict[str, Any]:
    """End-to-end offline zero-credit V2V base preprocessor with post-encode verification."""
    in_vp = pathlib.Path(input_video)
    out_vp = pathlib.Path(out_video)
    if in_vp.resolve() == out_vp.resolve():
        raise ValueError("out_video must be a different path from input_video (never overwrite source base clip).")

    src_meta = probe_video_metadata(in_vp, ffmpeg_path=ffmpeg_path)
    fps = float(src_meta["fps"]) or 24.0

    tmp_ctx = None
    if frames_dir is not None and pathlib.Path(frames_dir).is_dir():
        f_list = sorted(pathlib.Path(frames_dir).glob("raw_*.png")) or sorted(pathlib.Path(frames_dir).glob("frame_*.png")) or sorted(pathlib.Path(frames_dir).glob("*.png"))
    else:
        f_list = []
    if not f_list:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="p2_v2v_in_")
        f_list = extract_video_frames(in_vp, pathlib.Path(tmp_ctx.name), ffmpeg_path=ffmpeg_path, force=True)

    try:
        timeline = analyze_v2v_base_timeline(f_list, fps=fps)
        plan = build_v2v_base_frame_plan(
            timeline,
            fps=fps,
            freeze_start=freeze_start,
            freeze_end=freeze_end,
            keep_freeze_frames=keep_freeze_frames,
            min_freeze_keep=min_freeze_keep,
            target_retract_end_sec=target_retract_end_sec,
            min_tail_hold_sec=min_tail_hold_sec,
            tail_stance_source=tail_stance_source,
        )
        _encode_frames_to_mp4(
            f_list,
            plan["frame_plan"],
            out_vp,
            fps=fps,
            src_meta=src_meta,
            ffmpeg_path=ffmpeg_path,
            crf=crf,
        )
        if out_strip is not None:
            render_v2v_base_trim_strip(f_list, plan["frame_plan"], plan, timeline, pathlib.Path(out_strip))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    # Post-encode verification directly on the encoded output MP4!
    out_meta = probe_video_metadata(out_vp, ffmpeg_path=ffmpeg_path)
    with tempfile.TemporaryDirectory(prefix="p2_v2v_verify_") as vtd:
        out_frames = extract_video_frames(out_vp, pathlib.Path(vtd), ffmpeg_path=ffmpeg_path, force=True)
        out_timeline = analyze_v2v_base_timeline(out_frames, fps=float(out_meta["fps"]) or fps)
        # Measure actual verified retract completion (first frame after freeze reaching IoU >= 0.98)
        out_ious = out_timeline["iou_curve"]
        n_out = len(out_frames)
        out_fps = float(out_meta["fps"]) or fps
        ver_retract_98_idx = next(
            (i for i in range(int(plan["new_retract_start_idx"]), n_out) if out_ious[i] >= 0.98),
            n_out - 1,
        )
        ver_retract_98_sec = round(ver_retract_98_idx / out_fps, 4)
        ver_tail_hold_frames = n_out - ver_retract_98_idx
        ver_tail_hold_sec = round(ver_tail_hold_frames / out_fps, 4)
        bg_delta = [abs(int(out_timeline["bg_f0_rgb"][c]) - int(timeline["bg_f0_rgb"][c])) for c in range(3)]

    failures: list[str] = []
    if out_meta["width"] != src_meta["width"] or out_meta["height"] != src_meta["height"]:
        failures.append(
            f"Resolution mismatch: out={out_meta['width']}x{out_meta['height']} vs src={src_meta['width']}x{src_meta['height']}."
        )
    if abs(float(out_meta["fps"]) - float(src_meta["fps"])) > 0.05:
        failures.append(f"FPS mismatch: out={out_meta['fps']} vs src={src_meta['fps']}.")
    if n_out != int(timeline["n_frames"]):
        failures.append(f"Frame count mismatch: out={n_out} vs src={timeline['n_frames']}.")
    if ver_retract_98_sec > float(max_retract_end_sec):
        failures.append(
            f"Verified retract complete time {ver_retract_98_sec:.3f}s exceeds {max_retract_end_sec:.2f}s."
        )
    if ver_tail_hold_sec < float(min_verified_tail_hold_sec):
        failures.append(
            f"Verified static tail hold {ver_tail_hold_sec:.3f}s < {min_verified_tail_hold_sec:.2f}s."
        )
    if float(out_timeline["iou_f0_flast"]) < float(min_verified_iou):
        failures.append(
            f"Verified IoU(f0, f_last)={out_timeline['iou_f0_flast']:.4f} < {min_verified_iou:.2f}."
        )
    if max(bg_delta) > 6:
        failures.append(
            f"Green-screen background RGB drifted by {bg_delta} (src={timeline['bg_f0_rgb']}, out={out_timeline['bg_f0_rgb']})."
        )

    report_base = pathlib.Path(out_report).resolve().parent if out_report is not None else out_vp.resolve().parent
    report: dict[str, Any] = {
        "passed": len(failures) == 0,
        "input_video": safe_report_path(in_vp, report_base) or in_vp.name,
        "output_video": safe_report_path(out_vp, report_base) or out_vp.name,
        "output_strip": (safe_report_path(out_strip, report_base) or pathlib.Path(out_strip).name) if out_strip is not None else None,
        "source_probe": src_meta,
        "output_probe": out_meta,
        "source_timeline": {k: v for k, v in timeline.items() if k not in ("iou_curve", "delta_curve", "tip_curve")},
        "plan": {k: v for k, v in plan.items() if k != "frame_plan"},
        "verified": {
            "frame_count": n_out,
            "duration_sec": round(n_out / out_fps, 4),
            "retract_complete_idx": int(ver_retract_98_idx),
            "retract_complete_sec": ver_retract_98_sec,
            "tail_hold_frames": int(ver_tail_hold_frames),
            "tail_hold_sec": ver_tail_hold_sec,
            "iou_f0_flast": out_timeline["iou_f0_flast"],
            "src_bg_rgb": timeline["bg_f0_rgb"],
            "out_bg_rgb": out_timeline["bg_f0_rgb"],
            "bg_rgb_max_delta": int(max(bg_delta)),
        },
        "failures": failures,
    }
    if out_report is not None:
        rp = pathlib.Path(out_report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def extract_video_frames(
    video_path: pathlib.Path,
    out_dir: pathlib.Path,
    ffmpeg_path: str | None = None,
    timeout_s: int = 120,
    force: bool = False,
) -> list[pathlib.Path]:
    """Extract lossless PNG sequence from a generated MP4 using ffmpeg with hard timeout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("frame_*.png")) or sorted(out_dir.glob("*.png"))
    if existing and not force:
        return existing
    if force:
        for old in out_dir.glob("*.png"):
            old.unlink()
    exe = find_ffmpeg(ffmpeg_path)
    cmd = [exe, "-y", "-v", "error", "-i", str(video_path), str(out_dir / "frame_%04d.png")]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg extract failed (rc={proc.returncode}) on {video_path.name}")
    frames = sorted(out_dir.glob("frame_*.png"))
    if not frames:
        raise RuntimeError(f"ffmpeg produced 0 frames from {video_path.name}")
    return frames


def compile_from_config(cfg: dict, ffmpeg_override: str | None = None) -> dict:
    """Compile one multi-segment interpolation project from a structured dictionary."""
    preset_name = cfg.get("preset", "wuxia_clean")
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset '{preset_name}'; expected one of {sorted(PRESETS)}.")
    preset = PRESETS[preset_name]

    cell_size = int(cfg.get("cell_size", 192))
    lock_mode = str(cfg.get("lock_mode", preset.lock_mode))
    hole_gdom = float(cfg.get("hole_gdom", preset.hole_gdom))
    hole_g = float(cfg.get("hole_g", preset.hole_g))
    snap_hard = float(cfg.get("snap_hard", preset.snap_hard))
    snap_soft = float(cfg.get("snap_soft", preset.snap_soft))
    min_speck = int(cfg.get("min_speck", preset.min_speck))
    despill_light_tint = float(cfg.get("despill_light_tint", preset.despill_light_tint))
    smear_mode = str(cfg.get("smear_mode", preset.smear_mode))
    green_thr = int(cfg.get("green_qa_threshold", preset.green_qa_threshold))
    align_foot_y = cfg.get("align_foot_y", preset.align_foot_y)
    align_center_x = int(cfg.get("align_center_x", preset.align_center_x))
    align_max_dy = int(cfg.get("align_max_dy", 6))
    default_crop = tuple(int(v) for v in cfg["crop_box"]) if "crop_box" in cfg else None
    palette = load_palette(cfg.get("palette_refs", ()))

    all_frames: list[Image.Image] = []
    segment_reports: list[dict] = []
    align_clamp_warnings: list[str] = []

    for seg in cfg["segments"]:
        name = seg.get("name", f"seg_{len(segment_reports)}")
        seg_crop = tuple(int(v) for v in seg["crop_box"]) if "crop_box" in seg else default_crop
        if seg_crop is None:
            raise ValueError(f"Segment '{name}' missing crop_box.")
        if "frames_dir" in seg:
            frame_paths = sorted(pathlib.Path(seg["frames_dir"]).glob("*.png"))
            if not frame_paths and "video_path" in seg:
                frame_paths = extract_video_frames(
                    pathlib.Path(seg["video_path"]),
                    pathlib.Path(seg["frames_dir"]),
                    ffmpeg_path=ffmpeg_override or cfg.get("ffmpeg"),
                )
        elif "video_path" in seg:
            vp = pathlib.Path(seg["video_path"])
            frame_paths = extract_video_frames(
                vp,
                vp.with_suffix("") / "raw_frames",
                ffmpeg_path=ffmpeg_override or cfg.get("ffmpeg"),
            )
        else:
            raise ValueError(f"Segment '{name}' requires 'frames_dir' or 'video_path'.")
        if not frame_paths:
            raise FileNotFoundError(f"No PNG frames found for segment '{name}'.")

        hard_avoid_ranges = [
            pair for source in (cfg, seg) for key in ("avoid_ranges", "hard_avoid_ranges")
            for pair in parse_ranges(source.get(key))
        ]
        avoid = list(hard_avoid_ranges)
        detected_smear = detect_smear_candidates(frame_paths, seg_crop)
        auto_avoid_enabled = bool(seg.get("auto_avoid_smear", smear_mode == "clean"))
        explicit_indices = seg.get("indices")
        auto_avoid_effective_seg = bool(smear_mode == "clean" and auto_avoid_enabled and explicit_indices is None)
        smear_fallback_warning: str | None = None
        smear_avoid_skipped = False
        soft_avoid_ranges = []
        smear_pts_applied: list[int] = []
        if auto_avoid_effective_seg and detected_smear:
            pad = int(seg.get("smear_pad", 1))
            smear_pts_applied = sorted(
                {
                    j
                    for s in detected_smear
                    for j in range(max(0, s - pad), min(len(frame_paths) - 1, s + pad) + 1)
                }
            )
            soft_avoid_ranges = collapse_to_ranges(smear_pts_applied, pad=0, limit=len(frame_paths))

        anchors = parse_anchors(seg.get("anchors"))
        g1_contact_rep: dict[str, object] | None = None
        if explicit_indices is not None:
            picked = [int(i) for i in explicit_indices]
        elif seg.get("contact_frames"):
            arc = compute_motion_arc(frame_paths, seg_crop)
            retime_res = retime_combo_phase_anchors(
                arc,
                contact_frames=[int(x) for x in seg["contact_frames"]],
                segment_valleys=[int(x) for x in seg["segment_valleys"]] if seg.get("segment_valleys") else None,
                segment_frames=int(seg.get("segment_frames", 8)),
                contact_offset=int(seg.get("contact_offset", 3)),
                hard_avoid_ranges=hard_avoid_ranges,
                soft_avoid_ranges=soft_avoid_ranges,
            )
            picked = list(retime_res["picked_indices"])  # type: ignore[arg-type]
            g1_contact_rep = retime_res["g1_contact_columns"]  # type: ignore[assignment]
        else:
            arc = compute_motion_arc(frame_paths, seg_crop)
            avoid = hard_avoid_ranges + soft_avoid_ranges
            req_count = int(seg["count"])
            drop_last_flag = bool(seg.get("drop_last", True))
            start_i = int(seg.get("start_idx", 0))
            end_i = int(seg["end_idx"]) if "end_idx" in seg else None
            try:
                picked = select_monotonic_indices(
                    arc,
                    count=req_count,
                    drop_last=drop_last_flag,
                    avoid_ranges=avoid,
                    anchors=anchors,
                    start_idx=start_i,
                    end_idx=end_i,
                )
            except InsufficientValidFramesError:
                if not (auto_avoid_effective_seg and detected_smear):
                    raise
                pad = int(seg.get("smear_pad", 1))
                avoid_pad0 = hard_avoid_ranges + collapse_to_ranges(
                    list(detected_smear), pad=0, limit=len(frame_paths)
                )
                try:
                    if pad > 0:
                        picked = select_monotonic_indices(
                            arc,
                            count=req_count,
                            drop_last=drop_last_flag,
                            avoid_ranges=avoid_pad0,
                            anchors=anchors,
                            start_idx=start_i,
                            end_idx=end_i,
                        )
                        avoid = avoid_pad0
                        smear_pts_applied = sorted(set(detected_smear))
                        smear_fallback_warning = (
                            f"Segment '{name}': auto_avoid_smear reduced smear_pad from {pad} to 0 "
                            f"to fit {req_count} frames."
                        )
                    else:
                        raise InsufficientValidFramesError("pad already 0")
                except InsufficientValidFramesError:
                    avoid = list(hard_avoid_ranges)
                    picked = select_monotonic_indices(
                        arc,
                        count=req_count,
                        drop_last=drop_last_flag,
                        avoid_ranges=avoid,
                        anchors=anchors,
                        start_idx=start_i,
                        end_idx=end_i,
                    )
                    smear_pts_applied = []
                    smear_avoid_skipped = True
                    smear_fallback_warning = (
                        f"Segment '{name}': auto_avoid_smear skipped ({detected_smear}) because "
                        f"remaining valid frames < {req_count}."
                    )

        route = "indices" if explicit_indices is not None else (
            "retime" if g1_contact_rep else "anchors" if anchors else "arc")
        for fi in picked:
            if not 0 <= fi < len(frame_paths):
                raise ValueError(f"{name}/{route}: frame {fi} outside [0, {len(frame_paths)})")
        blocked = sorted({fi for fi in picked if _in_ranges(fi, hard_avoid_ranges)})
        if blocked:
            raise ValueError(f"{name}/{route}: frames {blocked} intersect hard_avoid_ranges")
        dropped_smear_frames = sorted(idx for idx in smear_pts_applied if idx not in picked)
        for fi in picked:
            with Image.open(frame_paths[fi]) as raw:
                rgb = np.asarray(raw.convert("RGB"))
            locked = lock_pixel_grid(rgb, seg_crop, cell_size=cell_size, mode=lock_mode)
            rgba = key_and_despill(
                locked,
                palette=palette,
                hole_gdom=hole_gdom,
                hole_g=hole_g,
                snap_hard=snap_hard,
                snap_soft=snap_soft,
                min_speck=min_speck,
                despill_light_tint=despill_light_tint,
            )
            if align_foot_y is not None:
                align_diag: dict[str, Any] = {}
                rgba = align_sprite_anchor(
                    rgba,
                    foot_y=int(align_foot_y),
                    center_x=align_center_x,
                    max_dy=align_max_dy,
                    diagnostics=align_diag,
                    frame_label=f"Segment '{name}' frame {fi}",
                    emit_stdout_warning=True,
                )
                if align_diag.get("clamped") and align_diag.get("warning"):
                    align_clamp_warnings.append(str(align_diag["warning"]))
            all_frames.append(Image.fromarray(rgba, "RGBA"))

        seg_rep: dict[str, Any] = {
            "name": name,
            "source_frame_count": len(frame_paths),
            "hard_avoid_ranges": [list(r) for r in hard_avoid_ranges],
            "avoid_ranges_used": [list(r) for r in avoid],
            "anchors_used": [list(a) for a in anchors],
            "detected_smear_frames": detected_smear,
            "auto_avoid_smear_effective": auto_avoid_effective_seg,
            "dropped_smear_frames": dropped_smear_frames,
            "picked_indices": picked,
        }
        if smear_fallback_warning:
            seg_rep["smear_fallback_warning"] = smear_fallback_warning
        if smear_avoid_skipped:
            seg_rep["smear_avoid_skipped"] = True
        if g1_contact_rep is not None:
            seg_rep["g1_contact_columns"] = g1_contact_rep
        segment_reports.append(seg_rep)

    qa = inspect_frames_qa(all_frames, green_thr=green_thr)
    g1_contacts_all = [sr["g1_contact_columns"] for sr in segment_reports if "g1_contact_columns" in sr]
    if g1_contacts_all:
        qa["g1_contact_columns"] = g1_contacts_all[0] if len(g1_contacts_all) == 1 else g1_contacts_all
    if cfg.get("stance_ref_path"):
        with Image.open(pathlib.Path(cfg["stance_ref_path"])) as st_im:
            qa["g1_return_to_stance"] = check_g1_return_to_stance_consistency(
                all_frames,
                st_im,
                segment_frames=int(cfg.get("segment_frames", 8)),
                min_iou=float(cfg.get("g1_stance_min_iou", G1_RETURN_STANCE_MIN_IOU)),
                max_shift_px=float(cfg.get("g1_stance_max_shift_px", G1_RETURN_STANCE_MAX_SHIFT_PX)),
                grip_points=cfg.get("grip_points"),
                ref_grip_px=cfg.get("ref_grip_px"),
            )
    smear_warnings = [sr["smear_fallback_warning"] for sr in segment_reports if "smear_fallback_warning" in sr]
    if smear_warnings:
        qa.setdefault("warnings", []).extend(smear_warnings)
    if align_clamp_warnings:
        qa.setdefault("warnings", []).extend(align_clamp_warnings)
    smear_skipped = [sr["smear_fallback_warning"] for sr in segment_reports if sr.get("smear_avoid_skipped")]
    if smear_skipped:
        qa["smear_fallback_skipped"] = smear_skipped
    seam_cfg = cfg.get("weapon_tip_seam_check")
    if seam_cfg not in (False, "off"):
        if isinstance(seam_cfg, dict):
            seam_indices = seam_cfg.get("frame_indices")
            seam_frames = (
                [np.asarray(all_frames[int(i)]) for i in seam_indices]
                if seam_indices is not None
                else [np.asarray(f) for f in all_frames]
            )
            qa["weapon_tip_seam"] = check_seam_weapon_tip_continuity(
                seam_frames,
                side=str(seam_cfg.get("side", "left")),
                y_range=tuple(int(v) for v in seam_cfg.get("y_range", (0, 88))),
                center_exclude_px=int(seam_cfg.get("center_exclude_px", 20)),
                color_mode=str(seam_cfg.get("color_mode", "metal")),
                max_area_jump_pct=float(seam_cfg.get("max_area_jump_pct", WEAPON_SEAM_MAX_AREA_JUMP_PCT)),
                max_lum_jump=float(seam_cfg.get("max_lum_jump", WEAPON_SEAM_MAX_LUM_JUMP)),
            )
        elif isinstance(seam_cfg, list):
            qa["weapon_tip_seam"] = run_multi_seam_weapon_tip_checks(all_frames, seam_cfg)
        elif (seam_cfg is None or seam_cfg == "auto") and preset_name == "turntable" and len(segment_reports) >= 2 and len(all_frames) >= 6:
            auto_windows = build_auto_turntable_seam_windows(all_frames, segment_reports)
            if auto_windows:
                qa["weapon_tip_seam"] = run_multi_seam_weapon_tip_checks(all_frames, auto_windows)
    keep_abs = bool(cfg.get("keep_absolute_paths", False))
    report_base = pathlib.Path(cfg["out_report"]).resolve().parent if "out_report" in cfg else None
    outputs_written: dict[str, str] = {}

    if "out_sheet" in cfg:
        out_sheet = pathlib.Path(cfg["out_sheet"])
        cols = int(cfg.get("sheet_cols", len(all_frames)))
        save_spritesheet(all_frames, out_sheet, cols=cols)
        outputs_written["sheet"] = safe_report_path(out_sheet, report_base, keep_absolute=keep_abs) or str(out_sheet.name)

    for extra in cfg.get("extra_sheets", ()):
        sub_frames = [all_frames[int(i)] for i in extra["frame_indices"]]
        ep = pathlib.Path(extra["out_path"])
        save_spritesheet(sub_frames, ep, cols=int(extra.get("cols", len(sub_frames))))
        outputs_written[extra.get("name", ep.stem)] = safe_report_path(ep, report_base, keep_absolute=keep_abs) or str(ep.name)

    if "out_qa_gif" in cfg:
        og = pathlib.Path(cfg["out_qa_gif"])
        gcrop = tuple(int(v) for v in cfg["gif_crop_box"]) if "gif_crop_box" in cfg else None
        save_qa_gif(
            all_frames,
            og,
            zoom=int(cfg.get("gif_zoom", 2)),
            crop_box=gcrop,
            duration_ms=int(cfg.get("gif_duration_ms", 65)),
            end_hold_ms=int(cfg.get("gif_end_hold_ms", 0)),
            title=str(cfg.get("gif_title", f"Plan-B {preset_name} ({smear_mode})")),
        )
        outputs_written["qa_gif"] = safe_report_path(og, report_base, keep_absolute=keep_abs) or str(og.name)

    effective_settings: dict[str, Any] = {
        "cell_size": cell_size,
        "lock_mode": lock_mode,
        "smear_mode": smear_mode,
        "auto_avoid_smear_effective": any(bool(sr.get("auto_avoid_smear_effective")) for sr in segment_reports),
        "dropped_smear_frames": sorted(
            {idx for sr in segment_reports for idx in sr.get("dropped_smear_frames", ())}
        ),
        "dropped_smear_frames_by_segment": {
            sr["name"]: list(sr.get("dropped_smear_frames", ())) for sr in segment_reports
        },
        "hole_gdom": hole_gdom,
        "hole_g": hole_g,
        "despill_light_tint": despill_light_tint,
        "align_foot_y": align_foot_y,
        "align_max_dy": align_max_dy,
        "palette_color_count": int(len(palette)) if palette is not None else 0,
        "backend": "scipy.cKDTree" if _cKDTree is not None else "numpy.chunked",
    }
    qa["effective_settings"] = dict(effective_settings)

    report = {
        "preset": asdict(preset),
        "effective_settings": effective_settings,
        "segments": segment_reports,
        "qa": qa,
        "outputs": outputs_written,
    }
    if "out_report" in cfg:
        rp = pathlib.Path(cfg["out_report"])
        rp.parent.mkdir(parents=True, exist_ok=True)
        outputs_written["report"] = safe_report_path(rp, rp.parent, keep_absolute=keep_abs) or rp.name
        rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


class _TrackExplicitInt(argparse.Action):
    """Store an int argument while recording that the flag was supplied explicitly."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, int(values))
        explicit = getattr(namespace, "_explicit_args", None)
        if explicit is None:
            explicit = set()
            setattr(namespace, "_explicit_args", explicit)
        explicit.add(self.dest)


def resolve_prepare_margins(args: argparse.Namespace) -> tuple[int, int, bool]:
    """Resolve effective (min_top_margin, min_side_margin, warn_combat_margins) for `prepare`."""
    explicit: set[str] = set(getattr(args, "_explicit_args", ()))
    is_combat = getattr(args, "action_kind", "turntable") == "combat"
    min_top = (
        int(args.min_top_margin)
        if "min_top_margin" in explicit
        else (COMBAT_RECOMMENDED_MIN_TOP_MARGIN if is_combat else int(args.min_top_margin))
    )
    min_side = (
        int(args.min_side_margin)
        if "min_side_margin" in explicit
        else (COMBAT_RECOMMENDED_MIN_SIDE_MARGIN if is_combat else int(args.min_side_margin))
    )
    return min_top, min_side, is_combat


def _cmd_prepare(args: argparse.Namespace) -> int:
    parity_mode = getattr(args, "weapon_tip_parity", "auto")
    req_color_mode = getattr(args, "weapon_color_mode", "auto")
    parity_card_arg = getattr(args, "parity_card", None)
    parity_report: dict[str, object] | None = None
    arr0: np.ndarray | None = None
    arr1: np.ndarray | None = None
    if parity_mode != "off" and len(args.inputs) == 2 and (parity_mode in ("right", "left") or args.action_kind == "turntable"):
        with Image.open(pathlib.Path(args.inputs[0])) as im0, Image.open(pathlib.Path(args.inputs[1])) as im1:
            arr0 = np.asarray(im0.convert("RGBA"), dtype=np.uint8)
            arr1 = np.asarray(im1.convert("RGBA"), dtype=np.uint8)
        chosen_side, chosen_color = detect_endpoint_weapon_tip_mode(
            arr0,
            arr1,
            requested_side=parity_mode,
            requested_color_mode=req_color_mode,
            y_range=(0, 88),
            center_exclude_px=24,
        )
        if chosen_side is not None:
            parity_report = check_endpoint_weapon_tip_parity(
                arr0,
                arr1,
                front_side=chosen_side,
                y_range=(0, 88),
                center_exclude_px=24,
                color_mode=chosen_color,
            )
            if parity_card_arg:
                card_p = pathlib.Path(parity_card_arg)
                render_endpoint_parity_card_4x(arr0, arr1, parity_report, card_p)
                parity_report["parity_card"] = str(card_p)
                print(f"[PARITY_CARD] {card_p}")
            if not parity_report["passed"]:
                for reason in parity_report["failures"]:
                    print(f"[WEAPON_TIP_PARITY_FAIL] {reason}", file=sys.stderr)
                print(
                    "[HARD-STOP] Endpoint weapon tips/butts diverge beyond hard gate; "
                    "mirror the approved symmetric weapon tip onto the rear endpoint before preparing keyframes "
                    "(or pass --weapon-tip-parity off only for intentionally asymmetric weapons).",
                    file=sys.stderr,
                )
                return 2
            print(
                f"[WEAPON_TIP_PARITY_PASS] side={chosen_side} mode={chosen_color} "
                f"area_diff={parity_report['area_diff_pct']}% "
                f"len_diff={parity_report['len_diff_px']}px "
                f"pos_diff={parity_report['pos_diff_px']}px "
                f"lum_diff={parity_report['lum_diff']}"
            )

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if parity_report is not None and arr0 is not None and arr1 is not None and not parity_card_arg:
        default_card = out_dir / "endpoint_parity_4x.png"
        render_endpoint_parity_card_4x(arr0, arr1, parity_report, default_card)
        parity_report["parity_card"] = str(default_card)
        print(f"[PARITY_CARD] {default_card}")
    min_top_margin, min_side_margin, warn_combat = resolve_prepare_margins(args)
    records = []
    for raw_path in args.inputs:
        src = pathlib.Path(raw_path)
        with Image.open(src) as im:
            # R3: block opaque #6A359C purple backdrop inputs from leaking into green-screen Omni frames
            r3_in = check_input_no_purple_backdrop(im)
            if not r3_in["passed"]:
                for reason in r3_in["failures"]:
                    print(f"[GREEN_SCREEN_FAIL] {src.name}: {reason}", file=sys.stderr)
                return 2
            canvas, meta = pack_keyframe_canvas(
                im,
                canvas_size=(args.width, args.height),
                scale=args.scale,
                min_top_margin=min_top_margin,
                bottom_margin=args.bottom_margin,
                auto_fit=(not args.no_auto_fit),
                min_side_margin=min_side_margin,
                warn_combat_margins=warn_combat,
            )
            r3_out = check_green_screen_canvas(canvas)
            if not r3_out["passed"]:
                for reason in r3_out["failures"]:
                    print(f"[GREEN_SCREEN_FAIL] {src.name}: {reason}", file=sys.stderr)
                return 2
        dst = out_dir / f"{src.stem}_16x9.png"
        canvas.save(dst, format="PNG")
        meta["action_kind"] = args.action_kind
        meta["green_screen_check"] = r3_out
        keep_abs = bool(getattr(args, "keep_absolute_paths", False))
        meta["input"] = safe_report_path(src, out_dir, keep_absolute=keep_abs)
        meta["output"] = safe_report_path(dst, out_dir, keep_absolute=keep_abs)
        if parity_report is not None and len(records) == 0:
            meta["weapon_tip_parity"] = parity_report
        records.append(meta)
        for warn in meta["warnings"]:
            print(f"[MARGIN_WARN] {src.name}: {warn}")
        print(
            f"[OK] {dst.name} scale={meta['scale']}x crop={meta['crop_box']} "
            f"top_margin={meta['content_top_margin_px']}px bot_margin={meta['content_bottom_margin_px']}px "
            f"left_margin={meta['left_margin']}px right_margin={meta['right_margin']}px"
        )
    manifest = out_dir / "prepare_manifest.json"
    manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    manifest_path = pathlib.Path(args.manifest)
    jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        raw_cmd = args.gflow_cmd or os.environ.get(DEFAULT_RUNNER_ENV, "").strip() or shutil.which("gflow-safe.cmd") or shutil.which("gflow-safe") or DEFAULT_GFLOW_CMD
        if not raw_cmd:
            raise ValueError("No video runner CLI configured. Pass --runner-cmd or set HD2D_VIDEO_RUNNER_CMD.")
        gflow_cmd = _validate_gflow_safe_cmd(raw_cmd)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    req_cap = args.max_credits_per_clip
    if args.confirm_spend and req_cap is None:
        print(
            "[CREDIT_CAP_FAIL] --confirm-spend requires explicit --max-credits-per-clip <N> "
            "(N4 hard ceiling: 3s<=9, 6s<=18, 7s<=21).",
            file=sys.stderr,
        )
        return 2
    cli_quote = getattr(args, "dry_run_quote", None)

    resolved_caps: list[int] = []
    for job in jobs:
        dur = int(job.get("duration", 3))
        job_quote = job.get("dry_run_quote", cli_quote)
        try:
            cap = resolve_credit_cap_for_duration(dur, requested_cap=req_cap, dry_run_quote=job_quote)
        except ValueError as exc:
            print(f"[CREDIT_CAP_FAIL] {job.get('tag', '')}: {exc}", file=sys.stderr)
            return 2
        resolved_caps.append(cap)

        # R3: verify existing initial/end frame files on disk are pure #00B140 green screen (zero #6A359C purple backdrop)
        for fk in ("initial_frame", "end_frame"):
            fp_raw = job.get(fk)
            if fp_raw:
                fp = pathlib.Path(str(fp_raw))
                if fp.is_file():
                    with Image.open(fp) as im_f:
                        r3_chk = check_green_screen_canvas(im_f)
                    if not r3_chk["passed"]:
                        for reason in r3_chk["failures"]:
                            print(f"[GREEN_SCREEN_FAIL] {job.get('tag', '')} {fk} ({fp.name}): {reason}", file=sys.stderr)
                        return 2

    total_cap = sum(resolved_caps)
    max_single_cap = max(resolved_caps) if resolved_caps else 0

    if not args.confirm_spend:
        print(
            f"[DRY-RUN] {len(jobs)} clip(s), max {max_single_cap} Flow credits/clip "
            f"(worst-case total: {total_cap}). Pass --confirm-spend --max-credits-per-clip <N> to invoke runner."
        )
        for job, cap in zip(jobs, resolved_caps):
            dur = int(job.get("duration", 3))
            print(
                f"  - {job['tag']}: {pathlib.Path(str(job['initial_frame'])).name} -> "
                f"{pathlib.Path(str(job['end_frame'])).name} => {pathlib.Path(str(job['out_file'])).name} "
                f"(duration={dur}s, cap={cap}, runner={pathlib.Path(gflow_cmd).name})"
            )
        return 0

    if not pathlib.Path(gflow_cmd).is_file():
        print(f"[ERROR] video runner CLI wrapper not found: {pathlib.Path(gflow_cmd).name}", file=sys.stderr)
        return 2

    summary_path = pathlib.Path(args.summary) if args.summary else manifest_path.with_name("run_summary.json")
    summary: dict[str, dict] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for job, per_clip_cap in zip(jobs, resolved_caps):
        tag = job["tag"]
        out_mp4 = pathlib.Path(job["out_file"])
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        if out_mp4.is_file() and out_mp4.stat().st_size > 0 and not args.overwrite:
            print(f"[SKIP] {tag}: existing output {out_mp4.name}")
            continue
        base_args = [
            "video",
            "i2v",
            "--initial-frame",
            str(job["initial_frame"]),
            "--end-frame",
            str(job["end_frame"]),
            "--model",
            str(job.get("model", "omni-1.2")),
            "--aspect",
            str(job.get("aspect", "16:9")),
            "--duration",
            str(job.get("duration", 3)),
            "--resolution",
            str(job.get("resolution", "720p")),
            "--count",
            "1",
            "--max-credits",
            str(per_clip_cap),
            "--project",
            str(args.project),
            "--out-file",
            str(out_mp4),
            "--json",
            str(job["prompt"]),
        ]
        is_win_batch = os.name == "nt" and gflow_cmd.lower().endswith((".cmd", ".bat"))
        if is_win_batch:
            try:
                reject_windows_cmd_metachars([gflow_cmd, *base_args])
            except ValueError as exc:
                print(f"[ERROR] {tag}: {exc}", file=sys.stderr)
                return 2
            cmd = ["cmd.exe", "/c", gflow_cmd, *base_args]
        else:
            cmd = [gflow_cmd, *base_args]
        print(f"[RUN] {tag} (cap={per_clip_cap}, runner={pathlib.Path(gflow_cmd).name})...", flush=True)
        t0 = time.time()
        error_kind = ""
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.timeout,
            )
            rc = proc.returncode
            if rc != 0:
                error_kind = "consent_gate" if rc == 27 else "runner_nonzero_exit"
        except subprocess.TimeoutExpired:
            rc = 124
            error_kind = "timeout"
        elapsed = round(time.time() - t0, 1)
        entry: dict[str, Any] = {
            "rc": rc,
            "elapsed_s": elapsed,
            "cap": per_clip_cap,
            "output": safe_report_path(out_mp4, summary_path.parent),
            "exists": out_mp4.is_file(),
            "size": out_mp4.stat().st_size if out_mp4.is_file() else 0,
        }
        if error_kind:
            entry["error_kind"] = error_kind
        summary[tag] = entry
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if rc != 0:
            print(f"[HARD-STOP] {tag} failed with rc={rc} after {elapsed}s. Saved progress to {summary_path.name}.", file=sys.stderr)
            return rc
        print(f"[OK] {tag} finished in {elapsed}s ({summary[tag]['size']} bytes).", flush=True)
    return 0


def _cmd_video_edit(args: argparse.Namespace) -> int:
    """N4 official `video-edit` (V2V) subcommand wrapping `video runner CLI video edit` with dry-run & duration caps."""
    try:
        raw_cmd = args.gflow_cmd or os.environ.get(DEFAULT_RUNNER_ENV, "").strip() or shutil.which("gflow-safe.cmd") or shutil.which("gflow-safe") or DEFAULT_GFLOW_CMD
        if not raw_cmd:
            raise ValueError("No video runner CLI configured. Pass --runner-cmd or set HD2D_VIDEO_RUNNER_CMD.")
        gflow_cmd = _validate_gflow_safe_cmd(raw_cmd)
    except ValueError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    cli_refs = list(getattr(args, "refs", None) or ())
    if args.manifest:
        manifest_path = pathlib.Path(args.manifest)
        jobs = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary_path = pathlib.Path(args.summary) if args.summary else manifest_path.with_name("video_edit_summary.json")
    else:
        if not (args.source and args.prompt and args.out_file):
            print(
                "[ERROR] Provide either --manifest <json> or (--source, --prompt, --out-file).",
                file=sys.stderr,
            )
            return 2
        jobs = [
            {
                "tag": args.tag or pathlib.Path(args.out_file).stem,
                "source_video": args.source,
                "out_file": args.out_file,
                "prompt": args.prompt,
                "refs": cli_refs,
                "duration": int(args.duration),
                "model": args.model,
                "aspect": args.aspect,
                "resolution": args.resolution,
            }
        ]
        summary_path = pathlib.Path(args.summary) if args.summary else pathlib.Path(args.out_file).with_name("video_edit_summary.json")

    req_cap = args.max_credits_per_clip
    if args.confirm_spend and req_cap is None:
        print(
            "[VIDEO_EDIT_GUARD_FAIL] --confirm-spend requires explicit --max-credits-per-clip <N> "
            "(N4 hard ceiling: 3s<=9, 6s<=18, 7s<=21).",
            file=sys.stderr,
        )
        return 2
    cli_quote = getattr(args, "dry_run_quote", None)
    built_jobs: list[tuple[dict, int, list[str]]] = []
    for job in jobs:
        dur = int(job.get("duration", args.duration))
        job_quote = job.get("dry_run_quote", cli_quote)
        try:
            cap = resolve_credit_cap_for_duration(dur, requested_cap=req_cap, dry_run_quote=job_quote)
            cmd = build_video_edit_command(
                job,
                gflow_cmd=gflow_cmd,
                project=str(args.project),
                per_clip_cap=cap,
                extra_refs=cli_refs if args.manifest else (),
                profile=args.profile,
            )
        except ValueError as exc:
            print(f"[VIDEO_EDIT_GUARD_FAIL] {job.get('tag', '')}: {exc}", file=sys.stderr)
            return 2
        built_jobs.append((job, cap, cmd))

    total_cap = sum(cap for _, cap, _ in built_jobs)
    if not args.confirm_spend:
        print(
            f"[DRY-RUN][VIDEO-EDIT] {len(built_jobs)} clip(s), worst-case total: {total_cap} Flow credits "
            f"(N4 duration caps: 3s=9, 6s=18, 7s=21). Pass --confirm-spend --max-credits-per-clip <N> to invoke runner."
        )
        for job, cap, _cmd in built_jobs:
            dur = int(job.get("duration", args.duration))
            refs_n = len(job.get("refs") or ()) + (len(cli_refs) if args.manifest else 0)
            src_label = pathlib.Path(str(job.get("source_video", job.get("source")))).name
            out_label = pathlib.Path(str(job["out_file"])).name
            print(
                f"  - {job.get('tag', 'v2v')}: source={src_label} => {out_label} "
                f"(duration={dur}s, cap={cap}, refs={refs_n}, runner={pathlib.Path(gflow_cmd).name})"
            )
        return 0

    if not pathlib.Path(gflow_cmd).is_file():
        print(f"[ERROR] video runner CLI wrapper not found: {pathlib.Path(gflow_cmd).name}", file=sys.stderr)
        return 2

    summary: dict[str, dict] = {}
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for job, per_clip_cap, cmd in built_jobs:
        tag = str(job.get("tag", "v2v"))
        out_mp4 = pathlib.Path(str(job["out_file"]))
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        if out_mp4.is_file() and out_mp4.stat().st_size > 0 and not args.overwrite:
            print(f"[SKIP] {tag}: existing output {out_mp4.name}")
            continue
        print(f"[RUN][VIDEO-EDIT] {tag} (cap={per_clip_cap}, runner={pathlib.Path(gflow_cmd).name})...", flush=True)
        t0 = time.time()
        error_kind = ""
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=args.timeout,
            )
            rc = proc.returncode
            if rc != 0:
                error_kind = "consent_gate" if rc == 27 else "runner_nonzero_exit"
        except subprocess.TimeoutExpired:
            rc = 124
            error_kind = "timeout"
        elapsed = round(time.time() - t0, 1)
        entry: dict[str, Any] = {
            "rc": rc,
            "elapsed_s": elapsed,
            "cap": per_clip_cap,
            "output": safe_report_path(out_mp4, summary_path.parent),
            "exists": out_mp4.is_file(),
            "size": out_mp4.stat().st_size if out_mp4.is_file() else 0,
        }
        if error_kind:
            entry["error_kind"] = error_kind
        summary[tag] = entry
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if rc != 0:
            print(
                f"[HARD-STOP][VIDEO-EDIT] {tag} failed with rc={rc} after {elapsed}s. Saved progress to {summary_path.name}.",
                file=sys.stderr,
            )
            return rc
        print(f"[OK][VIDEO-EDIT] {tag} finished in {elapsed}s ({summary[tag]['size']} bytes).", flush=True)
    return 0


def _cmd_prep_v2v_base(args: argparse.Namespace) -> int:
    """Offline zero-credit V2V base video timeline preprocessor."""
    out_strip = pathlib.Path(args.out_strip) if args.out_strip else None
    out_report = pathlib.Path(args.out_report) if args.out_report else pathlib.Path(args.out).with_suffix(".prep_report.json")
    try:
        report = prepare_v2v_base_video(
            pathlib.Path(args.input),
            pathlib.Path(args.out),
            out_strip=out_strip,
            out_report=out_report,
            frames_dir=pathlib.Path(args.frames_dir) if args.frames_dir else None,
            freeze_start=args.freeze_start,
            freeze_end=args.freeze_end,
            keep_freeze_frames=args.keep_freeze_frames,
            min_freeze_keep=args.min_freeze_keep,
            target_retract_end_sec=args.target_retract_end_sec,
            min_tail_hold_sec=args.min_tail_hold_sec,
            max_retract_end_sec=args.max_retract_end_sec,
            min_verified_tail_hold_sec=args.min_verified_tail_hold_sec,
            min_verified_iou=args.min_verified_iou,
            tail_stance_source=args.tail_stance_source,
            crf=args.crf,
            ffmpeg_path=args.ffmpeg,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"[PREP_V2V_BASE_FAIL] {type(exc).__name__}: {redact_secrets(str(exc), max_len=200)}", file=sys.stderr)
        return 2
    ver = report["verified"]
    pl = report["plan"]
    status = "[OK]" if report["passed"] else "[FAIL]"
    print(
        f"{status}[PREP-V2V-BASE] {pathlib.Path(args.out).name} "
        f"frames={ver['frame_count']} ({ver['duration_sec']:.2f}s @ {report['output_probe']['fps']}fps, "
        f"{report['output_probe']['width']}x{report['output_probe']['height']}) "
        f"freeze={pl['freeze_window_src']}({pl['freeze_frames_before']}f->{pl['freeze_frames_after']}f) "
        f"retract_done={ver['retract_complete_sec']:.2f}s tail_hold={ver['tail_hold_sec']:.2f}s "
        f"IoU(f0,f_last)={ver['iou_f0_flast']:.4f} bg_delta={ver['bg_rgb_max_delta']}"
    )
    if not report["passed"]:
        for reason in report["failures"]:
            print(f"[PREP_V2V_BASE_FAIL] {reason}", file=sys.stderr)
        return 2
    return 0


def _cmd_compile(args: argparse.Namespace) -> int:
    cfg = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
    if args.smear_mode:
        cfg["smear_mode"] = args.smear_mode
    report = compile_from_config(cfg, ffmpeg_override=args.ffmpeg)
    qa = report["qa"]
    seam = qa.get("weapon_tip_seam")
    seam_failed = isinstance(seam, dict) and not seam.get("passed", True)
    stance_rep = qa.get("g1_return_to_stance")
    stance_failed = isinstance(stance_rep, dict) and not stance_rep.get("passed", True)
    smear_skipped = qa.get("smear_fallback_skipped") or []
    allow_smear_fb = bool(getattr(args, "allow_smear_fallback", False)) or bool(cfg.get("allow_smear_fallback", False))
    smear_blocked = bool(smear_skipped) and not allow_smear_fb
    status_tag = "[FAIL]" if (seam_failed or stance_failed or smear_blocked) else "[OK]"
    print(
        f"{status_tag} compiled {qa['frame_count']} frames "
        f"(backend={report['effective_settings']['backend']}, "
        f"smear_mode={report['effective_settings']['smear_mode']}, "
        f"strong_green_px={qa['total_strong_green_px']}, "
        f"duplicates={len(qa['adjacent_duplicate_pairs'])}, "
        f"top_touch={qa['top_edge_touch_frames']})"
    )
    for seg in report["segments"]:
        print(f"  - {seg['name']}: picked={seg['picked_indices']} smear_candidates={seg['detected_smear_frames']}")
    for msg in smear_skipped:
        print(f"[SMEAR_FALLBACK] {msg}")
    if seam_failed:
        for reason in seam.get("failures", ()):
            print(f"[WEAPON_SEAM_FAIL] {reason}", file=sys.stderr)
        return 2
    if stance_failed:
        for reason in stance_rep.get("failures", ()):
            print(f"[G1_STANCE_FAIL] {reason}", file=sys.stderr)
        return 2
    if smear_blocked:
        print("[SMEAR_FALLBACK] Blocked (exit 3): smear frames entered output; pass --allow-smear-fallback to force acceptance.")
        return 3
    return 0


def _rgb_to_hsv_safe(rgb01: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert float32 RGB in [0, 1] to (hue_deg [0, 360), sat [0, 1], val [0, 1]) without divide warnings."""
    r, g, b = rgb01[:, :, 0], rgb01[:, :, 1], rgb01[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    h = np.zeros_like(mx)
    nz = df > 1e-5
    mr = nz & (mx == r)
    mg = nz & (mx == g) & (~mr)
    mb = nz & (~mr) & (~mg)
    h[mr] = (60.0 * ((g[mr] - b[mr]) / df[mr])) % 360.0
    h[mg] = (60.0 * ((b[mg] - r[mg]) / df[mg]) + 120.0) % 360.0
    h[mb] = (60.0 * ((r[mb] - g[mb]) / df[mb]) + 240.0) % 360.0
    s = np.zeros_like(mx)
    np.divide(df, mx, out=s, where=(mx > 1e-5))
    return h, s, mx


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def dye_chroma_id(rgba: np.ndarray, cloth_mask: np.ndarray) -> np.ndarray:
    """Temporarily dye mask.R -> cobalt blue (~215 deg) and mask.G -> orchid violet (~296 deg).

    Preserves unclipped luminance folds and dark ink lines (lum < 0.17) while staying separated
    from #00B140 green screen (142), peach skin (20), walnut wood (28), and crimson tassel (~4).
    """
    arr = rgba.astype(np.float32) / 255.0
    mk = cloth_mask.astype(np.float32) / 255.0
    lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
    ink_keep = np.clip((lum - 0.13) / 0.09, 0.0, 1.0)
    wr = mk[:, :, 0] * ink_keep
    wg = mk[:, :, 1] * ink_keep
    blue = np.stack([0.16 * lum, 0.45 * lum + 0.02, 0.90 * lum + 0.09], axis=-1)
    violet = np.stack([0.82 * lum + 0.08, 0.18 * lum, 0.85 * lum + 0.09], axis=-1)
    rgb = arr[:, :, :3] * (1.0 - wr[:, :, None]) + blue * wr[:, :, None]
    rgb = rgb * (1.0 - wg[:, :, None]) + violet * wg[:, :, None]
    out = np.zeros_like(rgba, dtype=np.uint8)
    out[:, :, :3] = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
    out[:, :, 3] = rgba[:, :, 3]
    return out


def recover_chroma_id_mask(rgba: np.ndarray, hair_guard_y: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Recover (neutral_base_rgba, cloth_mask_rgba) from a cobalt-blue / orchid-violet keyed frame.

    Set `hair_guard_y` (e.g., 68 on a 192x192 tier_128 sprite) to keep tiny pale hair clasps
    above the collar from leaking into mask.R when compressed frames shift slightly cool.
    """
    h_img, w_img, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    alpha = rgba[:, :, 3]
    fg = alpha > 0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    hue, sat, val = _rgb_to_hsv_safe(rgb)

    wb = (
        _smoothstep(184.0, 198.0, hue)
        * (1.0 - _smoothstep(242.0, 256.0, hue))
        * _smoothstep(0.26, 0.44, sat)
        * _smoothstep(0.18, 0.30, val)
    )
    wv = (
        _smoothstep(258.0, 274.0, hue)
        * (1.0 - _smoothstep(322.0, 336.0, hue))
        * _smoothstep(0.24, 0.42, sat)
        * _smoothstep(0.18, 0.30, val)
    )
    if hair_guard_y > 0:
        gy = min(h_img, int(hair_guard_y))
        wb[:gy, :] = 0.0
        wv[:gy, :] = 0.0

    core_b = wb > 0.55
    core_v = wv > 0.55
    near_b = core_b.copy()
    near_v = core_v.copy()
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        for src, dst in ((core_b, near_b), (core_v, near_v)):
            sh = np.zeros_like(src)
            sy0, sy1 = max(0, -dy), min(h_img, h_img - dy)
            sx0, sx1 = max(0, -dx), min(w_img, w_img - dx)
            sh[sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = src[sy0:sy1, sx0:sx1]
            dst |= sh

    b_band = _smoothstep(178.0, 192.0, hue) * (1.0 - _smoothstep(252.0, 266.0, hue)) > 0.2
    v_band = _smoothstep(250.0, 264.0, hue) * (1.0 - _smoothstep(328.0, 342.0, hue)) > 0.2
    wb = np.where(near_b & (~core_b) & fg & b_band & (sat > 0.14) & (val > 0.17), np.maximum(wb, _smoothstep(0.12, 0.28, sat)), wb)
    wv = np.where(near_v & (~core_v) & fg & v_band & (sat > 0.14) & (val > 0.17), np.maximum(wv, _smoothstep(0.12, 0.28, sat)), wv)
    if hair_guard_y > 0:
        gy = min(h_img, int(hair_guard_y))
        wb[:gy, :] = 0.0
        wv[:gy, :] = 0.0

    wtot = wb + wv
    over = wtot > 1.0
    wb[over] /= wtot[over]
    wv[over] /= wtot[over]
    wb[~fg] = 0.0
    wv[~fg] = 0.0
    wtot = wb + wv

    lum_b = np.clip(0.68 * (b - 0.09) / 0.90 + 0.32 * (g - 0.02) / 0.45, 0.16, 0.96)
    lum_v = np.clip(0.50 * ((r - 0.08) / 0.82 + (b - 0.09) / 0.85), 0.16, 0.92)
    gray = 0.2126 * r + 0.7152 * g + 0.0722 * b
    lum_rec = np.where(wtot > 1e-4, (wb * lum_b + wv * lum_v) / np.maximum(wtot, 1e-4), gray)

    near_any = near_b | near_v
    dark_fringe = near_any & fg & (wtot < 0.35) & (val <= 0.32) & (sat > 0.20) & (hue >= 185.0) & (hue <= 335.0)
    base_rgb = rgb * (1.0 - wtot[:, :, None]) + lum_rec[:, :, None] * wtot[:, :, None]
    base_rgb[dark_fringe] = gray[dark_fringe, None]

    base_rgba = np.zeros_like(rgba, dtype=np.uint8)
    base_rgba[:, :, :3] = np.clip(np.round(base_rgb * 255.0), 0, 255).astype(np.uint8)
    base_rgba[:, :, 3] = alpha

    mask_rgba = np.zeros_like(rgba, dtype=np.uint8)
    mask_rgba[:, :, 0] = np.clip(np.round(wb * 255.0), 0, 255).astype(np.uint8)
    mask_rgba[:, :, 1] = np.clip(np.round(wv * 255.0), 0, 255).astype(np.uint8)
    mask_rgba[:, :, 3] = alpha
    return base_rgba, mask_rgba


def measure_back_gap_rows(rgba: np.ndarray, y0: int = 102, y1: int = 136, back_side: str = "left", torso_mid_x: int = 90) -> int:
    """Count scanlines in [y0, y1) showing a transparent background slit behind the torso."""
    alpha = rgba[:, :, 3] > 0
    gap_rows = 0
    for y in range(max(0, y0), min(rgba.shape[0], y1)):
        xs = np.where(alpha[y])[0]
        if len(xs) < 6:
            continue
        diffs = np.diff(xs)
        for k in np.where(diffs >= 2)[0]:
            x_left = int(xs[k])
            if (back_side == "left" and x_left < torso_mid_x) or (back_side == "right" and x_left > torso_mid_x):
                gap_rows += 1
                break
    return gap_rows


def measure_weapon_tip_roi(
    rgba: np.ndarray,
    side: str = "right",
    y_range: tuple[int, int] = (0, 80),
    center_exclude_px: int = 20,
    max_chroma: int = 50,
    min_lum: int = 85,
    tip_window_px: int = 30,
    color_mode: str = "metal",
) -> dict[str, object]:
    """Measure pixel count, diagonal length, and mean luminance of an exposed upper weapon tip ROI.

    Anchors a tight window around the topmost matching pixel on the requested half of the cell so
    hairpins, collars, or lower shaft sheen cannot dilute size or luminance checks.
    """
    if side not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'.")
    if color_mode not in ("metal", "brass", "opaque"):
        raise ValueError("color_mode must be 'metal', 'brass', or 'opaque'.")
    h, w = rgba.shape[:2]
    mid = w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    x_mask = (xx >= mid + center_exclude_px) if side == "right" else (xx < mid - center_exclude_px)
    y0, y1 = max(0, int(y_range[0])), min(h, int(y_range[1]))
    y_mask = (yy >= y0) & (yy < y1)
    alpha = rgba[:, :, 3] > 128
    r = rgba[:, :, 0].astype(np.float32)
    g = rgba[:, :, 1].astype(np.float32)
    b = rgba[:, :, 2].astype(np.float32)
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    if color_mode == "metal":
        tone_mask = (chroma <= float(max_chroma)) & (lum >= float(min_lum))
    elif color_mode == "brass":
        tone_mask = (r > g) & (g >= b) & ((r - b) >= 28.0) & (lum >= max(95.0, float(min_lum)))
    else:
        tone_mask = np.ones((h, w), dtype=bool)
    cand = alpha & x_mask & y_mask & tone_mask
    ys, xs = np.where(cand)
    if len(ys) == 0:
        return {
            "found": False,
            "side": side,
            "pixel_count": 0,
            "diag_len_px": 0.0,
            "lum_mean": 0.0,
            "bbox": None,
            "tip_top_xy": None,
        }
    top_y = int(ys.min())
    top_row_xs = xs[ys == top_y]
    top_x_center = float(top_row_xs.mean())
    win = cand & (yy <= top_y + int(tip_window_px)) & (np.abs(xx.astype(np.float32) - top_x_center) <= float(tip_window_px))
    wy, wx = np.where(win)
    x_min, x_max = int(wx.min()), int(wx.max())
    y_min, y_max = int(wy.min()), int(wy.max())
    diag_len = float(math.hypot(x_max - x_min, y_max - y_min))
    return {
        "found": True,
        "side": side,
        "pixel_count": int(len(wy)),
        "diag_len_px": round(diag_len, 2),
        "lum_mean": round(float(lum[win].mean()), 2),
        "bbox": [x_min, y_min, x_max, y_max],
        "tip_top_xy": [round(top_x_center, 2), top_y],
    }


def detect_endpoint_weapon_tip_mode(
    front_rgba: np.ndarray,
    back_rgba: np.ndarray,
    requested_side: str = "auto",
    requested_color_mode: str = "auto",
    y_range: tuple[int, int] = (0, 88),
    center_exclude_px: int = 24,
    min_opaque_px: int = 20,
    min_toned_px: int = 25,
) -> tuple[str | None, str]:
    """Auto-detect `(front_side, color_mode)` without silently skipping single-side missing or non-silver weapons.

    Unlike a naive `s0 >= 25 and s1 >= 25` metal-only filter, this detector triggers whenever EITHER endpoint
    exhibits an upper outer weapon silhouette (`>= min_opaque_px`), preventing shrunk/missing/wrong-shoulder
    rear endpoints or brass/bamboo/dark-iron weapons from silently bypassing parity enforcement.
    """
    if requested_side in ("right", "left"):
        chosen_side: str | None = requested_side
    else:
        op_r0 = int(measure_weapon_tip_roi(front_rgba, side="right", y_range=y_range, center_exclude_px=center_exclude_px, color_mode="opaque")["pixel_count"])
        op_l1 = int(measure_weapon_tip_roi(back_rgba, side="left", y_range=y_range, center_exclude_px=center_exclude_px, color_mode="opaque")["pixel_count"])
        op_l0 = int(measure_weapon_tip_roi(front_rgba, side="left", y_range=y_range, center_exclude_px=center_exclude_px, color_mode="opaque")["pixel_count"])
        op_r1 = int(measure_weapon_tip_roi(back_rgba, side="right", y_range=y_range, center_exclude_px=center_exclude_px, color_mode="opaque")["pixel_count"])
        best_r = max(op_r0, op_l1)
        best_l = max(op_l0, op_r1)
        if best_r >= min_opaque_px and best_r >= best_l:
            chosen_side = "right"
        elif best_l >= min_opaque_px:
            chosen_side = "left"
        else:
            return None, (requested_color_mode if requested_color_mode in ("metal", "brass", "opaque") else "opaque")

    if requested_color_mode in ("metal", "brass", "opaque"):
        return chosen_side, requested_color_mode

    opp_side = "left" if chosen_side == "right" else "right"
    m0 = int(measure_weapon_tip_roi(front_rgba, side=chosen_side, y_range=y_range, center_exclude_px=center_exclude_px, color_mode="metal")["pixel_count"])
    m1 = int(measure_weapon_tip_roi(back_rgba, side=opp_side, y_range=y_range, center_exclude_px=center_exclude_px, color_mode="metal")["pixel_count"])
    b0 = int(measure_weapon_tip_roi(front_rgba, side=chosen_side, y_range=y_range, center_exclude_px=center_exclude_px, color_mode="brass")["pixel_count"])
    b1 = int(measure_weapon_tip_roi(back_rgba, side=opp_side, y_range=y_range, center_exclude_px=center_exclude_px, color_mode="brass")["pixel_count"])
    best_m = max(m0, m1)
    best_b = max(b0, b1)
    if best_m >= min_toned_px and best_m >= best_b:
        return chosen_side, "metal"
    if best_b >= min_toned_px:
        return chosen_side, "brass"
    return chosen_side, "opaque"


def measure_weapon_butt_roi(
    rgba: np.ndarray,
    side: str = "left",
    y_range: tuple[int, int] = (125, 182),
    center_exclude_px: int = 36,
    min_pixels: int = 15,
) -> dict[str, object]:
    """Measure exposed lower polearm shaft butt outside the robe silhouette (`|x - mid| >= 36`)."""
    if side not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'.")
    h, w = rgba.shape[:2]
    mid = w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    x_mask = (xx >= mid + center_exclude_px) if side == "right" else (xx < mid - center_exclude_px)
    y0, y1 = max(0, int(y_range[0])), min(h, int(y_range[1]))
    y_mask = (yy >= y0) & (yy < y1)
    cand = (rgba[:, :, 3] > 128) & x_mask & y_mask
    ys, xs = np.where(cand)
    if len(ys) < int(min_pixels):
        return {
            "found": False,
            "side": side,
            "pixel_count": int(len(ys)),
            "butt_end_xy": None,
        }
    bot_y = int(ys.max())
    bot_x_center = float(xs[ys == bot_y].mean())
    return {
        "found": True,
        "side": side,
        "pixel_count": int(len(ys)),
        "butt_end_xy": [round(bot_x_center, 2), bot_y],
    }


def check_endpoint_weapon_tip_parity(
    front_rgba: np.ndarray,
    back_rgba: np.ndarray,
    front_side: str = "right",
    y_range: tuple[int, int] = (0, 88),
    center_exclude_px: int = 20,
    color_mode: str = "metal",
    max_area_diff_pct: float = WEAPON_TIP_MAX_AREA_DIFF_PCT,
    max_len_diff_px: float = WEAPON_TIP_MAX_LEN_DIFF_PX,
    max_lum_diff: float = WEAPON_TIP_MAX_LUM_DIFF,
    max_pos_diff_px: float = WEAPON_TIP_MAX_POS_DIFF_PX,
    check_butt: bool = True,
    max_butt_area_diff_pct: float = WEAPON_BUTT_MAX_AREA_DIFF_PCT,
    max_butt_pos_diff_px: float = WEAPON_BUTT_MAX_POS_DIFF_PX,
) -> dict[str, object]:
    """Verify front (S) and rear (N) exposed weapon tips (and lower shaft butts) match before spending credits."""
    back_side = "left" if front_side == "right" else "right"
    f_stat = measure_weapon_tip_roi(front_rgba, side=front_side, y_range=y_range, center_exclude_px=center_exclude_px, color_mode=color_mode)
    b_stat = measure_weapon_tip_roi(back_rgba, side=back_side, y_range=y_range, center_exclude_px=center_exclude_px, color_mode=color_mode)
    failures: list[str] = []
    if not f_stat["found"]:
        failures.append(f"Front endpoint weapon tip missing on side='{front_side}' (mode='{color_mode}').")
    if not b_stat["found"]:
        failures.append(f"Back endpoint weapon tip missing on side='{back_side}' (mode='{color_mode}').")
    area_diff_pct = 0.0
    len_diff_px = 0.0
    lum_diff = 0.0
    pos_diff_px = 0.0
    w = int(front_rgba.shape[1])
    if f_stat["found"] and b_stat["found"]:
        a_f, a_b = int(f_stat["pixel_count"]), int(b_stat["pixel_count"])
        area_diff_pct = round(abs(a_f - a_b) / float(max(a_f, a_b, 1)) * 100.0, 2)
        len_diff_px = round(abs(float(f_stat["diag_len_px"]) - float(b_stat["diag_len_px"])), 2)
        lum_diff = round(abs(float(f_stat["lum_mean"]) - float(b_stat["lum_mean"])), 2)
        fx, fy = f_stat["tip_top_xy"]  # type: ignore[misc]
        bx, by = b_stat["tip_top_xy"]  # type: ignore[misc]
        mirror_fx = float(w - 1) - float(fx)
        pos_diff_px = round(float(math.hypot(mirror_fx - float(bx), float(fy) - float(by))), 2)
        if area_diff_pct > max_area_diff_pct:
            failures.append(
                f"Weapon tip area diff {area_diff_pct}% exceeds {max_area_diff_pct}% (front={a_f}px vs back={a_b}px)."
            )
        if len_diff_px > max_len_diff_px:
            failures.append(
                f"Weapon tip length diff {len_diff_px}px exceeds {max_len_diff_px}px "
                f"(front={f_stat['diag_len_px']}px vs back={b_stat['diag_len_px']}px)."
            )
        if lum_diff > max_lum_diff:
            failures.append(
                f"Weapon tip luminance diff {lum_diff} exceeds {max_lum_diff} "
                f"(front={f_stat['lum_mean']} vs back={b_stat['lum_mean']})."
            )
        if pos_diff_px > max_pos_diff_px:
            failures.append(
                f"Weapon tip mirrored position shift {pos_diff_px}px exceeds {max_pos_diff_px}px "
                f"(mirror(front)=[{mirror_fx}, {fy}] vs back=[{bx}, {by}])."
            )

    butt_report: dict[str, object] | None = None
    if check_butt:
        front_butt_side = "left" if front_side == "right" else "right"
        back_butt_side = front_side
        fb = measure_weapon_butt_roi(front_rgba, side=front_butt_side)
        bb = measure_weapon_butt_roi(back_rgba, side=back_butt_side)
        butt_area_diff = 0.0
        butt_pos_diff = 0.0
        if fb["found"] or bb["found"]:
            if fb["found"] != bb["found"]:
                failures.append(
                    f"Lower weapon butt presence mismatch (front[{front_butt_side}]={fb['found']} vs back[{back_butt_side}]={bb['found']})."
                )
            else:
                af, ab = int(fb["pixel_count"]), int(bb["pixel_count"])
                butt_area_diff = round(abs(af - ab) / float(max(af, ab, 1)) * 100.0, 2)
                bfx, bfy = fb["butt_end_xy"]  # type: ignore[misc]
                bbx, bby = bb["butt_end_xy"]  # type: ignore[misc]
                m_bfx = float(w - 1) - float(bfx)
                butt_pos_diff = round(float(math.hypot(m_bfx - float(bbx), float(bfy) - float(bby))), 2)
                if butt_area_diff > max_butt_area_diff_pct:
                    failures.append(
                        f"Lower weapon butt area diff {butt_area_diff}% exceeds {max_butt_area_diff_pct}% (front={af}px vs back={ab}px)."
                    )
                if butt_pos_diff > max_butt_pos_diff_px:
                    failures.append(
                        f"Lower weapon butt mirrored shift {butt_pos_diff}px exceeds {max_butt_pos_diff_px}px "
                        f"(mirror(front)=[{m_bfx}, {bfy}] vs back=[{bbx}, {bby}])."
                    )
        butt_report = {
            "front": fb,
            "back": bb,
            "area_diff_pct": butt_area_diff,
            "pos_diff_px": butt_pos_diff,
        }

    return {
        "passed": len(failures) == 0,
        "color_mode": color_mode,
        "front": f_stat,
        "back": b_stat,
        "area_diff_pct": area_diff_pct,
        "len_diff_px": len_diff_px,
        "lum_diff": lum_diff,
        "pos_diff_px": pos_diff_px,
        "butt": butt_report,
        "thresholds": {
            "max_area_diff_pct": max_area_diff_pct,
            "max_len_diff_px": max_len_diff_px,
            "max_lum_diff": max_lum_diff,
            "max_pos_diff_px": max_pos_diff_px,
        },
        "failures": failures,
    }


def render_endpoint_parity_card_4x(
    front_rgba: np.ndarray,
    back_rgba: np.ndarray,
    parity_report: dict[str, object],
    out_path: pathlib.Path,
    zoom: int = 4,
) -> pathlib.Path:
    """Render a 4x nearest-neighbor `S 0 deg | flip(S 0 deg) | N 180 deg` visual sign-off card before credit spend."""
    h, w = front_rgba.shape[:2]
    pw, ph = w * zoom, h * zoom
    pad = 12
    header_h = 64
    card_w = pw * 3 + pad * 4
    card_h = header_h + ph + pad * 2
    passed = bool(parity_report.get("passed", False))
    accent = (56, 230, 120) if passed else (255, 64, 64)

    card = Image.new("RGB", (card_w, card_h), DEFAULT_DARK_BG)
    dr = ImageDraw.Draw(card)
    font = _load_font(14)
    status_str = "PASS" if passed else "FAIL"
    summary_line = (
        f"[{status_str}] mode={parity_report.get('color_mode', 'metal')}  "
        f"area_diff={parity_report.get('area_diff_pct', 0)}%  "
        f"len_diff={parity_report.get('len_diff_px', 0)}px  "
        f"pos_diff={parity_report.get('pos_diff_px', 0)}px  "
        f"lum_diff={parity_report.get('lum_diff', 0)}"
    )
    dr.text((pad, 8), summary_line, fill=accent, font=font)

    panels = [
        ("S 0 deg (Front)", front_rgba),
        ("flip(S 0 deg) Ref", front_rgba[:, ::-1, :].copy()),
        ("N 180 deg (Back)", back_rgba),
    ]
    for idx, (title, arr) in enumerate(panels):
        ox = pad + idx * (pw + pad)
        oy = header_h
        dr.text((ox + 4, 36), title, fill=(235, 240, 248), font=font)
        im = Image.fromarray(arr, "RGBA").resize((pw, ph), Image.Resampling.NEAREST)
        bg = Image.new("RGB", (pw, ph), DEFAULT_MAGENTA_RGB)
        bg.paste(im, (0, 0), im)
        card.paste(bg, (ox, oy))
        dr.rectangle([ox - 1, oy - 1, ox + pw, oy + ph], outline=accent, width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    card.save(out_path, format="PNG")
    return out_path


def build_auto_turntable_seam_windows(
    all_frames: Sequence[Image.Image],
    segment_reports: Sequence[dict],
) -> list[dict]:
    """Build automatic North (inter-segment) and South (loop-closure) weapon-tip seam check windows."""
    total = len(all_frames)
    if total < 6 or len(segment_reports) < 2:
        return []
    seg0_cnt = len(segment_reports[0].get("picked_indices", ()))
    if seg0_cnt < 2 or seg0_cnt >= total - 1:
        return []
    arr_s = np.asarray(all_frames[0].convert("RGBA"), dtype=np.uint8)
    arr_n = np.asarray(all_frames[seg0_cnt].convert("RGBA"), dtype=np.uint8)
    chosen_side, chosen_color = detect_endpoint_weapon_tip_mode(
        arr_s,
        arr_n,
        requested_side="auto",
        requested_color_mode="auto",
        y_range=(0, 88),
        center_exclude_px=24,
    )
    if chosen_side is None:
        return []
    opp_side = "left" if chosen_side == "right" else "right"
    half_win = 2 if total >= 24 else 1
    n_indices = [i for i in range(seg0_cnt - half_win, seg0_cnt + half_win + 1) if 0 <= i < total]
    s_indices = [(total - half_win + k) % total for k in range(half_win * 2 + 1)]
    return [
        {
            "name": "north_seam",
            "side": opp_side,
            "color_mode": chosen_color,
            "y_range": [0, 88],
            "center_exclude_px": 20,
            "frame_indices": n_indices,
        },
        {
            "name": "south_seam",
            "side": chosen_side,
            "color_mode": chosen_color,
            "y_range": [0, 88],
            "center_exclude_px": 20,
            "frame_indices": s_indices,
        },
    ]


def run_multi_seam_weapon_tip_checks(
    all_frames: Sequence[Image.Image],
    windows: Sequence[dict],
) -> dict[str, object]:
    """Run weapon-tip seam continuity checks across multiple windows (e.g., both North and South seams)."""
    win_reports: list[dict[str, object]] = []
    all_failures: list[str] = []
    max_a = 0.0
    max_l = 0.0
    for idx, wcfg in enumerate(windows):
        wname = str(wcfg.get("name", f"seam_{idx}"))
        f_indices = wcfg.get("frame_indices")
        sub = (
            [np.asarray(all_frames[int(i)].convert("RGBA"), dtype=np.uint8) for i in f_indices]
            if f_indices is not None
            else [np.asarray(f.convert("RGBA"), dtype=np.uint8) for f in all_frames]
        )
        res = check_seam_weapon_tip_continuity(
            sub,
            side=str(wcfg.get("side", "left")),
            y_range=tuple(int(v) for v in wcfg.get("y_range", (0, 88))),
            center_exclude_px=int(wcfg.get("center_exclude_px", 20)),
            color_mode=str(wcfg.get("color_mode", "metal")),
            max_area_jump_pct=float(wcfg.get("max_area_jump_pct", WEAPON_SEAM_MAX_AREA_JUMP_PCT)),
            max_lum_jump=float(wcfg.get("max_lum_jump", WEAPON_SEAM_MAX_LUM_JUMP)),
        )
        res["name"] = wname
        if f_indices is not None:
            res["frame_indices"] = [int(i) for i in f_indices]
        max_a = max(max_a, float(res["max_area_jump_pct"]))
        max_l = max(max_l, float(res["max_lum_jump"]))
        for msg in res["failures"]:  # type: ignore[union-attr]
            all_failures.append(f"[{wname}] {msg}")
        win_reports.append(res)
    return {
        "passed": len(all_failures) == 0,
        "windows": win_reports,
        "max_area_jump_pct": round(max_a, 2),
        "max_lum_jump": round(max_l, 2),
        "failures": all_failures,
    }


def check_seam_weapon_tip_continuity(
    frames: Sequence[np.ndarray],
    side: str = "left",
    y_range: tuple[int, int] = (0, 80),
    center_exclude_px: int = 20,
    color_mode: str = "metal",
    max_area_jump_pct: float = WEAPON_SEAM_MAX_AREA_JUMP_PCT,
    max_lum_jump: float = WEAPON_SEAM_MAX_LUM_JUMP,
) -> dict[str, object]:
    """Detect abrupt single-frame weapon-tip area or luminance pops across turntable half-seams."""
    per_frame = [
        measure_weapon_tip_roi(f, side=side, y_range=y_range, center_exclude_px=center_exclude_px, color_mode=color_mode)
        for f in frames
    ]
    pairs: list[dict[str, object]] = []
    failures: list[str] = []
    max_a = 0.0
    max_l = 0.0
    for i in range(len(per_frame) - 1):
        p0, p1 = per_frame[i], per_frame[i + 1]
        if p0["found"] != p1["found"]:
            failures.append(f"Seam pair ({i}->{i + 1}): weapon tip visibility flipped ({p0['found']} -> {p1['found']}).")
            pairs.append({"pair": [i, i + 1], "area_jump_pct": 100.0, "lum_jump": 255.0})
            max_a = 100.0
            max_l = 255.0
            continue
        if not p0["found"]:
            pairs.append({"pair": [i, i + 1], "area_jump_pct": 0.0, "lum_jump": 0.0})
            continue
        a0, a1 = int(p0["pixel_count"]), int(p1["pixel_count"])
        aj = round(abs(a1 - a0) / float(max(a0, a1, 1)) * 100.0, 2)
        lj = round(abs(float(p1["lum_mean"]) - float(p0["lum_mean"])), 2)
        max_a = max(max_a, aj)
        max_l = max(max_l, lj)
        pairs.append({"pair": [i, i + 1], "area_jump_pct": aj, "lum_jump": lj})
        if aj > max_area_jump_pct:
            failures.append(
                f"Seam pair ({i}->{i + 1}): weapon tip area jump {aj}% exceeds {max_area_jump_pct}% ({a0}px -> {a1}px)."
            )
        if lj > max_lum_jump:
            failures.append(
                f"Seam pair ({i}->{i + 1}): weapon tip luminance jump {lj} exceeds {max_lum_jump} "
                f"({p0['lum_mean']} -> {p1['lum_mean']})."
            )
    return {
        "passed": len(failures) == 0,
        "side": side,
        "per_frame": per_frame,
        "pairs": pairs,
        "max_area_jump_pct": round(max_a, 2),
        "max_lum_jump": round(max_l, 2),
        "thresholds": {
            "max_area_jump_pct": max_area_jump_pct,
            "max_lum_jump": max_lum_jump,
        },
        "failures": failures,
    }


def build_turntable_180_prompt(
    character_desc: str,
    weapon_desc: str,
    via_side: str = "right",
    has_ponytail: bool = True,
    chroma_id: bool = False,
) -> str:
    """Build the verified free-180-deg S->N (or N->S) turntable prompt preventing floating side weapons."""
    if via_side not in ("right", "left"):
        raise ValueError("via_side must be 'right' or 'left'.")
    path_clause = (
        "from the exact pure front view (0 deg, initial frame) through the front-right 3/4 view (0.75s), "
        "pure right-profile facing RIGHT (90 deg, 1.5s), and back-right 3/4 view (2.25s) into the exact pure back view (180 deg, end frame)."
        if via_side == "right"
        else "from the exact pure back view (180 deg, initial frame) through the back-left 3/4 view (0.75s), "
        "pure left-profile facing LEFT (270 deg, 1.5s), and front-left 3/4 view (2.25s) into the exact pure front view (0 deg, end frame)."
    )
    out_dir = "left" if via_side == "right" else "right"
    hair_clause = (
        f" At the side-profile midpoint (1.5s), tuck the rigid shaft snugly INSIDE the hair depth pressed directly "
        f"against the rear edge of the shoulder, upper back, and sleeve so the soft high ponytail naturally drapes "
        f"and puffs OUTSIDE to the {out_dir} behind the shaft (hair is soft; the rigid weapon stays pressed on the body)."
        if has_ponytail
        else " At the side-profile midpoint (1.5s), press the rigid shaft tightly flush against the rear contour of the shoulder blade and spine."
    )
    chroma_clause = (
        " Strictly lock vivid COBALT-BLUE primary cloth and vivid ORCHID-VIOLET border/sash with ZERO hue shift."
        if chroma_id
        else ""
    )
    return (
        "Static locked-off orthographic 2D retro RPG wuxia pixel-art sprite turntable rotation. "
        "Zero camera movement, zero zoom, zero pan, zero tilt, zero shake, completely flat unlit uniform "
        "#00B140 chroma green screen background, zero floor plane, zero ground shadow, zero vignette, "
        "zero motion blur, zero blinking, silent. "
        f"Strictly preserve {character_desc} with zero style drift.{chroma_clause} "
        f"Over 3.0 seconds, smoothly rotate the standing character in place like a solid 3D figurine at steady constant angular speed by exactly 180 degrees {path_clause} "
        f"CRITICAL WEAPON ATTACHMENT (0px gap): {weapon_desc} MUST stay physically pressed tightly flush against the shoulder blade and spine throughout the ENTIRE 180-degree rotation. "
        "NEVER float the weapon behind the back, NEVER leave ANY green background air gap between the shaft and the upper back/shoulders/waist, "
        f"and NEVER tilt it backward like a protruding antenna.{hair_clause} "
        "On rear and 3/4-rear views, press the diagonal shaft flat against the robe folds with a subtle crisp dark contact shadow directly underneath. "
        "Zero chest straps, zero connector rods, unbroken dark 1px outer pixel outline, flat stepped cel-shading."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plan-B (omni-1.2 i2v) sprite turntable & combat interpolation pipeline."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prep = sub.add_parser("prepare", help="Pack transparent PNG keyframes into 16:9 #00B140 green-screen canvases.")
    p_prep.add_argument("--inputs", nargs="+", required=True, help="Input transparent RGBA PNG paths.")
    p_prep.add_argument("--out-dir", required=True, help="Output directory for packed 16:9 PNGs.")
    p_prep.add_argument("--scale", type=int, default=3, help="Target integer NEAREST upscale factor (default: 3).")
    p_prep.add_argument("--width", type=int, default=1280, help="Canvas width (default: 1280).")
    p_prep.add_argument("--height", type=int, default=720, help="Canvas height (default: 720).")
    p_prep.add_argument(
        "--min-top-margin",
        type=int,
        default=COMBAT_RECOMMENDED_MIN_TOP_MARGIN,
        action=_TrackExplicitInt,
        help="Minimum blank green headroom above opaque sprite pixels (default: 210px for overhead swings).",
    )
    p_prep.add_argument(
        "--min-side-margin",
        type=int,
        default=DEFAULT_MIN_SIDE_MARGIN,
        action=_TrackExplicitInt,
        help="Minimum blank green margin left/right of opaque sprite pixels (default: 180px; combat default: 220px).",
    )
    p_prep.add_argument(
        "--action-kind",
        choices=("turntable", "combat"),
        default="turntable",
        help="Motion profile: 'combat' raises unspecified margin thresholds to top=210px and side=220px with warnings.",
    )
    p_prep.add_argument(
        "--weapon-tip-parity",
        choices=("auto", "right", "left", "off"),
        default="auto",
        help="Hard-block 2-endpoint turntable packing if opposite upper weapon tips/butts diverge (default: auto).",
    )
    p_prep.add_argument(
        "--weapon-color-mode",
        choices=("auto", "metal", "brass", "opaque"),
        default="auto",
        help="Weapon tip material detector mode (default: auto waterfalls metal -> brass -> opaque silhouette).",
    )
    p_prep.add_argument(
        "--parity-card",
        default=None,
        help="Optional explicit path for the 4x S/flip(S)/N visual sign-off card PNG (written even on fail).",
    )
    p_prep.add_argument("--bottom-margin", type=int, default=72, help="Nominal bottom margin below canvas cell (default: 72px).")
    p_prep.add_argument("--no-auto-fit", action="store_true", help="Warn instead of reducing integer scale if headroom is tight.")
    p_prep.add_argument("--keep-absolute-paths", action="store_true", help="Keep local absolute paths in prepare_manifest.json (default: relative/aliased).")
    p_prep.set_defaults(func=_cmd_prepare)

    p_run = sub.add_parser("run", help="Serially invoke video runner CLI video i2v (dry-run unless --confirm-spend).")
    p_run.add_argument("--manifest", required=True, help="JSON list of {tag, initial_frame, end_frame, out_file, prompt, duration?}.")
    p_run.add_argument("--project", required=True, help="Google Flow project UUID to reuse serially.")
    p_run.add_argument(
        "--max-credits-per-clip",
        type=int,
        default=None,
        help="Optional per-clip credit cap (N4 duration table ceiling: 3s->9, 6s->18, 7s->21; never > --dry-run-quote).",
    )
    p_run.add_argument(
        "--dry-run-quote",
        type=int,
        default=None,
        help="Optional observed --dry-run Flow credit quote; hard-blocks if --max-credits-per-clip exceeds it.",
    )
    p_run.add_argument("--timeout", type=int, default=420, help="Per-clip subprocess hard timeout in seconds (default: 420).")
    p_run.add_argument("--runner-cmd", "--gflow-cmd", dest="gflow_cmd", default=None, help="Explicit path to video runner CLI wrapper (bare gflow forbidden).")
    p_run.add_argument("--summary", default=None, help="Path for incremental run summary JSON.")
    p_run.add_argument("--overwrite", action="store_true", help="Re-generate clips even if out_file already exists.")
    p_run.add_argument("--confirm-spend", action="store_true", help="Required flag to authorize actual billed generation.")
    p_run.set_defaults(func=_cmd_run)

    p_v2v = sub.add_parser(
        "video-edit",
        help="N4 official V2V wrapper around video runner CLI video edit (dry-run unless --confirm-spend).",
    )
    p_v2v.add_argument("--manifest", default=None, help="JSON list of {tag, source_video, out_file, prompt, refs?, duration?, dry_run_quote?}.")
    p_v2v.add_argument("--source", default=None, help="Single-job local video file or Flow clip UUID.")
    p_v2v.add_argument("--prompt", default=None, help="Single-job video-edit prompt.")
    p_v2v.add_argument("--out-file", default=None, help="Single-job output MP4 path.")
    p_v2v.add_argument("--tag", default=None, help="Single-job checkpoint tag.")
    p_v2v.add_argument("--ref", dest="refs", action="append", default=[], help="Reference image path (repeatable, up to 5).")
    p_v2v.add_argument("--duration", type=int, default=6, help="Clip duration in seconds for N4 credit cap lookup (3/6/7, default: 6).")
    p_v2v.add_argument("--model", default="omni-1.2", help="Video edit model (default: omni-1.2).")
    p_v2v.add_argument("--aspect", default="16:9", help="Output aspect ratio (default: 16:9).")
    p_v2v.add_argument("--resolution", default="720p", help="Output resolution (default: 720p).")
    p_v2v.add_argument("--profile", default=None, help="Optional video runner CLI profile name.")
    p_v2v.add_argument("--project", required=True, help="Google Flow project UUID to reuse serially.")
    p_v2v.add_argument(
        "--max-credits-per-clip",
        type=int,
        default=None,
        help="Optional per-clip credit cap (N4 duration ceiling: 3s->9, 6s->18, 7s->21; never > --dry-run-quote).",
    )
    p_v2v.add_argument(
        "--dry-run-quote",
        type=int,
        default=None,
        help="Optional observed --dry-run Flow credit quote; hard-blocks if --max-credits-per-clip exceeds it.",
    )
    p_v2v.add_argument("--timeout", type=int, default=420, help="Per-clip subprocess hard timeout in seconds (default: 420).")
    p_v2v.add_argument("--runner-cmd", "--gflow-cmd", dest="gflow_cmd", default=None, help="Explicit path to video runner CLI wrapper (bare gflow forbidden).")
    p_v2v.add_argument("--summary", default=None, help="Path for incremental V2V checkpoint summary JSON.")
    p_v2v.add_argument("--overwrite", action="store_true", help="Re-generate clips even if out_file already exists.")
    p_v2v.add_argument("--confirm-spend", action="store_true", help="Required flag to authorize actual billed V2V generation.")
    p_v2v.set_defaults(func=_cmd_video_edit)

    p_v2v_prep = sub.add_parser(
        "prep-v2v-base",
        help="Offline zero-credit preprocessor: shorten final-strike freeze & pad >=0.55s static stance tail for V2V.",
    )
    p_v2v_prep.add_argument("--input", required=True, help="Source green-screen base MP4 (never overwritten).")
    p_v2v_prep.add_argument("--out", required=True, help="Output V2V-ready MP4 path.")
    p_v2v_prep.add_argument("--out-strip", default=None, help="Optional before/after timeline comparison PNG path.")
    p_v2v_prep.add_argument("--out-report", default=None, help="Optional JSON metrics report path.")
    p_v2v_prep.add_argument("--frames-dir", default=None, help="Optional cached extracted PNG frame directory.")
    p_v2v_prep.add_argument("--freeze-start", type=int, default=None, help="Optional manual freeze start raw frame index.")
    p_v2v_prep.add_argument("--freeze-end", type=int, default=None, help="Optional manual freeze end raw frame index.")
    p_v2v_prep.add_argument("--keep-freeze-frames", type=int, default=None, help="Optional explicit freeze frames to keep.")
    p_v2v_prep.add_argument("--min-freeze-keep", type=int, default=4, help="Minimum final-strike hold frames to keep (default: 4).")
    p_v2v_prep.add_argument("--target-retract-end-sec", type=float, default=5.0, help="Target retraction completion time in sec (default: 5.0).")
    p_v2v_prep.add_argument("--min-tail-hold-sec", type=float, default=0.70, help="Target static ready-stance tail hold in sec (default: 0.70).")
    p_v2v_prep.add_argument("--max-retract-end-sec", type=float, default=5.15, help="Hard verification ceiling for retract completion (default: 5.15s).")
    p_v2v_prep.add_argument("--min-verified-tail-hold-sec", type=float, default=0.55, help="Hard verification floor for static tail hold (default: 0.55s).")
    p_v2v_prep.add_argument("--min-verified-iou", type=float, default=0.98, help="Hard verification floor for IoU(f0, f_last) (default: 0.98).")
    p_v2v_prep.add_argument("--tail-stance-source", choices=("best", "f0"), default="best", help="Tail hold source frame: highest-IoU end frame ('best') or 'f0'.")
    p_v2v_prep.add_argument("--crf", type=int, default=14, help="H.264 CRF quality (default: 14).")
    p_v2v_prep.add_argument("--ffmpeg", default=None, help="Optional explicit ffmpeg executable path.")
    p_v2v_prep.set_defaults(func=_cmd_prep_v2v_base)

    p_comp = sub.add_parser("compile", help="Resample, soft-pixel-lock, key green screen, and build SpriteSheet + QA GIF.")
    p_comp.add_argument("--config", required=True, help="Compile JSON config path.")
    p_comp.add_argument("--smear-mode", choices=("clean", "keep"), default=None, help="Override preset smear handling.")
    p_comp.add_argument(
        "--allow-smear-fallback",
        action="store_true",
        help="Allow compile to exit 0 even when auto_avoid_smear had to skip dodging smear frames due to insufficient valid frames.",
    )
    p_comp.add_argument("--ffmpeg", default=None, help="Optional explicit ffmpeg executable path.")
    p_comp.set_defaults(func=_cmd_compile)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
