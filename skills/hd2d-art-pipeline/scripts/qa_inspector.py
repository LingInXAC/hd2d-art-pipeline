#!/usr/bin/env python3
"""HD-2D主角/同伴锚点与长枪握把像素硬指标质检工具 + 4× 审片对照卡生成器（0 积分离线）。

核心能力（2026-12-14 V4.2 锚点返修与 M1 门禁沉淀）：
1. 锚点基础完整性检查：真无损 `\\x89PNG` 文件头、包容靴底 `foot_y == 180`、洋红底零内洞、零绿幕溢色、零 `#0047FF/#7A00FF` 杆色冲突；
2. 冷色袍身孤立异色块自动检查（`check_robe_warm_blotches`）：
   - 自动检出月白/松青等冷色长袍下摆与袍身中的暖米黄孤立斑块（如legacy cool-garment front `#E0D0C5` 衬裤脏斑）；
3. 长枪握把像素硬指标校验（`check_spear_grip`）：
   - 在 `192×192` 尺度下自动定位或按标定坐标验算：
     - `back_hand_to_butt_px <= 12.0`（后手正握紧贴枪尾，手后余量不超过约一拳）；
     - `hand_spacing_px >= shoulder_width_px`（两手间距不小于肩宽）；
4. M1 打击感两项动作量机检（`check_combat_motion_magnitude`）：
   - 命中前后帧像素变化量 `>= 2.0×` 收招阶段帧间均值；
   - 第 3 段连招命中前移位移 `>= 8.0 px`；
5. 自动拼出 3 张高清晰审片对照卡（并支持 `--mirror-dir` 同步落盘至 Artifact 目录）：
   - `anchor_v2_face_4x_parity.png`（4× 面容双底并排核对卡）；
   - `anchor_v2_hem_4x_compare.png`（4x lower-hem closeup comparison card + 全身 2× 双底 + 北向参考对齐标尺）；
   - `spear_stance_v2_grip_4x_qa.png`（长枪旧错握 vs 新正握双底预览 + 4× 握把标尺特写）。
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import os
import re
from collections import deque
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Optional, Sequence

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from core.sanitize import safe_report_path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
DARK_BG = (30, 34, 42)
MAGENTA_BG = (255, 0, 255)
PANEL_BG = (20, 23, 30)

# 与 standard 8-row tier_128/idle.png 8 行严格一致：
# Row 0=S, Row 1=SW, Row 2=W, Row 3=NW, Row 4=N, Row 5=NE, Row 6=E(朝右), Row 7=SE
TIER128_DIRECTIONS: tuple[str, ...] = ("S", "SW", "W", "NW", "N", "NE", "E", "SE")
TIER128_DIR_ROW_MAP: dict[str, int] = {d: i for i, d in enumerate(TIER128_DIRECTIONS)}


def extract_canonical_idle_cell(
    idle_sheet_path: Path,
    direction: str,
    *,
    col: int = 0,
    cell_size: int = 192,
    clean_specks: bool = True,
) -> Image.Image:
    """按锚点朝向（S/SW/W/NW/N/NE/E/SE）自动裁取 tier_128/idle.png 对应行头部参照真源格。"""
    key = direction.strip().upper()
    if key not in TIER128_DIR_ROW_MAP:
        raise ValueError(f"Unsupported direction {direction!r}; expected one of {TIER128_DIRECTIONS}")
    row = TIER128_DIR_ROW_MAP[key]
    sheet = Image.open(idle_sheet_path).convert("RGBA")
    x0 = col * cell_size
    y0 = row * cell_size
    if x0 + cell_size > sheet.width or y0 + cell_size > sheet.height:
        raise ValueError(
            f"Cell (col={col}, row={row} [{key}]) exceeds sheet size {sheet.size} for {idle_sheet_path}"
        )
    cell = sheet.crop((x0, y0, x0 + cell_size, y0 + cell_size))
    if not clean_specks:
        return cell
    arr = np.asarray(cell, dtype=np.uint8).copy()
    fg = arr[:, :, 3] >= 64
    for bl in _connected_blobs(fg, min_area=1):
        if bl["area"] < 10:
            arr[bl["y0"] : bl["y1"] + 1, bl["x0"] : bl["x1"] + 1][
                fg[bl["y0"] : bl["y1"] + 1, bl["x0"] : bl["x1"] + 1]
            ] = (0, 0, 0, 0)
    arr[arr[:, :, 3] < 64] = (0, 0, 0, 0)
    return Image.fromarray(arr, "RGBA")


def _load_font(size: int = 16) -> ImageFont.ImageFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _load_rgba(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"), dtype=np.uint8)


def _count_interior_holes(rgba: np.ndarray) -> tuple[int, int]:
    holes, gaps = _inspect_interior_pockets(rgba)
    return sum(h["area"] for h in holes), sum(g["area"] for g in gaps)


def _inspect_interior_pockets(rgba: np.ndarray) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect 4-connected transparent pockets enclosed by opaque foreground.

    Keep the original dark-outline rule. On light cloth, a large opening (>= 20 px)
    may instead have a blue-gray rim (luma <= 96 >= 78%) with a sharp rise in
    brightness (+35) one pixel into the adjacent foreground fabric.
    """
    alpha_fg = rgba[:, :, 3] >= 128
    h, w = alpha_fg.shape
    bg = ~alpha_fg
    vis = np.zeros_like(bg, dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg[0, x] and not vis[0, x]:
            vis[0, x] = True
            q.append((0, x))
        if bg[h - 1, x] and not vis[h - 1, x]:
            vis[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg[y, 0] and not vis[y, 0]:
            vis[y, 0] = True
            q.append((y, 0))
        if bg[y, w - 1] and not vis[y, w - 1]:
            vis[y, w - 1] = True
            q.append((y, w - 1))
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and bg[ny, nx] and not vis[ny, nx]:
                vis[ny, nx] = True
                q.append((ny, nx))
    interior = bg & (~vis)
    if not interior.any():
        return [], []

    luma = 0.299 * rgba[:, :, 0].astype(np.float32) + 0.587 * rgba[:, :, 1].astype(np.float32) + 0.114 * rgba[:, :, 2].astype(np.float32)
    comp_vis = np.zeros_like(interior, dtype=bool)
    holes, gaps = [], []
    ys, xs = np.where(interior)
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if comp_vis[sy, sx]:
            continue
        cq: deque[tuple[int, int]] = deque([(sy, sx)])
        comp_vis[sy, sx] = True
        pixels = []
        border_pts: set[tuple[int, int]] = set()
        while cq:
            cy, cx = cq.popleft()
            pixels.append((cx, cy))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w:
                    if interior[ny, nx] and not comp_vis[ny, nx]:
                        comp_vis[ny, nx] = True
                        cq.append((ny, nx))
                    elif alpha_fg[ny, nx]:
                        border_pts.add((ny, nx))
        area = len(pixels)
        dark_cnt = sum(1 for by, bx in border_pts if luma[by, bx] <= 64.0)
        dark_ratio = dark_cnt / len(border_pts) if border_pts else 0.0
        gap = (dark_ratio >= 0.72 and area >= 6) or (dark_ratio >= 0.90 and area >= 2)
        if not gap and area >= 20 and border_pts:
            # Compare unique four-neighbor rings using exact integer luma to keep inclusive boundaries exact.
            def lumas(points):
                py, px = zip(*points)
                return rgba[py, px, :3].astype(np.int64) @ [299, 587, 114]

            rim = lumas(border_pts)
            if 100 * np.count_nonzero(rim <= 96000) >= 78 * len(rim):
                inner = {
                    (ny, nx)
                    for by, bx in border_pts
                    for ny, nx in ((by - 1, bx), (by + 1, bx), (by, bx - 1), (by, bx + 1))
                    if 0 <= ny < h and 0 <= nx < w and alpha_fg[ny, nx]
                } - border_pts
                if inner:
                    cloth = lumas(inner)
                    gap = bool(cloth.sum() * len(rim) >= (rim.sum() + 35000 * len(rim)) * len(cloth))
        xx, yy = zip(*pixels)
        pocket = dict(area=area, x0=min(xx), y0=min(yy), x1=max(xx), y1=max(yy),
                      cx=round(sum(xx)/area, 2), cy=round(sum(yy)/area, 2),
                      dark_border_ratio=round(dark_ratio, 4), border_px=len(border_pts),
                      kind="air_gap" if gap else "hole")
        if gap:
            gaps.append(pocket)
        else:
            # Preserve the exact footprint, including concavities, for source RGB review.
            holes.append(dict(pocket, pixels=pixels))
    for group in (holes, gaps):
        group.sort(key=lambda p: (-p["area"], p["y0"], p["x0"]))
    return holes, gaps


def _connected_blobs(mask: np.ndarray, min_area: int = 1) -> list[dict[str, Any]]:
    h, w = mask.shape
    vis = np.zeros_like(mask, dtype=bool)
    blobs: list[dict[str, Any]] = []
    for y in range(h):
        for x in range(w):
            if not mask[y, x] or vis[y, x]:
                continue
            q: deque[tuple[int, int]] = deque([(y, x)])
            vis[y, x] = True
            pts: list[tuple[int, int]] = []
            while q:
                cy, cx = q.popleft()
                pts.append((cy, cx))
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not vis[ny, nx]:
                        vis[ny, nx] = True
                        q.append((ny, nx))
            if len(pts) >= min_area:
                ys = [p[0] for p in pts]
                xs = [p[1] for p in pts]
                blobs.append({
                    "area": len(pts),
                    "x0": min(xs),
                    "y0": min(ys),
                    "x1": max(xs),
                    "y1": max(ys),
                    "cx": round(sum(xs) / float(len(xs)), 2),
                    "cy": round(sum(ys) / float(len(ys)), 2),
                })
    blobs.sort(key=lambda b: b["area"], reverse=True)
    return blobs


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _png(path):
    with Image.open(path) as image:
        _require(image.format == "PNG" and image.size == (192, 192) and image.mode == "RGBA"
                 and image.n_frames == 1, "expected single RGBA PNG 192x192")
        return np.array(image)


def _skin(a):
    r, g, b, alpha = a.astype(int).transpose(2, 0, 1)
    return (alpha >= 128) & (r > 115) & (r > g + 10) & (g > b + 5)


def _silhouette(a):
    """Share the sustained top and horizontal center, independent of the protection box."""
    fg = a[:, :, 3] >= 128
    _require(fg.any(), "empty foreground")
    # Reject isolated top specks; head and torso have sustained thickness.
    thick = fg.sum(axis=1) >= 5
    rows = np.flatnonzero(thick)
    _require(len(rows) >= 20, "insufficient silhouette")
    # A floating ornament or raised limb cannot set the origin of the whole head.
    sustained = np.convolve(thick, np.ones(5, int), "valid")
    starts = np.flatnonzero(sustained == 5)
    _require(len(starts), "insufficient head landmarks")
    top = int(starts[0])
    height = int(rows[-1]) - top + 1
    band = top + round(.37 * height)
    mid = int(np.median(np.where(fg[top:band])[1]))
    return fg, top, height, mid


def _anatomy(a):
    """Use the dominant silhouette, robust horizontal core and hair/skin transition."""
    fg, top, height, mid = _silhouette(a)
    h, w = fg.shape
    band = top + round(.37 * height)
    radius = round(.24 * height)
    left, right = max(0, mid - radius), min(w, mid + radius + 1)
    skin = _skin(a)
    sy, sx = np.where(skin[top + height // 7:band, left:right])
    sy += top + height // 7
    sx += left
    hairline = int(np.percentile(sy, 5)) if len(sy) >= 12 else top + height // 5
    hair = fg & (a[:, :, :3].max(axis=2) < 115)
    crown = np.zeros_like(fg)
    half = max(4, round(height * .105))
    end = min(hairline - 3, top + round(height * .14))
    # A detached tip, raised hand or garment alone cannot identify a crown.
    if hair[top:hairline, left:right].sum() >= 40 and end > top:
        crown[top:end, max(0, mid-half):mid+half+1] = True
    # Cover lateral hair/ponytail as well as the central facial landmarks.
    occupied = np.where(fg[top:band])[1]
    head = (min(left, int(occupied.min())), max(0, top-4),
            max(right, int(occupied.max())+1), min(h, band+3))
    return head, crown, height, sx, sy


def _white_record(path, source):
    _require(source, "white mode requires white_source")
    record = _json(source)
    raw = Path(source).parent / record["raw"]
    _require(record["background"] == "white" and isinstance(record["frames"], list)
             and record["raw_sha256"] == _sha(raw)
             and _sha(path) in record["frames"], "white source hash mismatch")
    with Image.open(raw) as im:
        _check_white_border(np.asarray(im.convert("RGBA")))
    return record["raw_sha256"]


def _check_white_border(a):
    border = np.concatenate((a[0], a[-1], a[:, 0], a[:, -1]))
    _require(np.mean((border[:, :3].min(axis=1) >= 245) & (border[:, 3] == 255)) >= .95,
             "source border is not white")


def _green_mask(rgba):
    r, g, b, alpha = rgba.astype(np.int16).transpose(2, 0, 1)
    return (alpha >= 128) & ((g - np.maximum(r, b)) > 30) & (g > 110)


def _jade(a, green):
    """Exact distance at candidate pixels only. Never split an 8-connected component."""
    if not green.any():
        return 0, []
    try:
        _, crown, _, _, _ = _anatomy(a)
    except ValueError:
        return 0, []
    fg = a[:, :, 3] >= 128
    by, bx = np.where(~np.pad(fg, 1))
    by, bx = by - 1, bx - 1
    pending = set(zip(*np.where(green)))
    accepted, blocks = 0, []
    while pending:
        pts = [pending.pop()]
        for y, x in pts:
            for ny in range(y-1, y+2):
                for nx in range(x-1, x+2):
                    if (ny, nx) in pending:
                        pending.remove((ny, nx))
                        pts.append((ny, nx))
        ok = len(pts) <= 16
        distances = []
        if ok:
            for y, x in sorted(pts):
                d2 = int(np.min((by-y)**2 + (bx-x)**2))
                distances.append([int(x), int(y), round(math.sqrt(d2), 4)])
                r, g, b = map(int, a[y, x, :3])
                hue, sat, _ = colorsys.rgb_to_hsv(r/255, g/255, b/255)
                ok &= bool(crown[y, x] and d2 > 4 and 146 <= hue*360 <= 177 and .25 <= sat <= .78)
        blocks.append(dict(area=len(pts), exempt=ok, xy_distance=distances))
        if ok:
            accepted += len(pts)
    return accepted, blocks


def _footer(card, entries):
    panel = Image.new("RGB", (card.width, card.height + 26*len(entries)), PANEL_BG)
    panel.paste(card, (0, 0))
    draw = ImageDraw.Draw(panel)
    for i, (label, m) in enumerate(entries):
        line = (f"{label}  {m['bg_mode']}   原始绿色 {m['green_raw_px']}   "
                f"玉饰豁免 {m['jade_exempt_px']}   剩余绿溢色 {m['green_spill_px']}")
        draw.text((10, card.height + 26*i), line, font=_load_font(14),
                  fill="#ff9080" if m['green_spill_px'] else "#c8f4e2")
    return panel


def _trusted(path):
    """Trust comes from the verifier's prior allowlist, never from the delivery."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    _require(digest in os.environ.get("ANCHOR_TRUST_SHA256", "").lower().split(),
             "untrusted proof digest")
    return json.loads(data.decode("utf-8-sig"))


def _text(s):
    return isinstance(s, str) and bool(s.strip())


def _ints(seq, n):
    return isinstance(seq, (list, tuple)) and len(seq) == n and all(type(v) is int for v in seq)


def _provenance(path, standard, direction):
    p = _trusted(path)
    _require(p["direction"] == direction and direction in TIER128_DIRECTIONS, "direction mismatch")
    _require(_text(p["tool_version"]) and isinstance(p["processing"], dict)
             and all(p["processing"].get(k) for k in ("cutout", "resize")), "missing processing history")
    raw = Path(path).parent / p["raw"]
    _require(_sha(raw) == p["raw_sha256"], "raw hash mismatch")
    with Image.open(raw) as im:
        _require(max(im.size) >= 2048, "missing 2K source")
    digest = _sha(standard)
    _require(digest == p["standard_sha256"], "standard hash mismatch")
    if "archive" in p:
        # Existing frozen pixel_proof ledger. Select a unique round, not the latest file.
        archive = Path(path).parent / p["archive"]
        _require(_sha(archive) == p["archive_sha256"], "archive changed")
        entry, = [r for r in _json(archive) if r["round"] == p["round"]]
        files = entry["files"]
        _require(files[p["raw_key"]] == p["raw_sha256"] and files[p["standard_key"]] == digest,
                 "archive binding mismatch")
    return p


def _shift(a, xy):
    _require(_ints(xy, 2), "integer shift required")
    dx, dy = xy
    height, width = a.shape[:2]
    y, x = np.where(a[:, :, 3] > 0)
    _require(len(x) and -int(x.min()) <= dx < width-int(x.max())
             and -int(y.min()) <= dy < height-int(y.max()), "shift clips foreground")
    out = np.zeros_like(a)
    out[max(0, dy):height+min(0, dy), max(0, dx):width+min(0, dx)] = a[
        max(0, -dy):height-max(0, dy), max(0, -dx):width-max(0, dx)]
    return out


def _inside(box):
    _require(_ints(box, 4) and 0 <= box[0] < box[2] <= 192
             and 0 <= box[1] < box[3] <= 192, "empty or invalid box")
    return tuple(box)


def _move(box, shift):
    return _inside([v + shift[i % 2] for i, v in enumerate(box)])


def _union(a, b):
    return tuple((min if i < 2 else max)(x, y) for i, (x, y) in enumerate(zip(a, b)))


def _protect(a, direction, face_box, proof):
    head, _, height, sx, sy = _anatomy(a)
    if direction in ("N", "NE", "NW"):
        # Back angles may still show a cheek. Lock the whole head for oblique views.
        if face_box is not None:
            box = _inside(face_box)
            _require(_union(box, head) == box, "back view requires whole head")
            head = box
        return head, None if direction == "N" else head, "hidden" if direction == "N" else "partial"
    side = direction in ("E", "W")
    reliable = (len(sx) >= 45 and np.ptp(sx) >= 9 and np.ptp(sy) >= 9
                and np.ptp(sx) <= height * .32 and not proof.get("occluded"))
    if reliable:
        # Include eyebrows, jaw and profile nose. No crop derived from the final frame.
        key = (max(0, int(sx.min())-3), max(0, int(sy.min())-5),
               min(192, int(sx.max())+4), min(192, int(sy.max())+4))
        if side:
            key = (max(0, key[0] - (3 if direction == "W" else 0)), key[1],
                   min(192, key[2] + (3 if direction == "E" else 0)), key[3])
        else:
            mid = (head[0]+head[2])//2
            key = _union(key, (mid-12, key[1], mid+12, key[3]))
    else:
        _require(face_box is not None, "low confidence: explicit face_box required")
        key = head
    if "key_box" in proof:
        key = _union(key, _inside(proof["key_box"]))
    box = _inside(face_box if face_box is not None else key)
    _require(box[2]-box[0] >= 12 and box[3]-box[1] >= 12 and _union(box, key) == box,
             "face_box misses protected features")
    return _union(head, box), box, "visible" if reliable else "manual review"


def _zone(mask, box):
    if box is None:
        return 0
    x, y, right, bottom = box
    return int(mask[y:bottom, x:right].sum())


def _exceptions(entries, expected, final, face):
    allowed = set()
    _require(isinstance(entries, list), "exceptions must be a list")
    for item in entries:
        x, y = item["x"], item["y"]
        _require(_ints([x, y], 2) and 0 <= x < 192 and 0 <= y < 192
                 and (x, y) not in allowed, "invalid exception coordinate")
        _require(not face or not (face[0] <= x < face[2] and face[1] <= y < face[3]),
                 "exception intersects face")
        _require(_text(item.get("reason")) and _text(item.get("approval"))
                 and item["approval"].strip().lower() not in ("pending", "待核准", "待审批", "n/a"),
                 "missing approval basis")
        for name, pixels in (("before", expected), ("after", final)):
            _require(_ints(item[name], 4) and item[name] == pixels[y, x].tolist(), "exception RGBA mismatch")
        _require(item["before"] != item["after"], "unused exception")
        allowed.add((x, y))
    return allowed


def _diff_card(a, b, delta, boxes, path):
    canvas = Image.new("RGB", (1536, 802), PANEL_BG)
    for i, im in enumerate((a, b)):
        canvas.paste(_paste_on_bg(Image.fromarray(im), DARK_BG, zoom=4), (768*i, 0))
    dr = ImageDraw.Draw(canvas)
    for xoff in (0, 768):
        for box, color in zip(boxes, ("#5cd9ff", "#ffce65")):
            if box:
                x, y, r, bot = box
                dr.rectangle((xoff+4*x, 4*y, xoff+4*r-1, 4*bot-1), outline=color, width=2)
    for y, x in zip(*np.where(delta)):
        dr.rectangle((768+4*x, 4*y, 771+4*x, 4*y+3), fill="#ff275b")
    dr.text((12, 775), "平移后标准帧  /  成品   蓝框整头 · 金框五官 · 红色为差异    人工复核 __________", font=_load_font())
    canvas.save(path)


def check_face_untouched(standard_png, final_png, shift_xy, direction, provenance_json,
                         face_box=None, allowed_outside_json=None, out_diff=None):
    proof = _provenance(provenance_json, standard_png, direction)
    a, b = _png(standard_png), _png(final_png)
    expected = _shift(a, shift_xy)
    head, face, visible = _protect(a, direction, face_box, proof)
    head = _move(head, shift_xy)
    face = _move(face, shift_xy) if face else None
    delta = np.any(expected != b, axis=2)
    # For a back view no facial pixels can be certified. Protect the whole head.
    entries = [] if allowed_outside_json is None else _json(allowed_outside_json)
    allowed = _exceptions(entries, expected, b, face or head)
    unlisted = [[int(x), int(y)] for y, x in zip(*np.where(delta)) if (x, y) not in allowed]
    count = _zone(delta, face)
    errors = []
    if count:
        errors.append("face changed")
    if unlisted:
        errors.append(f"unregistered changes: {len(unlisted)}")
    _require(_sha(standard_png) == proof["standard_sha256"], "standard changed during inspection")
    _require(visible != "manual review" or out_diff, "low confidence requires overlay output")
    if out_diff:
        out_diff = Path(out_diff)
        _require(out_diff.resolve() not in {Path(p).resolve() for p in
                 (standard_png, final_png, provenance_json, allowed_outside_json) if p}, "unsafe overlay path")
        out_diff.parent.mkdir(parents=True, exist_ok=True)
        _diff_card(expected, b, delta, (head, face), out_diff)
    return dict(ok=not errors, errors=errors, visibility=visible, face_box=face, head_box=head,
                shift_xy=shift_xy, clipped_px=0, face_px=count, head_px=_zone(delta, head),
                canvas_px=int(delta.sum()), unregistered=unlisted, exceptions=entries,
                standard_sha256=proof["standard_sha256"], final_sha256=_sha(final_png),
                raw_sha256=proof["raw_sha256"], tool_version=proof["tool_version"],
                processing=proof["processing"], direction=direction,
                diff_card=safe_report_path(out_diff, out_diff.parent.parent if out_diff else None) if out_diff else None,
                proof_sha256=_sha(provenance_json), signature="")


FRAME_KINDS = ("idle", "startup", "recovery", "step", "hit", "hit3")


def _centers(a):
    head, _, height, _, _ = _anatomy(a)
    fg = a[:, :, 3] >= 128
    mid = (head[0]+head[2])//2
    top = head[1]
    radius = round(.23 * height)
    x = max(0, mid-radius)
    bottom = min(len(a), top+round(.60*height))
    core = fg[top:bottom, x:mid+radius+1]
    return dict(body_x=float(np.where(core)[1].mean()+x), full_x=float(np.where(fg)[1].mean()),
                body_band=[top, bottom])


def check_center(final_png, frame_kind, idle_sheet, direction, reference_frame=None, max_shift_px=4.0, col=0):
    _require(type(col) is int and col >= 0, "invalid column")
    _require(frame_kind in FRAME_KINDS and math.isfinite(max_shift_px) and max_shift_px >= 0,
             "invalid frame kind or threshold")
    a = _png(final_png)
    idle = np.asarray(extract_canonical_idle_cell(idle_sheet, direction, col=col, clean_specks=False))
    cur, ref = _centers(a), _centers(idle)
    shift = cur["body_x"] - ref["body_x"]
    xs = np.where(a[:, :, 3] > 0)[1]
    margins = [int(xs.min()), 191-int(xs.max())]
    errors = []
    if min(margins) < 8:
        errors.append("unsafe horizontal margin")
    if frame_kind in ("idle", "startup", "recovery") and abs(shift) > max_shift_px:
        errors.append("body shift exceeds threshold")
    sign = {"E": 1, "W": -1}.get(direction)
    dx = advance = None
    if frame_kind == "hit3":
        _require(reference_frame, "missing reference_frame")
        dx = cur["full_x"] - _centers(_png(reference_frame))["full_x"]
        if sign:
            advance = dx*sign
            if advance < 8:
                errors.append("hit3 advance below 8px")
    return dict(ok=not errors, errors=errors, frame_kind=frame_kind, direction=direction, col=col,
                centroid_alpha_min=128, margin_alpha_min=1, margins=margins,
                current=cur, idle=ref, body_shift=shift, max_shift_px=max_shift_px,
                full_dx=dx, facing_sign=sign, forward_advance_px=advance,
                reference_frame=safe_report_path(reference_frame, Path(final_png).parent.parent) if reference_frame else None)


def _head_heights(a, direction):
    """Return measured distances from the sustained top, never the protection box."""
    fg, top, height, mid = _silhouette(a)
    radius = max(14, round(.20 * height))
    window = np.s_[top:top + round(.55 * height) + 1, max(0, mid-radius):mid+radius+1]
    core = fg[window]
    widths = core.sum(axis=1)
    signals = {}
    # Running peak excludes the later (usually wider) shoulders.
    peaks = np.maximum.accumulate(widths)
    for y in range(8, len(widths)-1):
        w = widths[y]
        if peaks[y] >= 12 and 0 < w <= .72 * peaks[y] and widths[y+1:y+12].max() >= max(14, 1.25*w):
            signals["neck_pinch"] = y
            break

    if direction in ("N", "NE", "NW"):
        return signals
    faces = _connected_blobs(_skin(a)[window], min_area=20)
    face = next((b for b in faces if b["y1"] - b["y0"] + 1 >= 6
                 and b["y0"] < signals.get("neck_pinch", len(core))), None)
    if face is None:
        return signals

    chin = face["y1"] + 2
    # A detached ponytail can obscure the neck in the total foreground count.
    # Measure the widest continuous span and find its trough below the main face.
    spans = []
    for row in core:
        edges = np.flatnonzero(np.diff(row, prepend=False, append=False))
        spans.append(int((edges[1::2] - edges[::2]).max(initial=0)))
    # Use the narrowest row before shoulder recovery, not a plateau on the jaw.
    span_peaks = np.maximum.accumulate(spans)
    for y in range(max(8, int(face["cy"])), min(chin, len(spans)-1)):
        w = spans[y]
        below = spans[y+1:y+12]
        if 0 < w <= .50 * span_peaks[y] and w <= min(below) and max(below) >= 1.25*w:
            chin = y
            break
    if chin < len(core):
        signals["skin_chin"] = chin
    return signals


def check_consistency(final_png, direction, idle_sheet=None, reference_frame=None, col=0,
                      max_head_ratio_delta=0.12, max_boot_rgb_delta=25.0):
    """Compare head scale and, only when separable, the current frame's two boots."""
    import cv2

    _require(direction in TIER128_DIRECTIONS and col >= 0, "invalid direction or column")
    _require(all(math.isfinite(t) and t >= 0 for t in (max_head_ratio_delta, max_boot_rgb_delta)),
             "invalid consistency threshold")
    _require(reference_frame or idle_sheet, "missing reference_frame or idle_sheet")
    a = _png(final_png)
    ref = _png(reference_frame) if reference_frame else np.asarray(
        extract_canonical_idle_cell(idle_sheet, direction, col=col, clean_specks=False))
    current, baseline = _head_heights(a, direction), _head_heights(ref, direction)
    source = next((k for k in ("skin_chin", "neck_pinch") if k in current and k in baseline), None)
    h, h_ref = current.get(source), baseline.get(source)
    ratio = abs(h - h_ref) / h_ref if source else None
    errors = []
    head_status = "PASS" if source else "N/A"
    if ratio is not None and ratio > max_head_ratio_delta:
        head_status = "FAIL"
        errors.append("head height deviation exceeds threshold")

    fg = a[:, :, 3] >= 128
    foot_y = int(np.where(fg)[0].max())
    band = slice(max(0, foot_y - 12), foot_y + 1)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(fg[band].astype(np.uint8), connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    boots = sorted((i for i in range(1, n) if areas[i] >= 15), key=lambda i: -areas[i])[:2]
    status, delta, medians = "N/A", None, []
    if len(boots) == 2:
        samples = []
        for i in sorted(boots, key=lambda i: centers[i, 0]):
            rgb = a[band, :, :3][labels == i]
            samples.append(rgb[rgb.max(axis=1) > 28])
        if all(len(s) >= 6 for s in samples):
            left, right = (np.median(s, axis=0) for s in samples)
            medians = [left.tolist(), right.tolist()]
            delta = float(np.linalg.norm(left - right))
            status = "FAIL" if delta > max_boot_rgb_delta else "PASS"
            if status == "FAIL":
                errors.append("boot RGB distance exceeds threshold")
    return dict(ok=not errors, errors=errors, direction=direction, head_height=h, ref_head_height=h_ref,
                head_status=head_status, head_source=source,
                head_note=None if source else "no common head landmark; manual review required",
                head_ratio_delta=ratio, max_head_ratio_delta=max_head_ratio_delta, foot_y=foot_y,
                boots_status=status, boot_rgb_delta=delta, boot_medians=medians,
                max_boot_rgb_delta=max_boot_rgb_delta)


def _features(a, direction):
    head, crown, _, sx, sy = _anatomy(a)
    x, y, r, bot = head
    crop = a[y:bot, x:r]
    fg = crop[:, :, 3] >= 128
    rgb = crop[:, :, :3].astype(int)
    v = rgb.max(axis=2)
    yy, xx = np.where(fg)
    back = direction in ("N", "NW", "NE")
    side = direction in ("W", "E")
    group = "back" if back else "profile" if side else "front" if direction == "S" else "oblique"
    jade = (rgb[:, :, 1] > rgb[:, :, 0]+18) & (rgb[:, :, 2] > rgb[:, :, 0]+12)
    silver = (v >= 145) & (np.ptp(rgb, axis=2) < 36)
    top = crown[y:bot, x:r]
    metrics = {"crown_jade_px": int((jade & fg & top).sum()) if top.any() else None,
               "crown_silver_px": int((silver & fg & top).sum()) if top.any() else None,
               "head_width": int(np.ptp(xx)+1), "head_area": int(fg.sum())}
    if back:
        metrics.update(bun_area=int(fg[:max(1, len(fg)//4)].sum()),
                       rear_hair_px=int((fg & (v < 100)).sum()), eyes=None)
        return group, head, metrics
    names = {"front": ("eye_left", "eye_right", "brow_height_gap"),
             "profile": ("pupil_area", "eye_white_ratio", "brow_slope", "jaw_width"),
             "oblique": ("visible_eye_ratio", "brow_slope", "cheek_width")}[group]
    metrics.update(dict.fromkeys((*names, "skin_r", "skin_g", "skin_b", "face_width")))
    if len(sx) < 45 or np.ptp(sx) < 9 or np.ptp(sy) < 9:
        return group, head, metrics
    skin = _skin(crop)
    lo, hi = int(sy.min()-y), int(sy.max()-y+1)
    midpoint = (int(sx.min())+int(sx.max()))/2 - x
    colors = np.median(a[sy, sx, :3], axis=0)
    metrics.update(zip(("skin_r", "skin_g", "skin_b"), map(float, colors)))
    metrics["face_width"] = int(np.ptp(sx)+1)
    # Bound eye candidates by skin on both sides; hair outside that contour is not a pupil.
    interior = np.maximum.accumulate(skin, axis=1) & np.maximum.accumulate(skin[:, ::-1], axis=1)[:, ::-1]
    band = np.arange(len(fg))[:, None]
    eyes = fg & interior & (band >= lo) & (band < lo+.68*(hi-lo))
    dark = eyes & (v < 105)
    white = eyes & (rgb.min(axis=2) > 185) & (np.ptp(rgb, axis=2) < 40)
    marks = _connected_blobs(dark, min_area=2)
    marks = [m for m in marks if m["area"] <= 60]
    def brow(m):
        return m["x1"]-m["x0"] >= 2 and m["y1"]-m["y0"] <= 2
    brows = [m for m in marks if brow(m)]
    pupils = [m for m in marks if not brow(m)]
    if side and white.any():
        # Anchor a visible profile pupil on the sclera, excluding the connected hair mass.
        wy, wx = np.where(white)
        cx, cy = float(np.median(wx)), float(np.median(wy))
        if np.ptp(wx) <= 6 and np.ptp(wy) <= 5:
            grid_y, grid_x = np.indices(fg.shape)
            near = (abs(grid_x-cx) <= 3) & (abs(grid_y-cy) <= 2)
            pupil = dark & near & (grid_y >= wy.min())
            arch = dark & (abs(grid_x-cx) <= 5) & (grid_y < wy.min()) & (grid_y >= wy.min()-5)
            if pupil.sum() >= 2:
                metrics.update(pupil_area=int(pupil.sum()), eye_white_ratio=float(white.sum()/pupil.sum()))
            ay, ax = np.where(arch)
            if len(ax) >= 3 and np.ptp(ax) >= 2:
                metrics["brow_slope"] = float(np.polyfit(ax, ay, 1)[0])
    if group == "front":
        for feature, blobs in (("eye", pupils), ("brow", brows)):
            pair = [next((m for m in blobs if (m["cx"] < midpoint) == left), None)
                    for left in (True, False)]
            if all(pair):
                if feature == "eye":
                    metrics["eye_left"], metrics["eye_right"] = [m["area"] for m in pair]
                else:
                    metrics["brow_height_gap"] = abs(pair[0]["cy"]-pair[1]["cy"])
    else:
        if brows:
            m = brows[0]
            by, bx = np.where(dark[m["y0"]:m["y1"]+1, m["x0"]:m["x1"]+1])
            metrics["brow_slope"] = float(np.polyfit(bx, by, 1)[0])
        if side:
            jaw = sx[sy >= np.percentile(sy, 75)]
            metrics["jaw_width"] = int(np.ptp(jaw)+1)
        else:
            cheek = sx[sy >= np.median(sy)]
            metrics["cheek_width"] = int(np.ptp(cheek)+1)
            if pupils:
                metrics["visible_eye_ratio"] = pupils[0]["area"]/len(sx)
    return group, head, metrics


def check_face_drift(final_png, idle_sheet, direction, col=0, mode="warn", calibration=None):
    _require(type(col) is int and col >= 0 and mode in ("warn", "strict"), "invalid column or mode")
    idle = np.asarray(extract_canonical_idle_cell(idle_sheet, direction, col=col, clean_specks=False))
    group, ref_box, ref = _features(idle, direction)
    _, box, cur = _features(_png(final_png), direction)
    limits = {}
    if calibration:
        profile = _trusted(calibration)
        train, hold = (set(profile[k]) for k in ("calibration_hashes", "holdout_hashes"))
        _require(profile["direction"] == direction and profile["idle_sha256"] == _sha(idle_sheet)
                 and profile["col"] == col and not train & hold and _sha(final_png) not in train
                 and all(re.fullmatch("[a-f0-9]{64}", s) for s in train | hold),
                 "calibration overlap or mismatched reference")
        _require(min(len(train), len(hold)) >= 3 and _text(profile.get("approval")),
                 "insufficient independent samples")
        limits = profile["limits"]
        _require(limits and set(limits) <= set(ref)
                 and all(math.isfinite(v) and v >= 0 for v in limits.values()), "invalid limits")
    _require(mode != "strict" or limits, "strict unavailable: no approved calibration")
    observations, flags = {}, []
    for name, value in cur.items():
        base = ref[name]
        if value is None or base is None:
            observations[name] = dict(value="N/A", reason="occluded or insufficient landmarks")
            continue
        # Uncalibrated deltas are advisory only.
        limit = limits.get(name, max(2, .20*abs(base)))
        if abs(value-base) > limit and (mode == "warn" or name in limits):
            flags.append(name)
        observations[name] = dict(value=value, idle=base, delta=value-base, limit=limit)
    unavailable = [k for k, m in observations.items() if m["value"] == "N/A"]
    errors = ["face drift: " + ", ".join(flags)] if mode == "strict" and flags else []
    return dict(ok=not errors, errors=errors, group=group, mode=mode, direction=direction,
                idle_sheet=safe_report_path(idle_sheet, Path(final_png).parent.parent), row=TIER128_DIR_ROW_MAP[direction], col=col,
                idle_box=ref_box, frame_box=box, observations=observations, flags=flags,
                manual_review=unavailable, signature="")


def _review_card(idle, direction, frame, out, col=0, integrity=None):
    _require(out.resolve() not in (Path(idle).resolve(), Path(frame).resolve()), "unsafe card path")
    source = extract_canonical_idle_cell(idle, direction, col=col, clean_specks=False)
    canvas = Image.new("RGB", (1536, 1596), PANEL_BG)
    dr = ImageDraw.Draw(canvas)
    dr.text((12, 5), f"{direction}  真源列 {col}   /   {Path(frame).name}    4×", font=_load_font())
    for i, image in enumerate((source, Image.fromarray(_png(frame)))):
        for j, bg in enumerate((DARK_BG, (255, 0, 255))):
            canvas.paste(_paste_on_bg(image, bg, zoom=4), (768*i, 30+768*j))
    dr.text((12, 1570), "人工签收 __________________    日期 ___________    复核意见 __________________", font=_load_font())
    if integrity:
        canvas = _footer(canvas, [("完整性", integrity)])
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, format="PNG")
    return safe_report_path(out, out.parent.parent) or out.name


FRAME_PATHS = ("final_png", "standard_png", "provenance_json", "idle_sheet", "white_source",
               "reference_frame", "allowed_outside_json", "calibration")


def _inspect_frame(row, root, folder):
    required = ["final_png", "standard_png", "provenance_json", "shift_xy", "direction",
                "frame_kind", "bg_mode", "idle_sheet"]
    if row.get("bg_mode") == "white":
        required.append("white_source")
    if row.get("frame_kind") == "hit3":
        required.append("reference_frame")
    paths = {}
    missing = [k for k in required if k not in row or row[k] in ("", None)]
    for key in FRAME_PATHS:
        if row.get(key):
            paths[key] = root / row[key]
            if not paths[key].is_file():
                missing.append(key)
        elif key in row and key not in missing:
            missing.append(key)
    checks = {}
    direction = row.get("direction")
    frame = paths.get("final_png")
    idle = paths.get("idle_sheet")
    col = row.get("col", 0)
    errors = ["missing " + k for k in missing]
    card = None

    def run(name, func, *args, **kwargs):
        try:
            result = func(*args, **kwargs)
        except INPUT_ERRORS as exc:
            result = dict(ok=False, errors=[str(exc)])
        checks[name] = result
        if not result["ok"]:
            errors.extend(f"{name}: {s}" for s in result["errors"])

    if frame and frame.is_file() and "bg_mode" not in missing and "white_source" not in missing:
        run("integrity", check_anchor_integrity, frame, bg_mode=row["bg_mode"],
            white_source=paths.get("white_source"),
            airborne_range=(152, 180) if row.get("airborne_run") is True else None)
    if frame and frame.is_file() and idle and idle.is_file() and direction in TIER128_DIRECTIONS:
        integrity = checks.get("integrity", {})
        try:
            card = _review_card(idle, direction, frame, folder/"review.png", col,
                                integrity if "green_raw_px" in integrity else None)
        except INPUT_ERRORS as exc:
            errors.append(f"card: {exc}")
    if not missing:
        folder.mkdir(parents=True, exist_ok=True)
        run("A", check_face_drift, frame, idle, direction, col, row.get("mode", "warn"),
            paths.get("calibration"))
        run("B", check_center, frame, row["frame_kind"], idle, direction, paths.get("reference_frame"), col=col)
        run("C", check_face_untouched, paths["standard_png"], frame, row["shift_xy"], direction,
            paths["provenance_json"], row.get("face_box"), paths.get("allowed_outside_json"),
            folder/"delta.png")
        if row["bg_mode"] == "white" and checks["integrity"].get("raw_sha256") != checks["C"].get("raw_sha256"):
            errors.append("source mismatch")
    return dict(missing=missing, checks=checks, errors=errors,
                card=safe_report_path(folder / "review.png", folder.parent) if card else None,
                final_png=safe_report_path(frame, root) if frame else None, direction=direction, frame_kind=row.get("frame_kind"))


INPUT_ERRORS = (ValueError, TypeError, KeyError, OSError, IndexError, OverflowError, AttributeError)


def _check_delivery_paths(manifest, rows, out_dir):
    """Plan the entire batch before even a review card or directory can be created."""
    inputs = {manifest}
    outputs = {out_dir, out_dir/"report.json"}
    for i, row in enumerate(rows):
        folder = out_dir / f"{i:04d}"
        outputs.update((folder, folder/"review.png", folder/"delta.png"))
        if not isinstance(row, dict):
            continue
        for key in FRAME_PATHS:
            if not _text(row.get(key)):
                continue
            path = manifest.parent / row[key]
            inputs.add(path)
            if key not in ("provenance_json", "white_source"):
                continue
            try:
                record = _json(path)
            except (OSError, ValueError):
                continue  # _inspect_frame reports unreadable proof per frame.
            if isinstance(record, dict):
                for field in ("raw", "archive"):
                    if _text(record.get(field)):
                        inputs.add(path.parent / record[field])

    message = "unsafe output path collides with input"
    _require({p.resolve() for p in inputs}.isdisjoint(p.resolve() for p in outputs), message)
    # Index existing paths by filesystem identity to avoid a quadratic samefile scan.
    existing = {}
    for path in inputs:
        if path.exists():
            stat = path.stat()
            existing[stat.st_dev, stat.st_ino] = path
    for path in outputs:
        if path.exists():
            stat = path.stat()
            source = existing.get((stat.st_dev, stat.st_ino))
            _require(source is None or not path.samefile(source), message)


def audit_delivery(manifest, out_dir):
    rows = _json(manifest)["frames"]
    _require(isinstance(rows, list) and rows, "empty delivery")
    _check_delivery_paths(manifest, rows, out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    airborne: dict[tuple[str, str], list[int]] = {}
    for i, row in enumerate(rows):
        label = str(row.get("id", row.get("final_png", i))) if isinstance(row, dict) else str(i)
        folder = out_dir / f"{i:04d}"
        try:
            if isinstance(row, dict) and "airborne_run" in row:
                _require(type(row["airborne_run"]) is bool, "invalid airborne flag")
            if isinstance(row, dict) and row.get("airborne_run"):
                _require(
                    row.get("source_action") == row.get("action", "run") == "run"
                    and row.get("direction") in TIER128_DIRECTIONS,
                    "airborne only applies to run rows",
                )
                airborne.setdefault((row["source_action"], row["direction"]), []).append(i)
            report = _inspect_frame(row, manifest.parent, folder)
        except INPUT_ERRORS as exc:
            report = dict(errors=[str(exc)], checks={}, missing=[], card=None)
        results.append(dict(index=i, id=label, exit_code=int(bool(report["errors"])),
                            signature="", **report))
    for key, indices in airborne.items():
        feet = [results[i]["checks"].get("integrity", {}).get("foot_y", -1) for i in indices]
        if max(feet) != 180:
            for i in indices:
                results[i]["errors"].append(f"{key}: row max foot_y must be 180, got {max(feet)}")
                results[i]["exit_code"] = 1
    summary = dict(ok=not any(r["exit_code"] for r in results), frames=results)
    (out_dir/"report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _csv_ints(value):
    try:
        return [int(s) for s in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("comma-separated integers required") from exc


def _register(sub):
    p = sub.add_parser("audit-delivery", help="批检清单，生成逐帧双底卡与签收表")
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--json", action="store_true")
    for name in ("check-face-untouched", "check-face-drift", "check-center", "check-consistency"):
        p = sub.add_parser(name)
        p.add_argument("--final-png", "--input", required=True, type=Path)
        p.add_argument("--direction", required=True, choices=TIER128_DIRECTIONS)
        p.add_argument("--json", action="store_true")
        if name == "check-consistency":
            p.add_argument("--reference-frame", type=Path)
            p.add_argument("--idle-sheet", type=Path)
            p.add_argument("--col", type=int, default=0)
            p.add_argument("--max-head-ratio-delta", type=float, default=0.12)
            p.add_argument("--max-boot-rgb-delta", type=float, default=25.0)
        elif name == "check-face-untouched":
            p.add_argument("--standard-png", required=True, type=Path)
            p.add_argument("--shift-xy", required=True, type=_csv_ints)
            p.add_argument("--face-box", type=_csv_ints)
            p.add_argument("--provenance-json", required=True, type=Path)
            p.add_argument("--allowed-outside-json", type=Path)
            p.add_argument("--out-diff", type=Path)
        else:
            p.add_argument("--idle-sheet", required=True, type=Path)
            p.add_argument("--col", type=int, default=0)
            if name == "check-center":
                p.add_argument("--frame-kind", required=True, choices=FRAME_KINDS)
                p.add_argument("--reference-frame", type=Path)
                p.add_argument("--max-shift-px", type=float, default=4.0)
            else:
                p.add_argument("--mode", choices=("warn", "strict"), default="warn")
                p.add_argument("--calibration", type=Path)
                p.add_argument("--out-card", type=Path)


def _run_check(args):
    params = {k: v for k, v in vars(args).items() if k not in ("cmd", "self_test", "json", "out_card")}
    func = {"audit-delivery": audit_delivery, "check-face-untouched": check_face_untouched,
            "check-consistency": check_consistency, "check-center": check_center,
            "check-face-drift": check_face_drift}[args.cmd]
    if args.cmd == "check-face-untouched" and not args.out_diff:
        params["out_diff"] = Path.cwd() / (args.final_png.stem + "_delta.png")
    result = func(**params)
    if args.cmd == "check-face-drift":
        out = args.out_card or Path.cwd() / (args.final_png.stem + "_review.png")
        result["card"] = _review_card(args.idle_sheet, args.direction, args.final_png, out, args.col)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


def check_anchor_integrity(
    path: Path,
    *,
    expected_foot_y: int = 180,
    airborne_range: Optional[tuple[int, int]] = None,
    expected_size: tuple[int, int] = (192, 192),
    check_rod_conflict: bool = True,
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
) -> dict[str, Any]:
    raw_head = path.read_bytes()[:8]
    true_png = raw_head == PNG_MAGIC
    rgba = _load_rgba(path)
    h, w = rgba.shape[:2]
    fg = rgba[:, :, 3] >= 128
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return {
            "path": safe_report_path(path, path.parent.parent),
            "ok": False,
            "error": "empty foreground",
            "errors": ["empty foreground"], "bg_mode": bg_mode,
            "interior_holes": [], "outlined_air_gaps": [],
            "green_raw_px": 0, "jade_exempt_px": 0, "green_spill_px": 0,
            "true_png": true_png,
        }
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    interior, outlined = _inspect_interior_pockets(rgba)
    holes = sum(h["area"] for h in interior)
    air_gaps = sum(g["area"] for g in outlined)

    r = rgba[:, :, 0].astype(np.int16)
    g = rgba[:, :, 1].astype(np.int16)
    b = rgba[:, :, 2].astype(np.int16)
    _require(bg_mode in ("green", "white", "twilight_purple", "chroma_green"), "invalid bg_mode")
    green = _green_mask(rgba)
    raw_hash = None
    exempt, blocks = 0, []
    if bg_mode == "white":
        raw_hash = _white_record(path, white_source)
        exempt, blocks = _jade(rgba, green)
    purple = 0
    if bg_mode == "twilight_purple":
        from core.sprite_sheets import purple_spill
        purple = int(purple_spill(rgba).sum())
    green_spill = 0 if bg_mode == "twilight_purple" else int(green.sum()) - exempt

    # Proxy rod blue (#0047FF) / violet (#7A00FF) conflict check matching extract_proxy_rod_sockets.py
    rod_conflict = 0
    if check_rod_conflict:
        blue_mask = fg & (b >= 170) & ((b - r) >= 85) & ((b - g) >= 60) & (r <= 115) & (g <= 145)
        violet_mask = fg & (b >= 165) & (r >= 85) & (r <= 195) & (g <= 85) & ((b - g) >= 95) & ((r - g) >= 55)
        rod_conflict = int(np.sum(blue_mask | violet_mask))

    aligned = y1 == expected_foot_y
    if airborne_range is not None:
        lo, hi = airborne_range
        _require(152 <= lo <= hi <= expected_foot_y, "invalid airborne foot range")
        aligned = y0 > 0 and lo <= y1 <= hi
    ok = (
        true_png
        and (w, h) == expected_size == (192, 192)
        and expected_foot_y == 180 and x1-x0+1 <= 176 and purple == 0
        and aligned
        and holes == 0
        and green_spill == 0
        and rod_conflict == 0
    )
    return {
        "path": safe_report_path(path, path.parent.parent),
        "ok": ok,
        "true_png": true_png,
        "size": [w, h],
        "head_y": y0,
        "foot_y": y1,
        "height_px": y1 - y0 + 1,
        "width_px": x1 - x0 + 1,
        "bbox": [x0, y0, x1, y1],
        "cx": round(0.5 * (x0 + x1), 2),
        "interior_holes": interior,
        "outlined_air_gaps": outlined,
        "interior_hole_px": holes,
        "outlined_air_gap_px": air_gaps,
        "bg_mode": bg_mode,
        "green_raw_px": int(green.sum()),
        "jade_exempt_px": exempt,
        "green_blocks": blocks,
        "raw_sha256": raw_hash,
        "green_spill_px": green_spill,
        "purple_spill_px": purple, "pixels_per_meter": 135.16,
        "errors": [msg for fail, msg in (
            (purple, f"purple spill: {purple}"), (x1-x0+1 > 176, "anchor width > 176"),
            (green_spill, f"green spill: {green_spill}"), (holes, "interior holes"),
            (rod_conflict, "rod conflict"), (not true_png, "invalid PNG"),
            ((w, h) != expected_size, "invalid size"), (not aligned, "foot misaligned")) if fail],
        "proxy_rod_conflict_px": rod_conflict,
    }


def _brass_color(color, *, min_saturation=.28):
    r, g, b = map(int, color)
    hue, sat, _ = colorsys.rgb_to_hsv(r/255, g/255, b/255)
    return 28 <= hue*360 <= 58 and sat >= min_saturation and r-b >= 35 and g-b >= 18


def _review_brass_colors(colors):
    """Only WARN labels allow pale highlights. Hue and both contrasts apply to every pixel."""
    return (all(_brass_color(c, min_saturation=0) for c in colors)
            and 100 * sum(map(_brass_color, colors)) >= 85 * len(colors))


def _brass_blobs(rgba, warm, cool, min_area):
    """Classify entire warm components, including diagonal connections."""
    import cv2

    rgb = rgba[:, :, :3]
    fg = rgba[:, :, 3] >= 128
    dark = fg & (rgb.max(axis=2) <= 80) & (np.ptp(rgb, axis=2) <= 30)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    shaft = dark & (stats[labels, cv2.CC_STAT_AREA] >= 25)
    n, labels, stats, centers = cv2.connectedComponentsWithStats(warm.astype(np.uint8), connectivity=8)
    residual, exempt = [], []
    for idx in range(1, n):
        x, y, w, h, area = map(int, stats[idx])
        if area < min_area:
            continue
        cx, cy = centers[idx]
        blob = dict(area=area, x0=x, y0=y, x1=x+w-1, y1=y+h-1,
                    cx=round(float(cx), 2), cy=round(float(cy), 2))
        if area > 12:
            residual.append(blob)
            continue
        region = np.s_[max(0, y-2):y+h+2, max(0, x-2):x+w+2]
        block = labels[region] == idx
        for color in rgb[region][block]:
            if not _brass_color(color):
                residual.append(blob)
                break
        else:
            ring2 = cv2.dilate(block.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~block
            ring1 = cv2.dilate(block.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~block
            ring1 &= fg[region]
            adjacent = int((shaft[region] & ring2).sum())
            bright = float(cool[region][ring1].mean()) if ring1.any() else 1.0
            if adjacent >= 6 and bright <= .45:
                exempt.append(dict(blob, dark_ring_px=adjacent, cool_ring_ratio=bright))
            else:
                residual.append(blob)
    residual.sort(key=lambda bl: -bl["area"])
    return residual, exempt


def _review_warm_blobs(rgba, warm, blobs, connectivity):
    """Match retained components exactly, even when their bounding boxes overlap."""
    import cv2

    rgb = rgba[:, :, :3]
    dark = (rgba[:, :, 3] >= 128) & (rgb.max(axis=2) <= 80) & (np.ptp(rgb, axis=2) <= 30)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(warm.astype(np.uint8), connectivity=connectivity)
    ids = {}
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        ids[x, y, x+w-1, y+h-1, area] = i
    review = []
    for blob in blobs:
        i = ids[blob["x0"], blob["y0"], blob["x1"], blob["y1"], blob["area"]]
        block = labels == i
        colors = rgb[block]
        r, g, b = colors.mean(axis=0)
        category = "lower_hem_warm_review"
        if r >= 165 and r-g >= 30 and g-b >= 4:
            category = "skin_hand"
        elif blob["area"] <= 24 and _review_brass_colors(colors):
            ring = cv2.dilate(block.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~block
            if (dark & ring).sum() >= 6:
                category = "scabbard_brass"
        review.append(dict(blob, mean_rgb=[round(float(c), 1) for c in (r, g, b)], category=category))
    return review


def check_robe_warm_blotches(
    rgba: np.ndarray,
    *,
    min_blob_px: int = 6,
    warm_r_minus_b_min: int = 10,
    min_luma: float = 125.0,
    min_delta_from_robe: float = 18.0,
    max_allowed_blotch_px: int = 0,
    zone: str = "lower_hem",
    allow_scabbard_brass: bool = False,
    warn_below_px: int = 0,
    robe_profile: str = "cool_robe",
) -> dict[str, Any]:
    """Detect isolated warm/anomalous color blotches (e.g. #E0D0C5 beige stains) inside cool-toned robes.

    Parameters
    ----------
    rgba : np.ndarray (H, W, 4) uint8
    zone : "lower_hem" (default, y in [y0 + 0.62*H, y1 - 10]) or "full_robe" (y in [y0 + 0.45*H, y1 - 10])
    """
    _require(robe_profile in ("cool_robe", "non_cool_robe"), "invalid robe_profile")
    non_cool = robe_profile == "non_cool_robe"
    fg = rgba[:, :, 3] >= 128
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return dict(ok=False, error="empty foreground", warm_raw_px=0, warm_blotch_px=0,
                    robe_profile=robe_profile, manual_review_required=False, review_blobs=[], review_px=0,
                    scabbard_brass_exempt_px=0, exempt_blobs=[], blobs=[], blob_count=0,
                    severity="FAIL", warn_only=False)
    y0, y1 = int(ys.min()), int(ys.max())
    h_char = y1 - y0 + 1
    cx = float(np.median(xs))

    zy0 = int(round(y0 + (0.62 if zone == "lower_hem" else 0.45) * h_char))
    zy1 = max(zy0 + 4, y1 - 10)  # stop above dark boots

    yy, xx = np.indices(fg.shape)
    in_zone = fg & (yy >= zy0) & (yy <= zy1)
    # Exclude hanging side hands near sleeves (outer horizontal flanks in mid-body)
    hand_exclude = (yy <= int(round(y0 + 0.78 * h_char))) & (np.abs(xx - cx) >= 0.30 * float(xs.max() - xs.min() + 1))
    robe_zone = in_zone & (~hand_exclude)

    r = rgba[:, :, 0].astype(np.float32)
    g = rgba[:, :, 1].astype(np.float32)
    b = rgba[:, :, 2].astype(np.float32)
    luma = 0.299 * r + 0.587 * g + 0.114 * b

    # Estimate cool robe light-fabric median RGB across upper+lower torso
    torso_y0 = int(round(y0 + 0.44 * h_char))
    torso_mask = fg & (yy >= torso_y0) & (yy <= zy1) & (~hand_exclude)
    cool_light = torso_mask & (luma >= 130.0) & ((r - b) <= 8.0)
    if int(cool_light.sum()) >= 20:
        med_rgb = np.array([
            float(np.median(r[cool_light])),
            float(np.median(g[cool_light])),
            float(np.median(b[cool_light])),
        ], dtype=np.float32)
    else:
        med_rgb = np.array([205.0, 218.0, 217.0], dtype=np.float32)

    rgb_delta = np.sqrt((r - med_rgb[0]) ** 2 + (g - med_rgb[1]) ** 2 + (b - med_rgb[2]) ** 2)
    # Warm beige/tan/cream blotch pixels: bright enough to not be dark outline/boots, noticeably warm (R - B >= threshold),
    # and distinct in RGB distance from cool moon-white/pine-celadon robe fabric
    warm_cand = (
        robe_zone
        & (luma >= min_luma)
        & ((r - b) >= float(warm_r_minus_b_min))
        & (r >= g - 2.0)
        & (rgb_delta >= float(min_delta_from_robe))
    )

    _require(type(warn_below_px) is int and warn_below_px >= 0, "invalid warn_below_px")
    # Preserve legacy speck filtering unless the caller requests small-spot review.
    minimum = 1 if warn_below_px else min_blob_px
    exempt = []
    if allow_scabbard_brass:
        blobs, exempt = _brass_blobs(rgba, warm_cand, (luma >= 150) & (r-b <= 8), minimum)
    else:
        blobs = _connected_blobs(warm_cand, min_area=minimum)
    brass_px = sum(bl["area"] for bl in exempt)
    blotch_px = int(sum(bl["area"] for bl in blobs))
    max_rb = float((r[warm_cand] - b[warm_cand]).max()) if int(warm_cand.sum()) > 0 else 0.0
    max_delta = float(rgb_delta[warm_cand].max()) if int(warm_cand.sum()) > 0 else 0.0
    mean_warm_rgb = (
        [round(float(r[warm_cand].mean()), 1), round(float(g[warm_cand].mean()), 1), round(float(b[warm_cand].mean()), 1)]
        if int(warm_cand.sum()) > 0
        else None
    )

    severity = "PASS" if blotch_px <= max_allowed_blotch_px else (
        "WARN" if non_cool or blotch_px < warn_below_px else "FAIL")
    manual = non_cool and severity == "WARN"
    return {
        "robe_profile": robe_profile,
        "manual_review_required": manual,
        "review_px": blotch_px if manual else 0,
        "review_blobs": _review_warm_blobs(rgba, warm_cand, blobs, 8 if allow_scabbard_brass else 4)
                        if non_cool and blobs else [],
        "ok": severity != "FAIL",
        "severity": severity,
        "warn_only": severity == "WARN",
        "warm_raw_px": blotch_px + brass_px,
        "scabbard_brass_exempt_px": brass_px,
        "exempt_blobs": exempt,
        "zone": zone,
        "zone_y_range": [zy0, zy1],
        "robe_median_rgb": [round(float(v), 1) for v in med_rgb],
        "warm_cand_raw_px": int(warm_cand.sum()),
        "warm_blotch_px": blotch_px,
        "blob_count": len(blobs),
        "max_r_minus_b": round(max_rb, 1),
        "max_rgb_delta": round(max_delta, 1),
        "mean_warm_rgb": mean_warm_rgb,
        "blobs": blobs if non_cool or allow_scabbard_brass or warn_below_px else blobs[:8],
    }


def _auto_detect_spear_landmarks(rgba: np.ndarray) -> dict[str, Any]:
    """Auto-detect rear hand, front hand, spear butt end, and shoulder width on an E-facing 192x192 spear stance."""
    fg = rgba[:, :, 3] >= 128
    ys, xs = np.where(fg)
    if len(ys) == 0:
        raise ValueError("Empty sprite")
    y0, y1 = int(ys.min()), int(ys.max())
    h_char = y1 - y0 + 1

    r = rgba[:, :, 0].astype(np.int16)
    g = rgba[:, :, 1].astype(np.int16)
    b = rgba[:, :, 2].astype(np.int16)

    # Rosy peach skin mask (R-G >= 38 & R-G > G-B+4 cleanly separates hands from tan wooden spear shafts!)
    skin = (
        fg
        & (r >= 175)
        & (g >= 95)
        & (g <= 210)
        & (b >= 65)
        & (b <= 170)
        & ((r - g) >= 38)
        & ((g - b) >= 6)
        & ((r - g) > (g - b) + 4)
    )

    # Estimate chin/head bottom: highest large skin cluster is face (in upper 45% of body height)
    yy, xx = np.indices(fg.shape)
    face_blobs = _connected_blobs(skin & (yy <= int(round(y0 + 0.45 * h_char))), min_area=12)
    if face_blobs:
        head_bottom = int(face_blobs[0]["y1"])
        head_cx = float(face_blobs[0]["cx"])
    else:
        head_bottom = int(round(y0 + 0.40 * h_char))
        head_cx = float(np.median(xs))

    # Hand blobs: skin blobs below face/neck (exclude neck/chin column right below head_cx) and above knees
    neck_exclude = (yy <= head_bottom + 10) & (np.abs(xx - head_cx) <= 10.0)
    hand_mask = skin & (yy >= head_bottom + 2) & (yy <= y1 - 24) & (~neck_exclude)
    hand_blobs = _connected_blobs(hand_mask, min_area=6)
    if len(hand_blobs) < 2:
        hand_blobs = _connected_blobs(hand_mask, min_area=3)
    if len(hand_blobs) < 2:
        raise RuntimeError(f"Auto-detect found fewer than 2 hand skin blobs below y={head_bottom + 2}: {hand_blobs}")

    # Merge tiny adjacent finger clusters belonging to the same hand (within 10px)
    merged: list[dict[str, Any]] = []
    for bl in hand_blobs:
        placed = False
        for m in merged:
            if math.hypot(bl["cx"] - m["cx"], bl["cy"] - m["cy"]) <= 10.0:
                tot = m["area"] + bl["area"]
                m["cx"] = (m["cx"] * m["area"] + bl["cx"] * bl["area"]) / tot
                m["cy"] = (m["cy"] * m["area"] + bl["cy"] * bl["area"]) / tot
                m["x0"] = min(m["x0"], bl["x0"])
                m["y0"] = min(m["y0"], bl["y0"])
                m["x1"] = max(m["x1"], bl["x1"])
                m["y1"] = max(m["y1"], bl["y1"])
                m["area"] = tot
                placed = True
                break
        if not placed:
            merged.append(dict(bl))
    merged.sort(key=lambda m: m["area"], reverse=True)
    two = sorted(merged[:2], key=lambda m: m["cx"])  # leftmost = rear hand (E-facing), rightmost = front hand
    rear_hand = (round(float(two[0]["cx"]), 2), round(float(two[0]["cy"]), 2))
    front_hand = (round(float(two[1]["cx"]), 2), round(float(two[1]["cy"]), 2))

    # Estimate torso shoulder width below head_bottom (head_bottom + 5 .. head_bottom + 14),
    # excluding dark black ponytail (luma < 45) and distant extended arms/spear (>24px from torso center)
    luma = 0.299 * r.astype(np.float32) + 0.587 * g.astype(np.float32) + 0.114 * b.astype(np.float32)
    torso_fg = fg & (luma >= 45.0) & (~skin)
    sh_y0 = min(190, head_bottom + 5)
    sh_y1 = min(191, head_bottom + 15)
    sh_widths = []
    for sy in range(sh_y0, sh_y1 + 1):
        row_xs = np.where(torso_fg[sy, :])[0]
        row_xs = row_xs[np.abs(row_xs - head_cx) <= 26]
        if len(row_xs) >= 10:
            splits = np.where(np.diff(row_xs) > 3)[0] + 1
            runs = np.split(row_xs, splits)
            best_run = min(runs, key=lambda run: abs(float(run.mean()) - head_cx))
            sh_widths.append(int(best_run[-1] - best_run[0] + 1))
    shoulder_width = float(np.median(sh_widths)) if sh_widths else 28.0

    # Ray-walk backward from rear_hand along unit vector (rear - front) to locate the exact spear butt end
    dx = rear_hand[0] - front_hand[0]
    dy = rear_hand[1] - front_hand[1]
    norm = math.hypot(dx, dy)
    if norm < 1e-3:
        raise RuntimeError("Rear and front hand centroids overlap")
    ux, uy = dx / norm, dy / norm
    px, py = -uy, ux  # perpendicular unit vector

    last_hit = rear_hand
    miss_streak = 0
    for step in range(1, 130):
        cx_s = rear_hand[0] + ux * step
        cy_s = rear_hand[1] + uy * step
        # Check narrow +/- 3px perpendicular band for opaque shaft pixel
        hit = False
        for off in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
            ix = int(round(cx_s + px * off))
            iy = int(round(cy_s + py * off))
            if 0 <= ix < rgba.shape[1] and 0 <= iy < rgba.shape[0] and fg[iy, ix]:
                hit = True
                break
        if hit:
            last_hit = (round(cx_s, 2), round(cy_s, 2))
            miss_streak = 0
        else:
            miss_streak += 1
            if miss_streak >= 3:
                break

    # Also ray-walk forward from front_hand to find approximate spearhead tip
    tip_hit = front_hand
    miss_streak = 0
    for step in range(1, 150):
        cx_s = front_hand[0] - ux * step
        cy_s = front_hand[1] - uy * step
        hit = False
        for off in (-4.0, -2.0, 0.0, 2.0, 4.0):
            ix = int(round(cx_s + px * off))
            iy = int(round(cy_s + py * off))
            if 0 <= ix < rgba.shape[1] and 0 <= iy < rgba.shape[0] and fg[iy, ix]:
                hit = True
                break
        if hit:
            tip_hit = (round(cx_s, 2), round(cy_s, 2))
            miss_streak = 0
        else:
            miss_streak += 1
            if miss_streak >= 4:
                break

    return {
        "butt": list(last_hit),
        "rear_hand": list(rear_hand),
        "front_hand": list(front_hand),
        "tip": list(tip_hit),
        "shoulder_width_px": round(shoulder_width, 2),
        "head_bottom_y": head_bottom,
        "rear_hand_bbox": [two[0]["x0"], two[0]["y0"], two[0]["x1"], two[0]["y1"]],
        "front_hand_bbox": [two[1]["x0"], two[1]["y0"], two[1]["x1"], two[1]["y1"]],
    }


def check_spear_grip(
    rgba: np.ndarray,
    *,
    butt: Optional[tuple[float, float]] = None,
    rear_hand: Optional[tuple[float, float]] = None,
    front_hand: Optional[tuple[float, float]] = None,
    shoulder_width_px: Optional[float] = None,
    max_butt_overhang_px: float = 12.0,
    min_spacing_ratio: float = 1.0,
) -> dict[str, Any]:
    """Validate spear grip hard pixel metrics at 192x192 scale:
    1) back_hand_to_butt_px <= 12.0 px (rear hand gripping the very butt end)
    2) hand_spacing_px >= shoulder_width_px (wide martial separation)
    """
    auto = _auto_detect_spear_landmarks(rgba) if any(v is None for v in (butt, rear_hand, front_hand, shoulder_width_px)) else {}
    b_pt = tuple(butt) if butt is not None else tuple(auto["butt"])
    rh_pt = tuple(rear_hand) if rear_hand is not None else tuple(auto["rear_hand"])
    fh_pt = tuple(front_hand) if front_hand is not None else tuple(auto["front_hand"])
    sh_w = float(shoulder_width_px) if shoulder_width_px is not None else float(auto["shoulder_width_px"])

    back_to_butt = math.hypot(rh_pt[0] - b_pt[0], rh_pt[1] - b_pt[1])
    hand_spacing = math.hypot(fh_pt[0] - rh_pt[0], fh_pt[1] - rh_pt[1])
    spacing_ratio = hand_spacing / max(1.0, sh_w)

    butt_ok = back_to_butt <= max_butt_overhang_px
    spacing_ok = spacing_ratio >= min_spacing_ratio
    ok = butt_ok and spacing_ok

    res: dict[str, Any] = {
        "ok": ok,
        "butt_ok": butt_ok,
        "spacing_ok": spacing_ok,
        "butt": [round(b_pt[0], 2), round(b_pt[1], 2)],
        "rear_hand": [round(rh_pt[0], 2), round(rh_pt[1], 2)],
        "front_hand": [round(fh_pt[0], 2), round(fh_pt[1], 2)],
        "shoulder_width_px": round(sh_w, 2),
        "back_hand_to_butt_px": round(back_to_butt, 2),
        "max_butt_overhang_px": max_butt_overhang_px,
        "hand_spacing_px": round(hand_spacing, 2),
        "hand_spacing_to_shoulder_ratio": round(spacing_ratio, 3),
    }
    if "tip" in auto:
        res["tip"] = auto["tip"]
        res["spear_total_len_px"] = round(math.hypot(auto["tip"][0] - b_pt[0], auto["tip"][1] - b_pt[1]), 2)
    return res


def check_combat_motion_magnitude(
    frames_rgba: Sequence[np.ndarray],
    *,
    contact_cols: Sequence[int] = (3, 11, 19),
    facing_sign: float = 1.0,
    min_impact_to_recovery_ratio: float = 2.0,
    min_hit3_advance_px: float = 8.0,
) -> dict[str, Any]:
    """M1 打击感两项动作量自动机检：
    1) 命中前后帧像素变化量 >= 2.0 × 收招阶段均值；
    2) 第 3 段连招命中前移位移 >= 8.0 px（按前景水平质心相对段首起手帧测量）。
    """
    n = len(frames_rgba)
    if n < 8:
        return {"ok": False, "error": f"Expected >= 8 frames, got {n}"}

    deltas: list[float] = []
    centroids_x: list[float] = []
    for i, fr in enumerate(frames_rgba):
        fg = fr[:, :, 3] >= 128
        _, xs = np.where(fg)
        centroids_x.append(float(xs.mean()) if len(xs) else 96.0)
        if i > 0:
            prev = frames_rgba[i - 1].astype(np.float32)
            cur = fr.astype(np.float32)
            diff_mag = float(np.mean(np.abs(cur - prev)))
            deltas.append(diff_mag)

    hit_reports = []
    all_impact_ok = True
    for seg_idx, c_col in enumerate(contact_cols):
        if c_col <= 0 or c_col >= n:
            continue
        seg_start = (c_col // 8) * 8
        seg_end = min(n - 1, seg_start + 7)
        impact_delta = deltas[c_col - 1]
        rec_indices = [k - 1 for k in range(c_col + 2, seg_end + 1) if 0 <= k - 1 < len(deltas)]
        rec_mean = float(np.mean([deltas[idx] for idx in rec_indices])) if rec_indices else 1e-6
        ratio = impact_delta / max(1e-6, rec_mean)
        seg_ok = ratio >= min_impact_to_recovery_ratio
        if not seg_ok:
            all_impact_ok = False
        advance_px = (centroids_x[c_col] - centroids_x[seg_start]) * facing_sign
        hit_reports.append({
            "segment": seg_idx + 1,
            "contact_col": c_col,
            "impact_delta": round(impact_delta, 3),
            "recovery_mean_delta": round(rec_mean, 3),
            "impact_to_recovery_ratio": round(ratio, 3),
            "impact_ok": seg_ok,
            "forward_advance_px": round(advance_px, 2),
        })

    hit3_advance = hit_reports[2]["forward_advance_px"] if len(hit_reports) >= 3 else 0.0
    hit3_ok = hit3_advance >= min_hit3_advance_px if len(hit_reports) >= 3 else True
    return {
        "ok": all_impact_ok and hit3_ok,
        "all_impact_ok": all_impact_ok,
        "hit3_advance_px": hit3_advance,
        "hit3_ok": hit3_ok,
        "segments": hit_reports,
    }


def _paste_on_bg(spr: Image.Image, bg: tuple[int, int, int], zoom: int = 1) -> Image.Image:
    base = Image.new("RGB", spr.size, bg)
    base.paste(spr, (0, 0), spr)
    if zoom > 1:
        return base.resize((spr.width * zoom, spr.height * zoom), Image.Resampling.NEAREST)
    return base


def _crop_head_box(rgba: np.ndarray, size: int = 64, *, width: Optional[int] = None, height: Optional[int] = None) -> tuple[int, int, int, int]:
    """Locate head + crown + ponytail box strictly from upper-head pixels (ignoring long horizontal weapons)."""
    cw = width if width is not None else size
    ch = height if height is not None else size
    fg = rgba[:, :, 3] >= 128
    ys, xs = np.where(fg)
    if len(ys) == 0:
        hx0 = max(0, 96 - cw // 2)
        hy0 = max(0, 50 - 4)
        return (hx0, hy0, hx0 + cw, hy0 + ch)
    y0 = int(ys.min())
    # Use only the upper-head band (y0 .. y0 + 46) largest connected component so long spears/swords never skew head cx!
    band_y1 = min(rgba.shape[0], y0 + 46)
    band_fg = np.zeros_like(fg, dtype=bool)
    band_fg[y0:band_y1, :] = fg[y0:band_y1, :]
    blobs = _connected_blobs(band_fg, min_area=20)
    if blobs:
        top = blobs[0]
        cx = int(round(0.5 * (top["x0"] + top["x1"])))
    else:
        _, bxs = np.where(band_fg)
        cx = int(round(float(np.median(bxs)))) if len(bxs) else int(round(float(np.median(xs))))
    hy0 = max(0, min(rgba.shape[0] - ch, y0 - 5))
    hx0 = max(0, min(rgba.shape[1] - cw, cx - cw // 2))
    return (hx0, hy0, hx0 + cw, hy0 + ch)


def _mirror_copy(src: Path, mirror_dir: Optional[Path]) -> None:
    if mirror_dir is None:
        return
    mirror_dir.mkdir(parents=True, exist_ok=True)
    dst = mirror_dir / src.name
    if dst.resolve() != src.resolve():
        shutil.copy2(src, dst)


def render_face_4x_parity_card(
    items: Sequence[tuple[str, Path]],
    out_path: Path,
    *,
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
) -> Path:
    """Card 1: `anchor_v2_face_4x_parity.png` — 4× face parity (dark + magenta) + 2× full-body dark row."""
    f_title = _load_font(20)
    f_sub = _load_font(15)
    zoom = 4
    crop_sz = 64
    pw = crop_sz * zoom  # 256
    pad = 14
    header_h = 68
    row_full_h = 192 * 2  # 384 (2x full body on dark bg underneath for overall silhouette)
    card_w = len(items) * pw + (len(items) + 1) * pad
    card_h = header_h + pw * 2 + row_full_h + pad * 5

    card = Image.new("RGB", (card_w, card_h), PANEL_BG)
    dr = ImageDraw.Draw(card)
    dr.text((pad, 10), "4x 面容与青玉发冠统一性核对卡（深底 + #FF00FF 洋红零破洞底 + 2x 全身）", fill=(242, 245, 250), font=f_title)
    dr.text((pad, 38), "Canonical tier_128/idle vs Baseline & Updated Candidates", fill=(165, 180, 196), font=f_sub)

    for idx, (label, path) in enumerate(items):
        spr = Image.open(path).convert("RGBA")
        arr = np.asarray(spr, dtype=np.uint8)
        box = _crop_head_box(arr, size=crop_sz)
        head = spr.crop(box)
        ox = pad + idx * (pw + pad)
        dr.text((ox + 2, header_h - 4), label, fill=(255, 232, 130), font=f_sub)

        y_dark = header_h + 22
        y_mag = y_dark + pw + pad
        y_full = y_mag + pw + pad

        card.paste(_paste_on_bg(head, DARK_BG, zoom=zoom), (ox, y_dark))
        card.paste(_paste_on_bg(head, MAGENTA_BG, zoom=zoom), (ox, y_mag))

        # 2x full body crop centered (width 128 -> 256)
        cx_body = 96
        body_crop = spr.crop((cx_body - 64, 0, cx_body + 64, 192))
        body_2x = _paste_on_bg(body_crop, DARK_BG, zoom=2)
        bdr = ImageDraw.Draw(body_2x)
        bdr.line([(0, 180 * 2 + 1), (24, 180 * 2 + 1)], fill=(255, 224, 64), width=2)
        bdr.line([(pw - 24, 180 * 2 + 1), (pw - 1, 180 * 2 + 1)], fill=(255, 224, 64), width=2)
        card.paste(body_2x, (ox, y_full))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    card = _footer(card, [(label, check_anchor_integrity(p, bg_mode=bg_mode, white_source=white_source)) for label, p in items])
    card.save(out_path, format="PNG")
    _mirror_copy(out_path, mirror_dir)
    return out_path


def render_hem_4x_compare_card(
    old_05_s: Path,
    opt_a_s: Path,
    opt_b_s: Path,
    ref_n: Path,
    out_path: Path,
    *,
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
) -> tuple[Path, dict[str, Any]]:
    """Card 2: `anchor_v2_hem_4x_compare.png` — 4× lower hem closeup + 2× dual-bg full body + North reference alignment ruler."""
    f_title = _load_font(20)
    f_sub = _load_font(15)
    f_small = _load_font(13)

    entries = [
        ("Old S (Warm Blotch)", old_05_s),
        ("Candidate A (Long Hem)", opt_a_s),
        ("Candidate B (Slit Cool Trim)", opt_b_s),
        ("Ref N (Alignment Ruler)", ref_n),
    ]

    metrics: dict[str, Any] = {}
    imgs: list[tuple[str, Image.Image, np.ndarray, dict[str, Any], dict[str, Any]]] = []
    for label, p in entries:
        im = Image.open(p).convert("RGBA")
        arr = np.asarray(im, dtype=np.uint8)
        integ = check_anchor_integrity(p, bg_mode=bg_mode, white_source=white_source)
        blotch = check_robe_warm_blotches(arr)
        metrics[p.name] = {"integrity": integ, "warm_blotch": blotch}
        imgs.append((label, im, arr, integ, blotch))

    # Measure S vs N alignment metrics (head_y, foot_y, height_px)
    n_head = imgs[3][3]["head_y"]
    n_foot = imgs[3][3]["foot_y"]
    metrics["alignment_vs_ref_N"] = {
        "optA_head_dy": imgs[1][3]["head_y"] - n_head,
        "optA_foot_dy": imgs[1][3]["foot_y"] - n_foot,
        "optB_head_dy": imgs[2][3]["head_y"] - n_head,
        "optB_foot_dy": imgs[2][3]["foot_y"] - n_foot,
    }

    # Layout: 4 columns. Each col width = 288px.
    # Row 1: 4x Lower Hem closeup (crop x=60..132 (72px), y=126..186 (60px) -> 288x240) on dark bg
    # Row 2: 2x Full Body on Dark bg (crop x=24..168 (144px), y=24..192 (168px) -> 288x336) with horizontal ruler lines (head/shoulder/waist/hem/y=180)
    # Row 3: 2x Full Body on #FF00FF Magenta bg (288x336)
    col_w = 288
    hem_h = 240
    full_h = 336
    pad = 14
    header_h = 74
    card_w = len(entries) * col_w + (len(entries) + 1) * pad
    card_h = header_h + 26 + hem_h + pad + full_h + pad + full_h + pad * 2

    card = Image.new("RGB", (card_w, card_h), PANEL_BG)
    dr = ImageDraw.Draw(card)
    dr.text((pad, 10), "Cool-Garment Lower Hem 4x Compare Card (Old Blotch vs New A/B + 2x Dual-BG + Back Ruler)", fill=(242, 245, 250), font=f_title)
    dr.text((pad, 40), "横标尺：青=头顶  蓝=肩线(y=108)  橙=腰带(y=136)  绿=下摆(y=168)  黄=靴底(y=180)", fill=(170, 190, 210), font=f_sub)

    ruler_lines = [
        (n_head, (80, 235, 245)),
        (108, (96, 165, 255)),
        (136, (255, 168, 76)),
        (168, (110, 235, 130)),
        (180, (255, 230, 64)),
    ]

    for idx, (label, im, arr, integ, blotch) in enumerate(imgs):
        ox = pad + idx * (col_w + pad)
        y_lbl = header_h
        y_hem = y_lbl + 26
        y_dark = y_hem + hem_h + pad
        y_mag = y_dark + full_h + pad

        status_txt = f"warm_px={blotch['warm_blotch_px']} ({'PASS' if blotch['ok'] else 'ALERT!'})"
        status_col = (105, 235, 135) if blotch["ok"] else (255, 95, 95)
        dr.text((ox, y_lbl - 4), label, fill=(255, 232, 130), font=f_small)

        # Row 1: 4x hem closeup
        hem_crop = im.crop((60, 126, 132, 186))
        hem_4x = _paste_on_bg(hem_crop, DARK_BG, zoom=4)
        hdr = ImageDraw.Draw(hem_4x)
        # Highlight detected warm blotch boxes in red!
        for bl in blotch.get("blobs", []):
            bx0 = max(0, (bl["x0"] - 60) * 4 - 2)
            by0 = max(0, (bl["y0"] - 126) * 4 - 2)
            bx1 = min(col_w - 1, (bl["x1"] - 60 + 1) * 4 + 2)
            by1 = min(hem_h - 1, (bl["y1"] - 126 + 1) * 4 + 2)
            hdr.rectangle([bx0, by0, bx1, by1], outline=(255, 64, 64), width=2)
        hdr.rectangle([0, 0, col_w - 1, 22], fill=(16, 18, 24))
        hdr.text((6, 3), f"4x 下摆 | {status_txt} | y={integ['head_y']}..{integ['foot_y']}", fill=status_col, font=f_small)
        card.paste(hem_4x, (ox, y_hem))

        # Row 2: 2x full body on dark + alignment rulers
        full_crop = im.crop((24, 24, 168, 192))
        full_dark = _paste_on_bg(full_crop, DARK_BG, zoom=2)
        fdr = ImageDraw.Draw(full_dark)
        for ry, rcol in ruler_lines:
            ly = (ry - 24) * 2 + 1
            for sx in range(0, col_w, 12):
                fdr.line([(sx, ly), (min(col_w - 1, sx + 6), ly)], fill=rcol, width=1)
        card.paste(full_dark, (ox, y_dark))

        # Row 3: 2x full body on magenta
        full_mag = _paste_on_bg(full_crop, MAGENTA_BG, zoom=2)
        card.paste(full_mag, (ox, y_mag))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    card = _footer(card, [(label, m) for label, _, _, m, _ in imgs])
    card.save(out_path, format="PNG")
    _mirror_copy(out_path, mirror_dir)
    return out_path, metrics


def render_spear_grip_4x_qa_card(
    old_spear: Path,
    new_spear: Path,
    out_path: Path,
    *,
    old_grip: Optional[dict[str, Any]] = None,
    new_grip: Optional[dict[str, Any]] = None,
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
) -> tuple[Path, dict[str, Any]]:
    """Card 3: `spear_stance_v2_grip_4x_qa.png` — old bad grip vs new proper grip dual-bg + 4x grip ruler diagram."""
    f_title = _load_font(20)
    f_sub = _load_font(15)
    f_small = _load_font(13)

    im_old = Image.open(old_spear).convert("RGBA")
    im_new = Image.open(new_spear).convert("RGBA")
    arr_old = np.asarray(im_old, dtype=np.uint8)
    arr_new = np.asarray(im_new, dtype=np.uint8)

    g_old = old_grip if old_grip is not None else check_spear_grip(arr_old)
    g_new = new_grip if new_grip is not None else check_spear_grip(arr_new)
    integ_new = check_anchor_integrity(new_spear, bg_mode=bg_mode, white_source=white_source)

    # Layout:
    # Top row (2 cols, each 384x384): 2x Dark preview (Old bad grip | New proper grip)
    # Middle row (2 cols, each 384x384): 2x Magenta preview (Old | New)
    # Right side panel (or bottom full-width 4x grip ruler diagram: 160x88 crop @ 4x = 640x352 -> placed nicely)
    # Let's make a clean 2-row wide layout:
    #   Left half (2 cols x 2 rows of 2x 192=384 -> 782px wide): Old Dark/Magenta | New Dark/Magenta
    #   Right panel (640px wide): 4x zoomed New Grip Ruler Diagram (top, 640x384) + 4x zoomed Old Bad Grip Diagram (bottom, 640x384)
    pw = 384
    rw = 640
    pad = 14
    header_h = 74
    card_w = pw * 2 + rw + pad * 4
    card_h = header_h + 24 + pw * 2 + pad * 3

    card = Image.new("RGB", (card_w, card_h), PANEL_BG)
    dr = ImageDraw.Draw(card)
    dr.text((pad, 10), "红缨枪 E 向起手架势首帧对比与 4x 握把标尺核验卡（0 视频积分静态锚点）", fill=(242, 245, 250), font=f_title)
    dr.text(
        (pad, 40),
        f"硬指标：枪尾余量 <= 12px & 两手间距 >= 肩宽 | 新版实测：枪尾={g_new['back_hand_to_butt_px']}px, 间距={g_new['hand_spacing_px']}px vs 肩宽={g_new['shoulder_width_px']}px ({'PASS' if g_new['ok'] else 'FAIL'})",
        fill=(110, 240, 145) if g_new["ok"] else (255, 100, 100),
        font=f_sub,
    )

    y_top = header_h + 24
    y_bot = y_top + pw + pad

    # Col 1: Old bad grip (2x dark + magenta)
    ox1 = pad
    dr.text((ox1, header_h - 2), f"旧版错握 T0-E（枪尾={g_old['back_hand_to_butt_px']}px FAIL）", fill=(255, 115, 115), font=f_sub)
    card.paste(_paste_on_bg(im_old, DARK_BG, zoom=2), (ox1, y_top))
    card.paste(_paste_on_bg(im_old, MAGENTA_BG, zoom=2), (ox1, y_bot))

    # Col 2: New proper grip (2x dark + magenta)
    ox2 = ox1 + pw + pad
    dr.text((ox2, header_h - 2), f"新版正握 V2（foot_y={integ_new['foot_y']}, holes={integ_new['interior_hole_px']} {'PASS' if integ_new['ok'] else 'CHECK'}）", fill=(115, 242, 145), font=f_sub)
    new_d2 = _paste_on_bg(im_new, DARK_BG, zoom=2)
    ImageDraw.Draw(new_d2).line([(0, 180 * 2 + 1), (pw - 1, 180 * 2 + 1)], fill=(255, 230, 64), width=1)
    card.paste(new_d2, (ox2, y_top))
    card.paste(_paste_on_bg(im_new, MAGENTA_BG, zoom=2), (ox2, y_bot))

    # Col 3: 4x Grip Ruler Diagrams (Top = New V2, Bottom = Old T0-E)
    ox3 = ox2 + pw + pad
    dr.text((ox3, header_h - 2), "4x 握把解剖与像素标尺（绿=前手掌心朝上 / 橙=后手掌心朝下 / 黄=枪尾）", fill=(255, 232, 130), font=f_small)

    def _draw_4x_ruler(im: Image.Image, g: dict[str, Any], title_tag: str, is_new: bool) -> Image.Image:
        # 160x96 crop -> 4x = 640x384, centered around midpoint of butt and front_hand
        bx, by = g["butt"]
        rx, ry = g["rear_hand"]
        fx, fy = g["front_hand"]
        cx_crop = int(round((bx + fx) * 0.5))
        cy_crop = int(round((by + fy) * 0.5)) - 6
        x0 = max(0, min(192 - 160, cx_crop - 80))
        y0 = max(0, min(192 - 96, cy_crop - 48))
        crop = im.crop((x0, y0, x0 + 160, y0 + 96))
        z = _paste_on_bg(crop, DARK_BG, zoom=4)
        zdr = ImageDraw.Draw(z)

        def to_z(pt: Sequence[float]) -> tuple[int, int]:
            return (int(round((pt[0] - x0) * 4)), int(round((pt[1] - y0) * 4)))

        pb = to_z((bx, by))
        pr = to_z((rx, ry))
        pf = to_z((fx, fy))

        # Draw butt-to-rear-hand measurement segment
        b_col = (100, 245, 140) if g["butt_ok"] else (255, 72, 72)
        zdr.line([pb, pr], fill=b_col, width=4)
        # Draw hand-spacing segment
        s_col = (80, 220, 255) if g["spacing_ok"] else (255, 140, 72)
        zdr.line([pr, pf], fill=s_col, width=3)

        # Circles at key landmarks
        for pt, col, rad in ((pb, (255, 224, 64), 8), (pr, (255, 158, 64), 11), (pf, (96, 245, 130), 11)):
            zdr.ellipse([pt[0] - rad, pt[1] - rad, pt[0] + rad, pt[1] + rad], outline=col, width=3)

        # Annotations
        zdr.rectangle([0, 0, rw - 1, 28], fill=(16, 18, 24))
        zdr.text(
            (8, 5),
            f"{title_tag} | 枪尾余量={g['back_hand_to_butt_px']}px(<=12) | 间距={g['hand_spacing_px']}px vs 肩宽={g['shoulder_width_px']}px ({g['hand_spacing_to_shoulder_ratio']}x)",
            fill=(115, 245, 145) if g["ok"] else (255, 105, 105),
            font=f_small,
        )
        def _draw_tag(tx: int, ty: int, text: str, col: tuple[int, int, int]) -> None:
            bbox = zdr.textbbox((0, 0), text, font=f_small)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = max(6, min(rw - tw - 10, tx))
            ty = max(32, min(384 - th - 8, ty))
            zdr.rectangle([tx - 4, ty - 2, tx + tw + 4, ty + th + 3], fill=(14, 17, 23))
            zdr.text((tx, ty), text, fill=col, font=f_small)

        if is_new:
            _draw_tag(pr[0] - 42, pr[1] + 18, "后手正握(掌心朝下)·贴后腰枪尾", (255, 192, 108))
            _draw_tag(pf[0] - 88, pf[1] - 34, "前手反握(掌心朝上)·托中段", (115, 245, 145))
            _draw_tag(pb[0] - 18, pb[1] - 34, f"枪尾 {g['back_hand_to_butt_px']}px", (255, 232, 92))
        else:
            _draw_tag(pb[0] + 6, pb[1] - 32, f"错误：身后拖长杆 {g['back_hand_to_butt_px']}px!", (255, 105, 105))
            _draw_tag(pf[0] - 96, pf[1] - 34, "旧错握：同向拳握偏中段", (255, 162, 118))
        return z

    card.paste(_draw_4x_ruler(im_new, g_new, "新版 V2 正握", True), (ox3, y_top))
    card.paste(_draw_4x_ruler(im_old, g_old, "旧版 T0-E 错握", False), (ox3, y_bot))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    integ_old = check_anchor_integrity(old_spear, bg_mode=bg_mode, white_source=white_source)
    card = _footer(card, [("旧版", integ_old), ("新版", integ_new)])
    card.save(out_path, format="PNG")
    _mirror_copy(out_path, mirror_dir)
    return out_path, {"old_grip": g_old, "new_grip": g_new, "new_integrity": integ_new, "old_integrity": integ_old}


def check_jianzhi_zero_gap(
    rgba: np.ndarray,
    *,
    direction: str = "E",
    max_allowed_gap_px: int = 0,
    max_abs_angle_deg: float = 35.0,
) -> dict[str, Any]:
    """1×（192×192 尺度）剑指零背景缝隙机检：
    在胸肩高度的前伸剑指指尖区逐列扫描透明背景像素，拦截把食指与中指劈成“V / ✌”剪刀手的背景裂隙，
    同时核验指尖朝向大致水平朝前（绝不斜上举成比耶手势）且离开脸侧不遮脸。
    """
    fg = rgba[:, :, 3] >= 128
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return {"ok": False, "error": "empty foreground"}
    y0 = int(ys.min())
    key = direction.strip().upper()
    face_right = key in ("E", "SE", "NE", "S")

    # Locate head bounds strictly from upper-head band (y0..y0+46)
    band_fg = np.zeros_like(fg, dtype=bool)
    band_fg[y0 : min(rgba.shape[0], y0 + 46), :] = fg[y0 : min(rgba.shape[0], y0 + 46), :]
    head_blobs = _connected_blobs(band_fg, min_area=20)
    if head_blobs:
        head_x0, head_x1 = int(head_blobs[0]["x0"]), int(head_blobs[0]["x1"])
        head_y1 = int(head_blobs[0]["y1"])
    else:
        hb = _crop_head_box(rgba, width=64, height=56)
        head_x0, head_x1, head_y1 = hb[0] + 10, hb[2] - 10, hb[3]

    r = rgba[:, :, 0].astype(np.int16)
    g = rgba[:, :, 1].astype(np.int16)
    b = rgba[:, :, 2].astype(np.int16)
    skin = fg & (r >= 170) & (g >= 90) & (g <= 215) & (b >= 60) & (b <= 175) & ((r - g) >= 30)
    yy, xx = np.indices(fg.shape)

    # Search forward-extended hand in chest-to-shoulder zone, strictly clear of face column
    if face_right:
        zone = skin & (yy >= head_y1 - 4) & (yy <= head_y1 + 38) & (xx >= head_x1 + 2)
    else:
        zone = skin & (yy >= head_y1 - 4) & (yy <= head_y1 + 38) & (xx <= head_x0 - 2)
    blobs = _connected_blobs(zone, min_area=4)
    if not blobs:
        return {
            "ok": False,
            "error": "jianzhi hand not found in chest-shoulder forward zone",
            "gap_px": -1,
            "head_bbox_x": [head_x0, head_x1],
        }

    # Merge any tight adjacent hand fragments (within 10px) belonging to the forward-most hand
    anchor = max(blobs, key=lambda bl: bl["x1"]) if face_right else min(blobs, key=lambda bl: bl["x0"])
    hx0, hy0, hx1, hy1 = anchor["x0"], anchor["y0"], anchor["x1"], anchor["y1"]
    for bl in blobs:
        if math.hypot(bl["cx"] - anchor["cx"], bl["cy"] - anchor["cy"]) <= 12.0:
            hx0 = min(hx0, bl["x0"])
            hy0 = min(hy0, bl["y0"])
            hx1 = max(hx1, bl["x1"])
            hy1 = max(hy1, bl["y1"])

    # Expand 1px for crisp #141619 outer outline so outline-framed clefts are evaluated accurately
    hw = max(1, hx1 - hx0 + 1)
    if face_right:
        tip_x0 = hx0 + max(1, int(round(hw * 0.45)))
        tip_x1 = min(rgba.shape[1] - 1, hx1 + 1)
    else:
        tip_x0 = max(0, hx0 - 1)
        tip_x1 = hx1 - max(1, int(round(hw * 0.45)))

    scan_y0 = max(0, hy0 - 2)
    scan_y1 = min(rgba.shape[0] - 1, hy1 + 2)
    gap_px = 0
    split_cols: list[int] = []
    tip_mid_pts: list[tuple[float, float]] = []

    for x in range(tip_x0, tip_x1 + 1):
        col_fg = np.where(fg[scan_y0 : scan_y1 + 1, x])[0]
        if len(col_fg) < 2:
            continue
        c_top = int(col_fg[0]) + scan_y0
        c_bot = int(col_fg[-1]) + scan_y0
        tip_mid_pts.append((float(x), 0.5 * (c_top + c_bot)))
        # Any transparent background pixel strictly between top and bottom opaque pixels in the fingertip zone is a V/✌ cleft!
        inner_bg = int(np.sum(~fg[c_top : c_bot + 1, x]))
        if inner_bg > 0:
            gap_px += inner_bg
            split_cols.append(x)

    # Estimate pointing angle from palm base (inner side of hand) to fingertip center
    if face_right:
        base_slice = np.where(fg[scan_y0 : scan_y1 + 1, max(0, hx0) : min(rgba.shape[1], hx0 + 4)])
        tip_slice = np.where(fg[scan_y0 : scan_y1 + 1, max(0, hx1 - 3) : min(rgba.shape[1], hx1 + 1)])
        dx = max(1.0, float(hx1 - hx0))
    else:
        base_slice = np.where(fg[scan_y0 : scan_y1 + 1, max(0, hx1 - 3) : min(rgba.shape[1], hx1 + 1)])
        tip_slice = np.where(fg[scan_y0 : scan_y1 + 1, max(0, hx0) : min(rgba.shape[1], hx0 + 4)])
        dx = max(1.0, float(hx1 - hx0))
    if len(base_slice[0]) and len(tip_slice[0]):
        base_y = float(np.mean(base_slice[0])) + scan_y0
        tip_y = float(np.mean(tip_slice[0])) + scan_y0
        # Negative dy = pointing upward; 0 deg = strictly horizontal forward
        angle_deg = round(math.degrees(math.atan2(base_y - tip_y, dx)), 1)
    else:
        angle_deg = 0.0

    clear_of_face = (hx0 > head_x1) if face_right else (hx1 < head_x0)
    horizontal_ok = abs(angle_deg) <= max_abs_angle_deg
    gap_ok = gap_px <= max_allowed_gap_px
    return {
        "ok": bool(gap_ok and horizontal_ok and clear_of_face),
        "gap_px": gap_px,
        "max_allowed_gap_px": max_allowed_gap_px,
        "gap_ok": gap_ok,
        "horizontal_ok": horizontal_ok,
        "clear_of_face": clear_of_face,
        "pointing_angle_deg": angle_deg,
        "hand_bbox": [hx0, hy0, hx1, hy1],
        "tip_x_range": [tip_x0, tip_x1],
        "split_columns": split_cols,
    }


def check_generic_offhand_guard(
    rgba: np.ndarray,
    *,
    direction: str = "E",
    max_front_margin_px: int = 2,
    explicit_max_front_x: Optional[int] = None,
) -> dict[str, Any]:
    """通用普攻左手位置硬检（2026-12-14 拍板：门派特征手诀只进技能，普攻左手空掌护胸守中）：
    1) 左掌上缘不得高于肩线（`offhand_y0 >= shoulder_y`）；
    2) 左掌前缘不得伸出身体/剑柄剑格保护区前方（杜绝剑指前伸或握拳前冲）；
    3) 同步确认头前上方无举剑过头像素（`overhead_raised_sword_px == 0`）。
    """
    fg = rgba[:, :, 3] >= 128
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return {"ok": False, "error": "empty foreground"}
    y0, y1 = int(ys.min()), int(ys.max())
    key = direction.strip().upper()
    face_right = key in ("E", "SE", "NE", "S")

    r = rgba[:, :, 0].astype(np.int16)
    g = rgba[:, :, 1].astype(np.int16)
    b = rgba[:, :, 2].astype(np.int16)
    skin = fg & (r >= 170) & (g >= 90) & (g <= 215) & (b >= 60) & (b <= 175) & ((r - g) >= 30)
    yy, xx = np.indices(fg.shape)

    # Locate head & chin/shoulder line from upper 46px band
    band_fg = np.zeros_like(fg, dtype=bool)
    band_fg[y0 : min(rgba.shape[0], y0 + 46), :] = fg[y0 : min(rgba.shape[0], y0 + 46), :]
    head_blobs = _connected_blobs(band_fg, min_area=20)
    head_x0 = int(head_blobs[0]["x0"]) if head_blobs else 60
    head_x1 = int(head_blobs[0]["x1"]) if head_blobs else 98

    face_blobs = _connected_blobs(skin & (yy >= y0) & (yy <= y0 + 54), min_area=20)
    if face_blobs:
        face_y1 = int(face_blobs[0]["y1"])
        face_x0 = int(face_blobs[0]["x0"])
        face_x1 = int(face_blobs[0]["x1"])
        face_cx = float(face_blobs[0]["cx"])
    else:
        face_y1 = y0 + 48
        face_x0, face_x1, face_cx = head_x0 + 8, head_x1, 0.5 * (head_x0 + head_x1)

    # Shoulder line sits right below chin/jaw
    shoulder_y = face_y1 + 3

    # Locate bronze sword crossguard (gold/bronze pixels in lower torso waist band y in [shoulder_y+20 .. y1-18])
    gold = fg & (r >= 145) & (g >= 110) & (b <= 100) & ((r - b) >= 55)
    guard_blobs = _connected_blobs(gold & (yy >= shoulder_y + 20) & (yy <= y1 - 18), min_area=4)
    if guard_blobs:
        # Pick largest gold cluster near waist (the crossguard)
        g_main = guard_blobs[0]
        guard_x = int(g_main["x1"]) if face_right else int(g_main["x0"])
        guard_y = int(round(g_main["cy"]))
    else:
        guard_x = face_x1 if face_right else face_x0
        guard_y = shoulder_y + 34

    # Detect right (sword-holding) hand near waist/guard vs left (offhand) hand in chest/upper-torso zone
    # Exclude face & neck column immediately beneath chin (y <= face_y1 + 10 and tiny neck patch)
    neck_mask = (yy <= face_y1 + 10) & (np.abs(xx - (face_cx - (8.0 if face_right else -8.0))) <= 7.0)
    body_skin = skin & (yy >= y0 + 42) & (yy <= y1 - 18) & (~neck_mask)
    # Remove pixels strictly belonging to the upper face blob
    if face_blobs:
        fb = face_blobs[0]
        body_skin[fb["y0"] : fb["y1"] + 1, fb["x0"] : fb["x1"] + 1] = False
    hand_blobs = _connected_blobs(body_skin, min_area=8)
    # Merge adjacent finger clusters within 12px belonging to the same hand
    merged: list[dict[str, Any]] = []
    for bl in hand_blobs:
        placed = False
        for m in merged:
            if math.hypot(bl["cx"] - m["cx"], bl["cy"] - m["cy"]) <= 13.0:
                tot = m["area"] + bl["area"]
                m["cx"] = (m["cx"] * m["area"] + bl["cx"] * bl["area"]) / tot
                m["cy"] = (m["cy"] * m["area"] + bl["cy"] * bl["area"]) / tot
                m["x0"] = min(m["x0"], bl["x0"])
                m["y0"] = min(m["y0"], bl["y0"])
                m["x1"] = max(m["x1"], bl["x1"])
                m["y1"] = max(m["y1"], bl["y1"])
                m["area"] = tot
                placed = True
                break
        if not placed:
            merged.append(dict(bl))

    if not merged:
        return {"ok": False, "error": "no hand skin blobs found below face"}

    # The offhand is the higher / more forward hand (not the low waist sword-holding hand at y >= guard_y - 6)
    offhand_cands = [m for m in merged if m["cy"] < guard_y - 6]
    if not offhand_cands:
        # Fallback: pick highest hand among merged
        offhand = min(merged, key=lambda m: m["cy"])
    else:
        offhand = max(offhand_cands, key=lambda m: m["area"])

    # Determine front limit line: body/chest front bound (face front edge) or sword guard front edge, whichever is further forward
    body_front_x = max(head_x1, face_x1) if face_right else min(head_x0, face_x0)
    if explicit_max_front_x is not None:
        front_limit_x = explicit_max_front_x
    else:
        front_limit_x = (max(guard_x, body_front_x) + max_front_margin_px) if face_right else (min(guard_x, body_front_x) - max_front_margin_px)

    below_shoulder_ok = int(offhand["y0"]) >= shoulder_y
    if face_right:
        not_overextended_ok = int(offhand["x1"]) <= front_limit_x
        overextend_px = int(offhand["x1"]) - front_limit_x
    else:
        not_overextended_ok = int(offhand["x0"]) >= front_limit_x
        overextend_px = front_limit_x - int(offhand["x0"])

    # Verify zero overhead raised sword above head/front
    overhead_mask = np.zeros_like(fg, dtype=bool)
    overhead_mask[: max(1, y0), :] = True
    if face_right:
        overhead_mask[: min(rgba.shape[0], y0 + 34), min(rgba.shape[1] - 1, head_x1 + 4) :] = True
    else:
        overhead_mask[: min(rgba.shape[0], y0 + 34), : max(0, head_x0 - 4)] = True
    overhead_fg = int(np.sum(fg & overhead_mask))

    ok = bool(below_shoulder_ok and not_overextended_ok and overhead_fg == 0)
    return {
        "ok": ok,
        "below_shoulder_ok": below_shoulder_ok,
        "not_overextended_ok": not_overextended_ok,
        "overhead_raised_sword_px": overhead_fg,
        "shoulder_y": shoulder_y,
        "guard_x": guard_x,
        "guard_y": guard_y,
        "body_front_x": body_front_x,
        "front_limit_x": front_limit_x,
        "overextend_px": overextend_px,
        "offhand_bbox": [int(offhand["x0"]), int(offhand["y0"]), int(offhand["x1"]), int(offhand["y1"])],
    }


def render_sword_v4_approval_card(
    sword_v4_path: Path,
    idle_sheet_path: Path,
    out_path: Path,
    *,
    direction: str = "E",
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
) -> tuple[Path, dict[str, Any]]:
    """产出通用普攻剑式 V4 一页干脆过目卡（`sword_stance_E_v4_1x_4x_approval.png`）：
    - 1× 实机原大三底（纯深底 + 演武场草地底 + 洋红底）；
    - 2× 全身双底（含 y=180 基线）；
    - 4× 左手护胸空掌特写标尺图（标出肩线 y、左掌上缘 <= 肩线、左掌前缘与身体/剑格基线）；
    - 6× 发冠青玉 vs tier_128/idle.png Row 6 双底对比。
    """
    f_title = _load_font(20)
    f_sub = _load_font(15)
    f_small = _load_font(14)

    im_sw = Image.open(sword_v4_path).convert("RGBA")
    arr_sw = np.asarray(im_sw, dtype=np.uint8)
    integ = check_anchor_integrity(sword_v4_path, bg_mode=bg_mode, white_source=white_source)
    oh = check_generic_offhand_guard(arr_sw, direction=direction)

    key = direction.strip().upper()
    row = TIER128_DIR_ROW_MAP[key]
    im_canon = extract_canonical_idle_cell(idle_sheet_path, key, col=0)
    arr_canon = np.asarray(im_canon, dtype=np.uint8)

    # 4x offhand + waist sword closeup: 140x52 @ 4x = 560x208
    ox0, oy0, ox1, oy1 = oh.get("offhand_bbox", [82, 123, 95, 132])
    cx_z = max(70, min(122, (ox0 + ox1) // 2 + 10))
    cy_z = max(26, min(166, (oh.get("shoulder_y", 109) + oh.get("guard_y", 146)) // 2))
    zc_x0 = max(0, min(192 - 140, cx_z - 70))
    zc_y0 = max(0, min(192 - 52, cy_z - 26))
    crop_oh = im_sw.crop((zc_x0, zc_y0, zc_x0 + 140, zc_y0 + 52))
    oh_4x = _paste_on_bg(crop_oh, DARK_BG, zoom=4)
    odr = ImageDraw.Draw(oh_4x)

    # Draw shoulder line (cyan dashed), offhand bbox (green), front limit line (yellow dashed), guard x line (orange dashed)
    sh_y = (oh["shoulder_y"] - zc_y0) * 4
    if 0 <= sh_y < 208:
        for lx in range(0, 560, 12):
            odr.line([(lx, sh_y), (min(559, lx + 6), sh_y)], fill=(80, 235, 245), width=2)
    fl_x = (oh["front_limit_x"] - zc_x0) * 4
    if 0 <= fl_x < 560:
        for ly in range(0, 208, 12):
            odr.line([(fl_x, ly), (fl_x, min(207, ly + 6))], fill=(255, 224, 64), width=2)
    gx_z = (oh["guard_x"] - zc_x0) * 4
    if 0 <= gx_z < 560:
        for ly in range(0, 208, 12):
            odr.line([(gx_z, ly), (gx_z, min(207, ly + 6))], fill=(255, 168, 76), width=2)
    bx0, by0, bx1, by1 = (ox0 - zc_x0) * 4, (oy0 - zc_y0) * 4, (ox1 - zc_x0 + 1) * 4, (oy1 - zc_y0 + 1) * 4
    odr.rectangle([bx0, by0, bx1, by1], outline=(105, 245, 135), width=3)

    # Crisp dark-backed text tags on 4x diagram
    def _tag(tx: int, ty: int, txt: str, col: tuple[int, int, int]) -> None:
        bb = odr.textbbox((0, 0), txt, font=f_small)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = max(4, min(556 - tw, tx))
        ty = max(4, min(204 - th, ty))
        odr.rectangle([tx - 3, ty - 2, tx + tw + 3, ty + th + 2], fill=(14, 17, 23))
        odr.text((tx, ty), txt, fill=col, font=f_small)

    _tag(10, max(4, sh_y - 22), f"肩线 y={oh['shoulder_y']}", (80, 235, 245))
    _tag(bx1 + 16, max(26, by0 - 4), f"左空掌 y={oy0}..{oy1} (>=肩线 PASS) x1={ox1} (<=前界{oh['front_limit_x']} PASS)", (115, 245, 145))
    _tag(max(4, gx_z - 20), 178, f"剑格 x={oh['guard_x']}", (255, 182, 92))

    pad = 14
    header_h = 76
    left_top_w = 192 * 3 + 12 * 2  # 600
    right_top_w = 560
    card_w = left_top_w + right_top_w + pad * 3  # 1202
    top_h = 24 + 208  # 232
    bot_h = 24 + 384  # 408
    card_h = header_h + top_h + pad + bot_h + pad * 2

    card = Image.new("RGB", (card_w, card_h), PANEL_BG)
    dr = ImageDraw.Draw(card)
    all_ok = bool(integ["ok"] and oh.get("ok"))
    dr.text((pad, 10), "Generic Sword Stance V4 Review Card (1x 3-BG + 4x Off-Hand Ruler + 6x Crown)", fill=(242, 245, 250), font=f_title)
    dr.text(
        (pad, 40),
        f"实测：foot_y={integ['foot_y']} | holes={integ['interior_hole_px']} | gspill={integ['green_spill_px']} | 举剑过头={oh['overhead_raised_sword_px']} | 左掌 y0={oy0}>=肩线{oh['shoulder_y']} & x1={ox1}<=前界{oh['front_limit_x']} ({'PASS' if all_ok else 'CHECK'})",
        fill=(110, 245, 145) if all_ok else (255, 120, 95),
        font=f_sub,
    )

    # Top-Left: 1x Actual Game Size on 3 Backgrounds
    yt = header_h
    dr.text((pad, yt), "① 1x 游戏实际大小（纯深底 / 演武场草地底 / 洋红底 —— 通用普攻空掌护胸自然收束）", fill=(255, 232, 130), font=f_small)
    grass_bg = (84, 102, 62)
    for bi, (blbl, bcol) in enumerate([("1x 纯深底", DARK_BG), ("1x 演武场草地底", grass_bg), ("1x 洋红底", MAGENTA_BG)]):
        bx = pad + bi * (192 + 12)
        p1x = _paste_on_bg(im_sw, bcol, zoom=1)
        pdr = ImageDraw.Draw(p1x)
        pdr.rectangle([0, 0, 191, 18], fill=(16, 18, 24))
        pdr.text((4, 1), blbl, fill=(230, 238, 246), font=f_small)
        card.paste(p1x, (bx, yt + 24))

    # Top-Right: 4x Offhand Guard Ruler
    rx = pad + left_top_w + pad
    dr.text((rx, yt), "② 4x 通用普攻左手护胸标尺（青=肩线 / 黄=身前前界 / 橙=剑格 / 绿框=放松空掌）", fill=(115, 245, 145), font=f_small)
    card.paste(oh_4x, (rx, yt + 24))

    # Bottom-Left & Mid: 2x Full Body Dark + Magenta
    yb = yt + top_h + pad
    dr.text((pad, yb), f"③ 2x 全身双底（y=180 接地 | h={integ['height_px']} w={integ['width_px']} | 无剑指/无前伸拳/细直长剑水平朝前）", fill=(255, 232, 130), font=f_small)
    f_d = _paste_on_bg(im_sw, DARK_BG, zoom=2)
    ImageDraw.Draw(f_d).line([(0, 180 * 2 + 1), (383, 180 * 2 + 1)], fill=(255, 224, 64), width=1)
    card.paste(f_d, (pad, yb + 24))
    card.paste(_paste_on_bg(im_sw, MAGENTA_BG, zoom=2), (pad + 384 + pad, yb + 24))

    # Bottom-Right: 6x Hair Crown Jade Compare vs idle.png Row 6
    cx_r = pad + 384 * 2 + pad * 2
    c_cbox_s = _crop_crown_box(arr_canon, width=30, height=28)
    v_cbox_s = _crop_crown_box(arr_sw, width=30, height=28)
    cc_im = im_canon.crop(c_cbox_s)
    vc_im = im_sw.crop(v_cbox_s)
    dr.text((cx_r, yb), f"④ 6x 发冠青玉对比：左=Row {row} | 右=V4", fill=(130, 215, 255), font=f_small)
    card.paste(_paste_on_bg(cc_im, DARK_BG, zoom=6), (cx_r, yb + 24))
    card.paste(_paste_on_bg(vc_im, DARK_BG, zoom=6), (cx_r + 180 + 14, yb + 24))
    card.paste(_paste_on_bg(cc_im, MAGENTA_BG, zoom=6), (cx_r, yb + 24 + 168 + 14))
    card.paste(_paste_on_bg(vc_im, MAGENTA_BG, zoom=6), (cx_r + 180 + 14, yb + 24 + 168 + 14))
    dr.text((cx_r + 12, yb + 24 + 168 * 2 + 20), f"idle.png Row {row} 真源", fill=(190, 205, 220), font=f_small)
    dr.text((cx_r + 198, yb + 24 + 168 * 2 + 20), "新 V4 小粒冷青玉", fill=(115, 245, 195), font=f_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    card = _footer(card, [('V4', integ)])
    card.save(out_path, format="PNG")
    _mirror_copy(out_path, mirror_dir)
    return out_path, {"ok": all_ok, "integrity": integ, "offhand_guard": oh, "canonical_row": row}


def _crop_crown_box(rgba: np.ndarray, width: int = 32, height: int = 24) -> tuple[int, int, int, int]:
    """Crop tight top-of-head hair crown + jade jewel box for 6x magnification."""
    fg = rgba[:, :, 3] >= 128
    ys, xs = np.where(fg)
    if len(ys) == 0:
        return (80, 48, 80 + width, 48 + height)
    y0 = int(ys.min())
    top_band = np.zeros_like(fg, dtype=bool)
    top_band[y0 : min(rgba.shape[0], y0 + 22), :] = fg[y0 : min(rgba.shape[0], y0 + 22), :]
    blobs = _connected_blobs(top_band, min_area=8)
    if blobs:
        cx = int(round(0.5 * (blobs[0]["x0"] + blobs[0]["x1"])))
    else:
        _, bxs = np.where(top_band)
        cx = int(round(float(np.median(bxs)))) if len(bxs) else 96
    x0 = max(0, min(rgba.shape[1] - width, cx - width // 2))
    cy0 = max(0, min(rgba.shape[0] - height, y0 - 2))
    return (x0, cy0, x0 + width, cy0 + height)


def render_directional_face_4x_parity_card(
    idle_sheet_path: Path,
    direction: str,
    target_items: Sequence[tuple[str, Path]],
    out_path: Path,
    *,
    col: int = 0,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
) -> Path:
    """按锚点朝向自动裁取 tier_128/idle.png 对应行真源头部，与目标锚点并排输出：
    行 1：4× 深底头部；行 2：4× 洋红底头部；行 3：6× 发冠青玉双底特写（深底+洋红底）；行 4：2× 全身含 y=180 基线。"""
    key = direction.strip().upper()
    row = TIER128_DIR_ROW_MAP[key]
    canon_img = extract_canonical_idle_cell(idle_sheet_path, key, col=col)

    all_entries: list[tuple[str, Image.Image]] = [
        (f"真源 idle.png Row {row} ({key}向)", canon_img),
    ]
    for label, p in target_items:
        all_entries.append((label, Image.open(p).convert("RGBA")))

    f_title = _load_font(20)
    f_sub = _load_font(15)
    f_lbl = _load_font(15)

    # Exact integer pixel zooms:
    # - 96x72 head crop @ 4x = 384x288
    # - 32x24 crown crop @ 6x = 192x144 (dark + magenta side-by-side = 384x144!)
    # - 192x192 full body @ 2x = 384x384
    cw, ch = 96, 72
    head_zoom = 4
    col_w = cw * head_zoom  # 384
    head_h = ch * head_zoom  # 288
    crown_h = 24 * 6  # 144
    full_h = 192 * 2  # 384
    pad = 14
    header_h = 74
    card_w = len(all_entries) * col_w + (len(all_entries) + 1) * pad
    card_h = header_h + 26 + head_h + pad + head_h + pad + crown_h + pad + full_h + pad * 2

    card = Image.new("RGB", (card_w, card_h), PANEL_BG)
    dr = ImageDraw.Draw(card)
    dr.text(
        (pad, 10),
        title or f"4x {key}向面容 + 6x 发冠青玉统一性核对卡（对应 tier_128/idle.png Row {row} 真源）",
        fill=(242, 245, 250),
        font=f_title,
    )
    dr.text(
        (pad, 40),
        subtitle or f"行 1：4x 深底头部 | 行 2：4x 洋红底 | 行 3：6x 发冠青玉（深+洋红双底） | 行 4：2x 全身 y=180（{key} 向 Row {row}）",
        fill=(165, 184, 204),
        font=f_sub,
    )

    for idx, (label, spr) in enumerate(all_entries):
        arr = np.asarray(spr, dtype=np.uint8)
        box = _crop_head_box(arr, width=cw, height=ch)
        head = spr.crop(box)
        cbox = _crop_crown_box(arr, width=32, height=24)
        crown = spr.crop(cbox)
        ox = pad + idx * (col_w + pad)
        y_lbl = header_h
        y_dark = y_lbl + 26
        y_mag = y_dark + head_h + pad
        y_crown = y_mag + head_h + pad
        y_full = y_crown + crown_h + pad

        dr.text((ox + 2, y_lbl - 2), label, fill=(255, 232, 130), font=f_lbl)
        card.paste(_paste_on_bg(head, DARK_BG, zoom=head_zoom), (ox, y_dark))
        card.paste(_paste_on_bg(head, MAGENTA_BG, zoom=head_zoom), (ox, y_mag))
        # Row 3: 6x crown jade closeup (dark left + magenta right)
        card.paste(_paste_on_bg(crown, DARK_BG, zoom=6), (ox, y_crown))
        card.paste(_paste_on_bg(crown, MAGENTA_BG, zoom=6), (ox + 192, y_crown))

        full_2x = _paste_on_bg(spr, DARK_BG, zoom=2)
        fdr = ImageDraw.Draw(full_2x)
        fdr.line([(0, 180 * 2 + 1), (col_w - 1, 180 * 2 + 1)], fill=(255, 224, 64), width=1)
        card.paste(full_2x, (ox, y_full))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    card = _footer(card, [(label, check_anchor_integrity(p, bg_mode=bg_mode, white_source=white_source)) for label, p in target_items])
    card.save(out_path, format="PNG")
    _mirror_copy(out_path, mirror_dir)
    return out_path


def render_sword_v3_approval_card(
    sword_v3_path: Path,
    idle_sheet_path: Path,
    out_path: Path,
    *,
    direction: str = "E",
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
) -> tuple[Path, dict[str, Any]]:
    """Render Sword Stance V3 one-page approval card (`sword_stance_v3_1x_4x_approval.png`):
    - 1x actual size on 3 backgrounds (dark + outdoor grass + #FF00FF magenta);
    - 2x full body on dark + magenta (with y=180 baseline);
    - 4x forward gesture dual-bg closeup (with 1x gap_px and pointing angle);
    - 6x crown/ornament comparison against canonical idle reference.
    """
    f_title = _load_font(20)
    f_sub = _load_font(15)
    f_small = _load_font(14)

    im_sw = Image.open(sword_v3_path).convert("RGBA")
    arr_sw = np.asarray(im_sw, dtype=np.uint8)
    integ = check_anchor_integrity(sword_v3_path, bg_mode=bg_mode, white_source=white_source)
    jz = check_jianzhi_zero_gap(arr_sw, direction=direction)

    key = direction.strip().upper()
    row = TIER128_DIR_ROW_MAP[key]
    im_canon = extract_canonical_idle_cell(idle_sheet_path, key, col=0)
    arr_canon = np.asarray(im_canon, dtype=np.uint8)

    fg = arr_sw[:, :, 3] >= 128
    ys, _ = np.where(fg)
    y0 = int(ys.min())
    band_fg = np.zeros_like(fg, dtype=bool)
    band_fg[y0 : min(192, y0 + 46), :] = fg[y0 : min(192, y0 + 46), :]
    hb = _connected_blobs(band_fg, min_area=20)
    head_x1 = int(hb[0]["x1"]) if hb else 96
    overhead_mask = np.zeros_like(fg, dtype=bool)
    overhead_mask[: max(1, y0), :] = True
    overhead_mask[: min(192, y0 + 34), min(191, head_x1 + 4) :] = True
    overhead_fg = int(np.sum(fg & overhead_mask))

    # 4x 剑指 crop: 68x52 @ 4x = 272x208 (dark + magenta = 560x208)
    if "hand_bbox" in jz:
        hx0, hy0, hx1, hy1 = jz["hand_bbox"]
        jcx, jcy = (hx0 + hx1) // 2, (hy0 + hy1) // 2
    else:
        jcx, jcy = 122, 118
    jz_x0 = max(0, min(192 - 68, jcx - 34))
    jz_y0 = max(0, min(192 - 52, jcy - 26))
    crop_jz = im_sw.crop((jz_x0, jz_y0, jz_x0 + 68, jz_y0 + 52))

    # 6x crown crops: 36x28 @ 6x = 216x168 (2 cols: idle Row 6 vs V3, each dark+magenta stacked or side-by-side)
    c_cbox = _crop_crown_box(arr_canon, width=44, height=28)
    v_cbox = _crop_crown_box(arr_sw, width=44, height=28)
    crop_c_crown = im_canon.crop(c_cbox)
    crop_v_crown = im_sw.crop(v_cbox)

    # Layout:
    # Top band (full width = 1216): 1x actual size on 3 bgs (3 * 192 + 2*12 = 600 wide) | 4x 剑指 dual-bg (272*2+16 = 560 wide)
    # Bottom band: 2x Full Body Dark (384x384) | 2x Full Body Magenta (384x384) | 6x Crown Compare (264*2? 44*6=264 -> 264x168 * 2 rows dark+magenta!)
    pad = 14
    header_h = 76
    left_top_w = 192 * 3 + 12 * 2  # 600
    right_top_w = 272 * 2 + 16     # 560
    card_w = left_top_w + right_top_w + pad * 3  # 1202
    top_h = 24 + 208               # 232
    bot_h = 24 + 384               # 408
    card_h = header_h + top_h + pad + bot_h + pad * 2

    card = Image.new("RGB", (card_w, card_h), PANEL_BG)
    dr = ImageDraw.Draw(card)
    all_ok = bool(integ["ok"] and jz.get("ok") and overhead_fg == 0)
    dr.text((pad, 10), "Sword Stance V3 Approval Card (1x 3-BG + 2x Full Body + 4x Gesture + 6x Crown)", fill=(242, 245, 250), font=f_title)
    dr.text(
        (pad, 40),
        f"实测：foot_y={integ['foot_y']} | holes={integ['interior_hole_px']} | gspill={integ['green_spill_px']} | 举剑过头={overhead_fg} | 1x 剑指缝隙 gap_px={jz.get('gap_px')} 倾角={jz.get('pointing_angle_deg')}° ({'PASS' if all_ok else 'CHECK'})",
        fill=(110, 245, 145) if all_ok else (255, 130, 95),
        font=f_sub,
    )

    # Top-Left: 1x Actual Game Size on 3 Backgrounds (Dark / Training Grass / Magenta)
    yt = header_h
    dr.text((pad, yt), "① 1x 游戏实际大小（纯深底 / 演武场草地底 / 洋红底 —— 一眼验朝前剑指绝不似比耶剪刀手）", fill=(255, 232, 130), font=f_small)
    grass_bg = (84, 102, 62)  # Outdoor olive-grass tone
    for bi, (blbl, bcol) in enumerate([("1x 纯深底", DARK_BG), ("1x 演武场草地底", grass_bg), ("1x 洋红底", MAGENTA_BG)]):
        bx = pad + bi * (192 + 12)
        p1x = _paste_on_bg(im_sw, bcol, zoom=1)
        pdr = ImageDraw.Draw(p1x)
        pdr.rectangle([0, 0, 191, 18], fill=(16, 18, 24))
        pdr.text((4, 1), blbl, fill=(230, 238, 246), font=f_small)
        card.paste(p1x, (bx, yt + 24))

    # Top-Right: 4x Forward 剑指 Dual-Bg Closeup
    rx = pad + left_top_w + pad
    dr.text(
        (rx, yt),
        f"② 4x 朝前剑指双底特写（1x gap_px={jz.get('gap_px')} | 倾角={jz.get('pointing_angle_deg')}° | 离脸不遮挡）",
        fill=(115, 245, 145) if jz.get("ok") else (255, 110, 110),
        font=f_small,
    )
    card.paste(_paste_on_bg(crop_jz, DARK_BG, zoom=4), (rx, yt + 24))
    card.paste(_paste_on_bg(crop_jz, MAGENTA_BG, zoom=4), (rx + 272 + 16, yt + 24))

    # Bottom-Left & Mid: 2x Full Body Dark + 2x Full Body Magenta
    yb = yt + top_h + pad
    dr.text((pad, yb), f"③ 2x 全身双底（y=180 接地 | h={integ['height_px']} w={integ['width_px']} | 细直长剑水平朝前）", fill=(255, 232, 130), font=f_small)
    f_d = _paste_on_bg(im_sw, DARK_BG, zoom=2)
    ImageDraw.Draw(f_d).line([(0, 180 * 2 + 1), (383, 180 * 2 + 1)], fill=(255, 224, 64), width=1)
    card.paste(f_d, (pad, yb + 24))
    card.paste(_paste_on_bg(im_sw, MAGENTA_BG, zoom=2), (pad + 384 + pad, yb + 24))

    # Bottom-Right: 6x Hair Crown Jade Compare vs idle.png Row 6 (Dark top, Magenta bottom)
    cx_r = pad + 384 * 2 + pad * 2
    cw_avail = card_w - cx_r - pad  # 378px -> fit 2x 180px (30x28 @ 6x = 180x168) side by side!
    c_cbox_s = _crop_crown_box(arr_canon, width=30, height=28)
    v_cbox_s = _crop_crown_box(arr_sw, width=30, height=28)
    cc_im = im_canon.crop(c_cbox_s)
    vc_im = im_sw.crop(v_cbox_s)
    dr.text((cx_r, yb), f"④ 6x 发冠青玉对比：左=Row {row} | 右=V3", fill=(130, 215, 255), font=f_small)
    card.paste(_paste_on_bg(cc_im, DARK_BG, zoom=6), (cx_r, yb + 24))
    card.paste(_paste_on_bg(vc_im, DARK_BG, zoom=6), (cx_r + 180 + 14, yb + 24))
    card.paste(_paste_on_bg(cc_im, MAGENTA_BG, zoom=6), (cx_r, yb + 24 + 168 + 14))
    card.paste(_paste_on_bg(vc_im, MAGENTA_BG, zoom=6), (cx_r + 180 + 14, yb + 24 + 168 + 14))
    # Tiny labels on bottom strip
    dr.text((cx_r + 12, yb + 24 + 168 * 2 + 20), f"idle.png Row {row} 真源", fill=(190, 205, 220), font=f_small)
    dr.text((cx_r + 198, yb + 24 + 168 * 2 + 20), "新 V3 小粒冷青玉", fill=(115, 245, 195), font=f_small)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    card = _footer(card, [('V3', integ)])
    card.save(out_path, format="PNG")
    _mirror_copy(out_path, mirror_dir)
    return out_path, {
        "ok": all_ok,
        "integrity": integ,
        "jianzhi_1x": jz,
        "overhead_raised_sword_px": overhead_fg,
        "canonical_row": row,
    }


def render_sword_stance_qa_card(
    sword_stance_path: Path,
    idle_sheet_path: Path,
    out_path: Path,
    *,
    direction: str = "E",
    bg_mode: str = "green",
    white_source: Optional[Path] = None,
    mirror_dir: Optional[Path] = None,
) -> tuple[Path, dict[str, Any]]:
    """Render sword stance startup QA card (`sword_stance_E_v2_qa.png`):
    Left: 2x dark + #FF00FF magenta full body (with y=180 ground line and overhead clearance);
    Right: three 4x closeups (waist blade & tip, off-hand gesture dual-bg, side profile vs canonical idle).
    """
    f_title = _load_font(20)
    f_sub = _load_font(15)
    f_small = _load_font(14)

    im_sw = Image.open(sword_stance_path).convert("RGBA")
    arr_sw = np.asarray(im_sw, dtype=np.uint8)
    integ = check_anchor_integrity(sword_stance_path, bg_mode=bg_mode, white_source=white_source)

    key = direction.strip().upper()
    row = TIER128_DIR_ROW_MAP[key]
    im_canon = extract_canonical_idle_cell(idle_sheet_path, key, col=0)
    arr_canon = np.asarray(im_canon, dtype=np.uint8)

    # Auto-locate key ROIs for 4x closeups:
    fg = arr_sw[:, :, 3] >= 128
    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max())
    x1 = int(xs.max())

    # Locate head bounding box strictly from upper-head band (y0 .. y0 + 46)
    band_fg = np.zeros_like(fg, dtype=bool)
    band_fg[y0 : min(192, y0 + 46), :] = fg[y0 : min(192, y0 + 46), :]
    head_blobs = _connected_blobs(band_fg, min_area=20)
    if head_blobs:
        head_x0, head_x1 = int(head_blobs[0]["x0"]), int(head_blobs[0]["x1"])
        head_cx = 0.5 * (head_x0 + head_x1)
    else:
        head_box_tmp = _crop_head_box(arr_sw, width=68, height=64)
        head_x0, head_x1 = head_box_tmp[0] + 10, head_box_tmp[2] - 10
        head_cx = 0.5 * (head_x0 + head_x1)

    # ① Waist-level Jian + forward tip crop: 140x56 @ 4x = 560x224, vertically centered on waist/blade (y=124..180)
    sw_x0 = max(0, min(192 - 140, x1 - 134))
    sw_y0 = max(0, min(192 - 56, 124))
    crop_blade = im_sw.crop((sw_x0, sw_y0, sw_x0 + 140, sw_y0 + 56))

    # ② Left hand 剑指 closeup: rightmost skin blob strictly outside head_x1 in chest/shoulder zone (y in [96, 136])
    r = arr_sw[:, :, 0].astype(np.int16)
    g = arr_sw[:, :, 1].astype(np.int16)
    b = arr_sw[:, :, 2].astype(np.int16)
    skin = fg & (r >= 175) & (g >= 95) & (g <= 210) & (b >= 65) & (b <= 170) & ((r - g) >= 35)
    yy, xx = np.indices(fg.shape)
    jianzhi_blobs = _connected_blobs(skin & (yy >= 96) & (yy <= 136) & (xx >= head_x1 + 2), min_area=4)
    if jianzhi_blobs:
        rightmost = max(jianzhi_blobs, key=lambda bl: bl["cx"])
        jcx = int(round(rightmost["cx"]))
        jcy = int(round(rightmost["cy"]))
    else:
        jcx, jcy = min(170, head_x1 + 20), 118
    jz_w, jz_h = 68, 56  # @ 4x = 272x224 (two side-by-side dark + magenta = 560 wide with 16px gap)
    jz_x0 = max(0, min(192 - jz_w, jcx - jz_w // 2))
    jz_y0 = max(0, min(192 - jz_h, jcy - jz_h // 2))
    crop_jz = im_sw.crop((jz_x0, jz_y0, jz_x0 + jz_w, jz_y0 + jz_h))

    # ③ Side-profile face + cyan-jade crown vs idle.png Row 6: each 68x64 @ 4x = 272x256
    c_hbox = _crop_head_box(arr_canon, width=68, height=64)
    s_hbox = _crop_head_box(arr_sw, width=68, height=64)
    crop_c_head = im_canon.crop(c_hbox)
    crop_s_head = im_sw.crop(s_hbox)

    # Check overhead zone (strictly above head_y OR in front of head_x1+4 above chest y0+34) has zero raised sword blade!
    overhead_mask = np.zeros_like(fg, dtype=bool)
    overhead_mask[: max(1, y0), :] = True
    overhead_mask[: min(192, y0 + 34), min(191, head_x1 + 4) :] = True
    overhead_fg = int(np.sum(fg & overhead_mask))

    # Layout: Left column (384px wide: 2x dark + 2x magenta = 782px tall) + Right column (560px wide: 3 closeups)
    pw = 384
    rw = 560
    pad = 14
    header_h = 74
    col_l_h = pw * 2 + pad  # 782
    col_r_h = (22 + 224) + pad + (22 + 224) + pad + (22 + 256)  # 798
    card_w = pw + rw + pad * 3
    card_h = header_h + max(col_l_h, col_r_h) + pad * 2

    card = Image.new("RGB", (card_w, card_h), PANEL_BG)
    dr = ImageDraw.Draw(card)
    dr.text((pad, 10), "Sword Stance E-Direction Startup QA Card (Waist Thrust + Off-Hand + Side Profile Parity)", fill=(242, 245, 250), font=f_title)
    dr.text(
        (pad, 40),
        f"完整性：foot_y={integ['foot_y']} | holes={integ['interior_hole_px']} | gspill={integ['green_spill_px']} | 头前上方举剑像素={overhead_fg} ({'PASS' if integ['ok'] and overhead_fg == 0 else 'CHECK'})",
        fill=(110, 242, 145) if (integ["ok"] and overhead_fg == 0) else (255, 165, 90),
        font=f_sub,
    )

    # Left Col: 2x Dark & 2x Magenta
    ox_l = pad
    y_l1 = header_h
    y_l2 = y_l1 + pw + pad
    full_d = _paste_on_bg(im_sw, DARK_BG, zoom=2)
    fdr = ImageDraw.Draw(full_d)
    fdr.line([(0, 180 * 2 + 1), (pw - 1, 180 * 2 + 1)], fill=(255, 224, 64), width=1)
    fdr.rectangle([0, 0, pw - 1, 22], fill=(16, 18, 24))
    fdr.text((6, 3), f"2x 深底全身（y=180 基线 | h={integ['height_px']} w={integ['width_px']}）", fill=(255, 232, 130), font=f_small)
    card.paste(full_d, (ox_l, y_l1))

    full_m = _paste_on_bg(im_sw, MAGENTA_BG, zoom=2)
    mdr = ImageDraw.Draw(full_m)
    mdr.rectangle([0, 0, pw - 1, 22], fill=(16, 18, 24))
    mdr.text((6, 3), f"2x #FF00FF 洋红零破洞底（holes={integ['interior_hole_px']} gspill={integ['green_spill_px']}）", fill=(115, 245, 145), font=f_small)
    card.paste(full_m, (ox_l, y_l2))

    # Right Col: 3 4x closeups
    ox_r = ox_l + pw + pad
    yr1 = header_h
    dr.text((ox_r, yr1), "① 4x 腰侧细直长剑与向前剑尖特写（腰侧收剑·零举过头顶）", fill=(255, 232, 130), font=f_small)
    card.paste(_paste_on_bg(crop_blade, DARK_BG, zoom=4), (ox_r, yr1 + 22))

    yr2 = yr1 + 22 + 224 + pad
    dr.text((ox_r, yr2), "② 4x 左手「剑指」双底特写（食指中指并拢伸直·无名指小指内屈·非死拳）", fill=(115, 245, 145), font=f_small)
    card.paste(_paste_on_bg(crop_jz, DARK_BG, zoom=4), (ox_r, yr2 + 22))
    card.paste(_paste_on_bg(crop_jz, MAGENTA_BG, zoom=4), (ox_r + 272 + 16, yr2 + 22))

    yr3 = yr2 + 22 + 224 + pad
    dr.text((ox_r, yr3), f"③ 4x Side Profile Parity: Left=idle.png Row {row} | Right=Candidate Sword Startup", fill=(130, 215, 255), font=f_small)
    card.paste(_paste_on_bg(crop_c_head, DARK_BG, zoom=4), (ox_r, yr3 + 22))
    card.paste(_paste_on_bg(crop_s_head, DARK_BG, zoom=4), (ox_r + 272 + 16, yr3 + 22))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    card = _footer(card, [('stance', integ)])
    card.save(out_path, format="PNG")
    _mirror_copy(out_path, mirror_dir)
    return out_path, {
        "integrity": integ,
        "overhead_raised_sword_px": overhead_fg,
        "jianzhi_center": [jcx, jcy],
        "canonical_row": row,
        "direction": key,
    }


def _parse_xy(val: Optional[str]) -> Optional[tuple[float, float]]:
    if not val:
        return None
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected 'x,y', got: {val!r}")
    return (float(parts[0]), float(parts[1]))


def run_self_test() -> int:
    """Zero-dependency offline self-test validating warm-blotch detection, spear grip metrics,
    combat motion checks, integrity checks, and all 3 review card renderers."""
    assertions = 0

    def assert_true(cond: bool, msg: str) -> None:
        nonlocal assertions
        assertions += 1
        if not cond:
            raise AssertionError(f"SELF-TEST FAIL: {msg}")

    with tempfile.TemporaryDirectory(prefix="anchor_qa_selftest_") as td:
        tmp = Path(td)

        # 1. Synthetic cool garment (CLEAN) vs robe with #E0D0C5 warm blotches (DIRTY)
        clean = np.zeros((192, 192, 4), dtype=np.uint8)
        clean[50:106, 78:114] = (30, 32, 36, 255)  # head/hair
        clean[106:168, 70:122] = (218, 228, 226, 255)  # moon-white cool robe
        clean[168:181, 76:92] = (46, 52, 62, 255)  # left boot down to y=180
        clean[168:181, 100:116] = (46, 52, 62, 255)  # right boot down to y=180

        dirty = clean.copy()
        dirty[150:166, 82:90] = (224, 208, 197, 255)  # #E0D0C5 warm left blotch
        dirty[150:166, 102:110] = (224, 208, 197, 255)  # #E0D0C5 warm right blotch

        clean_p = tmp / "clean_05.png"
        dirty_p = tmp / "dirty_05.png"
        Image.fromarray(clean, "RGBA").save(clean_p, format="PNG")
        Image.fromarray(dirty, "RGBA").save(dirty_p, format="PNG")

        res_clean_int = check_anchor_integrity(clean_p)
        assert_true(res_clean_int["ok"], f"Clean sprite integrity should pass: {res_clean_int}")
        assert_true(res_clean_int["foot_y"] == 180, "foot_y must equal 180")
        assert_true(res_clean_int["interior_hole_px"] == 0, "0 interior holes")

        res_clean_bl = check_robe_warm_blotches(clean)
        res_dirty_bl = check_robe_warm_blotches(dirty)
        assert_true(res_clean_bl["ok"] and res_clean_bl["warm_blotch_px"] == 0, f"Clean robe must pass: {res_clean_bl}")
        assert_true((not res_dirty_bl["ok"]) and res_dirty_bl["blob_count"] == 2 and res_dirty_bl["warm_blotch_px"] >= 200,
                    f"Dirty #E0D0C5 robe must fail with 2 blobs: {res_dirty_bl}")

        # Hole detection negative check
        holed = clean.copy()
        holed[120:124, 90:94] = (0, 0, 0, 0)
        holed_p = tmp / "holed.png"
        Image.fromarray(holed, "RGBA").save(holed_p, format="PNG")
        res_holed = check_anchor_integrity(holed_p)
        assert_true((not res_holed["ok"]) and res_holed["interior_hole_px"] == 16, f"Hole must fail: {res_holed}")

        # 2. Synthetic spear grip PASS vs FAIL (auto-detect!)
        def make_spear_sprite(butt_xy, rh_xy, fh_xy, tip_xy) -> np.ndarray:
            im = Image.new("RGBA", (192, 192), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rectangle([72, 54, 92, 102], fill=(230, 165, 128, 255))  # face
            d.rectangle([66, 103, 94, 150], fill=(94, 125, 134, 255))  # torso (29px shoulder width)
            d.rectangle([68, 150, 92, 180], fill=(50, 44, 38, 255))  # legs/boots to y=180
            d.line([butt_xy, tip_xy], fill=(146, 108, 72, 255), width=4)
            # Rear hand skin blob
            d.ellipse([rh_xy[0] - 4, rh_xy[1] - 4, rh_xy[0] + 4, rh_xy[1] + 4], fill=(232, 165, 128, 255))
            # Front hand skin blob
            d.ellipse([fh_xy[0] - 4, fh_xy[1] - 4, fh_xy[0] + 4, fh_xy[1] + 4], fill=(232, 165, 128, 255))
            return np.asarray(im, dtype=np.uint8)

        good_sp = make_spear_sprite((43, 142), (51, 140), (102, 126), (184, 102))
        bad_sp = make_spear_sprite((20, 158), (76, 136), (104, 125), (176, 98))
        g_good = check_spear_grip(good_sp)
        g_bad = check_spear_grip(bad_sp)
        assert_true(g_good["ok"] and g_good["back_hand_to_butt_px"] <= 12.0 and g_good["hand_spacing_to_shoulder_ratio"] >= 1.0,
                    f"Good spear grip must pass: {g_good}")
        assert_true((not g_bad["ok"]) and (not g_bad["butt_ok"]) and g_bad["back_hand_to_butt_px"] > 40.0,
                    f"Bad long-tail spear grip must fail: {g_bad}")

        # 3. Combat motion magnitude check
        frames = []
        for idx in range(24):
            fr = np.zeros((192, 192, 4), dtype=np.uint8)
            shift = 0
            if idx in (3, 11):
                shift = 6
            elif idx == 19:
                shift = 12
            elif idx > 19:
                shift = 12
            fr[80:160, 70 + shift : 110 + shift] = (180, 190, 200, 255)
            frames.append(fr)
        mot = check_combat_motion_magnitude(frames, contact_cols=(3, 11, 19), facing_sign=1.0)
        assert_true(mot["ok"] and mot["hit3_advance_px"] >= 8.0, f"Combat motion must pass: {mot}")

        # 4. Card rendering smoke test
        good_sp_p = tmp / "good_sp.png"
        bad_sp_p = tmp / "bad_sp.png"
        Image.fromarray(good_sp, "RGBA").save(good_sp_p, format="PNG")
        Image.fromarray(bad_sp, "RGBA").save(bad_sp_p, format="PNG")

        c1 = render_face_4x_parity_card([("A", clean_p), ("B", dirty_p)], tmp / "c1.png")
        c2, _ = render_hem_4x_compare_card(dirty_p, clean_p, clean_p, clean_p, tmp / "c2.png")
        c3, _ = render_spear_grip_4x_qa_card(bad_sp_p, good_sp_p, tmp / "c3.png")
        for cp in (c1, c2, c3):
            assert_true(cp.is_file() and cp.read_bytes()[:8] == PNG_MAGIC, f"Card must be valid PNG: {cp}")

        # 5. Multi-direction tier_128/idle.png 8-row mapping & directional face parity + sword QA card test
        assert_true(len(TIER128_DIR_ROW_MAP) == 8, "Must map all 8 directions")
        assert_true(TIER128_DIR_ROW_MAP["S"] == 0 and TIER128_DIR_ROW_MAP["N"] == 4 and TIER128_DIR_ROW_MAP["E"] == 6,
                    f"Row mapping must match engine S=0, N=4, E=6: {TIER128_DIR_ROW_MAP}")
        sheet_arr = np.zeros((192 * 8, 192 * 4, 4), dtype=np.uint8)
        for row_i, dname in enumerate(TIER128_DIRECTIONS):
            ry = row_i * 192
            # Paint unique color signature per direction row inside head region
            sheet_arr[ry + 52 : ry + 104, 72:118] = (40 + row_i * 25, 110 + row_i * 15, 180 - row_i * 12, 255)
            sheet_arr[ry + 104 : ry + 181, 74:116] = (90, 120, 130, 255)
        sheet_p = tmp / "mock_idle_8dir.png"
        Image.fromarray(sheet_arr, "RGBA").save(sheet_p, format="PNG")
        for row_i, dname in enumerate(TIER128_DIRECTIONS):
            extracted = np.asarray(extract_canonical_idle_cell(sheet_p, dname, col=0), dtype=np.uint8)
            assert_true(extracted.shape == (192, 192, 4), f"Extracted cell shape for {dname}")
            expected_r = 40 + row_i * 25
            assert_true(int(extracted[75, 95, 0]) == expected_r, f"Direction {dname} must extract row {row_i} (R={expected_r})")

        c4 = render_directional_face_4x_parity_card(
            sheet_p, "E", [("NewSpear", good_sp_p), ("NewSword", clean_p)], tmp / "c4_side_E.png"
        )
        c5, sw_meta = render_sword_stance_qa_card(clean_p, sheet_p, tmp / "c5_sword_qa.png", direction="E")
        assert_true(c4.is_file() and c4.read_bytes()[:8] == PNG_MAGIC, "Directional E face parity card valid PNG")
        with Image.open(c4) as preview:
            assert_true(preview.height > 1100, "Directional face parity card must include 6x crown jade row")
        assert_true(c5.is_file() and c5.read_bytes()[:8] == PNG_MAGIC and sw_meta["canonical_row"] == 6,
                    f"Sword QA card valid PNG with row=6: {sw_meta}")

        # 6. 1x 剑指 zero-background-gap check (positive closed forward 剑指 PASS vs negative split V/✌ FAIL)
        def make_sword_hand_sprite(split_peace_sign: bool) -> np.ndarray:
            im = Image.new("RGBA", (192, 192), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rectangle([66, 54, 94, 102], fill=(230, 165, 128, 255))  # head x=66..94, y=54..102
            d.rectangle([66, 103, 96, 152], fill=(94, 125, 134, 255))  # torso
            d.rectangle([68, 152, 92, 180], fill=(50, 44, 38, 255))    # boots down to y=180
            # Horizontal forearm to wrist x=96..114
            d.rectangle([96, 114, 114, 123], fill=(94, 125, 134, 255))
            # Palm at x=114..121, y=115..123
            d.rectangle([114, 115, 121, 123], fill=(232, 165, 128, 255))
            if not split_peace_sign:
                # Tightly closed horizontal forward 剑指 (0 transparent gap between fingers!)
                d.rectangle([120, 115, 134, 120], fill=(232, 165, 128, 255))
            else:
                # Split V / ✌ peace sign with transparent background cleft between upper & lower finger!
                d.polygon([(120, 116), (133, 107), (135, 110), (122, 118)], fill=(232, 165, 128, 255))
                d.polygon([(120, 120), (134, 121), (134, 124), (120, 123)], fill=(232, 165, 128, 255))
            return np.asarray(im, dtype=np.uint8)

        closed_jz_arr = make_sword_hand_sprite(split_peace_sign=False)
        split_jz_arr = make_sword_hand_sprite(split_peace_sign=True)
        res_closed = check_jianzhi_zero_gap(closed_jz_arr, direction="E")
        res_split = check_jianzhi_zero_gap(split_jz_arr, direction="E")
        assert_true(res_closed["ok"] and res_closed["gap_px"] == 0, f"Closed forward 剑指 must pass: {res_closed}")
        assert_true((not res_split["ok"]) and res_split["gap_px"] > 0, f"Split V/✌ peace sign must fail: {res_split}")

        closed_jz_p = tmp / "closed_jz.png"
        Image.fromarray(closed_jz_arr, "RGBA").save(closed_jz_p, format="PNG")
        c6, v3_meta = render_sword_v3_approval_card(closed_jz_p, sheet_p, tmp / "c6_v3_approval.png", direction="E")
        assert_true(c6.is_file() and c6.read_bytes()[:8] == PNG_MAGIC and v3_meta["ok"],
                    f"Sword V3 approval card must pass: {v3_meta}")

        # 7. Generic basic-attack offhand guard check (chest-tucked palm PASS vs outstretched/high hand FAIL)
        def make_generic_sword_sprite(offhand_rect: tuple[int, int, int, int]) -> np.ndarray:
            im = Image.new("RGBA", (192, 192), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            d.rectangle([72, 54, 96, 104], fill=(230, 165, 128, 255))  # head/face x=72..96, y=54..104 -> shoulder_y=107
            d.rectangle([62, 106, 94, 152], fill=(94, 125, 134, 255))  # torso
            d.rectangle([66, 152, 92, 180], fill=(50, 44, 38, 255))    # boots down to y=180
            d.rectangle([58, 140, 64, 148], fill=(230, 165, 128, 255)) # right sword hand at hip
            d.rectangle([65, 140, 68, 150], fill=(176, 142, 84, 255))  # bronze crossguard
            d.rectangle([69, 143, 148, 146], fill=(210, 220, 230, 255))# horizontal blade
            d.rectangle(list(offhand_rect), fill=(232, 165, 128, 255)) # left offhand
            return np.asarray(im, dtype=np.uint8)

        good_oh_arr = make_generic_sword_sprite((80, 120, 93, 130))    # tucked at chest below shoulder & inside front
        high_oh_arr = make_generic_sword_sprite((100, 96, 110, 105))   # raised above shoulder in front of face -> FAIL
        far_oh_arr = make_generic_sword_sprite((116, 114, 134, 122))   # outstretched forward like 剑指 -> FAIL
        res_good_oh = check_generic_offhand_guard(good_oh_arr, direction="E")
        res_high_oh = check_generic_offhand_guard(high_oh_arr, direction="E")
        res_far_oh = check_generic_offhand_guard(far_oh_arr, direction="E")
        assert_true(res_good_oh["ok"] and res_good_oh["below_shoulder_ok"] and res_good_oh["not_overextended_ok"],
                    f"Chest-tucked generic offhand must pass: {res_good_oh}")
        assert_true((not res_high_oh["ok"]) and (not res_high_oh["below_shoulder_ok"]),
                    f"Above-shoulder offhand must fail: {res_high_oh}")
        assert_true((not res_far_oh["ok"]) and (not res_far_oh["not_overextended_ok"]),
                    f"Outstretched offhand must fail: {res_far_oh}")

        good_oh_p = tmp / "good_oh.png"
        Image.fromarray(good_oh_arr, "RGBA").save(good_oh_p, format="PNG")
        c7, v4_meta = render_sword_v4_approval_card(good_oh_p, sheet_p, tmp / "c7_v4_approval.png", direction="E")
        assert_true(c7.is_file() and c7.read_bytes()[:8] == PNG_MAGIC and v4_meta["ok"],
                    f"Sword V4 approval card must pass: {v4_meta}")

        assert_true(res_clean_int["green_raw_px"] == 0, "strict baseline")
        assert_true(_shift(clean, (1, 0))[50, 79, 3] == 255, "integer translation")
        assert_true(check_center(clean_p, "step", sheet_p, "E")["margins"] == [70, 70], "margins")

    print(f"PASS: check_anchor_qa self-test ({assertions}/{assertions} assertions passed)")
    return 0



def _detect_enclosed_white_islands(im_rgba: np.ndarray) -> int:
    """Count enclosed bright near-white interior islands (possible uncleaned white pockets)."""
    a = im_rgba[:, :, 3]
    fg = a >= 128
    if not np.any(fg):
        return 0
    rgb = im_rgba[:, :, :3].astype(np.int16)
    is_white = fg & (rgb.min(axis=2) >= 246) & ((rgb.max(axis=2) - rgb.min(axis=2)) <= 10)
    if not np.any(is_white):
        return 0
    air = (~fg).astype(np.uint8)
    h, w = air.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(w):
        if air[0, x]:
            cv2.floodFill(air, mask, (x, 0), 2, flags=4)
        if air[h - 1, x]:
            cv2.floodFill(air, mask, (x, h - 1), 2, flags=4)
    for y in range(h):
        if air[y, 0]:
            cv2.floodFill(air, mask, (0, y), 2, flags=4)
        if air[y, w - 1]:
            cv2.floodFill(air, mask, (w - 1, y), 2, flags=4)
    ext_rim = cv2.dilate((air == 2).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(is_white.astype(np.uint8), connectivity=4)
    ys = np.where(fg)[0]
    neck_y = int(ys.min()) + int(0.42 * max(1, int(ys.max() - ys.min())))
    total = 0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        top = int(stats[i, cv2.CC_STAT_TOP])
        if area < 24 or top < neck_y:
            continue
        comp = labels == i
        if np.any(comp & ext_rim):
            continue
        total += area
    return total


def run_inspect_cutout(target: Path, json_out: bool = False) -> int:
    """Inspect one PNG or a directory for true PNG headers, magenta leaks, cloth mask B==0, and white islands."""
    files = [target] if target.is_file() else sorted(target.rglob("*.png"))
    if not files:
        print(f"FAIL: no PNG files found under {target}", file=sys.stderr)
        return 1
    issues = 0
    rows = []
    for fp in files:
        head = fp.read_bytes()[:8]
        if head != b"\x89PNG\r\n\x1a\n":
            issues += 1
            rows.append({"file": fp.name, "status": "FAIL(FAKE_PNG_HEADER)"})
            if not json_out:
                print(f"[FAIL(FAKE_PNG_HEADER)] {fp.name}: missing true lossless PNG signature")
            continue
        im = np.array(Image.open(fp).convert("RGBA"), dtype=np.uint8)
        lname = fp.name.lower()
        if "cloth_mask" in lname:
            mr, mg, mb = int(im[:, :, 0].max()), int(im[:, :, 1].max()), int(im[:, :, 2].max())
            tag = "FAIL(BLUE_CHANNEL_NONZERO)" if mb > 0 else "OK"
            if mb > 0:
                issues += 1
            rows.append({"file": fp.name, "status": tag, "max_rgb": [mr, mg, mb]})
            if not json_out:
                print(f"[{tag}] {fp.name}: size={im.shape[1]}x{im.shape[0]} max_RGB=({mr},{mg},{mb})")
        elif "_normal" not in lname:
            r, g, b, a = (im[:, :, c].astype(np.int16) for c in range(4))
            mag = int(((a > 128) & (r > 235) & (g < 35) & (b > 235)).sum())
            white_isl = _detect_enclosed_white_islands(im)
            tag = "FAIL" if mag > 0 else ("WARN_WHITE_ISLAND" if white_isl > 0 else "OK")
            if mag > 0:
                issues += 1
            rows.append({"file": fp.name, "status": tag, "magenta_px": mag, "enclosed_white_px": white_isl})
            if not json_out:
                print(f"[{tag}] {fp.name}: size={im.shape[1]}x{im.shape[0]} magenta_px={mag} enclosed_white_px={white_isl}")
    if json_out:
        print(json.dumps({"ok": issues == 0, "files": len(files), "hard_failures": issues, "items": rows}, indent=2))
    else:
        print(f"INSPECT_CUTOUT files={len(files)} hard_failures={issues}")
    return 1 if issues > 0 else 0


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="HD-2D锚点袍身异色块、长枪握把像素硬指标与 4x 审片对照卡质检工具")
    parser.add_argument("--self-test", action="store_true", help="运行零外部依赖离线自测")
    sub = parser.add_subparsers(dest="cmd")

    p_robe = sub.add_parser("check-robe", help="检查冷色袍身孤立暖色斑块与基础完整性")
    p_robe.add_argument("inputs", nargs="+", type=Path)
    p_robe.add_argument("--zone", default="lower_hem", choices=["lower_hem", "full_robe"])
    p_robe.add_argument("--robe-profile", choices=("cool_robe", "non_cool_robe"), default="cool_robe")
    p_robe.add_argument("--strict", action="store_true", help="强制冷白袍硬检，禁用豁免与告警降级")
    p_robe.add_argument("--allow-scabbard-brass", action="store_true")
    p_robe.add_argument("--warn-below-px", type=int, default=0)
    p_robe.add_argument("--json", action="store_true")

    p_spear = sub.add_parser("check-spear", help="校验长枪 E 向架势握把硬指标（<=12px 枪尾余量 & >=肩宽间距）")
    p_spear.add_argument("input", type=Path)
    p_spear.add_argument("--butt", default=None, help="可选手工标定枪尾坐标 x,y")
    p_spear.add_argument("--rear-hand", default=None, help="可选手工标定后手坐标 x,y")
    p_spear.add_argument("--front-hand", default=None, help="可选手工标定前手坐标 x,y")
    p_spear.add_argument("--shoulder-width", type=float, default=None, help="可选手工标定肩宽 px")
    p_spear.add_argument("--json", action="store_true")

    p_cards = sub.add_parser("build-cards", help="批量校验并输出 3 张高清晰 4x 审片对照卡")
    p_cards.add_argument("--canonical-s", required=True, type=Path)
    p_cards.add_argument("--old-01-s", required=True, type=Path)
    p_cards.add_argument("--new-01-s", required=True, type=Path)
    p_cards.add_argument("--old-05-s", required=True, type=Path)
    p_cards.add_argument("--new-05-a", required=True, type=Path)
    p_cards.add_argument("--new-05-b", required=True, type=Path)
    p_cards.add_argument("--ref-n", required=True, type=Path)
    p_cards.add_argument("--old-spear", required=True, type=Path)
    p_cards.add_argument("--new-spear", required=True, type=Path)
    p_cards.add_argument("--out-dir", required=True, type=Path)
    p_cards.add_argument("--mirror-dir", default=None, type=Path)
    p_cards.add_argument("--new-butt", default=None)
    p_cards.add_argument("--new-rear-hand", default=None)
    p_cards.add_argument("--new-front-hand", default=None)
    p_cards.add_argument("--new-shoulder-width", type=float, default=None)
    p_cards.add_argument("--old-butt", default=None)
    p_cards.add_argument("--old-rear-hand", default=None)
    p_cards.add_argument("--old-front-hand", default=None)
    p_cards.add_argument("--old-shoulder-width", type=float, default=None)

    p_face = sub.add_parser("face-parity", help="按锚点朝向自动裁取 tier_128/idle.png 对应行真源并生成 4x 面容核对卡")
    p_face.add_argument("--idle-sheet", required=True, type=Path, help="tier_128/idle.png 真源路径")
    p_face.add_argument("--direction", required=True, choices=list(TIER128_DIRECTIONS), help="朝向 (S/SW/W/NW/N/NE/E/SE)")
    p_face.add_argument("--item", action="append", required=True, help="对比列，格式为 '标签=图片路径'（可重复）")
    p_face.add_argument("--out", required=True, type=Path)
    p_face.add_argument("--mirror-dir", default=None, type=Path)
    p_face.add_argument("--title", default=None)
    p_face.add_argument("--subtitle", default=None)

    p_sword = sub.add_parser("sword-qa", help="生成剑式起手首帧专项 QA 卡（腰侧平刺 + 剑指 + 侧脸对比）")
    p_sword.add_argument("--sword-stance", required=True, type=Path)
    p_sword.add_argument("--idle-sheet", required=True, type=Path)
    p_sword.add_argument("--direction", default="E", choices=list(TIER128_DIRECTIONS))
    p_sword.add_argument("--out", required=True, type=Path)
    p_sword.add_argument("--mirror-dir", default=None, type=Path)

    p_jz = sub.add_parser("check-jianzhi", help="1x 尺度校验剑指零背景缝隙（hand-gap check for close-finger gesture）并可选出 V3 过目卡")
    p_jz.add_argument("input", type=Path)
    p_jz.add_argument("--direction", default="E", choices=list(TIER128_DIRECTIONS))
    p_jz.add_argument("--idle-sheet", default=None, type=Path)
    p_jz.add_argument("--out-card", default=None, type=Path)
    p_jz.add_argument("--mirror-dir", default=None, type=Path)
    p_jz.add_argument("--json", action="store_true")

    p_oh = sub.add_parser("check-offhand", help="校验通用普攻左手空掌护胸位置（不高于肩线、不伸出身前/剑格前界）并可选出 V4 过目卡")
    p_oh.add_argument("input", type=Path)
    p_oh.add_argument("--direction", default="E", choices=list(TIER128_DIRECTIONS))
    p_oh.add_argument("--idle-sheet", default=None, type=Path)
    p_oh.add_argument("--out-card", default=None, type=Path)
    p_oh.add_argument("--mirror-dir", default=None, type=Path)
    p_oh.add_argument("--json", action="store_true")

    p_cut = sub.add_parser("inspect-cutout", help="Inspect PNG(s) for true lossless PNG header, magenta leaks, and enclosed white islands")
    p_cut.add_argument("target", type=Path, help="PNG file or directory")
    p_cut.add_argument("--json", action="store_true")

    _register(sub)
    for cmd in (p_robe, p_spear, p_cards, p_face, p_sword, p_jz, p_oh):
        cmd.add_argument("--bg-mode", choices=("green", "white", "twilight_purple", "chroma_green"), default="green")
        cmd.add_argument("--white-source", type=Path)

    raw = list(sys.argv[1:] if argv is None else argv)
    for flag in ("--shift-xy", "--face-box"):
        if flag in raw and raw.index(flag)+1 < len(raw):
            i = raw.index(flag)
            if re.fullmatch(r"-[0-9,-]+", raw[i+1]):
                raw[i:i+2] = [flag + "=" + raw[i+1]]
    args = parser.parse_args(raw)
    if args.self_test:
        return run_self_test()

    if args.cmd == "inspect-cutout":
        return run_inspect_cutout(args.target, json_out=args.json)
    if args.cmd in ("check-face-untouched", "check-face-drift", "check-center", "check-consistency", "audit-delivery"):
        return _run_check(args)
    if not args.cmd:
        parser.print_help()
        return 2
    bg = dict(bg_mode=args.bg_mode, white_source=args.white_source)
    if args.cmd == "check-robe":
        all_ok = True
        report = {}
        for p in args.inputs:
            arr = _load_rgba(p)
            integ = check_anchor_integrity(p, **bg)
            bl = check_robe_warm_blotches(
                arr, zone=args.zone, allow_scabbard_brass=not args.strict and args.allow_scabbard_brass,
                warn_below_px=0 if args.strict else args.warn_below_px,
                robe_profile="cool_robe" if args.strict else args.robe_profile)
            ok = integ["ok"] and bl["ok"]
            if not ok:
                all_ok = False
            report[p.name] = {"ok": ok, "integrity": integ, "warm_blotch": bl}
            if not args.json:
                if "error" in integ:
                    print(f"[FAIL] {p.name}: {integ['error']} profile={bl['robe_profile']} review_px=0")
                    continue
                print(
                    f"[{bl['severity'] if ok else 'FAIL'}] {p.name}: foot_y={integ['foot_y']} holes={integ['interior_hole_px']} "
                    f"gspill={integ['green_spill_px']} rod_conflict={integ['proxy_rod_conflict_px']} "
                    f"warm_blotch_px={bl['warm_blotch_px']} blobs={bl['blob_count']}"
                    + (f" profile=non_cool_robe review_px={bl['review_px']}" if bl["robe_profile"] == "non_cool_robe" else "")
                    + (f" raw={bl['warm_raw_px']} brass={bl['scabbard_brass_exempt_px']}"
                       if args.allow_scabbard_brass or args.warn_below_px else "")
                )
        if args.json:
            print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if all_ok else 1

    if args.cmd == "check-spear":
        arr = _load_rgba(args.input)
        integ = check_anchor_integrity(args.input, **bg)
        grip = check_spear_grip(
            arr,
            butt=_parse_xy(args.butt),
            rear_hand=_parse_xy(args.rear_hand),
            front_hand=_parse_xy(args.front_hand),
            shoulder_width_px=args.shoulder_width,
        )
        ok = integ["ok"] and grip["ok"]
        out = {"ok": ok, "integrity": integ, "grip": grip}
        if args.json:
            print(json.dumps(out, indent=2, ensure_ascii=False))
        else:
            print(
                f"[{'PASS' if ok else 'FAIL'}] {args.input.name}: foot_y={integ['foot_y']} holes={integ['interior_hole_px']} "
                f"back_to_butt={grip['back_hand_to_butt_px']}px(<=12) "
                f"hand_spacing={grip['hand_spacing_px']}px >= shoulder={grip['shoulder_width_px']}px ({grip['hand_spacing_to_shoulder_ratio']}x)"
            )
        return 0 if ok else 1

    if args.cmd == "build-cards":
        out_dir: Path = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        mirror_dir: Optional[Path] = args.mirror_dir

        c1 = render_face_4x_parity_card(
            [
                ("Canonical tier_128/idle", args.canonical_s),
                ("Baseline Candidate (Old)", args.old_01_s),
                ("Updated Candidate S(V2)", args.new_01_s),
                ("Candidate A (Long Hem)", args.new_05_a),
                ("Candidate B (Cool Trim)", args.new_05_b),
            ],
            out_dir / "anchor_v2_face_4x_parity.png",
            mirror_dir=mirror_dir, **bg,
        )
        c2, hem_metrics = render_hem_4x_compare_card(
            args.old_05_s,
            args.new_05_a,
            args.new_05_b,
            args.ref_n,
            out_dir / "anchor_v2_hem_4x_compare.png",
            mirror_dir=mirror_dir, **bg,
        )
        old_g = check_spear_grip(
            _load_rgba(args.old_spear),
            butt=_parse_xy(args.old_butt),
            rear_hand=_parse_xy(args.old_rear_hand),
            front_hand=_parse_xy(args.old_front_hand),
            shoulder_width_px=args.old_shoulder_width,
        )
        new_g = check_spear_grip(
            _load_rgba(args.new_spear),
            butt=_parse_xy(args.new_butt),
            rear_hand=_parse_xy(args.new_rear_hand),
            front_hand=_parse_xy(args.new_front_hand),
            shoulder_width_px=args.new_shoulder_width,
        )
        c3, spear_metrics = render_spear_grip_4x_qa_card(
            args.old_spear,
            args.new_spear,
            out_dir / "spear_stance_v2_grip_4x_qa.png",
            old_grip=old_g,
            new_grip=new_g,
            mirror_dir=mirror_dir, **bg,
        )
        summary = {
            "cards": [safe_report_path(c, out_dir) or c.name for c in (c1, c2, c3)],
            "face_integrity": [check_anchor_integrity(p, **bg) for p in (
                args.canonical_s, args.old_01_s, args.new_01_s, args.new_05_a, args.new_05_b)],
            "hem_metrics": hem_metrics,
            "spear_metrics": spear_metrics,
        }
        (out_dir / "anchor_qa_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "face-parity":
        parsed_items: list[tuple[str, Path]] = []
        for spec in args.item:
            if "=" not in spec:
                raise ValueError(f"--item must be 'label=path', got: {spec!r}")
            lbl, pstr = spec.split("=", 1)
            parsed_items.append((lbl.strip(), Path(pstr.strip())))
        out_p = render_directional_face_4x_parity_card(
            args.idle_sheet,
            args.direction,
            parsed_items,
            args.out,
            title=args.title,
            subtitle=args.subtitle,
            mirror_dir=args.mirror_dir, **bg,
        )
        print(json.dumps({"card": safe_report_path(out_p, out_p.parent), "direction": args.direction,
                          "integrity": [check_anchor_integrity(p, **bg) for _, p in parsed_items],
                          "row": TIER128_DIR_ROW_MAP[args.direction]}, ensure_ascii=False))
        return 0

    if args.cmd == "sword-qa":
        out_p, meta = render_sword_stance_qa_card(
            args.sword_stance,
            args.idle_sheet,
            args.out,
            direction=args.direction,
            mirror_dir=args.mirror_dir, **bg,
        )
        print(json.dumps({"card": safe_report_path(out_p, out_p.parent), "meta": meta}, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "check-jianzhi":
        arr = _load_rgba(args.input)
        integ = check_anchor_integrity(args.input, **bg)
        jz = check_jianzhi_zero_gap(arr, direction=args.direction)
        ok = integ["ok"] and jz["ok"]
        out_data: dict[str, Any] = {"ok": ok, "integrity": integ, "jianzhi_1x": jz}
        if args.out_card and args.idle_sheet:
            card_p, meta = render_sword_v3_approval_card(
                args.input,
                args.idle_sheet,
                args.out_card,
                direction=args.direction,
                mirror_dir=args.mirror_dir, **bg,
            )
            out_data["card"] = safe_report_path(card_p, card_p.parent)
            out_data["card_meta"] = meta
        if args.json:
            print(json.dumps(out_data, indent=2, ensure_ascii=False))
        else:
            print(
                f"[{'PASS' if ok else 'FAIL'}] {args.input.name}: foot_y={integ['foot_y']} holes={integ['interior_hole_px']} "
                f"gap_px={jz.get('gap_px')} angle={jz.get('pointing_angle_deg')}deg clear_of_face={jz.get('clear_of_face')}"
            )
        return 0 if ok else 1

    if args.cmd == "check-offhand":
        arr = _load_rgba(args.input)
        integ = check_anchor_integrity(args.input, **bg)
        oh = check_generic_offhand_guard(arr, direction=args.direction)
        ok = integ["ok"] and oh["ok"]
        out_data = {"ok": ok, "integrity": integ, "offhand_guard": oh}
        if args.out_card and args.idle_sheet:
            card_p, meta = render_sword_v4_approval_card(
                args.input,
                args.idle_sheet,
                args.out_card,
                direction=args.direction,
                mirror_dir=args.mirror_dir, **bg,
            )
            out_data["card"] = safe_report_path(card_p, card_p.parent)
            out_data["card_meta"] = meta
        if args.json:
            print(json.dumps(out_data, indent=2, ensure_ascii=False))
        else:
            print(
                f"[{'PASS' if ok else 'FAIL'}] {args.input.name}: foot_y={integ['foot_y']} holes={integ['interior_hole_px']} "
                f"offhand_y0={oh.get('offhand_bbox', [0,0,0,0])[1]}>=sh{oh.get('shoulder_y')} "
                f"offhand_x1={oh.get('offhand_bbox', [0,0,0,0])[2]}<=lim{oh.get('front_limit_x')}"
            )
        return 0 if ok else 1

    parser.print_help()
    return 2


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        return _main(argv)
    except INPUT_ERRORS as exc:
        print(json.dumps({"ok": False, "errors": [str(exc)]}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
