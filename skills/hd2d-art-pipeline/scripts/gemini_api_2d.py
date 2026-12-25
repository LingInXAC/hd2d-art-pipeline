# -*- coding: utf-8 -*-
"""
AI Studio (Gemini Interactions API) 2D / 2.5D 美术批产与本地零积分后处理管线。

用于平替 Meowa 的「生图 + 抠白底」环节，直接消耗用户自己的 Google AI Studio 赠金（GEMINI_API_KEY），
并复用本地 Python 连通域四象限切图、Alpha 白边净化（Alpha Halo Decontamination）、像素对齐与双底色拼图质检。
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import importlib.util
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from core.sanitize import ensure_within_dir, redact_secrets, safe_report_path, validate_safe_stem

DEFAULT_OUT_DIR = os.path.abspath(os.path.join(os.getcwd(), "output", "hd2d_2d"))
DEFAULT_QA_DIR = os.path.abspath(os.path.join(os.getcwd(), "output", "hd2d_2d_qa"))

SUPPORTED_MODELS = (
    "gemini-nano-banana-3",
    "gemini-nano-banana-2.1",
    "gemini-3-pro-image",
)
SUPPORTED_IMAGE_SIZES = ("512", "1K", "2K", "4K")

SUPPORTED_BG_MODES = ("white", "chroma_green", "twilight_purple")
SUPPORTED_GRIDS = ("1x1", "2x2", "4x2", "4x4")

BG_DESCRIPTIONS: dict[str, tuple[str, tuple[int, int, int, int]]] = {
    "white": ("pure solid flat white #FFFFFF", (255, 255, 255, 255)),
    "chroma_green": ("pure solid flat matte chroma green #00B140", (0, 177, 64, 255)),
    "twilight_purple": ("pure solid flat matte twilight purple #6A359C", (106, 53, 156, 255)),
}

GRID_2X2_SUFFIX = (
    "Strictly output a 2x2 grid of 4 completely separate, centered items on a pure solid flat white #FFFFFF background. "
    "Leave generous empty white margins between all 4 items and the image borders so none of them touch or overlap. "
    "No text, no labels, no grid lines, no boxes, no drop shadows, no background scenery."
)
SINGLE_ITEM_SUFFIX = (
    "Strictly output 1 centered subject on a pure solid flat white #FFFFFF background with generous margins. "
    "No text, no labels, no borders, no drop shadows, no background scenery."
)
FOLIAGE_STYLE_PROMPT = (
    "Match the exact HD-2D pixel-art foliage aesthetic, crisp dark ink outlines, "
    "palette saturation, and top-down slightly angled 2.5D perspective of the reference image. "
)


def prepare_proxy_env() -> list[str]:
    """
    Windows 常见代理工具（如 Clash/v2ray）同时设置 HTTP_PROXY=http://... 与 ALL_PROXY=socks5://...，
    而 httpx 在未安装 socksio 时会因 ALL_PROXY 报错退出。若未安装 socksio 且存在 HTTP/HTTPS 代理，
    自动移除临时进程中的 ALL_PROXY / all_proxy，避免 SDK 初始化崩溃。
    """
    removed: list[str] = []
    has_socksio = importlib.util.find_spec("socksio") is not None
    if has_socksio:
        return removed
    has_http_proxy = bool(os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY"))
    for key in ("ALL_PROXY", "all_proxy"):
        val = os.environ.get(key, "")
        if val.lower().startswith("socks") and has_http_proxy:
            os.environ.pop(key, None)
            removed.append(key)
    return removed


def resolve_api_key() -> str:
    """Read Gemini API key from GEMINI_API_KEY or GOOGLE_API_KEY environment variables."""
    return (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()


def guess_mime_type(path: str) -> str:
    """推断参考图的标准 MIME 类型。"""
    mime, _ = mimetypes.guess_type(path)
    if mime in ("image/png", "image/jpeg", "image/webp"):
        return mime
    return "image/png"


def build_grid_suffix(grid: str, bg_mode: str = "white") -> str:
    """Return layout + flat backdrop prompt constraints for the chosen grid and background mode."""
    if bg_mode not in BG_DESCRIPTIONS:
        raise ValueError(f"Unsupported bg_mode: {bg_mode!r}")
    if bg_mode == "white" and grid == "2x2":
        return GRID_2X2_SUFFIX
    if bg_mode == "white" and grid == "1x1":
        return SINGLE_ITEM_SUFFIX

    bg_phrase, _ = BG_DESCRIPTIONS[bg_mode]
    if grid == "1x1":
        return (
            f"Strictly output 1 centered subject on a {bg_phrase} background with generous margins. "
            "No text, no labels, no borders, no drop shadows, no background scenery."
        )
    cols, rows = map(int, grid.split("x"))
    total = cols * rows
    return (
        f"Strictly output a uniform {cols}x{rows} grid ({cols} columns by {rows} rows, {total} completely separate, "
        f"centered subjects) on a {bg_phrase} background. Leave generous empty background margins between every cell "
        "and the image borders so no silhouettes touch or overlap. "
        "No text, no labels, no grid lines, no boxes, no drop shadows, no background scenery."
    )


def build_prompt(
    base_prompt: str,
    grid: str,
    has_refs: bool,
    preset: str,
    bg_mode: str = "white",
) -> str:
    """Assemble preset, prompt, and flat-backdrop grid constraints (replaces checkerboard-prone transparent wording)."""
    bg_phrase, _ = BG_DESCRIPTIONS[bg_mode]
    cleaned = base_prompt.strip().replace("透明背景", f"{bg_phrase}背景")
    parts = []
    if preset == "foliage" and has_refs:
        parts.append(FOLIAGE_STYLE_PROMPT.strip())
    parts.append(cleaned)
    parts.append(build_grid_suffix(grid, bg_mode=bg_mode))
    return " ".join(parts)


def build_interaction_payload(
    prompt: str,
    ref_paths: list[str],
    model: str,
    aspect_ratio: str,
    image_size: str,
) -> dict[str, Any]:
    """构造 Interactions API 请求体；无参考图时传纯文本，有参考图时传图文多模态列表。"""
    if not ref_paths:
        input_payload: Any = prompt
    else:
        blocks: list[dict[str, str]] = [{"type": "text", "text": prompt}]
        for path in ref_paths:
            with open(path, "rb") as f:
                raw_bytes = f.read()
            blocks.append(
                {
                    "type": "image",
                    "data": base64.b64encode(raw_bytes).decode("utf-8"),
                    "mime_type": guess_mime_type(path),
                }
            )
        input_payload = blocks

    return {
        "model": model,
        "input": input_payload,
        "response_format": {
            "type": "image",
            "aspect_ratio": aspect_ratio,
            "image_size": image_size,
        },
    }


def redact_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """对请求体中的 base64 图片内容做脱敏摘要，用于 --dry-run 离线预览。"""
    redacted = dict(payload)
    inp = payload.get("input")
    if isinstance(inp, list):
        safe_blocks = []
        for blk in inp:
            if isinstance(blk, dict) and blk.get("type") == "image":
                safe_blocks.append(
                    {
                        "type": "image",
                        "mime_type": blk.get("mime_type"),
                        "data": f"<base64:{len(blk.get('data', ''))} chars>",
                    }
                )
            else:
                safe_blocks.append(blk)
        redacted["input"] = safe_blocks
    return redacted


def extract_output_image_bytes(interaction: Any) -> bytes:
    """从 Interaction 响应中提取最终生成图片的二进制字节（兼容 output_image 与 steps 遍历）。"""
    out_img = getattr(interaction, "output_image", None)
    data = getattr(out_img, "data", None) if out_img is not None else None
    if isinstance(data, str) and data:
        return base64.b64decode(data)

    steps = getattr(interaction, "steps", None) or []
    for step in reversed(steps):
        if getattr(step, "type", None) != "model_output":
            continue
        for item in reversed(getattr(step, "content", None) or []):
            if getattr(item, "type", None) == "image" and getattr(item, "data", None):
                return base64.b64decode(item.data)

    raise RuntimeError("Gemini 响应中未找到输出图片数据，请检查提示词或模型返回状态。")


_HTTP_STATUS_ASCII_RE = re.compile(r"^[1-5][0-9]{2}$")


def _validated_http_status(raw_code: Any, *, is_rate_limit: bool) -> str:
    if type(raw_code) is int and 100 <= raw_code <= 599:
        return str(raw_code)
    if isinstance(raw_code, str) and _HTTP_STATUS_ASCII_RE.fullmatch(raw_code):
        return raw_code
    return "429" if is_rate_limit else "unknown"


def call_gemini_image(payload: dict[str, Any], api_key: str) -> bytes:
    """Invoke google-genai Interactions API and return raw image bytes (controlled error metadata only)."""
    prepare_proxy_env()
    stage = "init"
    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        stage = "request"
        interaction = client.interactions.create(**payload)
    except Exception as exc:
        try:
            raw_msg = str(exc)
        except Exception:
            raw_msg = ""
        raw_code = getattr(exc, "status_code", None)
        if raw_code is None:
            raw_code = getattr(exc, "code", None)
        exc_type = type(exc).__name__
        is_rate_limit = (
            (type(raw_code) is int and raw_code == 429)
            or raw_code == "429"
            or "429" in raw_msg
            or "RESOURCE_EXHAUSTED" in raw_msg
            or "quota" in raw_msg.lower()
        )
        status_label = _validated_http_status(raw_code, is_rate_limit=is_rate_limit)
        if is_rate_limit:
            print(
                f"[HARD_STOP_429] Gemini API rate-limited/quota exhausted (stage={stage}, status={status_label}, error_type={exc_type})",
                file=sys.stderr,
                flush=True,
            )
            raise RuntimeError(
                f"HARD_STOP_429: Gemini API rate-limited/quota exhausted (stage={stage}, status={status_label}, error_type={exc_type})"
            ) from None
        raise RuntimeError(
            f"Gemini API {stage} failed (status={status_label}, error_type={exc_type})"
        ) from None
    return extract_output_image_bytes(interaction)


def strip_white_bg_flood(
    arr: np.ndarray,
    white_min: int = 232,
    color_dist: int = 28,
    strip_interior_white: bool = False,
    interior_white_min: int = 246,
) -> np.ndarray:
    """
    从图像四边 flood-fill 剥离纯白/浅灰底；若原图四角已透明则保留，
    可选启用 strip_interior_white 清除闭合镂空内部的纯白死区。
    """
    h, w, _ = arr.shape
    out = arr.copy()
    a = out[:, :, 3]
    corners = [int(a[0, 0]), int(a[0, -1]), int(a[-1, 0]), int(a[-1, -1])]
    if max(corners) >= 40:
        bg_rgb = out[0, 0, :3].astype(np.int32)
        visited = np.zeros((h, w), dtype=bool)
        q: deque[tuple[int, int]] = deque()
        for x in range(w):
            for y in (0, h - 1):
                if not visited[y, x]:
                    visited[y, x] = True
                    q.append((y, x))
        for y in range(h):
            for x in (0, w - 1):
                if not visited[y, x]:
                    visited[y, x] = True
                    q.append((y, x))
        while q:
            cy, cx = q.popleft()
            rgb = out[cy, cx, :3].astype(np.int32)
            is_bg = (
                out[cy, cx, 3] < 40
                or int(np.max(np.abs(rgb - bg_rgb))) < color_dist
                or int(rgb.min()) >= white_min
            )
            if not is_bg:
                continue
            out[cy, cx, 3] = 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

    if strip_interior_white:
        rgb = out[:, :, :3].astype(np.int32)
        chroma = rgb.max(axis=2) - rgb.min(axis=2)
        pure_white_hole = (rgb.min(axis=2) >= interior_white_min) & (chroma <= 10)
        out[pure_white_hole, 3] = 0

    return out


def connected_components_2d(mask: np.ndarray) -> list[tuple[list[tuple[int, int]], int, float, float]]:
    """对二维布尔掩码执行 8-邻域连通域扫描，返回 (点集, 面积, 质心x, 质心y)。"""
    h, w = mask.shape
    visited = np.zeros((h, w), dtype=bool)
    comps: list[tuple[list[tuple[int, int]], int, float, float]] = []
    ys, xs = np.where(mask)
    for y0, x0 in zip(ys, xs):
        y0_i, x0_i = int(y0), int(x0)
        if visited[y0_i, x0_i]:
            continue
        q: deque[tuple[int, int]] = deque([(y0_i, x0_i)])
        visited[y0_i, x0_i] = True
        pts: list[tuple[int, int]] = []
        sum_x = 0
        sum_y = 0
        while q:
            cy, cx = q.popleft()
            pts.append((cy, cx))
            sum_x += cx
            sum_y += cy
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and mask[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
        area = len(pts)
        comps.append((pts, area, sum_x / area, sum_y / area))
    return comps


def split_four_quadrants(arr: np.ndarray) -> list[np.ndarray]:
    """
    按图像比例在中心 42%..58% 区间搜索像素谷线，再按 8-邻域连通域质心归属四象限，
    确保斜置长兵器或枝叶越过几何中线时仍保持完整不被截断。
    返回 [tl, tr, bl, br]。
    """
    h, w, _ = arr.shape
    mask = arr[:, :, 3] >= 60

    x_lo, x_hi = max(1, int(w * 0.42)), min(w - 1, int(w * 0.58))
    y_lo, y_hi = max(1, int(h * 0.42)), min(h - 1, int(h * 0.58))
    col_sums = mask.sum(axis=0)
    row_sums = mask.sum(axis=1)
    sx = x_lo + int(np.argmin(col_sums[x_lo:x_hi]))
    sy = y_lo + int(np.argmin(row_sums[y_lo:y_hi]))

    min_area = max(16, (h * w) // 65536)
    comps = [c for c in connected_components_2d(mask) if c[1] >= min_area]

    quads = [np.zeros_like(arr) for _ in range(4)]
    for pts, _area, cx, cy in comps:
        qx = 0 if cx < sx else 1
        qy = 0 if cy < sy else 1
        q_idx = qy * 2 + qx
        for py, px in pts:
            quads[q_idx][py, px] = arr[py, px]
    return quads


def purify_and_format_sprite(
    rgba_arr: np.ndarray,
    target_size: int = 64,
    target_span: int = 56,
    pixel_snap: int = 0,
) -> Image.Image:
    """
    去白边光晕净化（Alpha Halo Decontamination）、紧致裁切包围盒，
    可选按 pixel_snap 做最近邻像素网格对齐，并输出目标尺寸（target_size <= 0 时保持紧致裁切尺寸）。
    """
    a = rgba_arr[:, :, 3]
    r, g, b = rgba_arr[:, :, 0], rgba_arr[:, :, 1], rgba_arr[:, :, 2]
    is_white_halo = (a < 190) & (r > 220) & (g > 220) & (b > 220)
    keep = (a >= 110) & (~is_white_halo)

    ys, xs = np.where(keep)
    if len(xs) == 0:
        side = target_size if target_size > 0 else 64
        return Image.new("RGBA", (side, side), (0, 0, 0, 0))

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    sub = rgba_arr[y0:y1, x0:x1].copy()
    sub_keep = keep[y0:y1, x0:x1]
    sub[~sub_keep] = 0
    sub[sub_keep, 3] = 255

    pil_sub = Image.fromarray(sub, "RGBA")
    cw, ch = pil_sub.size

    if pixel_snap > 0 and max(cw, ch) > pixel_snap:
        snap_scale = pixel_snap / float(max(cw, ch))
        sw = max(1, int(round(cw * snap_scale)))
        sh = max(1, int(round(ch * snap_scale)))
        pil_sub = pil_sub.resize((sw, sh), Image.Resampling.NEAREST)
        cw, ch = pil_sub.size

    if target_size <= 0:
        return pil_sub

    span = target_span if target_span > 0 else max(1, target_size - 8)
    scale = min(span / float(cw), span / float(ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    resized = pil_sub.resize((nw, nh), Image.Resampling.NEAREST)
    rarr = np.array(resized)
    rarr[rarr[:, :, 3] < 128] = 0
    rarr[rarr[:, :, 3] >= 128, 3] = 255
    clean_icon = Image.fromarray(rarr, "RGBA")

    canvas = Image.new("RGBA", (target_size, target_size), (0, 0, 0, 0))
    canvas.paste(clean_icon, ((target_size - nw) // 2, (target_size - nh) // 2), clean_icon)
    return canvas


def build_dual_bg_contact_sheet(items: list[tuple[str, Image.Image]], out_path: str, cell_px: int = 256) -> str:
    """生成深墨底（#1E2321 测白边光晕）与浅宣纸底（#EBE4D2 测黑噪）双底色 4× 质检拼图。"""
    cols = min(4, max(1, len(items)))
    rows = (len(items) + cols - 1) // cols
    pad = 16
    label_h = 26
    width = cols * cell_px + (cols + 1) * pad
    height = rows * (cell_px + label_h) + (rows + 1) * pad
    sheet = Image.new("RGBA", (width, height), (24, 24, 24, 255))
    draw = ImageDraw.Draw(sheet)

    for idx, (key, icon_im) in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_px + pad)
        y0 = pad + r * (cell_px + label_h + pad)
        draw.rectangle([x0, y0, x0 + cell_px - 1, y0 + cell_px // 2 - 1], fill=(30, 35, 33, 255))
        draw.rectangle([x0, y0 + cell_px // 2, x0 + cell_px - 1, y0 + cell_px - 1], fill=(235, 228, 210, 255))
        draw.rectangle([x0, y0, x0 + cell_px - 1, y0 + cell_px - 1], outline=(110, 96, 70, 255), width=2)

        iw, ih = icon_im.size
        scale = min(cell_px / float(iw), cell_px / float(ih))
        dw = max(1, int(round(iw * scale)))
        dh = max(1, int(round(ih * scale)))
        up = icon_im.resize((dw, dh), Image.Resampling.NEAREST)
        sheet.paste(up, (x0 + (cell_px - dw) // 2, y0 + (cell_px - dh) // 2), up)
        draw.text((x0 + 4, y0 + cell_px + 5), key, fill=(235, 224, 195, 255))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path)
    return out_path


def process_raw_sheet(
    raw_png_path: str,
    out_dir: str,
    grid: str = "2x2",
    keys: list[str] | None = None,
    target_size: int = 64,
    target_span: int = 56,
    pixel_snap: int = 0,
    strip_interior_white: bool = False,
    contact_sheet_path: str | None = None,
) -> list[tuple[str, str]]:
    """对单张原始生成图执行零积分抠白底、四宫格切分、去白边净化并保存派生图与拼图。"""
    os.makedirs(out_dir, exist_ok=True)
    im = Image.open(raw_png_path).convert("RGBA")
    stripped = strip_white_bg_flood(np.array(im), strip_interior_white=strip_interior_white)

    if grid == "2x2":
        parts = split_four_quadrants(stripped)
        default_keys = ["tl", "tr", "bl", "br"]
    else:
        parts = [stripped]
        default_keys = [os.path.splitext(os.path.basename(raw_png_path))[0]]

    out_root = Path(out_dir).resolve()
    final_keys = keys if (keys and len(keys) == len(parts)) else default_keys
    safe_keys = [validate_safe_stem(k, label="sprite key") for k in final_keys]
    produced: list[tuple[str, Image.Image]] = []
    saved: list[tuple[str, str]] = []
    for key, arr in zip(safe_keys, parts):
        sprite = purify_and_format_sprite(
            arr,
            target_size=target_size,
            target_span=target_span,
            pixel_snap=pixel_snap,
        )
        out_path = str(ensure_within_dir(out_root / f"{key}.png", out_root, label="sprite output"))
        sprite.save(out_path)
        produced.append((key, sprite))
        saved.append((key, out_path))

    if contact_sheet_path:
        build_dual_bg_contact_sheet(produced, contact_sheet_path)
    return saved


def load_manifest_sheets(manifest_path: str) -> list[dict[str, Any]]:
    """Load batch 2x2 sheet definitions from a user-provided JSON array."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("manifest JSON must be a list of sheet objects")
    return data


def run_generate_cmd(args: argparse.Namespace) -> int:
    """Run Gemini image generation (defaults to [DRY-RUN]; requires --confirm-spend and --max-calls for live calls)."""
    confirm_spend = bool(getattr(args, "confirm_spend", False))
    explicit_dry_run = bool(getattr(args, "dry_run", False))
    if confirm_spend and explicit_dry_run:
        print("ERR: cannot combine --dry-run with --confirm-spend.", file=sys.stderr)
        return 2
    is_dry_run = not confirm_spend

    bg_mode = getattr(args, "bg_mode", "white")
    jobs: list[dict[str, Any]] = []
    if args.preset == "manifest":
        if not args.manifest:
            print("ERR: --preset manifest requires --manifest <sheets.json>", file=sys.stderr)
            return 2
        sheets = load_manifest_sheets(args.manifest)
        if args.sheet_id:
            sheets = [s for s in sheets if s["id"] == args.sheet_id]
        elif args.batch is not None:
            sheets = [s for s in sheets if s["batch"] == args.batch]
        if not sheets:
            print("ERR: no matching sheet entry found in manifest JSON.", file=sys.stderr)
            return 2
        for s in sheets:
            sid = validate_safe_stem(s["id"], label="sheet id")
            skeys = [validate_safe_stem(k, label="sprite key") for k in s["keys_tl_tr_bl_br"]]
            jobs.append(
                {
                    "id": sid,
                    "prompt": build_prompt(s["prompt"], "2x2", bool(args.ref), "manifest", bg_mode=bg_mode),
                    "keys": skeys,
                    "grid": "2x2",
                    "bg_mode": bg_mode,
                }
            )
    else:
        if not args.prompt:
            print("ERR: foliage or custom preset requires --prompt.", file=sys.stderr)
            return 2
        keys = [validate_safe_stem(k.strip(), label="sprite key") for k in args.keys.split(",") if k.strip()] if args.keys else None
        prompt_text = (
            args.prompt.strip()
            if getattr(args, "raw_prompt", False)
            else build_prompt(args.prompt, args.grid, bool(args.ref), args.preset, bg_mode=bg_mode)
        )
        jobs.append(
            {
                "id": validate_safe_stem(args.job_id or "custom_sheet", label="job_id"),
                "prompt": prompt_text,
                "keys": keys,
                "grid": args.grid,
                "bg_mode": bg_mode,
            }
        )

    max_calls_raw = getattr(args, "max_calls", None)
    if confirm_spend and max_calls_raw is None:
        print(
            f"ERR: --confirm-spend requires explicit --max-calls <N> (this batch has {len(jobs)} call(s)).",
            file=sys.stderr,
        )
        return 2
    if max_calls_raw is not None:
        max_calls = int(max_calls_raw)
        if max_calls <= 0:
            print(f"ERR: --max-calls must be > 0, got {max_calls}.", file=sys.stderr)
            return 2
        if confirm_spend and len(jobs) > max_calls:
            print(
                f"ERR: batch has {len(jobs)} call(s), exceeding --max-calls {max_calls}. "
                "Increase --max-calls explicitly or filter with --sheet-id / --batch.",
                file=sys.stderr,
            )
            return 2

    api_key = ""
    if confirm_spend:
        api_key = resolve_api_key()
        if not api_key:
            print(
                "ERR: GEMINI_API_KEY or GOOGLE_API_KEY environment variable is not set.\n"
                "Export it in the current shell only (never commit keys to Git).",
                file=sys.stderr,
            )
            return 3

    out_root = Path(args.out_dir).resolve()
    raw_dir = out_root / "raw"
    derived_dir = out_root / "derived"

    for job in jobs:
        payload = build_interaction_payload(
            prompt=job["prompt"],
            ref_paths=args.ref or [],
            model=args.model,
            aspect_ratio=args.aspect_ratio,
            image_size=args.image_size,
        )
        raw_path = ensure_within_dir(raw_dir / f"{job['id']}.png", out_root, label="raw output")
        if is_dry_run:
            rel_raw = safe_report_path(raw_path, out_root)
            print(
                f"[DRY-RUN] job={job['id']} bg_mode={job['bg_mode']} grid={job['grid']} "
                f"raw={rel_raw} (pass --confirm-spend --max-calls {len(jobs)} to execute)"
            )
            if (job["bg_mode"] != "white" or job["grid"] in ("4x2", "4x4")) and args.image_size == "1K":
                print("[DRY-RUN NOTE] Recommended: pass --image-size 2K for chroma character sheets and 4x2/4x4 grids.")
            print(json.dumps(redact_payload(payload), ensure_ascii=False, indent=2))
            continue

        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"=== Calling Gemini ({args.model}) for {job['id']} ===", flush=True)
        img_bytes = call_gemini_image(payload, api_key=api_key)
        with Image.open(io.BytesIO(img_bytes)) as decoded_im:
            decoded_im.save(raw_path, format="PNG")
        print(f"Saved raw -> {safe_report_path(raw_path, out_root)}", flush=True)

        if not args.no_process:
            if job["bg_mode"] != "white" or job["grid"] not in ("1x1", "2x2"):
                print(
                    f"Handoff ready -> run `hd2d_art.py cutout {safe_report_path(raw_path, out_root)} "
                    f"-o <out_dir> --bg-mode {job['bg_mode']} --grid {job['grid']} --logical-finish` "
                    "(or feed into `hd2d_art.py keyframes`)."
                )
            else:
                job_derived = ensure_within_dir(derived_dir / job["id"], out_root, label="derived dir")
                qa_path = ensure_within_dir(out_root / f"{job['id']}_qa_4x.png", out_root, label="qa sheet")
                saved = process_raw_sheet(
                    raw_png_path=str(raw_path),
                    out_dir=str(job_derived),
                    grid=job["grid"],
                    keys=job["keys"],
                    target_size=args.target_size,
                    target_span=args.target_span,
                    pixel_snap=args.pixel_snap,
                    strip_interior_white=args.strip_interior_white,
                    contact_sheet_path=str(qa_path),
                )
                print(f"Sliced {len(saved)} sprites -> {safe_report_path(job_derived, out_root)}")
                print(f"QA sheet -> {safe_report_path(qa_path, out_root)}")

    return 0


def run_process_cmd(args: argparse.Namespace) -> int:
    """仅执行本地零积分抠底、切图、去白边与双底色拼图。"""
    keys = [k.strip() for k in args.keys.split(",") if k.strip()] if args.keys else None
    saved = process_raw_sheet(
        raw_png_path=os.path.abspath(args.input),
        out_dir=os.path.abspath(args.out_dir),
        grid=args.grid,
        keys=keys,
        target_size=args.target_size,
        target_span=args.target_span,
        pixel_snap=args.pixel_snap,
        strip_interior_white=args.strip_interior_white,
        contact_sheet_path=os.path.abspath(args.contact_sheet) if args.contact_sheet else None,
    )
    for key, path in saved:
        print(f"  {key:20s} -> {path}")
    return 0


def encode_image_for_edit(src_path: str, canvas_side: int = 512, bg_mode: str = "white") -> tuple[str, str]:
    """Center input image (including transparent PNG) onto a solid square backdrop and encode PNG base64."""
    im = Image.open(src_path).convert("RGBA")
    w, h = im.size
    side = max(canvas_side, w, h)
    margin = max(16, side // 10)
    avail = side - margin * 2
    scale = max(1, avail // max(1, max(w, h))) if max(w, h) <= avail else (avail / float(max(w, h)))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.Resampling.NEAREST)
    _, bg_rgba = BG_DESCRIPTIONS[bg_mode]
    canvas = Image.new("RGBA", (side, side), bg_rgba)
    canvas.paste(resized, ((side - nw) // 2, (side - nh) // 2), resized)
    buf = io.BytesIO()
    canvas.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8"), "image/png"


def run_edit_cmd(args: argparse.Namespace) -> int:
    """Single-image localized edit via Gemini (defaults to [DRY-RUN]; requires --confirm-spend to call API)."""
    confirm_spend = bool(getattr(args, "confirm_spend", False))
    explicit_dry_run = bool(getattr(args, "dry_run", False))
    if confirm_spend and explicit_dry_run:
        print("ERR: cannot combine --dry-run with --confirm-spend.", file=sys.stderr)
        return 2
    is_dry_run = not confirm_spend

    max_calls_raw = getattr(args, "max_calls", None)
    if confirm_spend and max_calls_raw is None:
        print("ERR: --confirm-spend requires explicit --max-calls <N> (e.g. --max-calls 1).", file=sys.stderr)
        return 2
    if max_calls_raw is not None and int(max_calls_raw) <= 0:
        print(f"ERR: --max-calls must be > 0, got {max_calls_raw}.", file=sys.stderr)
        return 2

    safe_job_id = validate_safe_stem(args.job_id, label="job_id")
    src_path = os.path.abspath(args.input_image)
    if not os.path.isfile(src_path):
        print(f"ERR: input image not found: {Path(src_path).name}", file=sys.stderr)
        return 2

    bg_mode = getattr(args, "bg_mode", "white")
    prompt = args.prompt.strip()
    if not args.raw_prompt:
        prompt = f"{prompt} {build_grid_suffix('1x1', bg_mode=bg_mode)}"

    b64_data, mime_type = encode_image_for_edit(src_path, bg_mode=bg_mode)
    payload: dict[str, Any] = {
        "model": args.model,
        "input": [
            {"type": "text", "text": prompt},
            {"type": "image", "data": b64_data, "mime_type": mime_type},
        ],
        "response_format": {
            "type": "image",
            "aspect_ratio": args.aspect_ratio,
            "image_size": args.image_size,
        },
    }

    out_root = Path(args.out_dir).resolve()
    raw_dir = out_root / "raw"
    derived_dir = out_root / "derived"
    raw_path = ensure_within_dir(raw_dir / f"{safe_job_id}.png", out_root, label="raw output")
    if is_dry_run:
        print(f"[DRY-RUN] edit job={safe_job_id} raw={safe_report_path(raw_path, out_root)} (pass --confirm-spend --max-calls 1 to execute)")
        print(json.dumps(redact_payload(payload), ensure_ascii=False, indent=2))
        return 0

    api_key = resolve_api_key()
    if not api_key:
        print(
            "ERR: GEMINI_API_KEY or GOOGLE_API_KEY environment variable is not set.",
            file=sys.stderr,
        )
        return 3

    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== Editing via Gemini ({args.model}) for {safe_job_id} ===", flush=True)
    img_bytes = call_gemini_image(payload, api_key=api_key)
    with Image.open(io.BytesIO(img_bytes)) as decoded_im:
        decoded_im.save(raw_path, format="PNG")
    print(f"Saved raw -> {safe_report_path(raw_path, out_root)}", flush=True)

    if bg_mode != "white":
        print(
            f"Handoff ready -> run `hd2d_art.py cutout {safe_report_path(raw_path, out_root)} "
            f"-o <out.png> --bg-mode {bg_mode} --logical-finish`."
        )
        return 0

    saved = process_raw_sheet(
        raw_png_path=str(raw_path),
        out_dir=str(derived_dir),
        grid="1x1",
        keys=[safe_job_id],
        target_size=args.target_size,
        target_span=args.target_span,
        pixel_snap=args.pixel_snap,
        strip_interior_white=args.strip_interior_white,
        contact_sheet_path=None,
    )
    after_path = saved[0][1]
    before_im = Image.open(src_path).convert("RGBA")
    after_im = Image.open(after_path).convert("RGBA")
    compare_path = ensure_within_dir(out_root / f"{safe_job_id}_before_after_4x.png", out_root, label="compare sheet")
    build_dual_bg_contact_sheet([("before", before_im), ("after", after_im)], str(compare_path))
    print(f"Edited sprite -> {safe_report_path(after_path, out_root)}")
    print(f"Before/After QA -> {safe_report_path(compare_path, out_root)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Studio (Gemini) 2D/2.5D 美术批产与本地后处理工具")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate", help="调用 Gemini 生图模型并自动本地抠底切图")
    p_gen.add_argument("--preset", choices=["manifest", "foliage", "custom"], default="custom")
    p_gen.add_argument("--manifest", type=str, help="JSON file of batch 2x2 sheet definitions (for --preset manifest)")
    p_gen.add_argument("--batch", type=int, help="Optional batch filter when using --manifest")
    p_gen.add_argument("--sheet-id", type=str, help="仅生成指定 sheet_id（如 sheet_01_armor_4slots）")
    p_gen.add_argument("--job-id", type=str, default="sheet_01", help="输出文件名前缀")
    p_gen.add_argument("--prompt", type=str, help="生图提示词")
    p_gen.add_argument("--ref", action="append", default=[], help="参考图路径（可多次传入以克隆画风）")
    p_gen.add_argument("--model", choices=SUPPORTED_MODELS, default="gemini-nano-banana-3")
    p_gen.add_argument("--aspect-ratio", default="1:1")
    p_gen.add_argument("--image-size", choices=SUPPORTED_IMAGE_SIZES, default="1K")
    p_gen.add_argument("--bg-mode", choices=SUPPORTED_BG_MODES, default="white", help="Backdrop mode: white (icons/foliage), chroma_green (#00B140), or twilight_purple (#6A359C)")
    p_gen.add_argument("--grid", choices=SUPPORTED_GRIDS, default="2x2")
    p_gen.add_argument("--keys", type=str, default="", help="2x2 四象限命名（tl,tr,bl,br 逗号分隔）")
    p_gen.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p_gen.add_argument("--target-size", type=int, default=64, help="输出画布边长，0 表示紧致裁切原尺寸")
    p_gen.add_argument("--target-span", type=int, default=56, help="主体在画布内的最大跨度")
    p_gen.add_argument("--pixel-snap", type=int, default=0, help="像素网格预对齐分辨率（0 表示关闭）")
    p_gen.add_argument("--strip-interior-white", action="store_true", help="同时清除闭合镂空内部的纯白底")
    p_gen.add_argument("--no-process", action="store_true", help="仅保存原图，不执行本地切图")
    p_gen.add_argument("--raw-prompt", action="store_true", help="直接使用原始提示词，不自动追加纯白平底或四宫格后缀")
    p_gen.add_argument("--dry-run", action="store_true", help="Explicit preview-only mode (default unless --confirm-spend is set)")
    p_gen.add_argument("--confirm-spend", action="store_true", help="Required flag to authorize live billed Gemini API calls")
    p_gen.add_argument("--max-calls", type=int, default=None, help="Required hard cap on API calls when --confirm-spend is set")

    p_edit = sub.add_parser("edit", help="对既有单张图做改色/局部精修并生成修改前后对比图")
    p_edit.add_argument("--input-image", required=True, help="待修改的本地图片路径")
    p_edit.add_argument("--prompt", required=True, help="局部修改或改色指令")
    p_edit.add_argument("--job-id", type=str, default="edited_item")
    p_edit.add_argument("--model", choices=SUPPORTED_MODELS, default="gemini-nano-banana-3")
    p_edit.add_argument("--aspect-ratio", default="1:1")
    p_edit.add_argument("--image-size", choices=SUPPORTED_IMAGE_SIZES, default="1K")
    p_edit.add_argument("--bg-mode", choices=SUPPORTED_BG_MODES, default="white", help="Backdrop mode: white, chroma_green (#00B140), or twilight_purple (#6A359C)")
    p_edit.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p_edit.add_argument("--target-size", type=int, default=64)
    p_edit.add_argument("--target-span", type=int, default=56)
    p_edit.add_argument("--pixel-snap", type=int, default=64)
    p_edit.add_argument("--strip-interior-white", action="store_true")
    p_edit.add_argument("--raw-prompt", action="store_true", help="不自动追加纯白平底单格后缀")
    p_edit.add_argument("--dry-run", action="store_true", help="Explicit preview-only mode (default unless --confirm-spend is set)")
    p_edit.add_argument("--confirm-spend", action="store_true", help="Required flag to authorize live billed Gemini API call")
    p_edit.add_argument("--max-calls", type=int, default=None, help="Required hard cap on API calls when --confirm-spend is set")

    p_proc = sub.add_parser("process", help="零积分本地抠底、四宫格切分与去白边质检")
    p_proc.add_argument("--input", required=True, help="待处理的原始 PNG 路径")
    p_proc.add_argument("--out-dir", required=True, help="派生图输出目录")
    p_proc.add_argument("--grid", choices=["2x2", "1x1"], default="2x2")
    p_proc.add_argument("--keys", type=str, default="", help="输出文件名列表（逗号分隔）")
    p_proc.add_argument("--target-size", type=int, default=64)
    p_proc.add_argument("--target-span", type=int, default=56)
    p_proc.add_argument("--pixel-snap", type=int, default=0)
    p_proc.add_argument("--strip-interior-white", action="store_true")
    p_proc.add_argument("--contact-sheet", default=os.path.join(DEFAULT_QA_DIR, "qa_contact_4x.png"))

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "generate":
            return run_generate_cmd(args)
        if args.command == "edit":
            return run_edit_cmd(args)
        return run_process_cmd(args)
    except RuntimeError as exc:
        print(f"ERR: {redact_secrets(str(exc), max_len=200)}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
