#!/usr/bin/env python3
"""White-background floodfill cutout & edge-defringe utility for HD-2D static sprites, props, and foliage.

Designed for isolated RGB JPEG/PNG assets on uniform white (#FFFFFF) backgrounds:
1. Corner/border flood-fill marks exterior background while protecting enclosed interior whites.
2. Boundary pixels adjacent to transparent exterior undergo white-halo decontamination
   (alpha estimation + white un-premultiplication / interior-neighbor ink blending) so wispy
   silhouettes (thatch eaves, foliage) stay clean against dark scenes.
3. Optional grid splitting and bottom-anchored canvas output.
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
from PIL import Image

if __package__:
    from .thresholds import MAX_CHROMA, WHITE_MIN
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from thresholds import MAX_CHROMA, WHITE_MIN


def flood_exterior_mask(
    rgb: np.ndarray,
    white_min: int = WHITE_MIN,
    max_chroma: int = MAX_CHROMA,
) -> np.ndarray:
    """Return boolean mask of exterior white-ish pixels reachable from image borders."""
    h, w, _ = rgb.shape
    c_min = np.min(rgb, axis=2)
    c_max = np.max(rgb, axis=2)
    is_white_bg = (c_min >= white_min) & ((c_max - c_min) <= max_chroma)

    visited = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    for x in range(w):
        for y in (0, h - 1):
            if is_white_bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if is_white_bg[y, x] and not visited[y, x]:
                visited[y, x] = True
                queue.append((y, x))

    while queue:
        cy, cx = queue.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_white_bg[ny, nx]:
                visited[ny, nx] = True
                queue.append((ny, nx))
    return visited


def _adjacent_mask(mask: np.ndarray) -> np.ndarray:
    pad = np.pad(mask, 1, constant_values=True)
    return (
        pad[:-2, 1:-1]
        | pad[2:, 1:-1]
        | pad[1:-1, :-2]
        | pad[1:-1, 2:]
        | pad[:-2, :-2]
        | pad[:-2, 2:]
        | pad[2:, :-2]
        | pad[2:, 2:]
    )


def defringe_white_halo(
    rgba: np.ndarray,
    ring_passes: int = 2,
    bright_cutoff: int = 188,
    chroma_cutoff: int = 34,
    drop_alpha_below: int = 96,
) -> np.ndarray:
    """Clean white/grey JPEG anti-aliased fringe along exterior alpha edges without eating dark ink."""
    out = rgba.copy()
    h, w, _ = out.shape

    for _ in range(ring_passes):
        alpha = out[:, :, 3]
        fg = alpha > 0
        bg = ~fg
        edge = fg & _adjacent_mask(bg)
        ys, xs = np.where(edge)
        if len(ys) == 0:
            break

        rgb = out[:, :, :3].astype(np.float32)
        for y, x in zip(ys, xs):
            r, g, b = rgb[y, x]
            c_min = min(r, g, b)
            c_max = max(r, g, b)
            chroma = c_max - c_min
            luma = 0.299 * r + 0.587 * g + 0.114 * b

            if luma < bright_cutoff or chroma > chroma_cutoff:
                continue

            y0, y1 = max(0, y - 1), min(h, y + 2)
            x0, x1 = max(0, x - 1), min(w, x + 2)
            patch_a = alpha[y0:y1, x0:x1]
            patch_rgb = rgb[y0:y1, x0:x1]
            patch_luma = (
                0.299 * patch_rgb[:, :, 0]
                + 0.587 * patch_rgb[:, :, 1]
                + 0.114 * patch_rgb[:, :, 2]
            )
            solid_mask = (patch_a >= 200) & (patch_luma < luma - 18.0)

            if not np.any(solid_mask):
                out[y, x, 3] = 0
                continue

            fg_est = np.mean(patch_rgb[solid_mask], axis=0)
            fg_luma = float(0.299 * fg_est[0] + 0.587 * fg_est[1] + 0.114 * fg_est[2])
            denom = max(20.0, 255.0 - fg_luma)
            est_a = np.clip((255.0 - luma) / denom, 0.0, 1.0)
            new_a = int(round(est_a * 255.0))

            if new_a < drop_alpha_below:
                out[y, x, 3] = 0
                continue

            a_f = new_a / 255.0
            unpremul = np.clip((rgb[y, x] - (1.0 - a_f) * 255.0) / max(a_f, 0.12), 0.0, 255.0)
            cleaned = np.clip(0.5 * unpremul + 0.5 * fg_est, 0.0, 255.0)
            out[y, x, :3] = cleaned.astype(np.uint8)
            out[y, x, 3] = new_a

    # Remove tiny disconnected opaque dust islands (<= 5 pixels) outside main body
    alpha = out[:, :, 3]
    fg = alpha > 0
    seen = np.zeros((h, w), dtype=bool)
    for y in range(h):
        for x in range(w):
            if fg[y, x] and not seen[y, x]:
                comp = []
                q = deque([(y, x)])
                seen[y, x] = True
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            q.append((ny, nx))
                if len(comp) <= 5:
                    for py, px in comp:
                        out[py, px, 3] = 0

    return out


def measure_edge_halo(img: Image.Image) -> dict[str, float]:
    """Count remaining opaque bright edge pixels bordering transparency."""
    arr = np.array(img.convert("RGBA"))
    alpha = arr[:, :, 3]
    rgb = arr[:, :, :3]
    fg = alpha > 0
    pad = np.pad(fg, 1, constant_values=False)
    edge = fg & (~pad[:-2, 1:-1] | ~pad[2:, 1:-1] | ~pad[1:-1, :-2] | ~pad[1:-1, 2:])
    edge_count = int(np.sum(edge))
    if edge_count == 0:
        return {"edge_pixels": 0, "bright_edge_pixels": 0, "bright_edge_pct": 0.0}
    edge_rgb = rgb[edge]
    bright = int(np.sum(np.all(edge_rgb >= 200, axis=1)))
    return {
        "edge_pixels": edge_count,
        "bright_edge_pixels": bright,
        "bright_edge_pct": round(100.0 * bright / edge_count, 2),
    }


def clean_cutout(
    img: Image.Image,
    white_min: int = WHITE_MIN,
    max_chroma: int = MAX_CHROMA,
    ring_passes: int = 1,
    drop_alpha_below: int = 96,
    clear_enclosed_whites: bool = False,
    enclosed_white_min: int = WHITE_MIN,
    enclosed_max_chroma: int = MAX_CHROMA,
    trim: bool = True,
    pad: int = 2,
) -> Image.Image:
    """Extract crisp transparent RGBA cutout from an isolated white-background image."""
    rgba = np.array(img.convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3]
    bg_mask = flood_exterior_mask(rgb, white_min=white_min, max_chroma=max_chroma)
    if clear_enclosed_whites:
        c_min = np.min(rgb, axis=2)
        c_max = np.max(rgb, axis=2)
        enclosed = (c_min >= enclosed_white_min) & ((c_max - c_min) <= enclosed_max_chroma)
        bg_mask = bg_mask | enclosed
    rgba[bg_mask, 3] = 0
    cleaned = defringe_white_halo(
        rgba,
        ring_passes=ring_passes,
        drop_alpha_below=drop_alpha_below,
    )
    out = Image.fromarray(cleaned, mode="RGBA")
    if not trim:
        return out
    bbox = out.getbbox()
    if bbox is None:
        return out
    w, h = out.size
    x0 = max(0, bbox[0] - pad)
    y0 = max(0, bbox[1] - pad)
    x1 = min(w, bbox[2] + pad)
    y1 = min(h, bbox[3] + pad)
    return out.crop((x0, y0, x1, y1))


def resize_bottom_anchored(
    img: Image.Image,
    canvas_size: tuple[int, int],
    pixel_art: bool = False,
) -> Image.Image:
    """Fit cutout proportionally into canvas_size, anchored flush at bottom-center."""
    bbox = img.getbbox()
    if bbox is not None:
        img = img.crop(bbox)
    cw, ch = img.size
    tw, th = canvas_size
    scale = min(tw / max(1, cw), th / max(1, ch))
    nw = max(1, round(cw * scale))
    nh = max(1, round(ch * scale))
    resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    resized = img.resize((nw, nh), resample)
    if not pixel_art:
        arr = np.array(resized)
        a = arr[:, :, 3]
        a[a < 110] = 0
        arr[:, :, 3] = a
        resized = Image.fromarray(arr, mode="RGBA")
    canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
    canvas.paste(resized, ((tw - nw) // 2, th - nh))
    return canvas


def split_grid(img: Image.Image, cols: int, rows: int) -> list[Image.Image]:
    """Split a regular WxH grid image into row-major sub-images."""
    w, h = img.size
    cw, ch = w // cols, h // rows
    cells = []
    for r in range(rows):
        for c in range(cols):
            cells.append(img.crop((c * cw, r * ch, (c + 1) * cw, (r + 1) * ch)))
    return cells


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean white background & halo from HD-2D sprites/foliage/props.")
    parser.add_argument("input", type=Path, help="Input image (.jpg / .png)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output PNG path (or prefix when --grid is used)")
    parser.add_argument("--grid", default="", help="Optional grid split e.g. 2x2")
    parser.add_argument("--target-size", default="", help="Optional target canvas e.g. 192x160")
    parser.add_argument("--white-min", type=int, default=WHITE_MIN)
    parser.add_argument("--ring-passes", type=int, default=1)
    parser.add_argument("--drop-alpha-below", type=int, default=96)
    parser.add_argument("--clear-enclosed-whites", action="store_true", help="Also clear enclosed pure-white gaps (for trees/foliage/hollow props)")
    parser.add_argument("--pixel-art", action="store_true", help="Use nearest-neighbor when resizing to --target-size")
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    src = Image.open(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    target = None
    if args.target_size:
        tw_s, th_s = args.target_size.lower().split("x")
        target = (int(tw_s), int(th_s))

    if args.grid:
        cols_s, rows_s = args.grid.lower().split("x")
        cells = split_grid(src, int(cols_s), int(rows_s))
        stem = args.output.with_suffix("")
        for idx, cell in enumerate(cells):
            cleaned = clean_cutout(
                cell,
                white_min=args.white_min,
                ring_passes=args.ring_passes,
                drop_alpha_below=args.drop_alpha_below,
                clear_enclosed_whites=args.clear_enclosed_whites,
            )
            if target is not None:
                cleaned = resize_bottom_anchored(cleaned, target, pixel_art=args.pixel_art)
            out_path = Path(f"{stem}_{idx}.png")
            cleaned.save(out_path, format="PNG")
            stats = measure_edge_halo(cleaned)
            print(f"[{idx}] {out_path} size={cleaned.size} edge={stats}")
    else:
        cleaned = clean_cutout(
            src,
            white_min=args.white_min,
            ring_passes=args.ring_passes,
            drop_alpha_below=args.drop_alpha_below,
            clear_enclosed_whites=args.clear_enclosed_whites,
        )
        if target is not None:
            cleaned = resize_bottom_anchored(cleaned, target, pixel_art=args.pixel_art)
        cleaned.save(args.output, format="PNG")
        stats = measure_edge_halo(cleaned)
        print(f"{args.output} size={cleaned.size} edge={stats}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
