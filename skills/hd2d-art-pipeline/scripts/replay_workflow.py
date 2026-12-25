#!/usr/bin/env python3
"""Offline-only SHA-256 checkpoint replay and single-cell sprite sheet patch engine.

Resumes deterministic 2K -> cutout -> logical B2 -> inverse translate -> OKLab color lock ->
V2 volumetric normal baking from locally cached, SHA-256-verified raw sheets with zero cloud calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
from PIL import Image

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from bake_normals_v2 import bake_character_normal_v2
from core.oklab_color_lock import lock_frames
from core.sanitize import ensure_within_dir, safe_report_path
from core.sprite_sheets import BG_PRESETS, cutout_multi_bg, finish_logical_cell, save_true_lossless_png

CANONICAL_DIRECTIONS = ("S", "SW", "W", "NW", "N", "NE", "E", "SE")
VALID_TASK_KINDS = ("static_sheet", "single_patch", "reuse_replay")
REQUIRED_FIELDS = (
    "schema_version",
    "task_kind",
    "source",
    "source_sha256",
    "action",
    "bg_mode",
    "grid",
    "cells",
    "boot_y",
    "cell_size",
    "protections",
    "normal_policy",
    "output",
    "input",
    "input_sha256",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _resolve_manifest_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p.resolve()
    return (base_dir / p).resolve()


def save_manifest_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate_manifest(task: dict[str, Any], base_dir: Path) -> None:
    """Validate manifest schema, framing contract, and immutable SHA-256 input digests."""
    for key in REQUIRED_FIELDS:
        if key not in task or task[key] is None or task[key] == "":
            raise ValueError(f"Incomplete replay manifest: missing {key!r}")
    if task["schema_version"] != 1 or task["task_kind"] not in VALID_TASK_KINDS:
        raise ValueError(f"Unsupported replay manifest schema/task_kind: {task.get('task_kind')!r}")
    if task["bg_mode"] not in BG_PRESETS or task["normal_policy"] != "v2":
        raise ValueError("Unsupported background mode or normal_policy (must be 'v2')")
    protections = task["protections"]
    if not isinstance(protections, dict) or not {"face_box", "weapon", "shoes"} <= protections.keys():
        raise ValueError("Missing required protection regions (face_box, weapon, shoes)")

    offline_demo = task.get("offline_demo") is True
    if not offline_demo and (task["cell_size"], task["boot_y"], task.get("ppm")) != ([192, 192], 180, 135.16):
        raise ValueError("Production replay requires tier_128 framing ([192, 192], boot_y=180, ppm=135.16)")

    grid = task["grid"]
    cells = task["cells"]
    if (
        not isinstance(cells, list)
        or not cells
        or not isinstance(grid, list)
        or len(grid) != 2
        or any(type(n) is not int or n < 1 for n in grid)
    ):
        raise ValueError("Invalid grid or cells specification")

    calls = task.get("calls", 0)
    if type(calls) is not int or calls < 0:
        raise ValueError("Invalid calls budget field")

    total_slots = grid[0] * grid[1]
    for cell in cells:
        if (
            not cell.get("direction")
            or type(cell.get("frame")) is not int
            or cell["frame"] < 0
            or type(cell.get("duration_ms")) is not int
            or cell["duration_ms"] <= 0
            or not isinstance(cell.get("inverse"), list)
            or len(cell["inverse"]) != 2
            or not all(type(x) is int for x in cell["inverse"])
        ):
            raise ValueError("Invalid cell timing or inverse translation offset")
        if type(cell.get("index")) is not int or not 0 <= cell["index"] < total_slots:
            raise ValueError(f"Invalid cell index {cell.get('index')!r} for grid {grid}")

    for ref_raw, expected_sha in (task.get("references") or {}).items():
        ref_path = _resolve_manifest_path(ref_raw, base_dir)
        if not ref_path.is_file() or sha256_file(ref_path) != expected_sha:
            raise ValueError(f"Reference SHA-256 mismatch: {ref_path.name}")

    for field in ("source", "input"):
        fp = _resolve_manifest_path(str(task[field]), base_dir)
        if not fp.is_file() or sha256_file(fp) != task[f"{field}_sha256"]:
            raise ValueError(f"{field} SHA-256 mismatch: {fp.name}")

    if not offline_demo:
        idle_raw = task.get("idle_sheet")
        if not idle_raw:
            raise ValueError("Production replay requires frozen idle_sheet and idle_sha256")
        idle_path = _resolve_manifest_path(str(idle_raw), base_dir)
        if not idle_path.is_file() or sha256_file(idle_path) != task.get("idle_sha256") or idle_path.name != "idle.png":
            raise ValueError("Production replay requires a frozen idle.png matching idle_sha256")


def extract_idle_master(idle_path: Path, direction: str) -> np.ndarray:
    """Extract canonical neutral standing column (col 3) from a 4x8 tier_128 idle.png."""
    with Image.open(idle_path) as im:
        if im.size != (768, 1536) or direction not in CANONICAL_DIRECTIONS:
            raise ValueError("Expected 768x1536 tier_128 idle.png and canonical direction")
        y0 = CANONICAL_DIRECTIONS.index(direction) * 192
        master = np.array(im.crop((576, y0, 768, y0 + 192)).convert("RGBA"), dtype=np.uint8)
    if not (master[..., 3] >= 128).any():
        raise ValueError(f"Empty {direction} idle neutral column")
    return master


def translate_cell(src: np.ndarray, size: Sequence[int], offset: Sequence[int]) -> np.ndarray:
    """Paste an RGBA sprite onto a transparent canvas at integer (dx, dy), forbidding any clipping."""
    canvas = Image.new("RGBA", (int(size[0]), int(size[1])), (0, 0, 0, 0))
    canvas.paste(Image.fromarray(src, mode="RGBA"), (int(offset[0]), int(offset[1])))
    result = np.array(canvas, dtype=np.uint8)
    if int(np.count_nonzero(result[..., 3])) != int(np.count_nonzero(src[..., 3])):
        raise ValueError("Foreground clipped during inverse offset translation")
    return result


def patch_single_cell(sheet: np.ndarray, replacement: np.ndarray, index: int, cols: int) -> np.ndarray:
    """Replace one cell in a sprite sheet and assert byte-for-byte SHA-256 identity on all other cells."""
    h, w = replacement.shape[:2]
    if sheet.shape[1] != cols * w or sheet.shape[0] % h != 0 or not 0 <= index < cols * (sheet.shape[0] // h):
        raise ValueError("Misaligned single-cell patch geometry")
    out = sheet.copy()
    r, c = divmod(index, cols)
    out[r * h : (r + 1) * h, c * w : (c + 1) * w] = replacement
    for y in range(0, out.shape[0], h):
        for x in range(0, out.shape[1], w):
            if (y // h, x // w) != (r, c):
                if digest_array(sheet[y : y + h, x : x + w]) != digest_array(out[y : y + h, x : x + w]):
                    raise AssertionError("Unrelated frame changed during single_patch")
    return out


def compute_manifest_signature(task: dict[str, Any]) -> str:
    payload = {k: v for k, v in task.items() if k != "receipt"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def replay_manifest(
    manifest_path: Path,
    *,
    face_box: Sequence[int] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute deterministic offline replay (or verify existing checkpoint receipt) with zero cloud calls."""
    manifest_path = manifest_path.resolve()
    base_dir = manifest_path.parent
    task = json.loads(manifest_path.read_text(encoding="utf-8"))

    if face_box is not None:
        if "receipt" in task:
            raise ValueError("Cannot edit face_box on a frozen manifest that already contains a receipt")
        task.setdefault("protections", {})["face_box"] = [int(v) for v in face_box]
        if not dry_run:
            save_manifest_atomic(manifest_path, task)

    validate_manifest(task, base_dir)
    signature = compute_manifest_signature(task)
    output_dir = _resolve_manifest_path(str(task["output"]), base_dir)
    ensure_within_dir(output_dir, base_dir, label="replay output")

    bg_mode = str(task["bg_mode"])
    cols, rows = int(task["grid"][0]), int(task["grid"][1])
    raw_path = _resolve_manifest_path(str(task["input"]), base_dir)

    if task["task_kind"] == "single_patch":
        base_raw = task.get("base")
        if len(task["cells"]) != 1 or not base_raw:
            raise ValueError("single_patch requires exactly one cell and an immutable base sheet")
        base_path = _resolve_manifest_path(str(base_raw), base_dir)
        if not base_path.is_file() or sha256_file(base_path) != task.get("base_sha256"):
            raise ValueError("single_patch base sheet missing or SHA-256 mismatch")
        with Image.open(base_path) as base_im:
            cw, ch = int(task["cell_size"][0]), int(task["cell_size"][1])
            target, base_cols = task.get("target"), task.get("base_cols")
            if (
                any(type(n) is not int for n in (cw, ch, base_cols, target))
                or min(cw, ch, base_cols) <= 0
                or base_im.width != cw * base_cols
                or base_im.height % ch != 0
                or not 0 <= target < base_cols * (base_im.height // ch)
            ):
                raise ValueError("Misaligned single_patch base dimensions or target index")

    if "receipt" in task:
        receipt = task["receipt"]
        if (
            receipt.get("signature") != signature
            or set((receipt.get("files") or {}).keys()) != {"frames.png", "normal.png"}
            or any(
                not (output_dir / fname).is_file() or sha256_file(output_dir / fname) != expected_sha
                for fname, expected_sha in receipt["files"].items()
            )
        ):
            raise ValueError("Resume integrity failure: manifest or output artifacts changed after receipt")
        return receipt

    if dry_run:
        return {
            "dry_run": True,
            "signature": signature,
            "task_kind": task["task_kind"],
            "action": task["action"],
            "bg_mode": bg_mode,
            "cells": len(task["cells"]),
            "output": safe_report_path(output_dir, base_dir),
            "actual_calls": 0,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(raw_path) as raw_im:
        raw_arr = np.array(raw_im.convert("RGBA"), dtype=np.uint8)
    if raw_arr.shape[0] % rows != 0 or raw_arr.shape[1] % cols != 0:
        raise ValueError(f"Input image {raw_arr.shape[1]}x{raw_arr.shape[0]} is not evenly divisible by {cols}x{rows}")
    grid_cells = [
        cell
        for row_strip in np.split(raw_arr, rows, axis=0)
        for cell in np.split(row_strip, cols, axis=1)
    ]

    logical_size = tuple(int(v) for v in task.get("logical_size", task["cell_size"]))
    despill = 0.0 if bg_mode == "twilight_purple" else 0.85
    frames: list[np.ndarray] = []
    alpha_removed: list[int] = []
    for cell_spec in task["cells"]:
        z = grid_cells[int(cell_spec["index"])]
        removed_px = 0
        if not task.get("precut"):
            cut = cutout_multi_bg(z, bg_mode=bg_mode, despill=despill)
            logical_im = Image.fromarray(cut, mode="RGBA").resize(logical_size, Image.Resampling.NEAREST)
            z, removed_px = finish_logical_cell(np.array(logical_im, dtype=np.uint8), bg_mode)
        frames.append(translate_cell(z, task["cell_size"], cell_spec["inverse"]))
        alpha_removed.append(int(removed_px))

    face_box_val = task["protections"]["face_box"]
    if task.get("offline_demo") is True:
        strength = 0.6 if task.get("oklab", True) else 0.0
        frames, stats = lock_frames(frames, face_box=face_box_val, strength=strength)
    else:
        idle_path = _resolve_manifest_path(str(task["idle_sheet"]), base_dir)
        stats = []
        for idx, cell_spec in enumerate(task["cells"]):
            master = extract_idle_master(idle_path, str(cell_spec["direction"]))
            locked, report = lock_frames([frames[idx]], master=master, face_box=face_box_val)
            frames[idx] = locked[0]
            stats.extend(report)

    if task.get("offline_demo") is not True:
        airborne_run = bool(task.get("airborne_run", False))
        foot_ys: list[int] = []
        for z in frames:
            ys, xs = np.where(z[..., 3] >= 128)
            if ys.size == 0:
                raise ValueError("Empty foreground frame during production replay")
            y_bot = int(ys.max())
            foot_ys.append(y_bot)
            if airborne_run:
                if not (152 <= y_bot <= 180):
                    raise ValueError(f"Invalid airborne run foot_y={y_bot} (expected 152..180)")
            elif y_bot != 180:
                raise ValueError(f"Invalid production boot anchor y={y_bot} != 180")
            if task["task_kind"] == "static_sheet" and int(np.ptp(xs)) >= 176:
                raise ValueError("Static sheet frame exceeds horizontal safety span (176px)")
        if airborne_run and max(foot_ys) != 180:
            raise ValueError(f"Airborne run row must contain at least one grounded frame at y=180 (got max={max(foot_ys)})")

    out_cols = cols
    if task["task_kind"] == "single_patch":
        base_path = _resolve_manifest_path(str(task["base"]), base_dir)
        base_arr = np.array(Image.open(base_path).convert("RGBA"), dtype=np.uint8)
        patched = patch_single_cell(base_arr, frames[0], int(task["target"]), int(task["base_cols"]))
        cw, ch = int(task["cell_size"][0]), int(task["cell_size"][1])
        frames = [
            patched[y : y + ch, x : x + cw]
            for y in range(0, patched.shape[0], ch)
            for x in range(0, patched.shape[1], cw)
        ]
        out_cols = int(task["base_cols"])

    if len(frames) < out_cols:
        out_cols = len(frames)
    if len(frames) % out_cols != 0:
        raise ValueError("Incomplete output row in replayed sprite sheet")

    normals = [bake_character_normal_v2(z) for z in frames]
    files_sha: dict[str, str] = {}
    for fname, cell_list in (("frames.png", frames), ("normal.png", normals)):
        sheet_arr = np.vstack([np.hstack(cell_list[i : i + out_cols]) for i in range(0, len(cell_list), out_cols)])
        out_file = ensure_within_dir(output_dir / fname, output_dir, label="replay sheet")
        save_true_lossless_png(sheet_arr, out_file)
        files_sha[fname] = sha256_file(out_file)

    receipt: dict[str, Any] = {
        "signature": signature,
        "output": safe_report_path(output_dir, base_dir),
        "files": files_sha,
        "green_alpha_removed": alpha_removed,
        "stats": stats,
        "frames": [digest_array(z) for z in frames],
        "actual_calls": 0,
    }
    task["receipt"] = receipt
    save_manifest_atomic(manifest_path, task)
    print(
        f"REPLAY_OK action={task['action']} kind={task['task_kind']} frames={len(frames)} "
        f"alpha_removed={sum(alpha_removed)} face_changed={sum(r['face_changed_px'] for r in stats)} "
        f"out={receipt['output']}"
    )
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline SHA-256 checkpoint replay and single-cell patch engine (zero cloud calls)."
    )
    parser.add_argument("manifest", type=Path, help="Path to replay manifest JSON")
    parser.add_argument(
        "--face-box",
        nargs=4,
        type=int,
        metavar=("X0", "Y0", "X1", "Y1"),
        help="Optional face protection rectangle override (rejected if manifest already has a receipt)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest SHA-256s without writing outputs")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        res = replay_manifest(args.manifest, face_box=args.face_box, dry_run=args.dry_run)
        if args.dry_run:
            print(json.dumps(res, ensure_ascii=False, indent=2))
    except (ValueError, AssertionError, FileNotFoundError) as exc:
        print(f"REPLAY_ERR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
