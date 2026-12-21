#!/usr/bin/env python3
"""Offline 2K static keyframe pipeline: split, cutout, B2 despill, OKLab lock, freeze standard/final & audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import sys

import cv2
import numpy as np
from PIL import Image

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import qa_inspector as qa
from core.oklab_color_lock import lock_frames, protection
from core.sanitize import safe_report_path
from core.sprite_sheets import (
    cutout_multi_bg,
    finish_logical_cell,
    purple_spill,
    save_true_lossless_png,
    split_grid_sheet,
)

GRIDS = ("1x1", "2x1", "2x2", "4x2", "4x4", "4x5")
BACKGROUNDS = {
    "white": "white",
    "green": "chroma_green",
    "chroma_green": "chroma_green",
    "twilight_purple": "twilight_purple",
}
DEFRINGE = dict(white_defringe_min=242, white_defringe_chroma=10)


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_job(args):
    if args.job:
        job = qa._json(args.job)
        base = args.job.resolve().parent
        qa._require(isinstance(job, dict), "job must be a JSON object")
        if args.out_dir:
            job["out_dir"] = args.out_dir.resolve()
    else:
        base = Path.cwd()
        job = vars(args).copy()
        if args.cells_json:
            job["cells"] = qa._json(args.cells_json)
        else:
            qa._require(args.grid == "1x1", "multi-cell grid requires --cells-json or --job")
            job["cells"] = [
                dict(
                    cell_index=0,
                    id=args.id,
                    direction=args.direction,
                    frame_kind=args.frame_kind,
                    reference_frame=args.reference_frame,
                    shift_x=args.shift_x,
                )
            ]
    for key in ("input", "idle_sheet", "out_dir"):
        qa._require(job.get(key), f"missing {key}")
        job[key] = (base / job[key]).resolve()
    for key, default in (("min_height", 124), ("max_height", 130), ("target_height", 128), ("col", 0)):
        job.setdefault(key, default)
        qa._require(type(job[key]) is int, f"invalid {key}")
    qa._require(
        0 < job["min_height"] <= job["max_height"] <= 181 and job["target_height"] > 0 and job["col"] >= 0,
        "invalid height range or column",
    )
    for key, required in dict(cell_w=192, cell_h=192, boot_y=180, pixels_per_meter=135.16).items():
        qa._require(job.get(key, required) == required, f"tier_128 requires {key}={required}")
    profile_in = job.get("garment_profile") or job.get("robe_profile") or "cool_garment"
    profile_map = {"cool_robe": "cool_garment", "non_cool_robe": "colored_garment"}
    profile_norm = profile_map.get(profile_in, profile_in)
    qa._require(profile_norm in ("cool_garment", "colored_garment"), "invalid garment_profile")
    if args.garment_profile != "cool_garment":
        profile_norm = profile_map.get(args.garment_profile, args.garment_profile)
    job["garment_profile"] = profile_norm
    job["strict_warm"] = args.strict_warm or job.get("strict_warm", False)
    job["run_audit"] = args.run_audit or job.get("run_audit", False)
    qa._require(job["grid"] in GRIDS and job["bg_mode"] in BACKGROUNDS, "invalid grid or background")
    cols, rows = map(int, job["grid"].split("x"))
    qa._require(isinstance(job["cells"], list) and job["cells"], "empty cells")
    names, indices = set(), set()
    for row in job["cells"]:
        name, i = row["id"], row["cell_index"]
        qa._require(
            isinstance(name, str)
            and re.fullmatch(r"[\w-]+", name)
            and name.casefold() not in names | {"audit"}
            and not PureWindowsPath(name).is_reserved(),
            "unsafe or duplicate frame id",
        )
        names.add(name.casefold())
        qa._require(type(i) is int and 0 <= i < cols * rows and i not in indices, "invalid cell_index")
        indices.add(i)
        qa._require(
            row["direction"] in qa.TIER128_DIRECTIONS and row["frame_kind"] in qa.FRAME_KINDS,
            "invalid direction or frame_kind",
        )
        if row.get("reference_frame"):
            row["reference_frame"] = (base / row["reference_frame"]).resolve()
            qa._require(row["reference_frame"].is_file(), "missing reference_frame")
            qa._require(not row.get("reference_id"), "ambiguous reference")
    by_id = {r["id"]: r for r in job["cells"]}
    for row in job["cells"]:
        ref = row.get("reference_id")
        if ref:
            qa._require(
                ref in by_id
                and by_id[ref]["frame_kind"] == "startup"
                and by_id[ref]["direction"] == row["direction"]
                and ref != row["id"],
                "reference_id must identify a same-direction startup",
            )
        if row["frame_kind"] == "hit3":
            qa._require(ref or row.get("reference_frame"), "hit3 requires reference_frame or reference_id")

    out = job["out_dir"]
    inputs = [job["input"], job["idle_sheet"], args.job, args.cells_json]
    inputs.extend(row.get("reference_frame") for row in job["cells"])
    files = [Path(p).resolve(strict=True) for p in inputs if p]
    outputs = [out / s for s in ("preview_report.json", "delivery_manifest.json", "trust_digests.json")]
    for row in job["cells"]:
        folder = out / row["id"]
        qa._require(folder.resolve() == folder, "redirected frame directory")
        outputs.extend(folder / s for s in ("standard.png", "final.png", "provenance.json", "white.json", "review.png"))
    if job["run_audit"]:
        audit = out / "audit"
        outputs.append(audit / "report.json")
        for i in range(len(job["cells"])):
            outputs.extend(audit / f"{i:04d}" / s for s in ("review.png", "delta.png"))
    for path in outputs:
        qa._require(
            path.resolve() == path
            and path not in files
            and not (path.exists() and any(path.samefile(src) for src in files)),
            f"unsafe output: {path}",
        )
    return job


def _clean_white_edge(a: np.ndarray):
    """Remove isolated white edge specks (alpha only, never recolor or touch head)."""
    head = qa._anatomy(a)[0]
    rgb, alpha = a[:, :, :3], a[:, :, 3]
    white = (alpha > 0) & (rgb.min(axis=2) >= 240) & (np.ptp(rgb, axis=2) <= 12)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(white.astype(np.uint8), connectivity=8)
    air = (alpha == 0).astype(np.uint8)
    cv2.floodFill(air, None, (0, 0), 2, flags=4)
    rim = cv2.dilate((air == 2).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    dark = (alpha >= 128) & (rgb.max(axis=2) <= 95)
    bright = (alpha >= 128) & (rgb.astype(np.int32) @ [299, 587, 114] >= 180000)
    removed = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 4 or stats[i, cv2.CC_STAT_TOP] < head[3]:
            continue
        ys, xs = np.where(labels == i)
        if rim[ys, xs].all():
            alpha[ys, xs] = 0
        else:
            colors = rgb[ys, xs]
            if colors.min() < 242 or np.ptp(colors, axis=1).max() > 10:
                continue
            block = labels == i
            ring = (cv2.dilate(block.astype(np.uint8), None) > 0) & ~block
            if not dark[ring].any() or dark[ring].mean() < 0.70 or bright[ring].any():
                continue
            holes = qa._count_interior_holes(a)[0]
            original = alpha[ys, xs]
            alpha[ys, xs] = 0
            if qa._count_interior_holes(a)[0] > holes:
                alpha[ys, xs] = original
                continue
        removed.extend([[int(x), int(y)] for x, y in zip(xs, ys)])
    return removed


def _tight(a: np.ndarray):
    image = Image.fromarray(a)
    box = image.getchannel("A").getbbox()
    qa._require(box, "empty foreground")
    return image.crop(box), box


def _resize(sprite: Image.Image, height: int, bg: str):
    width = max(1, round(height * sprite.width / sprite.height))
    qa._require(width <= 176, f"width {width} > 176: refusing to crop foreground")
    scaled = np.array(sprite.resize((width, height), Image.Resampling.NEAREST))
    scaled[scaled[:, :, 3] < 128] = 0
    scaled[scaled[:, :, 3] >= 128, 3] = 255
    canvas = np.zeros((192, 192, 4), np.uint8)
    x = (192 - width) // 2
    canvas[181 - height : 181, x : x + width] = scaled
    if bg == "white":
        canvas = cutout_multi_bg(canvas, bg_mode="white", **DEFRINGE)
    canvas, cleared = finish_logical_cell(canvas, BACKGROUNDS[bg])
    cleaned = _clean_white_edge(canvas) if bg == "white" else []
    tight, box = _tight(canvas)
    x, y = (192 - tight.width) // 2, 181 - tight.height
    standard = np.zeros_like(canvas)
    standard[y:181, x : x + tight.width] = np.asarray(tight)
    return standard, dict(height=height, width=width, crop=box, paste=[x, y], green_alpha_removed=cleared), cleaned


def _warm(a: np.ndarray, strict: bool, garment_profile: str = "cool_garment"):
    rp = "cool_robe" if (strict or garment_profile == "cool_garment") else "non_cool_robe"
    return qa.check_robe_warm_blotches(
        a,
        allow_scabbard_brass=not strict,
        warn_below_px=0 if strict else 15,
        robe_profile=rp,
    )


def _select(cell: np.ndarray, job: dict):
    bg = job["bg_mode"]
    params = dict(
        DEFRINGE,
        despill=0.0 if bg == "twilight_purple" else 0.85,
        tol=44.0,
        clear_enclosed_chroma_pockets=True,
        min_enclosed_pocket_px=16,
    )
    sprite, crop = _tight(cutout_multi_bg(cell, bg_mode=BACKGROUNDS[bg], **params))
    best = None
    scan = []
    for h in range(job["min_height"], job["max_height"] + 1):
        std, resize, cleaned = _resize(sprite, h, bg)
        holes, _ = qa._count_interior_holes(std)
        green = purple_spill(std) if bg == "twilight_purple" else qa._green_mask(std)
        exempt = qa._jade(std, green)[0] if bg == "white" else 0
        spill = int(green.sum()) - exempt
        warm = _warm(std, job["strict_warm"], job.get("garment_profile", "cool_garment"))
        count = warm["warm_blotch_px"]
        hard = count if not warm["ok"] else 0
        warn = count if warm["warn_only"] else 0
        score = (holes, spill, hard, warn, abs(h - job["target_height"]), h)
        scan.append(
            dict(
                height=h,
                interior_hole_px=holes,
                green_spill_px=spill,
                warm_hard_fail_px=hard,
                warm_warn_px=warn,
                score=score,
            )
        )
        if best is None or score < best[0]:
            cutout = dict(
                bg_mode=BACKGROUNDS[bg],
                crop=crop,
                **params,
                removed_white_px=len(cleaned),
                removed_white_xy=cleaned,
                coordinate_space="192x192 before final tight crop",
            )
            best = score, std, dict(cutout=cutout, resize=dict(resize, method="NEAREST", alpha_min=128))
    return best[1], best[2], scan


def _classify_hole_review(cell: np.ndarray, processing: dict, holes: list):
    """Inverse-map each enclosed hole back to original 2K cell RGB to distinguish true cloth punctures from backdrop gaps."""
    if not holes:
        return []
    cut, size = processing["cutout"], processing["resize"]
    w, h = size["width"], size["height"]
    origin = np.array(cut["crop"][:2])
    scale = (np.array(cut["crop"][2:]) - origin) / [w, h]
    offset = (
        np.array(size["crop"][:2])
        - size["paste"]
        - np.array(processing["shift_xy"])
        - [(192 - w) // 2, 181 - h]
    )
    results = []
    for hole in holes:
        xy = np.array(hole["pixels"]) + offset
        lo = origin + np.ceil(xy * scale - 0.5).astype(int)
        hi = origin + np.ceil((xy + 1) * scale - 0.5).astype(int)
        bounds = [cell.shape[1], cell.shape[0]]
        lo, hi = np.clip(lo, 0, bounds), np.clip(hi, 0, bounds)
        x0, y0 = lo.min(axis=0)
        x1, y1 = hi.max(axis=0)
        mask = np.zeros((y1 - y0, x1 - x0), bool)
        for (x, y), (u, v) in zip(lo, hi):
            mask[y - y0 : v - y0, x - x0 : u - x0] = True
        r, g, b = cell[y0:y1, x0:x1, :3][mask].astype(np.int32).T
        if cut["bg_mode"] == "twilight_purple":
            bg = (r > g + 15) & (b > g + 25) & ((r - 106) ** 2 + (g - 53) ** 2 + (b - 156) ** 2 <= 55**2)
        elif cut["bg_mode"] == "chroma_green":
            bg = (g > np.maximum(r, b) + 30) & (g >= 95)
        else:
            low = np.minimum(np.minimum(r, g), b)
            bg = (low >= 240) & (np.maximum(np.maximum(r, g), b) - low <= 15)
        ratio = float(bg.mean()) if bg.size else 0.0
        results.append(
            dict(
                area=hole["area"],
                bbox=[hole[k] for k in ("x0", "y0", "x1", "y1")],
                dark_border_ratio=hole["dark_border_ratio"],
                source_roi=list(map(int, (x0, y0, x1 - 1, y1 - 1))),
                source_backdrop_ratio=round(ratio, 4),
                classification="source_backdrop_gap_review" if ratio >= 0.80 else "cloth_puncture_suspect",
            )
        )
    return results


def _process(row: dict, cell: np.ndarray, job: dict, raw_hash: str):
    out, idle_sheet = job["out_dir"], job["idle_sheet"]
    name, direction, kind = row["id"], row["direction"], row["frame_kind"]
    col = job["col"]
    idle = np.asarray(qa.extract_canonical_idle_cell(idle_sheet, direction, col=col, clean_specks=False))
    folder = out / name
    std, processing, scan = _select(cell, job)
    box = row.get("face_box", job.get("face_box"))
    face, protected = protection(std, box)
    locked, stats = lock_frames([std], face_box=box, master=idle)
    std = locked[0]
    processing.update(
        face_box=box,
        oklab=stats[0],
        pixels_per_meter=135.16,
        boot_y=180,
        protection=dict(
            face_sha256=hashlib.sha256(face.tobytes()).hexdigest(),
            mask_sha256=hashlib.sha256(protected.tobytes()).hexdigest(),
            protected_px=int(protected.sum()),
        ),
    )
    standard = save_true_lossless_png(std, folder / "standard.png")
    frozen = qa._sha(standard)
    proof = folder / "provenance.json"
    source = dict(raw=os.path.relpath(job["input"], folder), raw_sha256=raw_hash)
    xs = np.where(std[:, :, 3] > 0)[1]
    low, high = 8 - int(xs.min()), 183 - int(xs.max())
    dx = row.get("shift_x")
    if dx is None:
        dx = 0
        if kind in ("idle", "startup", "recovery"):
            dx = round(qa._centers(idle)["body_x"] - qa._centers(std)["body_x"])
        dx = max(low, min(dx, high))
    qa._require(type(dx) is int and low <= dx <= high, "shift_x violates horizontal margins")
    shift = [dx, 0]
    processing.update(
        grid=job["grid"],
        cell_index=row["cell_index"],
        shift_xy=shift,
        frame_kind=kind,
        idle_col=col,
        idle_sha256=qa._sha(idle_sheet),
    )
    mode = "green" if BACKGROUNDS[job["bg_mode"]] == "chroma_green" else job["bg_mode"]
    record = dict(
        **source,
        direction=direction,
        tool_version="static_keyframes/1",
        processing=processing,
        standard_sha256=frozen,
    )
    if mode != "white":
        _write(proof, record)
        proof_hash = qa._sha(proof)
    final = qa._shift(std, shift)
    png = save_true_lossless_png(final, folder / "final.png")
    final_hash = qa._sha(png)
    if mode == "white":
        _write(proof, dict(**record, final_sha256=final_hash))
        proof_hash = qa._sha(proof)
    qa._require(qa._sha(standard) == frozen and qa._sha(proof) == proof_hash, "standard or provenance changed after freeze")
    entry = dict(
        id=name,
        direction=direction,
        frame_kind=kind,
        col=col,
        bg_mode=mode,
        final_sha256=final_hash,
        shift_xy=shift,
        idle_sheet=os.path.relpath(idle_sheet, out),
        final_png=png.relative_to(out).as_posix(),
        standard_png=standard.relative_to(out).as_posix(),
        provenance_json=proof.relative_to(out).as_posix(),
    )
    white = None
    if mode == "white":
        white = folder / "white.json"
        _write(white, dict(**source, background="white", frames=[frozen, final_hash]))
        entry["white_source"] = white.relative_to(out).as_posix()
    if row.get("reference_id"):
        entry["reference_frame"] = row["reference_id"] + "/final.png"
    elif row.get("reference_frame"):
        entry["reference_frame"] = os.path.relpath(row["reference_frame"], out)
    integrity = qa.check_anchor_integrity(png, bg_mode=mode, white_source=white)
    integrity["path"] = safe_report_path(png, out) or png.name
    qa._require(integrity["foot_y"] == 180, "foot_y must equal 180")
    warm = _warm(final, job["strict_warm"], job.get("garment_profile", "cool_garment"))
    qa._review_card(idle_sheet, direction, png, folder / "review.png", col, integrity)
    card = safe_report_path(folder / "review.png", out) or "review.png"
    preview = dict(
        id=name,
        ok=integrity["ok"] and warm["ok"],
        shift_xy=shift,
        height_scan=scan,
        chosen_height=processing["resize"]["height"],
        integrity=integrity,
        hole_review=_classify_hole_review(cell, processing, integrity["interior_holes"]),
        warm_blotch=warm,
        card=card,
        signature="",
    )
    return entry, dict(path=entry["provenance_json"], sha256=proof_hash), preview


def process(job: dict):
    path, out = job["input"], job["out_dir"]
    digest = qa._sha(path)
    with Image.open(path) as image:
        qa._require(max(image.size) >= 2048, "input below 2K")
        sheet = np.asarray(image.convert("RGBA"))
    if job["bg_mode"] == "white":
        qa._check_white_border(sheet)
    if job["grid"] == "1x1":
        cells = [sheet]
    else:
        cols, rows = map(int, job["grid"].split("x"))
        cells = split_grid_sheet(sheet, cols, rows, enforce_2k=True)
    entries, digests, previews = [], [], []
    for row in job["cells"]:
        entry, proof, preview = _process(row, cells[row["cell_index"]], job, digest)
        entries.append(entry)
        digests.append(proof)
        previews.append(preview)
    qa._require(qa._sha(path) == digest, "input changed during processing")
    manifest = out / "delivery_manifest.json"
    _write(manifest, dict(frames=entries))
    _write(out / "trust_digests.json", digests)
    report = dict(ok=all(p["ok"] for p in previews), trust_verified=False, frames=previews)
    _write(out / "preview_report.json", report)
    if job["run_audit"]:
        report["audit"] = qa.audit_delivery(manifest, out / "audit")
        report["ok"] &= report["audit"]["ok"]
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--job", type=Path)
    source.add_argument("--input", type=Path)
    parser.add_argument("--grid", choices=GRIDS)
    parser.add_argument("--cells-json", type=Path)
    parser.add_argument("--id")
    parser.add_argument("--direction", choices=qa.TIER128_DIRECTIONS)
    parser.add_argument("--frame-kind", choices=qa.FRAME_KINDS)
    parser.add_argument("--idle-sheet", type=Path)
    parser.add_argument("--bg-mode", choices=BACKGROUNDS, default="chroma_green")
    parser.add_argument("--face-box", type=int, nargs=4)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--col", type=int, default=0)
    parser.add_argument("--min-height", type=int, default=124)
    parser.add_argument("--max-height", type=int, default=130)
    parser.add_argument("--target-height", type=int, default=128)
    parser.add_argument("--reference-frame", type=Path)
    parser.add_argument("--shift-x", type=int)
    parser.add_argument(
        "--garment-profile",
        "--robe-profile",
        dest="garment_profile",
        choices=("cool_garment", "colored_garment", "cool_robe", "non_cool_robe"),
        default="cool_garment",
    )
    parser.add_argument("--strict-warm", action="store_true")
    parser.add_argument("--run-audit", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        job = _load_job(args)
        result = process(job)
    except (ValueError, TypeError, KeyError, OSError, IndexError, cv2.error) as exc:
        print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False))
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for frame in result["frames"]:
            print(
                frame["id"],
                "height",
                frame["chosen_height"],
                "shift",
                frame["shift_xy"],
                "warm",
                frame["warm_blotch"]["severity"],
                frame["integrity"]["errors"],
            )
        for frame in result.get("audit", {}).get("frames", []):
            print(frame["id"], "audit", frame["exit_code"], frame["errors"])
        print("Preview only (trust_verified=false):", job["out_dir"] / "preview_report.json")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
