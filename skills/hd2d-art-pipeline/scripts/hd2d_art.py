#!/usr/bin/env python3
"""Unified CLI dispatcher for the HD-2D Art Pipeline Skill.

Usage:
  python hd2d_art.py doctor
  python hd2d_art.py <command> [args...]
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent

SUBCOMMANDS: dict[str, tuple[str, Path, str]] = {
    "cutout": ("python", SCRIPTS_DIR / "core" / "sprite_sheets.py", "Chroma-green/twilight-purple/white cutout & 2K grid split"),
    "cutout-white": ("python", SCRIPTS_DIR / "core" / "cutout_clean.py", "White-background flood-fill cutout & halo decontamination"),
    "keyframes": ("python", SCRIPTS_DIR / "static_keyframes.py", "2K static keyframe split, B2 despill, OKLab lock, freeze & audit"),
    "replay": ("python", SCRIPTS_DIR / "replay_workflow.py", "Offline SHA-256 checkpoint replay & single-cell sprite sheet patcher"),
    "normals": ("python", SCRIPTS_DIR / "bake_normals_v2.py", "V2 per-cell volumetric soft normal map baker (Alpha 128..248)"),
    "mask": ("python", SCRIPTS_DIR / "bake_modular_mask.py", "Modular character RGBA8 / 2-channel LA8 depth mask baker"),
    "head-offsets": ("python", SCRIPTS_DIR / "extract_head_offsets.py", "Per-frame headwear [dx, dy] anchor offset extractor"),
    "mannequin": ("blender", SCRIPTS_DIR / "mannequin" / "mannequin_guide_driver.py", "Headless Blender decoupled mannequin pose guide driver"),
    "video": ("python", SCRIPTS_DIR / "video_interpolator.py", "Video turntable/combo/V2V prepare, prep-v2v-base, run, compile"),
    "qa": ("python", SCRIPTS_DIR / "qa_inspector.py", "Deterministic QA (inspect-cutout, Sentinels A/B/C, parity cards)"),
    "gemini-2d": ("python", SCRIPTS_DIR / "gemini_api_2d.py", "Optional official Gemini API 2D generator & 2x2 processor"),
    "glb-check": ("python", SCRIPTS_DIR / "glb" / "check_glb.py", "Read-only 3D GLB geometry, AABB, skew, texture & fit inspector"),
    "glb-vram": ("python", SCRIPTS_DIR / "glb" / "apply_vram_policy.py", "Godot 4 GLB companion texture BC7/BC5/BC1 VRAM policy"),
    "glb-slim": ("node", SCRIPTS_DIR / "glb" / "slim_highpoly_glb.mjs", "UV-preserving & submesh-preserving high-poly GLB slimmer"),
}


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def run_doctor(as_json: bool = False) -> int:
    py_mods = {
        "PIL": _has_module("PIL"),
        "numpy": _has_module("numpy"),
        "cv2": _has_module("cv2"),
        "scipy": _has_module("scipy"),
        "google.genai": _has_module("google.genai"),
    }
    bins = {
        "python": sys.executable,
        "ffmpeg": shutil.which("ffmpeg") or "",
        "ffprobe": shutil.which("ffprobe") or "",
        "blender": shutil.which("blender") or "",
        "node": shutil.which("node") or "",
        "godot": shutil.which("godot") or "",
    }
    glb_node_mods = (SCRIPTS_DIR / "glb" / "node_modules").is_dir()
    core_ok = py_mods["PIL"] and py_mods["numpy"]
    report = {
        "ok": core_ok,
        "python_version": sys.version.split()[0],
        "python_packages": py_mods,
        "binaries": {k: bool(v) for k, v in bins.items()},
        "glb_node_modules_installed": glb_node_mods,
    }
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"HD-2D Art Pipeline Doctor (Python {report['python_version']})")
        print("  Core packages (required):  PIL=%s  numpy=%s" % (py_mods["PIL"], py_mods["numpy"]))
        print("  Optional Python packages:  cv2=%s  scipy=%s  google-genai=%s" % (py_mods["cv2"], py_mods["scipy"], py_mods["google.genai"]))
        print(
            "  Optional CLI binaries:     ffmpeg=%s  blender=%s  node=%s  godot=%s"
            % (bool(bins["ffmpeg"]), bool(bins["blender"]), bool(bins["node"]), bool(bins["godot"]))
        )
        print(f"  GLB slimmer node_modules:  {glb_node_mods} (run `npm install` in scripts/glb/ when needed)")
        print(f"  STATUS: {'READY' if core_ok else 'MISSING_CORE_DEPS'}")
    return 0 if core_ok else 1


def print_help() -> None:
    print("HD-2D Art Pipeline Unified CLI")
    print("\nUsage:\n  python hd2d_art.py doctor [--json]\n  python hd2d_art.py <command> [args...]\n")
    print("Commands:")
    for name, (kind, _path, desc) in SUBCOMMANDS.items():
        print(f"  {name:<14} [{kind:<7}] {desc}")
    print("\nTip: pass --help after any subcommand to inspect its exact flags.")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print_help()
        return 0
    cmd = args[0]
    rest = args[1:]
    if cmd == "doctor":
        return run_doctor(as_json="--json" in rest)
    if cmd not in SUBCOMMANDS:
        print(f"Unknown command: {cmd!r}. Run `python hd2d_art.py --help`.", file=sys.stderr)
        return 2
    kind, script_path, _desc = SUBCOMMANDS[cmd]
    if kind == "python":
        return subprocess.call([sys.executable, "-B", str(script_path), *rest])
    if kind == "node":
        node_bin = shutil.which("node")
        if not node_bin:
            print("ERROR: `node` not found in PATH.", file=sys.stderr)
            return 3
        return subprocess.call([node_bin, str(script_path), *rest])
    if kind == "blender":
        if any(f in rest for f in ("-h", "--help")):
            return subprocess.call([sys.executable, "-B", str(script_path), *rest])
        blender_bin = shutil.which("blender")
        if not blender_bin:
            print(
                "ERROR: `blender` not found in PATH. Run directly with your Blender binary:\n"
                "  <blender> -b --factory-startup --python-exit-code 1 "
                "--python scripts/mannequin/mannequin_guide_driver.py -- <args>",
                file=sys.stderr,
            )
            return 3
        return subprocess.call([blender_bin, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script_path), "--", *rest])
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
