# Upstream Feedback & Project Integration Guide

This repository (`hd2d-art-pipeline`) intentionally stays **project-agnostic** and **generator-agnostic** so any indie HD-2D game can adopt it and contribute improvements back.

## How to Integrate into a Private Game Repo

Keep a clean two-layer boundary:

1. **Generic Pipeline Layer (this repository)**
   - Core pixel math (`scripts/core/`): thresholds, chroma-green / twilight-purple B2 despill, OKLab 4-guard palette lock, 0-cost micro-breath synthesis, localized cell patching.
   - Normal baking (`scripts/bake_normals_v2.py`) and modular depth masks (`scripts/bake_modular_mask.py`).
   - Headless Blender mannequin guides (`scripts/mannequin/`).
   - Video-to-sprite compiler (`scripts/video_interpolator.py`).
   - Deterministic QA sentinels (`scripts/qa_inspector.py`).
   - 3D GLB inspection, UV/submesh-preserving slimming, and VRAM policies (`scripts/glb/`).
   - Standalone Godot 4 reference shaders (`shaders/godot4/`).

2. **Private Game Adapter Layer (inside your game repo)**
   - Character catalogs, roster IDs, faction/biome palettes, and scope whitelists.
   - Project-specific directory layouts, `.tres` / prefab publishers, and engine scene bindings.
   - Project-specific prompt presets and channel credentials (never committed to Git).

## Syncing Community Improvements Back to Your Game

Core algorithmic functions preserve stable signatures (`cutout_multi_bg`, `finish_logical_cell`, `purple_spill`, `lock_frames`, `protection`, `bake_character_normal_v2`, `synthesize_zero_credit_idle_breath`, `stitch_patched_cells`, `save_true_lossless_png`).

When contributors submit improvements here (for example: better twilight-purple spill suppression, new Blender mannequin weapon presets, improved V2 normal blade masks, or stricter QA gates):

1. Review the PR against the offline unit test suite (`python -B skills/hd2d-art-pipeline/tests/run_all.py`).
2. Pull the updated standalone module or cherry-pick the pure function into your game project's tooling layer.
3. Run your game's own regression and engine-level visual verification before promoting to production assets.
