# HD-2D Art Pipeline (`hd2d-art-pipeline`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

[English](README.md) | [简体中文](README.zh-CN.md)

**A battle-tested, generator-agnostic HD-2D game art production methodology, offline post-processing toolchain, standalone Godot 4 shaders, and Agent Skill (for Antigravity, OpenAI Codex, and open Agent Skills-compatible tools).**

Built from real indie HD-2D production experience (2D volumetric pixel characters + 2.5D wind-swayed foliage + 3D pixelized architecture & coupled weather), this repository packages the hardest lessons of shipping cohesive HD-2D art into:
- **Progressive-disclosure Agent Skill (`skills/hd2d-art-pipeline/SKILL.md` + 8 reference manuals)** so AI coding/art agents follow strict budget gates, true 8-direction handedness, green/twilight-purple chroma ordering, 12 HD-2D World Craft visual laws (`V01–V12`), and evidence-first QA instead of wasting credits.
- **100% Offline, Generator-Agnostic CLI (`scripts/hd2d_art.py`, 15 commands)** that works with outputs from **any** AI image/video generator (Gemini API, Flow, Veo, Kling, Wan, ComfyUI, Midjourney, Meowa) or hand-drawn pixel art (Aseprite), plus SHA-256 checkpoint `replay` and single-cell patching.
- **4 Standalone Godot 4 Reference Shaders (`shaders/godot4/`)** for AgX-calibrated `M3-ZeroRim` volumetric character lighting (with optional `sharp_cell_enabled` & single-event blade glint), clean solid-canopy `6.5 FPS` foliage wind, 3D-to-pixel architecture shading, and Godot 4.5+ stencil-locked smooth roof cutaway fading.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Any Generator or Built-in Gemini 2D<br/>(2K Grid / MP4 / GLB / Hand-Drawn)"] --> B["Offline Processing CLI<br/>scripts/hd2d_art.py (15 cmds)"]
    M["Headless Blender Mannequin<br/>10 Heads × 8 Bodies × 5 Shapes<br/>Dual 1A Charcoal Run Guides"] -->|Pose Guides| A
    B --> C["2D Character Factory<br/>Green/Purple B2 · OKLab Lock<br/>SHA-256 Replay · V2 Normals"]
    B --> D["Video Sprite Compiler<br/>180°/90° Turntables · Phase Retime<br/>Stance IoU · Dual-Seam Gate"]
    B --> E["3D GLB & World Craft<br/>UV2/Geometry/R13 Audit · Slimmer<br/>Godot VRAM BC7/BC5/BC1"]
    C & D --> F["Deterministic QA Sentinels<br/>Airborne Run · Light-Cloth Air-Gap<br/>Hole Review · Face Untouched"]
    C & E & F --> G["4 Standalone Godot 4 Shaders<br/>M3 AgX · Solid Foliage · 3D Pixel<br/>Stencil Roof Smooth Alpha"]
```

---

## Headless Blender Mannequin Pose Guides (Visual Showcase)

All images below are rendered directly by `scripts/mannequin/mannequin_guide_driver.py` at `12°` orthographic elevation (**Right Limb = Coral `#F97316`**, **Left Limb = Sky Cyan `#06B6D4`**) to give AI image generators unambiguous 3D volume, silhouette, and limb-depth anchors before painting 2K sprite sheets:

### 1. Decoupled `10 Heads × 8 Bodies × 5 Shapes` + Dual Backdrop (`#00B140` / `#6A359C`)
Mix head accessories, garments, and body proportions independently — automatically switching between `#00B140` chroma green (default) and `#6A359C` twilight purple (for vivid green outfits), with `veil_gate` verifying unobstructed eye visibility:

![Headless Blender Decoupled Mannequin Presets](docs/assets/mannequin_decoupled_presets.png)

### 2. Dual `1A` Charcoal-Inked Running Guides (`qinggong_c1m` vs. `sprint_a_smooth`)
Bare-joint articulated guides traced with `1 px` `#232024` charcoal silhouette and limb-overlap (`> 0.08 m` depth delta) contours on a shared ground baseline (dashed line = `y = 180` in `tier_128`, allowing legal airborne float in `152..180` while guaranteeing grounded contact frames):

![Dual 1A Charcoal-Inked Running Mannequins](docs/assets/mannequin_run_1a_comparison.png)

### 3. True 8-Direction Handedness (Zero Mirroring), Weapon Clearance & Etiquette Props
Compare East (`E`) vs. West (`W`) below: the weapon arm stays physically true to the character's right side rather than horizontally flipping the sprite, while `world_tip_min_z >= 0` guarantees blades never clip below the floor plane:

![True Handedness, Weapon Clearance and Etiquette Props](docs/assets/mannequin_actions_and_handedness.png)

---

## First-Time Image Generation: How It Works

This Skill is **generator-agnostic by design** — it never locks you into one cloud vendor:
1. **Option 1 · Built-in Official Gemini API (`hd2d_art.py gemini-2d`)**:
   - Install optional SDK (`pip install -e ".[gemini]"`), export `GEMINI_API_KEY` in your current shell, and preview prompts/grids at `$0` cost (defaults to `[DRY-RUN]`):
     ```bash
     # 2K character walk sheet over #00B140 chroma green (or --bg-mode twilight_purple for green robes)
     python -B skills/hd2d-art-pipeline/scripts/hd2d_art.py gemini-2d generate \
       --preset custom --job-id hero_walk_vol1 --bg-mode chroma_green --grid 4x2 \
       --aspect-ratio 16:9 --image-size 2K --prompt "Crisp HD-2D pixel-art swordsman..."
     ```
   - Add `--confirm-spend --max-calls 1` only after verifying the `[DRY-RUN]` preview, then pass the saved 2K PNG into `cutout`, `keyframes`, or `replay`.
2. **Option 2 · Bring Any External Generator or Hand-Drawn Art**:
   - Generate 2K `2×2`/`4×2`/`4×4` sheets (optionally guided by `mannequin` PNGs) in Web Gemini, Flow, Midjourney, ComfyUI, GPT Image, or Aseprite over `#00B140` chroma green or `#6A359C` twilight purple, save them to a short ASCII folder outside your repo, and feed them directly into `cutout` / `keyframes` / `replay` → `normals` → `qa`.

---

## What's Inside

### 1. Progressive-Disclosure Agent Skill (`skills/hd2d-art-pipeline/`)
- [`SKILL.md`](skills/hd2d-art-pipeline/SKILL.md) — Lean top-level router (≤120 lines) with the 3-category HD-2D taxonomy, 6 iron production laws, and unified CLI map.
- [`agents/openai.yaml`](skills/hd2d-art-pipeline/agents/openai.yaml) — OpenAI Codex metadata (`allow_implicit_invocation: true`).
- `references/01..08.md` — Loaded on demand only for the active asset branch:
  1. `01-asset-taxonomy-and-budget.md` — 3D/2.5D/2D split, dual texel density (`135.16 px/m` foreground vs `~68 px/m` environment), 3-tier budget quoting & 1-sample pilot rule.
  2. `02-character-4station-pipeline.md` — 4-station humanoid workflow: high-density grid packing (`2×2`/`4×2`/`4×4`), 10×8×5 Blender mannequin with dual `1A` charcoal run guides (`qinggong_c1m` / `sprint_a_smooth`), green `#00B140` vs twilight-purple `#6A359C` B2 despill, OKLab color lock, offline SHA-256 `replay`, V2 normals, LA8 masks.
  3. `03-video-turntable-and-combat.md` — 180° vs 90° turntables, symmetric high-shoulder polearm endpoint mirror lock, `prep-v2v-base`, N1 contact-frame retiming, G1 stance return `IoU >= 0.85`.
  4. `04-props-foliage-beasts-vfx.md` — Soft-edge 2.5D foliage (no `2×` thick black outlines), 2×2 icons, split-body mounts, animated WebP → lossless PNG atlas, decoupled VFX.
  5. `05-3d-glb-blender-pipeline.md` — 6 anti-plastic style locks, `glb-check` UV2/geometry/R13 audit, UV/submesh-preserving `meshoptimizer` slimming, Godot 4 VRAM policy.
  6. `06-qa-sentinels-and-review.md` — Deterministic QA gates (`\x89PNG`, magenta leak, `airborne_run` row-max-180, light-cloth air-gap contrast rule, `hole_review`, Sentinels A/B/C) + 5× chest-shoulder anatomy verification + dual-background full-frame GIF review.
  7. `07-generator-adapters.md` — Official Gemini API adapter (`white`/`chroma_green`/`twilight_purple`, `1x1..4x4`), pluggable video runner configuration, Windows `MAX_PATH` guard, and rate-limit `HARD STOP`.
  8. `08-hd2d-world-craft-lighting-weather.md` — 12 Visual Constitution rules (`V01–V12`), 26° offline greybox walkthrough, `1H=0.9472 m`/R13 furniture caps, 7 architectural archetypes, `2048²` 4-family pixel atlases, Wave 1A AgX + Protocol A stencil occlusion, Protocols B/C weather & 3/7/9 FPS water clocks, and 8-frame ablation sign-off.

### 2. Offline Toolchain (`scripts/hd2d_art.py`)
| Command | Description | Dependencies |
| :--- | :--- | :--- |
| `doctor` | Inspect installed Python packages & optional binaries | Stdlib only |
| `cutout` | Chroma-green (`#00B140`), twilight-purple (`#6A359C`), or white cutout + 2K grid split + B2 despill | `Pillow`, `numpy`, `opencv` |
| `cutout-white` | White-background flood-fill & halo decontamination for foliage/props/icons | `Pillow`, `numpy` |
| `keyframes` | 4-station static keyframe pipeline (`standard.png` freeze, OKLab lock, `hole_review`, audit) | `Pillow`, `numpy`, `opencv` |
| `replay` | Offline SHA-256 checkpoint replay & single-cell patch engine (`actual_calls=0`, relative receipt) | `Pillow`, `numpy`, `opencv` |
| `normals` | V2 per-cell volumetric soft normal baker (`A = 128 + (rim_q << 3) + spec_q`, cloth protection, blade exemption, 2×2 alignment) | `Pillow`, `numpy`, `opencv` |
| `mask` | Modular character RGBA8 or 2-channel lossless LA8 depth mask baker | `Pillow`, `numpy` |
| `head-offsets` | Per-frame headwear `[dx, dy]` anchor extractor (`tier_128` default + strict sheet shape check) | `Pillow`, `numpy` |
| `mannequin` | Headless Blender 10×8×5 decoupled pose guide renderer (`qinggong_c1m`/`sprint_a_smooth`, `projection_gate`, `veil_gate`) | Blender 4.5–5.3+ |
| `video` | Video `prepare`, `prep-v2v-base`, pluggable `run`/`video-edit`, and offline `compile` | `Pillow`, `numpy`, `scipy`, `ffmpeg` |
| `qa` | Deterministic QA (`inspect-cutout`, Sentinels A/B/C, `airborne_run`, `check-consistency`, `face-parity`, `check-robe`, `check-spear`, `audit-delivery`) | `Pillow`, `numpy`, `opencv` |
| `gemini-2d` | Optional official `google-genai` 2D generator (`white`/`chroma_green`/`twilight_purple`, `1x1..4x4`; defaults to `[DRY-RUN]`; requires `--confirm-spend --max-calls <N>`) | Optional `google-genai` |
| `glb-check` | Read-only 3D GLB AABB, tris, yaw skew (`> 1.5°`), `--check-uv2`, `--check-geometry`, `--r13-category`, `--json` | `Pillow`, `numpy` |
| `glb-slim` | UV-preserving & submesh-preserving (`prim >= 1`) high-poly GLB slimmer with SHA-256 backup & AABB drift guard | Node.js 18+ (`npm install` in `scripts/glb/`) |
| `glb-vram` | Godot 4 GLB companion texture BC7/BC5/BC1 `.import` policy checker & applier | Stdlib only |

### 3. Standalone Godot 4 Shaders (`shaders/godot4/`)
Drop-in single-file `.gdshader` modules with zero external `#include` or `global uniform` dependencies:
- [`hd2d_character_volume_m3.gdshader`](shaders/godot4/hd2d_character_volume_m3.gdshader) (AgX-calibrated `M3-ZeroRim`, optional `sharp_cell_enabled` & single-event blade glint)
- [`hd2d_foliage_wind.gdshader`](shaders/godot4/hd2d_foliage_wind.gdshader) (stepped `6.5 FPS` wind, soft-edge harmony, clean solid-canopy alpha-scissor)
- [`hd2d_surface_pixel.gdshader`](shaders/godot4/hd2d_surface_pixel.gdshader) (3D architecture pixel quantization + ground AO)
- [`hd2d_roof_smooth_alpha.gdshader`](shaders/godot4/hd2d_roof_smooth_alpha.gdshader) (Godot 4.5+ stencil `231` anti-double-blend smooth roof fade + `dFdx/dFdy` untangented normal reconstruction)

---

## Quickstart

### 1. Install Python Dependencies
```bash
# Core + OpenCV + SciPy (covers all offline 2D/replay/video/normal/QA tools)
pip install -e ".[dev]"

# Optional: add official Google Gemini SDK for `gemini-2d generate`
pip install -e ".[all]"

# Optional: install Node dependencies for 3D GLB high-poly slimming
cd skills/hd2d-art-pipeline/scripts/glb && npm install
```

### 2. Verify Environment & Run Offline Test Suite
```bash
python -B skills/hd2d-art-pipeline/scripts/hd2d_art.py doctor
python -B skills/hd2d-art-pipeline/tests/run_all.py
```

### 3. Install as an Agent Skill (Antigravity / OpenAI Codex / Project Workspace)

**Option A · Global Shared User Skills (`~/.agents/skills/` — auto-discovered by both Antigravity and OpenAI Codex):**
- Windows PowerShell:
  ```powershell
  pwsh -NoProfile -File scripts/install_local.ps1
  ```
- macOS / Linux:
  ```bash
  bash scripts/install_local.sh
  ```

**Option B · Per-Project Workspace Skill:**
Copy `skills/hd2d-art-pipeline/` into `<your-game-repo>/.agents/skills/hd2d-art-pipeline/`.

---

## Contributing & Community Feedback

PRs are welcome — especially:
- Additional headless Blender mannequin weapon rigs (spear, staff, bow, polearm),
- Engine shader ports (Unity URP / Unreal / GameMaker equivalents of `M3-ZeroRim`, stepped-wind foliage & stencil roof cutaway),
- Improved despill / anti-halo heuristics and synthetic QA test cases.

Before opening a PR, run the full offline suite (which includes the automated privacy/hygiene check):
```bash
python -B skills/hd2d-art-pipeline/tests/run_all.py
```

See [docs/UPSTREAM_FEEDBACK_GUIDE.md](docs/UPSTREAM_FEEDBACK_GUIDE.md) for how to keep private game repos cleanly layered on top of this generic pipeline.

---

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, SPDX: `LicenseRef-MITNC-1.0`)**. See [`LICENSE`](LICENSE) for full terms.
