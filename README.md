# HD-2D Art Pipeline (`hd2d-art-pipeline`)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)

[English](README.md) | [简体中文](README.zh-CN.md)

**A battle-tested, generator-agnostic HD-2D game art production methodology, offline post-processing toolchain, standalone Godot 4 shaders, and Agent Skill (for Antigravity, OpenAI Codex, and open Agent Skills-compatible tools).**

Built from real indie HD-2D production experience (2D volumetric pixel characters + 2.5D wind-swayed foliage + 3D pixelized buildings/props), this repository packages the hardest lessons of shipping cohesive HD-2D art into:
- **Progressive-disclosure Agent Skill (`skills/hd2d-art-pipeline/SKILL.md` + 7 reference manuals)** so AI coding/art agents follow strict budget gates, true 8-direction handedness, green/twilight-purple chroma ordering, and evidence-first QA instead of wasting credits.
- **100% Offline, Generator-Agnostic CLI (`scripts/hd2d_art.py`)** that works with outputs from **any** AI image/video generator (Gemini API, Flow, Veo, Kling, Wan, ComfyUI, Midjourney, Meowa) or hand-drawn pixel art (Aseprite).
- **Standalone Godot 4.3+ Reference Shaders (`shaders/godot4/`)** for `M3-ZeroRim` volumetric character lighting, stepped `6.5 FPS` soft-edge 2.5D foliage wind, and 3D-to-pixel architecture shading.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Any Generator or Hand-Drawn Art<br/>(2K Grid / MP4 / GLB)"] --> B["Offline Processing CLI<br/>scripts/hd2d_art.py"]
    M["Headless Blender Mannequin<br/>Decoupled Head × Body × Shape"] -->|Pose Guides| A
    B --> C["2D Character Factory<br/>Green/Purple B2 · OKLab Lock<br/>V2 Normals · LA8 Masks"]
    B --> D["Video Sprite Compiler<br/>180°/90° Turntables · Phase Retime<br/>Stance IoU · Dual-Seam Gate"]
    B --> E["3D GLB Pipeline<br/>Skew Check · Submesh Slimming<br/>Godot VRAM BC7/BC5/BC1"]
    C & D --> F["Deterministic QA Sentinels<br/>True PNG · Hole Review · Face Untouched<br/>Dual-BG Review Cards & GIFs"]
    C & E & F --> G["Standalone Godot 4 Shaders<br/>M3-ZeroRim · Soft Foliage · 3D Pixel"]
```

---

## What's Inside

### 1. Progressive-Disclosure Agent Skill (`skills/hd2d-art-pipeline/`)
- [`SKILL.md`](skills/hd2d-art-pipeline/SKILL.md) — Lean top-level router (≤140 lines) with the 3-category HD-2D taxonomy, 6 iron production laws, and unified CLI map.
- [`agents/openai.yaml`](skills/hd2d-art-pipeline/agents/openai.yaml) — OpenAI Codex metadata (`allow_implicit_invocation: true`).
- `references/01..07.md` — Loaded on demand only for the active asset branch:
  1. `01-asset-taxonomy-and-budget.md` — 3D/2.5D/2D split, dual texel density (`135.16 px/m` foreground vs `~68 px/m` environment), 3-tier budget quoting & 1-sample pilot rule.
  2. `02-character-4station-pipeline.md` — 4-station humanoid workflow: high-density grid packing (`2×2`/`4×2`/`4×4`), decoupled Blender mannequin, green `#00B140` vs twilight-purple `#6A359C` B2 despill, 4-zone protected OKLab color lock, V2 normals, LA8 depth masks.
  3. `03-video-turntable-and-combat.md` — 180° vs 90° turntables, symmetric high-shoulder polearm endpoint mirror lock, `prep-v2v-base`, N1 contact-frame retiming, G1 stance return `IoU >= 0.85`.
  4. `04-props-foliage-beasts-vfx.md` — Soft-edge 2.5D foliage (no `2×` thick black outlines), 2×2 icons, split-body mounts, animated WebP → lossless PNG atlas, decoupled VFX.
  5. `05-3d-glb-blender-pipeline.md` — 6 anti-plastic style locks, Tripo/Blender GLB inspection, UV/submesh-preserving `meshoptimizer` slimming, Godot 4 VRAM policy.
  6. `06-qa-sentinels-and-review.md` — Deterministic QA gates (`\x89PNG`, magenta leak, `hole_review`, Sentinels A/B/C) + 5× chest-shoulder anatomy verification + dual-background full-frame GIF review.
  7. `07-generator-adapters.md` — Official Gemini API adapter, pluggable video runner configuration, Windows `MAX_PATH` guard, and rate-limit `HARD STOP` protocol.

### 2. Offline Toolchain (`scripts/hd2d_art.py`)
| Command | Description | Dependencies |
| :--- | :--- | :--- |
| `doctor` | Inspect installed Python packages & optional binaries | Stdlib only |
| `cutout` | Chroma-green (`#00B140`), twilight-purple (`#6A359C`), or white cutout + 2K grid split + B2 despill | `Pillow`, `numpy`, `opencv` |
| `cutout-white` | White-background flood-fill & halo decontamination for foliage/props/icons | `Pillow`, `numpy` |
| `keyframes` | 4-station static keyframe pipeline (`standard.png` freeze, OKLab lock, `hole_review`, audit) | `Pillow`, `numpy`, `opencv` |
| `normals` | V2 per-cell volumetric soft normal baker (`A = 128 + (rim_q << 3) + spec_q`, cloth protection, blade exemption, 2×2 alignment) | `Pillow`, `numpy`, `opencv` |
| `mask` | Modular character RGBA8 or 2-channel lossless LA8 depth mask baker | `Pillow`, `numpy` |
| `head-offsets` | Per-frame headwear `[dx, dy]` anchor extractor (ground-aligned projection) | `Pillow`, `numpy` |
| `mannequin` | Headless Blender decoupled pose guide renderer (`world_tip_min_z >= 0`) | Blender 4.5–5.3+ |
| `video` | Video `prepare`, `prep-v2v-base`, pluggable `run`/`video-edit`, and offline `compile` | `Pillow`, `numpy`, `scipy`, `ffmpeg` |
| `qa` | Deterministic QA (`inspect-cutout`, Sentinels A/B/C, `check-consistency`, `face-parity`, `check-robe`, `check-spear`, `audit-delivery`) | `Pillow`, `numpy`, `opencv` |
| `gemini-2d` | Optional official `google-genai` 2D generator + 2×2 local post-processor (defaults to `[DRY-RUN]`; requires `--confirm-spend --max-calls <N>` for live calls) | Optional `google-genai` |
| `glb-check` | Read-only 3D GLB AABB, triangle count, yaw skew (`> 1.5°`), texture & occlusion fit inspector | `Pillow`, `numpy` |
| `glb-slim` | UV-preserving & submesh-preserving (`prim >= 1`) high-poly GLB slimmer with SHA-256 backup & AABB drift guard | Node.js 18+ (`npm install` in `scripts/glb/`) |
| `glb-vram` | Godot 4 GLB companion texture BC7/BC5/BC1 `.import` policy checker & applier | Stdlib only |

### 3. Standalone Godot 4 Shaders (`shaders/godot4/`)
Drop-in single-file `.gdshader` modules with zero external `#include` dependencies:
- [`hd2d_character_volume_m3.gdshader`](shaders/godot4/hd2d_character_volume_m3.gdshader)
- [`hd2d_foliage_wind.gdshader`](shaders/godot4/hd2d_foliage_wind.gdshader)
- [`hd2d_surface_pixel.gdshader`](shaders/godot4/hd2d_surface_pixel.gdshader)

---

## Quickstart

### 1. Install Python Dependencies
```bash
# Core + OpenCV + SciPy (covers all offline 2D/video/normal/QA tools)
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
- Engine shader ports (Unity URP / Unreal / GameMaker equivalents of `M3-ZeroRim` & stepped-wind foliage),
- Improved despill / anti-halo heuristics and synthetic QA test cases.

Before opening a PR, run the full offline suite (which includes the automated privacy/hygiene check):
```bash
python -B skills/hd2d-art-pipeline/tests/run_all.py
```

See [docs/UPSTREAM_FEEDBACK_GUIDE.md](docs/UPSTREAM_FEEDBACK_GUIDE.md) for how to keep private game repos cleanly layered on top of this generic pipeline.

---

## License

Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, SPDX: `LicenseRef-MITNC-1.0`)**. See [`LICENSE`](LICENSE) for full terms.
