---
name: hd2d-art-pipeline
description: >-
  Use when designing, generating, post-processing, normal-baking, or auditing HD-2D game art assets:
  2D pixel character sprite sheets, headless Blender pose guides, chroma-green or twilight-purple 2K
  cutout, offline SHA-256 replay, OKLab color locking, V2 volumetric sprite normals, video-to-sprite
  turntable or combat compilation, 2.5D layered foliage and icons, quadruped mounts, 3D GLB
  pixelization/slimming/UV2/R13 checks, HD-2D world craft/lighting/weather/occlusion, or deterministic
  sprite QA. Exclude ordinary gameplay code, backend/database work, UI logic, and general Git/CI tasks.
---

# HD-2D Art Pipeline (`hd2d-art-pipeline`)

Production rules, offline processing tools, standalone Godot 4 shaders, and deterministic QA gates for unified HD-2D games (2D pixel characters + 2.5D layered foliage + 3D pixelated worlds). All local tools are **generator-agnostic** and run offline at `$0` cost; optional built-in `gemini-2d` (official `google-genai`, default `[DRY-RUN]`) covers direct Gemini image generation, or drop raw 2K/MP4/GLB outputs from any tool straight into `scripts/hd2d_art.py`.

## 1. Route by Asset Category First

Classify the asset before choosing a generator or script, then read **only** the matching reference:

| Category | Asset Types | Standard Path | Reference |
| :--- | :--- | :--- | :--- |
| **Taxonomy & Budget** | Any new batch or mixed HD-2D scene | 3-category split, dual texel density, 3-tier budget quote + 1-sample pilot | [01-asset-taxonomy-and-budget.md](references/01-asset-taxonomy-and-budget.md) |
| **2D Humanoid Sprites** | Heroes, companions, NPCs, modular bodies | 4-station flow: grid (`2x2`/`4x2`/`4x4`) → Blender 10×8×5 mannequin (`qinggong_c1m`/`sprint_a_smooth`) → green/purple B2 + OKLab + `replay` → V2 normals + M3-ZeroRim | [02-character-4station-pipeline.md](references/02-character-4station-pipeline.md) |
| **Video Interpolation** | 360° turntables, back-slung polearms, multi-hit combos, V2V outfit swaps | `video` CLI: `#00B140` green screen only, endpoint parity lock, phase retiming, stance IoU, dual-seam gate | [03-video-turntable-and-combat.md](references/03-video-turntable-and-combat.md) |
| **2.5D & Aux 2D** | Foliage, icons, quadruped beasts, split mounts, live patches, VFX/SFX | Soft-edge foliage (no `2x` black border, no canopy hole-punch), 2×2 icons, split mounts, animated WebP → lossless PNG | [04-props-foliage-beasts-vfx.md](references/04-props-foliage-beasts-vfx.md) |
| **3D Buildings & Props** | Hard architectural `.glb`, bridges, collision furniture | Tripo/Blender → 6 style locks → `glb-check` (UV2/geometry/R13) → submesh-preserving `glb-slim` → VRAM policy | [05-3d-glb-blender-pipeline.md](references/05-3d-glb-blender-pipeline.md) |
| **QA & Review** | Pre-commit audit, review cards, GIF sign-off | `qa` CLI (true PNG, cutout, airborne run, light-cloth air-gap, Sentinels A/B/C, `hole_review`) + 5× chest-shoulder check | [06-qa-sentinels-and-review.md](references/06-qa-sentinels-and-review.md) |
| **Generator Adapters** | Official Gemini API, Flow/CLI runners, Web UI, Meowa, ComfyUI, hand-drawn | Built-in `gemini-2d` (`white`/`chroma_green`/`twilight_purple`), universal handoff, Windows `MAX_PATH` guard, `HARD STOP` | [07-generator-adapters.md](references/07-generator-adapters.md) |
| **HD-2D World Craft** | Full districts, lighting, occlusion, weather, water, ablation | 12 visual laws (`V01–V12`), 26° greybox walkthrough, `1H`/R13, 7 archetypes, 2048² atlases, Protocols A/B/C, 8-frame ablation | [08-hd2d-world-craft-lighting-weather.md](references/08-hd2d-world-craft-lighting-weather.md) |

## 2. Six Non-Negotiable Production Laws

1. **Quote Three Tiers & Pilot One Sample First**: Before any batch generation, present three options — **Tier A (Fast/High-Density)**, **Tier B (Max Quality)**, and **Tier C (Hybrid)** — explicitly listing grid layout, total call count, and hard cost cap. After user approval, produce **1 pilot sample** and verify crispness at target runtime scale before launching the batch.
2. **True 8-Direction Handedness (Zero Horizontal Mirroring)**: Never mirror East-facing humanoid frames (`E/SE/NE`) to fake West-facing frames (`W/SW/NW`); handedness and asymmetric collars must stay physically true. Only high-shoulder symmetric back-slung polearms use a physical `S 0° ↔ N 180°` mirror lock on endpoints.
3. **Green vs. Twilight-Purple Split Order (Lossless)**:
   - Default **`#00B140` Chroma Green**: 2K `cutout_multi_bg(despill=0.85)` → `NEAREST` downscale to logical grid → strip outer strong-green alpha (`G>75, G-max(R,B)>18`) → logical-grid RGB-only B2 clamp (`G <= max(R,B)` on outer 2 rings).
   - Vivid green garments/props (static 2K only) **`#6A359C` Twilight Purple**: 2K `cutout_multi_bg(despill=0.0)` → `NEAREST` downscale → **skip strong-green alpha strip** → outer 2-ring directional RGB-only purple B2 (`258°..288°`).
   - Video pipelines lock **`#00B140` Green only** (never twilight purple). Pure white `#FFFFFF` is for icons/foliage and legacy compatibility only.
4. **True Lossless PNG & Stop-When-Passing**: Re-encode every generator output through `save_true_lossless_png` (verify `\x89PNG\r\n\x1a\n` header; reject JPEG-in-`.png`). Once the visual subject passes and all hard gates return exit code `0`, **stop and deliver** — never burn extra generation rounds chasing `WARN`s or ≤4 px non-face specks visible only at 6× zoom.
5. **5× Chest-Shoulder Anatomy Check & Evidence-First Review**: For every directional attack or weapon pose, crop a 5× chest-shoulder closeup and state: (a) collar orientation, (b) whether the foreground sleeve holds the weapon or is empty, (c) handedness match with reference `F0`. Reject reversed hands immediately; present full-frame dual-background (dark + `#FF00FF` magenta) GIFs, never single-frame cherry-picks.
6. **Rate-Limit / Quota / CAPTCHA `HARD STOP`**: On `429`, quota exhaustion, or CAPTCHA, immediately save completed artifacts, halt execution, and report to the user. Never loop retries, bypass anti-bot challenges, or silently switch to paid channels.

## 3. Unified Offline CLI (`scripts/hd2d_art.py`)

Run `doctor` first to inspect installed Python packages and optional CLI binaries (`ffmpeg`, `blender`, `node`):

```bash
python -B scripts/hd2d_art.py doctor
python -B scripts/hd2d_art.py --help
```

| Subcommand | Role | Key Inputs / Outputs |
| :--- | :--- | :--- |
| `cutout` | Chroma-green / twilight-purple / white cutout & 2K grid split | 2K sheet → lossless RGBA PNGs (`--bg-mode`, `--grid`, `--logical-finish`) |
| `cutout-white` | White-background flood-fill & halo decontamination | Foliage/props/icons → transparent PNG (`--clear-enclosed-whites`) |
| `keyframes` | 4-station static keyframe split, B2, OKLab lock, freeze & `hole_review` | `--job <job.json>` → `standard.png`, `final.png`, `provenance.json`, `delivery_manifest.json` |
| `replay` | Offline SHA-256 checkpoint replay & single-cell sprite sheet patcher (`actual_calls=0`) | `<manifest.json>` (`--face-box`, `--dry-run`) → `frames.png`, `normal.png`, relative receipt |
| `normals` | V2 per-cell volumetric soft normal baker (`A = 128 + (rim_q<<3) + spec_q`) | Sprite sheet → `*_normal.png` (`--cloth-protect auto --align-2x2 auto`) |
| `mask` | Modular character depth/material mask (`--depth-only --la8` or RGBA8) | Albedo sheet → `*_mat_mask.png` |
| `head-offsets` | Per-frame headwear `[dx, dy]` anchor extractor (`tier_128` default) | `--tiers-root <dir>` → `head_offsets.json` |
| `mannequin` | Headless Blender 10×8×5 decoupled pose guide (`--run-style qinggong_c1m/sprint_a_smooth`) | `--head-preset --body-preset --shape --mode --bg-mode --out` |
| `video` | Video turntable/combo/V2V `prepare`, `prep-v2v-base`, `run`, `video-edit`, `compile` | Anchors / `.mp4` → transparent sprite sheet + QA GIF + `qa_report.json` |
| `qa` | Deterministic QA (`inspect-cutout`, Sentinels A/B/C, `airborne_run`, `face-parity`, `audit-delivery`) | Frames / manifest → pass/fail JSON + 4× dual-bg review cards |
| `gemini-2d` | Optional official `google-genai` 2D generator (`white`/`chroma_green`/`twilight_purple`, `1x1..4x4`) | Defaults to `[DRY-RUN]` → pass `--confirm-spend --max-calls <N>` for live calls |
| `glb-check` | Read-only 3D GLB AABB, tris, skew, `--check-uv2`, `--check-geometry`, `--r13-category`, `--json` | `model.glb` (`--fit-rect`, `--r13-category table`) |
| `glb-slim` | UV/submesh-preserving `meshoptimizer` high-poly GLB slimmer (Node) | `--input <glb> --archive-dir <backup> --target-tris 75000` |
| `glb-vram` | Godot 4 GLB companion texture BC7/BC5/BC1 `.import` enforcer | `--root <dir> [--check]` |

Discover exact flags for any subcommand with `python -B scripts/hd2d_art.py <subcommand> --help`.

## 4. Standard Execution Loop & Completion Criteria

1. **Classify & Plan**: Identify asset category (3D / 2.5D / 2D / World Craft), texel tier, background mode, and 3-tier budget quote. Wait for approval on any paid/batch generation.
2. **Generate or Ingest (Out-of-Repo Staging)**: Keep raw 2K masters and video clips in a short ASCII staging path (`< 100` chars on Windows) outside the game repo.
3. **Process & Bake Locally**: Run `cutout`/`keyframes`/`replay` or `video compile` → `normals` (V2) → optional `mask` / `head-offsets` (or `glb-check` → `glb-slim` → `glb-vram` for 3D).
4. **Verify Deterministically**: Run `qa inspect-cutout` and applicable `qa` sentinels (all exit code `0`, `alpha_mismatch == 0`, `interior_hole_px == 0`, boot baseline `180` or airborne `152..180` with row max `180`).
5. **Present Visual Evidence**: Hand off full-frame dual-background (dark + `#FF00FF`) GIFs/cards plus multi-resolution in-engine screenshots (`800×600`, `1280×720`, `1920×1080`) or 8-frame ablation sheets for human sign-off.
