# 07 · Generator Adapters, Staging Hygiene & Rate-Limit Guardrails

All local processing, normal baking, Blender pose guiding, offline SHA-256 replay, video compilation, and QA tools in `scripts/` are **100% generator-agnostic**. Pair them with whichever image/video backend fits your budget and platform.

## 1. Pairing Any Generator with This Pipeline

| Backend / Tool | Best Role | Handoff into `hd2d_art.py` |
| :--- | :--- | :--- |
| **Official Gemini API (`google-genai`)** | Batch `2×2` icons, 2.5D foliage (`white`), or 2K `1×1`/`2×2`/`4×2`/`4×4` character sheets (`chroma_green` / `twilight_purple`) | Built-in optional adapter: `python -B scripts/hd2d_art.py gemini-2d generate ...` (defaults to `[DRY-RUN]`; live calls require `--confirm-spend --max-calls <N>`, `GEMINI_API_KEY`, and `pip install ".[gemini]"`) |
| **Web Image Editors / Flow / Midjourney / GPT Image / ComfyUI** | Interactive face locks, native 2K `2×2`/`4×2`/`4×4` grids over `#00B140` green or `#6A359C` twilight purple (guided by `mannequin` PNGs; skip redundant upscaling when native output is already `>= 2K`) | Save raw 2K PNG/JPG to an out-of-repo staging folder → run `cutout`, `keyframes`, or `replay` → `normals` → `qa` |
| **Video I2V / V2V (Omni, Veo, Kling, Wan, Runway)** | 360° turntables, back-slung polearms, multi-hit combos, V2V outfit transfers over `#00B140` green | Run `video prepare` → feed packed 1280×720 green frames to your generator (or pluggable `--runner-cmd`) → run `video compile` → `normals` |
| **Meowa / Dedicated Pixel Animation Services** | Quadruped beasts, split mounts, Dual-Grid terrain tilesets, local-region animated backdrops | Always quote before submit, enforce `--max-credits`, keep output paths `< 100` ASCII chars, convert animated `.webp` to lossless PNG atlas before Godot import |
| **Tripo / Meshy / Blender Native** | Solid 3D buildings, bridges, large collision furniture (`.glb`) | Run `glb-check` (`--check-uv2`, `--check-geometry`, `--r13-category`) → `glb-slim --archive-dir <backup>` → `glb-vram` → `hd2d_surface_pixel.gdshader` |
| **Hand-Drawn Pixel Art (Aseprite / Pyxel Edit)** | Flagship heroes & bespoke polish | Export clean RGBA PNG sheets → run `normals` (V2), `mask`, `head-offsets`, and `qa inspect-cutout` |

## 2. Optional Official Gemini API Adapter (`gemini_api_2d.py`)

```bash
# 1. Export your API key in the current shell only (NEVER commit keys to Git)
export GEMINI_API_KEY="your-key-here"           # macOS / Linux
# $env:GEMINI_API_KEY="your-key-here"           # Windows PowerShell

# 2A. Icons / 2.5D Foliage on solid white #FFFFFF (auto-sliced & halo-cleaned after generation)
# Default is [DRY-RUN] ($0 cost, never reads API key)
python -B scripts/hd2d_art.py gemini-2d generate \
  --preset custom \
  --job-id lantern_props \
  --bg-mode white \
  --grid 2x2 \
  --keys paper_lantern,stone_lantern,brazier,oil_lamp \
  --prompt "Four medieval wooden and stone village lanterns in crisp HD-2D pixel art, slight top-down 2.5D angle"

# 2B. 2K Character Sheet on #00B140 Chroma Green (or --bg-mode twilight_purple for vivid green robes)
python -B scripts/hd2d_art.py gemini-2d generate \
  --preset custom \
  --job-id hero_walk_vol1 \
  --bg-mode chroma_green \
  --grid 4x2 \
  --aspect-ratio 16:9 \
  --image-size 2K \
  --ref ./work/guide_walk_vol1.png \
  --prompt "Follow the exact mannequin poses to paint a crisp HD-2D pixel-art swordsman in dark indigo robes"

# 3. Pass explicit --confirm-spend --max-calls <N> ONLY after verifying the [DRY-RUN] prompt & budget
# python -B scripts/hd2d_art.py gemini-2d generate ... --confirm-spend --max-calls 1

# 4. Hand off non-white / 4x2 / 4x4 raw 2K sheets directly into offline cutout, keyframes, or replay
python -B scripts/hd2d_art.py cutout ./output/hd2d_2d/raw/hero_walk_vol1.png \
  -o ./work/hero_walk_cells --bg-mode chroma_green --grid 4x2 --logical-finish
```

- When `--bg-mode` is `chroma_green` (`#00B140`) or `twilight_purple` (`#6A359C`), or `--grid` is `4x2` / `4x4`, `gemini-2d` skips the legacy white-background icon slicer and prints the exact `cutout` / `keyframes` handoff command.
- Once raw 2K masters are cached locally, re-run post-processing or patch single cells at `$0` cost via `hd2d_art.py replay <manifest.json>`.

## 3. Pluggable Video Runner Configuration (`video_interpolator.py`)

If you use a local safe wrapper CLI for `video run` or `video video-edit`:
- Pass `--runner-cmd /path/to/your-safe-wrapper` or set environment variable `HD2D_VIDEO_RUNNER_CMD`.
- Always run without `--confirm-spend` first to inspect the `[DRY-RUN]` plan and credit cap.
- If you generate `.mp4` clips through a web UI or another API, skip `run` entirely and feed your `.mp4` paths directly into `video compile --config <compile.json>`.

## 4. Operational Hygiene & Safety Guardrails

1. **Out-of-Repo Short ASCII Staging Paths (`< 100` chars on Windows)**:
   - Write raw 2K masters, Blender guides, and `.mp4` videos to a short ASCII folder outside your game repo (e.g., `./work/hero_t8` or `D:/art_stage/hero_t8`) to prevent Windows 260-char `MAX_PATH` errors and keep heavy raw media out of Git history.
2. **Strict Serial Execution per Account**:
   - Never run parallel automated generation jobs against the same provider account/session; space requests cleanly to avoid anti-abuse triggers.
3. **Immediate `HARD STOP` on `429`, Quota Exhaustion, or CAPTCHA**:
   - Save all completed outputs and manifests, stop immediately, and notify the user. Never loop retries, solve/bypass CAPTCHAs, or silently switch to another paid channel without explicit approval.
4. **Never `git rm` Legacy Replaced Assets Blindly**:
   - In production game repos, archive superseded art into an export-excluded archive folder until all runtime references are verified zero.
