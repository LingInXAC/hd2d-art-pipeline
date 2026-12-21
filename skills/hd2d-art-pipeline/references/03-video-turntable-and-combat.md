# 03 · Video Turntable, Back-Slung Polearm, Combat & V2V Compilation

Use `scripts/video_interpolator.py` (`python -B scripts/hd2d_art.py video ...`) for smooth 360° character turntables, back-slung long polearms, multi-hit melee combos, and V2V outfit transfers. The `prepare`, `prep-v2v-base`, and `compile` subcommands run **100% offline** on any green-screen `.mp4` (from Veo, Omni, Kling, Wan, Runway, etc.).

## 1. Six Production Rules for Video-to-Sprite Pipelines

1. **Choose Two-Segment 180° vs. Four-Segment 90° Routing**:
   - **Back-slung polearms, long ponytails with depth overlap, or missing true `E/W` side masters** → Use **two free 180° arcs** (`S 0° → N 180°` via right + `N 180° → S 0°` via left). Extract clean `0 px`-gap true side views (`E/W`) first (`measure_back_gap_rows == 0`), rather than hand-pasting fake side views into I2V.
   - **No back-weapon depth conflict + already verified `S/E/N/W` masters requiring pixel-locked side faces** → Use **four 90° arcs** (`S→E→N→W→S`).
   - **Avoid**: single-image `S→S` 4s direct spins (severe anime side-face drift) and multi-image R2V turntable guesses (scale zoom + pendulum direction drops).
2. **Video Chroma Lock = `#00B140` Green Only**:
   - Video interpolation **always** uses solid `#00B140` green screen — **never `#6A359C` twilight purple** (purple collides with chroma-ID mask hues `258°..336°`).
   - If a character wears vivid green cloth or carries a green bamboo staff, temporarily recolor to neutral/warm wood before video generation and shift back after green-screen keying.
3. **Symmetric High-Shoulder Polearm Endpoint Mirror Lock & Human Gate**:
   - For symmetric back-slung polearms extending above the shoulder (e.g., symmetric spearhead or ringed monk staff), the `N 180°` endpoint projection of the weapon is physically the horizontal mirror of `S 0°`. Anchor `N 180°` from a mirrored `S 0°` weapon overlay so the north seam has 0% weapon jump. (Exemptions: short weapons below shoulder line, asymmetric single-edge blades/lutes, strong one-sided specular blades.)
   - `prepare` runs `--weapon-tip-parity auto` (enforcing area diff `<= 12%`, length diff `<= 2.5 px`, luma diff `<= 18`, mirrored tip drift `<= 4.0 px`) and outputs **`endpoint_parity_4x.png` (`S | flip(S) | N`)** for human approval **before** spending video credits.
   - If either `S` or `N` endpoint changes, re-run **both** 180° arcs together; never splice a new half-arc onto an old half-arc.
4. **Independent Real-Weapon Combat Passes (`3B` Strategy)**:
   - Shoot each weapon class (sword, spear, short staff, long staff, unarmed) with its own authentic real-weapon choreography rather than trying to reuse one proxy-rod motion across radically different weapon grips.
   - Never run a Cartesian product of `all outfits × all weapons` in video; shoot one canonical clean base combo per weapon, then transfer outfits via V2V or modular compositing.
5. **Pre-V2V Base Trimming (`prep-v2v-base`), Phase Retiming & Stance IoU**:
   - Before feeding a combat clip into `video-edit` (V2V outfit transfer), run offline `prep-v2v-base` so weapon sheathing finishes by `<= 5.15 s` with `>= 0.55 s` quiet stance hold (`IoU(f0, f_last) >= 0.98`), preventing V2V lag from truncating the recovery animation.
   - Default clean presets (`wuxia_clean` / `jade`) enable `auto_avoid_smear=True` to strip opaque white AI smear arcs (add crisp engine VFX separately via weapon sockets).
   - Multi-hit combos use `retime_combo_phase_anchors()` to lock contact frames exactly onto target columns (e.g. `3/11/19` for 3-hit 24f combos, `3/11/19/27` for 4-hit 32f polearm combos; `0` column error), verify every segment end frame `f7` returns to stance with **`IoU >= 0.85` and centroid drift `<= 4.0 px`**, and enforce zero intersection with `hard_avoid_ranges`.
6. **Hard Dry-Run & Per-Clip Credit Caps**:
   - `run` and `video-edit` default to **`[DRY-RUN]`**. Real execution requires explicit `--confirm-spend --max-credits-per-clip <N>` capped to duration (`3s <= 9`, `6s <= 18`, `7s <= 21`, and never exceeding dry-run quote).

## 2. Standard Five-Stage Command Sequence

Keep all working directories in short ASCII paths (`< 100` chars on Windows):

```bash
# 1. Pack #00B140 green-screen 1280x720 canvases + verify endpoint parity (add --action-kind combat for high swings)
python -B scripts/hd2d_art.py video prepare \
  --inputs ./work/s.png ./work/n.png \
  --out-dir ./work/packed \
  --scale 3 --width 1280 --height 720 --min-top-margin 210 --bottom-margin 72

# 2. (V2V only, 0 cost) Trim base combat video so recovery finishes cleanly before end
python -B scripts/hd2d_art.py video prep-v2v-base \
  --input ./work/base_6s.mp4 \
  --out ./work/base_v2v_ready_6s.mp4 \
  --out-strip ./work/v2v_trim_strip.png

# 3. Optional pluggable runner execution (omit --confirm-spend first for [DRY-RUN])
# Configure --runner-cmd or HD2D_VIDEO_RUNNER_CMD, OR generate MP4s externally and jump straight to step 4.
python -B scripts/hd2d_art.py video run \
  --manifest ./work/manifest.json \
  --project <PROJECT_ID> \
  --runner-cmd <PATH_TO_SAFE_RUNNER> \
  --max-credits-per-clip 9

# 4. Compile MP4(s) -> transparent 192x192 sheet (ground_y=180) + dual-seam & stance IoU gates + dual-bg QA GIF
python -B scripts/hd2d_art.py video compile \
  --config examples/sample_video_compile.json

# 5. Bake V2 soft normals immediately after compile
python -B scripts/hd2d_art.py normals ./work/compiled_sheet.png --cloth-protect auto --align-2x2 auto
```

## 3. Compile Acceptance Checklist

Verify `qa_report.json` and the generated dual-background QA GIF before engine integration:
- `total_strong_green_px == 0`
- `has_adjacent_duplicate == false`
- `north_seam` and `south_seam` weapon ROI area/luma jump `<= 20%` (exit code `2` blocks broken seams)
- Contact frames match target hit columns (`0` column error) and `f7` stance return `IoU >= 0.85` / offset `<= 4.0 px`
- Inclusive boot baseline locked at `align_foot_y = 180` (`0 px` drift)
- Zero clipped weapon tips at top/side frame borders (`prepare --action-kind combat` enforces top `210 px` / side `220 px` padding)
