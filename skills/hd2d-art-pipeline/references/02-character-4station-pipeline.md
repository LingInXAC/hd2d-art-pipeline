# 02 · Four-Station 2D Character Pipeline

This workflow produces consistent, crisp `tier_128` (`192×192`, `128 px` standing, `ground_y = 180`) true-8-direction humanoid sprite sheets with zero West-side mirroring and clean volumetric lighting.

## Station 1 · Purpose Routing & High-Density Grid Packing

Choose the minimal grid that keeps per-cell resolution high (`≥ 384 px` per cell on 2K sheets):

| Task | Grid & Resolution | Notes |
| :--- | :--- | :--- |
| Initial face lock or single-cell patch | `1×1` (`2K`) | Never roll 8 directions one-by-one blindly. If a high-res character portrait exists, drive Volume A directly from it |
| Paired static views (e.g. `S` + `N` + 2 angles) | `2×2` (`1:1`, `≥ 2048px`) | Row 1: `S`, `N`; Row 2: extra views or detail refs. Lock **neutral calm `S` face** as sole facial anchor across all directions (no forced smiles/frowns; `vol_b` appends cropped `S` face as final reference) |
| 8-dir 4-frame walk (standard high clarity) | `4×2` × 4 volumes (`16:9` / `~2752×1536`) | Pairs `(S/SW)`, `(W/NW)`, `(N/NE)`, `(E/SE)`, 4 frames per row, `6.0 FPS` |
| 8-dir 4-frame run (compact) / guard / hit | `4×4` × 2 or `4×2` × 4 (`≥ 2048px`) | Standard 4-frame run plays at `9.5 FPS`; `4×4` **must enforce `≥ 2K`** |
| 8-frame hero run or sweeping melee combo | `4×2` per direction (`16:9`, `≥ 2048px`) | Hero 8-frame run plays at `14.0 FPS`; preserves tall weapon clearance and unbroken `1 px` silver blade ink |
| Idle animation | **0 calls** (local synthesis) | Run `core.sprite_sheets.synthesize_zero_credit_idle_breath(neutral_col=3)` from verified standing frame (0px boot drift, untouched face band) |

**Whole-Body Generation Rule**: Always generate complete whole-body characters with head, neck, and shoulders intact. Never slice heads horizontally off collars (box-neck seam artifact) and never bake a dead scabbard onto empty-hand/polearm base bodies (mount scabbard only when sword is equipped).

## Station 2 · Headless Blender Decoupled Mannequin Pose Guides

For consistent 8-direction silhouettes, short actions, running cycles, and etiquette poses, render 3D pose guides with color-coded limbs (**Right = Coral Orange `#F97316`**, **Left = Sky Cyan `#06B6D4`**) at `12°` orthographic elevation (`26°` camera minus `14°` billboard tilt):

```bash
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/mannequin/mannequin_guide_driver.py -- \
  --mode run_8f --run-style qinggong_c1m \
  --head-preset topknot --body-preset robe \
  --shape young --bg-mode chroma_green --out ./output/guide_run
```

- **Decoupled axes (`10 × 8 × 5 × 10`)**:
  - `--head-preset` (10): `bald | topknot | scholar_cap | bamboo_hat | female_bun | veil_hat | silver_horn | wild_mane | low_cap | twin_buns`
  - `--body-preset` (8): `robe | martial_pants | monk_robe | skirt_robe | fur_mantle | wide_sleeve_robe | cloak_long | cloak_short`
  - `--shape` (5): `young | female | strong | elder | child`
  - `--mode` (10): `movie_slash_4f | scholar_bow_4f | scholar_tea_4f | stand_8dir | walk_4f | run_4f | run_8f | guard_4f | hit_4f | roll_8f`
  - `--pose-json`: Custom 4-row joint target override (see `examples/sample_pose_custom.json`).
- **Dual `1A` Charcoal-Inked Running Mannequins (`--run-style`)**:
  - `qinggong_c1m`: Flowing martial stride (wide arm sweep, airborne lift wave `[0, 0.029, 0.055, 0.026]`) with articulated bare-joint silhouette + `1 px` charcoal (`#232024`) silhouette/depth-occlusion ink (`> 0.08 m` depth delta, never inking eyes).
  - `sprint_a_smooth`: Tucked-elbow athletic sprint (airborne lift wave `[0, 0.026, 0.050, 0.024]`) with the same `1 px` charcoal contour discipline.
  - `legacy`: Classic untagged clothed mannequin run.
  - **Prompt Safety Rule**: When describing bare-joint `1A` guide mannequins to image generators, write *"anatomical articulated wooden/clay artist mannequin"* — **never** write `naked`, `bare`, or `unclothed` (triggers false safety filters).
- **Shared-Baseline Airborne Run Contract**: Keep a shared ground baseline across all frames in a running row so airborne frames float naturally within `152 <= boot_y <= 180` while at least one contact frame per direction lands cleanly at `boot_y == 180`.
- **Hard Framing & Visibility Gates**: `gate()` rejects `world_tip_min_z < 0`, margin `< 4 px`, or `below_boot_px > 36`; `projection_gate()` enforces per-mode safe framing; `veil_gate()` enforces `100%` eye & `>= 85%` face skin visibility on veiled-hat presets.
- **Current coverage note**: Built-in weapon mesh covers one-handed sword; spears/staves/polearms are explicitly flagged unsupported — use Station 3 video pipelines or custom Blender rigs for long polearms.

## Station 3 · Green vs. Twilight-Purple B2 Cutout, OKLab Lock, Keyframes & Offline Replay

Run downscaling **before** logical-grid edge cleanup so JPEG 4:2:0 chroma fringes shrink cleanly to 1–2 logical pixels instead of leaving thick grey/green blocks:

1. **`#00B140` Chroma Green (Default for pale robes, armor, silver blades)**:
   - 2K `cutout_multi_bg(bg_mode="chroma_green", despill=0.85, tol=44.0)` (also punches enclosed chroma pockets `>= 16 px` between arms/legs)
   - `NEAREST` resize to target logical height (`124–130 px`, target `128 px`, alpha binarize at `>= 128`)
   - Logical-grid `strip_strong_green_alpha_fringe` (`G > 75` and `G - max(R, B) > 18`, logged separately)
   - Logical-grid RGB-only **B2** `despill_logical_chroma_edge` (outer 2 cross-eroded rings only: clamps `G <= max(R, B)`, zero Alpha edits, zero interior edits).
2. **`#6A359C` Twilight Purple (Required for vivid green garments / jade bamboo props, static 2K only)**:
   - 2K `cutout_multi_bg(bg_mode="twilight_purple", despill=0.0, tol=44.0)` (**despill MUST be 0.0 at 2K** so green cloth and pale collars keep 100% original hue)
   - `NEAREST` downscale to logical grid
   - **Never run strong-green alpha stripping**
   - Logical-grid outer 2-ring RGB-only **B2** `purple_spill` (`R > G + 10`, `B > G + 10`, hue sector `258°..288°` around `#6A359C` 271°), pulling excess R/B gently toward `G + 8`. Preserves vermilion, cool blue, emerald green, and white collars with 0 alpha edits.
3. **4-Zone Protected OKLab Palette Lock (`core/oklab_color_lock.py`)**:
   - Builds a shared `<= 96`-color palette from the reference idle/keyframe, snapping pixels within OKLab distance `<= 0.075` at blend `0.6`.
   - **Strictly untouched (`0 px` delta enforced by assertion)**: (1) head/face box + upper 46% + warm skin, (2) cool steel/silver blades, (3) high-saturation small ornaments, (4) outer 2-px B2 boundary ring. Zero Alpha changes allowed.
4. **Sentinel C Freeze Order (`scripts/static_keyframes.py`) & Controlled Lower-Body Helpers**:
   - Complete cutout → downscale → B2 → OKLab → freeze `standard.png` + `provenance.json` SHA-256 → apply **only legal integer horizontal translation** `shift_xy` → save true lossless `\x89PNG` `final.png` → inspect `hole_review` & run independent `qa audit-delivery`.
   - Optional explicit zero-cost helpers in `core/sprite_sheets.py` (strictly preserving the upper 40% head band and logging every edited coordinate): `close_narrow_chroma_seams()` (fills enclosed `<= 3 px` wide / `<= 16 px` area lower-body seams with same-frame ink) and `clamp_residual_green_edge()` (clamps `<= 4 px` residual green rim on `chroma_green` only; strict no-op on `twilight_purple`).

```bash
python -B scripts/hd2d_art.py keyframes --job examples/sample_static_job.json --out-dir ./output/static --run-audit
```

5. **Offline SHA-256 Checkpoint Replay & Single-Cell Patching (`scripts/replay_workflow.py`)**:
   - Re-run deterministic 2K → cutout → B2 → OKLab → V2 normal baking from locally cached raw sheets at **zero cloud calls (`actual_calls = 0`)** with SHA-256 verification on `source`, `input`, `references`, `idle.png`, and `base`:
   ```bash
   python -B scripts/hd2d_art.py replay ./work/hero_walk_manifest.json --dry-run
   python -B scripts/hd2d_art.py replay ./work/hero_walk_manifest.json
   ```
   - `task_kind: "single_patch"` splices one repaired cell into an immutable base sheet and asserts byte-for-byte SHA-256 identity on all untouched cells; receipts store only relative paths and skip redundant work on intact re-runs.
   - When patching manually in Python, `build_masked_patch_sheet` + `stitch_patched_cells` also verifies untouched cells via SHA-256, boot baseline `<= 2 px`, height diff `<= 4 px`, and CIELAB delta `<= 8.0`.
6. **Versioned Atomic Release**: Publish updated character packs into `<character_id>/v2/` alongside a new `<character_id>_v2.tres` (`standard_height_px = 128`; record true child heights separately in `delivery_stand_px`), keeping superseded top-level files untouched until zero references remain.

## Station 4 · V2 Volumetric Normals, Modular Depth Masks & M3-ZeroRim

### A. V2 Per-Cell Volumetric Soft Normals (`scripts/bake_normals_v2.py`)
```bash
python -B scripts/hd2d_art.py normals ./output/hero_walk.png \
  --cell-size 192 --cloth-protect auto --align-2x2 auto --qa-preview ./output/normal_qa.png
```
- **Per-cell EDT**: Computes exact 2D Euclidean distance independently per `192×192` cell (prevents frame-to-frame bleed).
- **Alpha Bitmask Contract**: Foreground (`albedo.a >= 128`) packs `A = 128 + (rim_q << 3) + spec_q` (`128..248`, `rim_q ∈ [0..15]`, `spec_q ∈ [0..7]`); transparent background is strictly `(128, 128, 255, 0)`; `alpha_mismatch == 0`.
- **Cloth Protection (`auto` threshold `6%`)**: Clamps large bright yellow/pale robes to cloth `spec_q <= 1` while protecting small metal clasps (`<= 24 px`) and protruding steel/brass blades via `weapon_exempt_mask`, clamping isolated white cloth shoe soles to `<= 1`, and clearing `<= 3 px` outer silhouette metallic flecks.
- **2×2 Pixel-Doubled Alignment (`--align-2x2 auto`)**: Detects strict 2×2 doubled art across 4 phases and averages/renormalizes unit vectors per 2×2 block.

### B. Modular Depth Mask (`scripts/bake_modular_mask.py`) & Head Offsets (`scripts/extract_head_offsets.py`)
- For direct hand-painted outfits without runtime LUT recoloring, bake 2-channel lossless LA8 depth masks (`--depth-only --la8`: body `slot 7 → L=140`, optional high ponytail `slot 10 → L=200`, optional `--front-hand-mask` `slot 12 → L=240`). **P4 Contract**: GPUs expand LA8 to `(L, L, L, A)` so `msk.r == L` — only legal when palette recoloring is disabled. Never auto-segment sleeves.
- Extract per-frame headwear anchors via `head-offsets` (defaults to `--primary-tier tier_128`, validating exact `(8 * cell, n_cols * cell, 4)` sheet dimensions); ground-aligned projection between `256/240` master space and `192/180` `tier_128` space is `hcx = 96 + (ax - 128) * (2/3)`, `hcy = 180 - (240 - ay) * (2/3)` (never naive `0.75` scaling, which drops headwear by `11 px`).

### C. Runtime `M3-ZeroRim` Lighting (`shaders/godot4/hd2d_character_volume_m3.gdshader`)
Default production parameters: `use_m3_lighting = true`, `rim_strength = 0.0`, `grounding_ao = 0.24`. Wave 1A adds AgX-calibrated hyperbolic highlight compression (`slope / (1.0 + 0.50 * lum)`), directional bright-albedo damping, optional `sharp_cell_enabled` premultiplied border smoothing (keeping ink/blades/normals nearest-neighbor), and optional single-event `blade_glint_enabled` specular reflections. Broadcast `daylight_warm_tint` per time of day (Day `(1.03, 0.96, 0.82)`, Dusk `(1.04, 0.94, 0.78)`, Night `(0.88, 0.94, 1.06)`).
