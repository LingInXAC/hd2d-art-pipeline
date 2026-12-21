# 04 · 2.5D Foliage, Icons, Quadruped Beasts/Mounts, Live Patches & VFX

## 1. 2.5D Layered Foliage & Scene Props (`~68 px/m`)

- **Generation layout**: Generate 4 coherent variants in a single **`2×2` grid** on pure solid white `#FFFFFF` (or native RGBA transparent PNG where supported) with generous margins so items never touch.
- **Outline rule**: Do **not** add `2×` thick pure-black pixel borders around trees, grass, or props. Keep edges crisp and clean; let `shaders/godot4/hd2d_foliage_wind.gdshader` (`edge_darken_ratio = 0.76`) handle soft silhouette contrast and anti-halo harmony against dark ground scenes.
- **Offline white cutout & halo decontamination**:
  ```bash
  # Single or 2x2 grid foliage (pass --clear-enclosed-whites for hollow leaf canopies)
  python -B scripts/hd2d_art.py cutout-white ./work/trees_2x2.png \
    -o ./work/tree.png --grid 2x2 --clear-enclosed-whites --ring-passes 2 --pixel-art

  # Or use gemini-2d process for automatic 2x2 quadrant slicing + 4x dark/magenta QA contact sheet
  python -B scripts/hd2d_art.py gemini-2d process \
    --input ./work/trees_2x2.png --out-dir ./work/derived \
    --grid 2x2 --keys pine,willow,reed,bush --target-size 0 --strip-interior-white
  ```
- **Runtime wind**: Place 2–3 layered alpha cards per tree in 3D space with staggered `phase_offset`, `anim_fps = 6.5`, `texel_density = 68.0`, and `backlight_strength = 0.20` so trees sway in discrete pixel steps and cast animated 3D shadows.

## 2. Inventory / Equipment Icons (`64×64` Standard)

- Batch 4 related icons per **`2×2`** `1K` sheet (`target_size = 64`, `target_span = 56`, optional `--pixel-snap 64`).
- Inspect the generated 4× dual-background contact sheet (`dark + #FF00FF magenta`) for bright white edge specks or accidental crop clipping.
- Reuse zero-cost engine shaders for rarity borders, glow badges, and palette-shifted tiers rather than generating redundant icon variants.

## 3. Quadruped Beasts & Split-Body Mounts

- **Symmetry exception**: Unlike humanoids (strictly zero West mirroring), symmetric quadruped beasts without asymmetric riders/weapons may mirror horizontal directions to save budget in Tier A/C.
- **Split-Mount Rider Architecture (Prevents Leg Clipping & Outfit Mismatch)**:
  - Bake generic dark riding trousers and boots directly onto the mount torso sprite sheet (horse/donkey/beast).
  - Composite only the rider's **upper body (waist up)** anchored to per-frame saddle bob offsets.
  - This eliminates near-leg/far-leg depth sorting bugs and guarantees every character outfit/headwear renders accurately on horseback without multiplying mount sprite sheets by outfit count.
- **Zero-cost elite variants**: Derive dark/warhorse or elite beast palettes offline via CIELAB/OKLab palette remapping (`core.sprite_sheets.match_palette_cielab` or `shift_vfx_hue_preserve_core`).

## 4. Animated WebP / Local-Region Live Backdrop Patches → Lossless PNG Atlas

- **Engine trap (Godot 4)**: Godot 4's default `.webp` texture import reads **only frame 0** of an animated WebP. Never attach an animated `.webp` directly to a `TextureRect` or `Sprite3D`.
- **Required conversion**: Extract every frame via Pillow into a lossless RGBA PNG sprite sheet (`sheet.png` + `patch_meta.json` with frame count, FPS, and feathered bounding rect), lock `.png.import` to `compress/mode = 0`, `mipmaps/generate = false`, `detect_3d/compress_to = 0`, and drive playback in code/shader with feathered edge blending.
- **Repo hygiene**: Archive raw animated `.webp`/`.mp4` masters `> 5 MB` outside Git; commit only the compiled atlas, `patch_meta.json`, and small preview thumbnail.

## 5. Combat & Ambient VFX (Zero Cloud Cost First)

- Keep character attack sprites **free of baked opaque white slash smears** (`auto_avoid_smear=True`).
- Separate combat VFX into three lightweight layers:
  1. Procedural/shader blade trails anchored to weapon sockets (`weapon_sockets.json`),
  2. Same-silhouette afterimages rendered from the active `tier_128` sprite frame,
  3. Offline procedural pixel VFX / sparks / fire / elemental hue shifts (`core.sprite_sheets.shift_vfx_hue_preserve_core`, which shifts outer glow hue while keeping bright low-saturation white cores pure).
