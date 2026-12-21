# 01 · HD-2D Asset Taxonomy, Dual Texel Density & 3-Tier Budget Gating

## 1. The Three-Category HD-2D Split

Never blur asset categories — using 3D for wispy trees or 2D for solid stone buildings breaks visual cohesion and wastes budget:

| Category | Use For | Authoring & Runtime Strategy | Never Do |
| :--- | :--- | :--- | :--- |
| **A · 3D Pixelated Geometry (`.glb`)** | Solid wood/stone architecture, bridges, wells, fences, walls, large collision furniture (beds, counters, stoves, shelves) | High-poly Tripo or clean native Blender → submesh-preserving `glb-slim` → runtime pixelization shader (`hd2d_surface_pixel.gdshader`) | Never paint flat 2D facades over buildings that already have crisp 3D depth; never convert wispy trees into solid 3D clay blobs |
| **B · 2.5D Layered Alpha Cards** | Trees, reeds, grass tufts, bamboo leaves, shrubs, flower clusters | Cutout & white-halo-cleaned 2D pixel transparent layers placed in 3D depth + stepped `6.5 FPS` wind shader (`hd2d_foliage_wind.gdshader`) casting real 3D shadows | Never add `2×` thick pure-black outlines around midground foliage |
| **C · 2D Volumetric Sprites** | All playable heroes, companions, NPCs, interactive combat targets (e.g., training dummies with hit-flash/knockback), quadruped beasts/mounts, and small tabletop props (`< 0.4 m`) | Hand-painted/AI-assisted 2D pixel sprites + V2 packed volumetric soft normal map (`bake_normals_v2.py`) + `M3-ZeroRim` lighting shader | Never mix static 3D lookalike dummies with interactive 2D combat targets in the same arena; never use `Alpha=255` flat normal maps on characters |

## 2. Dual-Layer Texel Density & Physical Outline Alignment

A common HD-2D pitfall is mismatched outline weight between high-res foreground characters and lower-res environments. Lock two complementary densities under a `26°` narrow-FOV miniature diorama camera (`100 gameplay px = 1.0 m`, billboard tilt `-14°`):

- **Foreground Interactive Character Tier (`tier_128` canonical preset)**:
  - **Cell**: `192 × 192 px`
  - **Standing Height**: `128 px` (`0.947 m` world height → **`135.16 px/m`**, `pixel_size = 0.00739844 m`, `3.0` head-to-body ratio)
  - **Inclusive Boot Baseline**: `ground_y = 180` (`int(foreground_ys.max()) == 180`, error `0 px`). This embeds the bottommost sole row 1 texel (`~7.4 mm`) into the ground plane when anchored at `(180 - 96) * pixel_size`, eliminating floating feet. Never "fix" this to `180.5` or `181`.
  - **Archive Master**: Keep `256 × 256 px` masters (`192 px` standing, `ground_y = 240`) strictly outside the runtime package; ship only the active runtime tier (do not compile dead-weight unused tiers).
  - **Outline**: Crisp `1 px` dark ink outline (`~0.74 cm` world width, `~1.04` screen px at 1080p).
- **Midground / Environment Tier (3D Buildings, 2.5D Foliage, Ground Tiles, VFX)**:
  - **Density**: **`~68 px/m`** (dynamic calligraphic signboards may run `135–200 px/m` for readability).
  - **Outline Harmony**: Keep midground silhouettes softly darkened (`edge_darken_ratio = 0.76`) rather than `2×` thick hard black borders so visual edge weight matches the `~0.74 cm` foreground ink line.
  - **Three-Resolution Anti-Moiré Check**: Inspect every new 2D/2.5D asset alongside a `tier_128` character at **`800×600`**, **`1280×720`**, and **`1920×1080`** to verify crisp 1080p detail and zero moiré shimmer at `800×600`.

## 3. Three-Tier Budget Gating & One-Sample Pilot Protocol

Before executing any batch generation task, present a concise comparison table and wait for user selection:

| Tier | Strategy | Typical Use Case |
| :--- | :--- | :--- |
| **⚡ Tier A · High-Efficiency** | High-density 2K grids (`4×4` / `4×2` / `2×2`) + 100% local 0-cost derivation (slicing, `col 3` micro-breath idle, palette variants, V2 normals, procedural shaders) | Rapid production, crowd NPCs, icons, foliage, common enemies |
| **💎 Tier B · Maximum Quality** | Dedicated high-res multi-volume renders + video-interpolated 360° turntables / signature combos / true pixel loop animations | Hero flagship animations, main companions, showcase bosses, landmarks |
| **🌟 Tier C · Hybrid Sweet Spot** | Tier A high-density base + localized `--patch-cells` fixes; reserve Tier B video/custom passes strictly for 1–2 focal actions or hero centerpieces | Default daily production balance (~20–30% of Tier B cost) |

**Mandatory fields in every quote**:
1. Channel & model name
2. Grid layout (`1×1`, `2×2`, `4×2`, `4×4`) and target resolution (`2K` required for `4×4` / `4×5`)
3. Exact image/video call count and estimated cost/credits + hard cap
4. **Pilot-first commitment**: Generate **1 sample sheet**, run local cutout + normal bake, and verify at target runtime scale before committing the batch. Immediately reject any external preset/template whose native height falls below your runtime tier (`< 128 px` for `tier_128`).

**Recommended per-character image call caps** (including retries):
- Ambient town NPC: `≤ 3–4` calls (or `8` base / `≤ 11` hard cap for full 4-state stand/walk/run reset)
- Playable companion (4 states): `≤ 7–9` calls (or `14` base / `≤ 18` hard cap for 8-frame run + full 8-dir reset)
- Flagship hero archetype base: `≤ 14–18` calls
