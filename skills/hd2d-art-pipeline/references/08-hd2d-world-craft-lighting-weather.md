# 08 · HD-2D World Craft, Pixel Atlases, Lighting, Occlusion & Weather

End-to-end architectural and rendering discipline for cohesive HD-2D worlds — bridging 3D miniature architecture, 2.5D layered foliage, and `tier_128` 2D characters under a single `26°` gameplay camera.

---

## 1. Twelve Visual Constitution Rules (`V01–V12`) & Camera Law

Lock the **gameplay camera** before authoring a single building or shader:
- **Camera Contract**: `26°` pitch, `24°` vertical FOV (`KEEP_HEIGHT`), miniature scale `100 px = 1.0 m`, adult character height `1H = 0.9472 m` (`tier_128`: `135.16 px/m`), world/architecture pixel density `68 px/m` (~1:2 foreground-to-environment contrast).
- **Gameplay Camera Is Sole Sign-Off**: Never approve assets solely from free-orbit Blender turntables or top-down maps; judge silhouettes, roof spacing, doorways, and occlusion strictly through the live `26°` gameplay framing.

| Rule | Core Mandate |
| :--- | :--- |
| **V01** | **Foreground-to-World 2:1 Texel Hierarchy**: Characters read crisp at `~135 px/m`; buildings/props stay at `~68 px/m` matte pixel grain so sprites pop cleanly without busy background noise. |
| **V02** | **Single Source of Scale (`1H = 0.9472 m`)**: Derive doorways (`1.15–1.25 m`), eaves, and every piece of furniture from `1H` — never eyeball random meter sizes per artist. |
| **V03** | **Zero Cloned Two-Story Boxes**: Differentiate landmarks, shops, dwellings, gateways, courtyards, and waterfront structures via the 7 architectural archetypes (§3). |
| **V04** | **Readable Negative Space & Sightlines**: Keep main streets wide enough for unobstructed `26°` traversal; never stack foreground roofs over critical doorways or interactables. |
| **V05** | **Watertight Silhouettes & Soft Bevels**: Solid `cull_back` hulls require clean manifold geometry and `0.006–0.018 m` edge bevels; never ship razor-sharp 90° cubes or single-sided paper walls. |
| **V06** | **Delit Matte Materiality**: Keep architectural surfaces matte (`roughness ~0.94`, `metallic = 0.0`, `specular <= 0.20`), reserving crisp specular glints strictly for wet stone, water, and weapon steel. |
| **V07** | **Pixel-Locked Atlases Without Mip Seams**: Pack recurring trims/tiles/wood into `2048²` pixel atlases with explicit gutters and compute screen-space UV derivatives (`dFdx`/`dFdy`) *before* UV wrapping. |
| **V08** | **Single-Writer Occlusion (Protocol A)**: One central controller owns roof cutaway/fade states with generation guards; never let competing shaders or distance hacks double-blend overlapping eaves into black ghosts. |
| **V09** | **No Canopy Hole-Punching**: Never carve Bayer/alpha holes through tree canopies around the player; keep foliage silhouettes solid and reveal occluded actors via a `2 px` inverse-depth silhouette pass. |
| **V10** | **AgX-Calibrated Character Lighting**: Tone-map scenes in AgX and apply hyperbolic shoulder compression (`hd2d_m3_finish`) on characters so dark cloth folds keep detail while bright highlights never blow out. |
| **V11** | **Coupled Physical Weather (Protocols B/C)**: Drive rain wetness, snow accumulation, wind sway, and cloud shadows from one weather publisher plus a linear physical rain-shelter height map so overhangs stay dry. |
| **V12** | **8-Frame Same-Camera Ablation Sign-Off**: Validate every lighting/weather wave by capturing 8 identical camera shots (Full + `L1`–`L7` toggled off one by one) to prove every layer adds real value without artifacts. |

---

## 2. Offline 26° Greybox Layout & 4-Angle Walkthrough Method

Before sculpting high-detail buildings or painting final textures, run a **zero-art-cost greybox walkthrough**:
1. **Block Out Streets, Footprints & Heights**: Place plain untextured boxes matching exact `1H` proportions, doorway anchors (`front_facade_z <= door_player_z`), stair rises, and district palette color codes.
2. **Walk Four Core Views at `26°` Pitch**:
   - **Street Traversal**: Confirm `>= 2.0H` clear walking lanes and unbroken sightlines to landmarks.
   - **Doorway Entry**: Verify the front eave does not prematurely fade when standing at the threshold, yet fades cleanly once behind the facade.
   - **District Boundary**: Confirm clear color-temperature separation between adjacent zones (e.g., warm timber market vs. cool slate courtyard).
   - **High-Elevation / Stair Vantage**: Check that elevated terraces expose lower street facades cleanly without clipping or awkward framing.
3. **Iterate Greybox First**: Fixing a cramped plaza or misaligned doorway takes 2 minutes in greybox and 2 days after textures and collisions are baked.

---

## 3. Blender Scale, R13 Furniture Caps & 7 Architectural Archetypes

### A. R13 Furniture Height Caps (`1H = 0.9472 m`)
Audit every furniture `.glb` with `hd2d_art.py glb-check <model.glb> --r13-category <cat> --check-geometry --check-uv2 --json`:

| Category (`--r13-category`) | Max Top Height | Meter Cap (`1H = 0.9472 m`) | Notes |
| :--- | :--- | :--- | :--- |
| `stool` / `chair` | `<= 0.78 H` | `<= 0.739 m` | Backrest included; seat sits comfortably below knee/hip |
| `couch` | `<= 0.85 H` | `<= 0.805 m` | Seat cushion height strictly `0.26–0.35 H` (`0.246–0.332 m`) |
| `table` / `deck` | `<= 0.62 H` | `<= 0.587 m` | Measured to tabletop surface excluding decorative dishes/props |
| `brazier` / `censer` | `<= 0.90 H` | `<= 0.852 m` | Rim height excluding particle flame/smoke |
| `tall_furniture` / `large` | `<= 1.38 H` | `<= 1.307 m` | Cabinets, bookshelves, screens, racks |

### B. Geometry & Silhouette Discipline
- **Bevels & Thickness**: Apply `0.006–0.018 m` edge bevels on timber beams, plinths, and stone steps; never leave `0.0 m` razor corners or zero-thickness walls on `cull_back` shells.
- **Zero Mirror Inversion**: Never leave negative-determinant transforms (`scale = (-1, 1, 1)`) on exported nodes (`--check-geometry` catches `neg_det_nodes`, degenerate triangles, and non-manifold edges).
- **Four-Tier Tree Canopies**: Build 2.5D/3D trees from staggered silhouette clusters (trunk + lower boughs + mid-crown + sunlit tip) rather than flat lollipop discs.

### C. Seven Anti-Shortcut Architectural Archetypes
Every town or district should combine distinct silhouettes instead of reskinning one box:
1. **Landmark Hall / Gatehouse**: Multi-tier hip-and-gable roof, elevated stone plinth, recessed portico, single centered signboard (`primIndex >= 1`).
2. **Arcade / Shopfront**: Open ground-floor counter/awning bay, upper lattice balcony, hanging lantern brackets, clear street-side threshold.
3. **Courtyard Dwelling**: Lower ridge line, enclosing perimeter wall + side gate, pitched gable ends, matte roof tiles, zero signboard clutter.
4. **Tower / Pavilion**: Vertical multi-eave or octagonal/square silhouette with open balustrade and deep overhanging cornice.
5. **Waterfront / Stilted Structure**: Pier pilings descending cleanly into riverbed (`Y < 0`), timber deck overhang, damp lower masonry skirt.
6. **Stone Bridge / Retaining Wall**: Corbelled arch or stepped buttresses, weathered coping stones, grounded base skirts eliminating terrain gaps.
7. **Open-Air Shed / Stall / Ruin**: Exposed post-and-beam framing, asymmetrical thatch/cloth awning, clutter props anchored flush to ground.

---

## 4. `2048²` Four-Family Pixel Atlases & `UV2` Preservation

Instead of scattering dozens of unique `2048²` textures per building, pack architectural surfaces into **4 shared `2048²` pixel-art atlas families** (e.g., Roof & Tile, Timber & Joinery, Masonry & Plaster, Accent & Trim):

| Layout | Tile Resolution | Padding Gutter | Best For |
| :--- | :--- | :--- | :--- |
| **Standard `4×4`** | `480 × 480 px` | `16 px` per side | General planks, plaster, lattice, carved panels |
| **Heavy-Mip `4×4`** | `448 × 448 px` | `32 px` per side | High-contrast roof ridges, stone masonry prone to mip bleed |
| **Hero `2×2`** | `960 × 960 px` | `32 px` per side | Broad courtyards, hero facades, ornate doors |

**Critical Shader & Import Rules**:
- **Derivative-Before-Wrap**: Always evaluate `vec2 du = dFdx(uv); vec2 dv = dFdy(uv);` on continuous mesh UVs *before* `fract()` / atlas tile remapping, then sample with `textureGrad(..., du, dv)`. Computing derivatives after `fract()` creates bright 1-pixel hardware seam lines along tile boundaries.
- **Preserve `UV2` (`TEXCOORD_1`)**: Encode per-face material class / baked AO / window flags in `UV2`, set Godot `.glb.import` `meshes/light_baking = 0` so the engine does not overwrite `UV2` with lightmap UVs, and verify with `hd2d_art.py glb-check model.glb --check-uv2`.
- **Material Boundaries & Warm Windows**: Separate the 7 architectural surface classes (timber, roof tile, masonry, plaster, metal, lattice, paper pane) cleanly; drive paper windows with a 5-layer model (paper grain, lattice silhouette, warm interior glow, subtle hearth flicker, dusk/night curve) instead of flat emissive rectangles.

---

## 5. Wave 1A Lighting, AgX Calibration & Protocol A Occlusion

### Protocol A · Single-Writer Occlusion & Stencil Roof Fade
- **Single-Writer Generation Guard**: Only one occlusion controller updates roof/wall proxy fade alphas, tagging transitions with an integer generation token so overlapping enter/exit events never race.
- **Smooth `0.24 s` Cutaway (`0.20–0.25` floor)**: Fade occluding roof layers smoothly over `0.24 s` down to `0.20–0.25` alpha (keeping architectural context readable).
- **Zero Double-Blend Ghosts**: Assign `shaders/godot4/hd2d_roof_smooth_alpha.gdshader` to fading roof proxies. Its `stencil_mode read, write, compare_not_equal, 231` + `depth_draw_never` guarantees each screen pixel blends **at most one** roof layer, eliminating dark overlapping eave ghosts, while `dFdx/dFdy` screen-space basis reconstruction preserves surface relief even on untangented or procedural meshes.
- **Continuous Doorway Light Handoff**: Blend exterior sun factor `f * (1.0 - h)` with interior hearth factor `h` continuously across doorway thresholds (`h ∈ [0, 1]`) so lighting never snaps when stepping inside.
- **Canopy / Archway Silhouette**: Keep `shaders/godot4/hd2d_foliage_wind.gdshader` free of character hole-punching; render hidden actors behind dense foliage or bridge arches using a subtle `2 px` inverse-depth silhouette pass.

### Character AgX Shoulder & Edge Reflection
- `shaders/godot4/hd2d_character_volume_m3.gdshader` uses hyperbolic shoulder compression `slope / (1.0 + 0.50 * lum)` in `hd2d_m3_finish()` plus directional bright-albedo damping under AgX, optional `sharp_cell_enabled` premultiplied border smoothing (keeping ink, metallic blades, and normal lookups strictly nearest-neighbor), and optional single-event `hd2d_edge_reflection` blade glints (zero persistent emission).

---

## 6. Coupled Weather Ecosystem (Protocols B/C) & 8-Frame Ablation

### Protocols B & C · Physical Rain Shelter, Weather Publisher & Water Clocks
- **Rain-Shelter Height Map (Protocol B)**: Bake an orthographic linear `RGBA8` world shelter texture storing canopy/roof heights as `code = 1 + round(clamp(h, 0, 8) * 253 / 8)` (`0` = open sky). Shaders sample the map in world XZ: surfaces below shelter height stay dry under rain/snow; puddles and ripples appear strictly on exposed ground.
- **Single Weather Publisher (Protocol C)**: Broadcast rain wetness, snow cover, independent `snow_fall_rate`, world XZ `wind_dir`, cloud-shadow drift, and stepped animation time from one authority so terrain, buildings, foliage, water, and actors stay synchronized.
- **Three-Clock Stepped Water Rhythm**: Separate animated water into 3 stepped clocks matching HD-2D pixel aesthetics:
  - **3 FPS**: Gentle pond/lake shimmer & ambient puddle ripples
  - **7 FPS**: Flowing brooks, canals, and river currents
  - **9 FPS**: High-energy waterfalls, sluices, and plunge foam.

### 8-Frame Same-Camera Ablation Sign-Off
Before signing off a world lighting/weather milestone, lock a representative `26°` gameplay camera and capture **8 identical PNG frames**:
1. **`F0` (Full Stack)**: All lighting, occlusion, weather, foliage, and character shaders enabled.
2. **`F1` (No Directional Cloud Shadows)**
3. **`F2` (No Wetness / Snow Surface Response)**
4. **`F3` (No Warm Window / Local Lantern Pools)**
5. **`F4` (No Distance Mist / Atmospheric Depth)**
6. **`F5` (No Character M3 Soft Volume / Grounding AO)**
7. **`F6` (No Foliage Wind / Canopy Sun Gaps)**
8. **`F7` (Unlit / Base Albedo Reference)**

Compare adjacent pairs (`F0` vs `F1..F7`) side-by-side: every enabled layer must provide clear readability improvement without washing out silhouettes, blowing out AgX whites, or introducing double-darkened shadows.
