# Standalone Godot 4 HD-2D Reference Shaders

These four `.gdshader` files are **100% self-contained** (zero external `.gdshaderinc` includes or project `global uniform` dependencies) so you can drop them directly into any Godot 4 HD-2D project.

| Shader | Asset Category | Engine Req | Pairs With Tool | Key Defaults |
| :--- | :--- | :--- | :--- | :--- |
| `hd2d_character_volume_m3.gdshader` | 2D Characters / NPCs / Interactive Targets | Godot 4.3+ | `bake_normals_v2.py` | `use_m3_lighting = true`, `rim_strength = 0.0`, `grounding_ao = 0.24`, `sharp_cell_enabled = false`, optional `blade_glint_enabled` |
| `hd2d_foliage_wind.gdshader` | 2.5D Layered Trees / Grass / Bushes | Godot 4.3+ | `cutout_clean.py` / `gemini_api_2d.py` | `anim_fps = 6.5`, `texel_density = 68.0`, `edge_darken_ratio = 0.76`, clean solid-canopy alpha-scissor (zero canopy hole-punching) |
| `hd2d_surface_pixel.gdshader` | 3D Buildings / Bridges / Hard Props (`.glb`) | Godot 4.3+ | `glb/check_glb.py`, `glb/slim_highpoly_glb.mjs` | `virtual_texels = 580.0`, `roughness_val = 0.94`, `ground_ao_strength = 0.26` |
| `hd2d_roof_smooth_alpha.gdshader` | Architectural Roof Fade Proxies (Protocol A) | Godot 4.5+ (`stencil_mode`) | `glb/check_glb.py --check-uv2` | `stencil_mode ... 231`, `depth_draw_never`, `roof_alpha` (`1.0 -> 0.22` over `0.24 s`), `dFdx/dFdy` untangented normal reconstruction |

## Critical Import Settings (Godot 4)

For **character sprites and `_normal.png`** paired with `hd2d_character_volume_m3.gdshader`:
- `compress/mode = 0` (Lossless)
- `compress/normal_map = 0` (Disabled — custom tangent XYZ + packed Alpha bitmask unpacked manually)
- `mipmaps/generate = false`
- `process/fix_alpha_border = false` (Critical: prevents alpha bleeding from corrupting `A = 128 + (rim_q << 3) + spec_q`)

For **3D architectural `.glb` files** carrying `UV2` (`TEXCOORD_1`) material/AO channels:
- Set `meshes/light_baking = 0` in the `.glb.import` file so Godot does not overwrite `UV2`, and audit with `hd2d_art.py glb-check model.glb --check-uv2`.

## Wave 1A Character & Occlusion Highlights

- **AgX Shoulder Calibration (`hd2d_character_volume_m3.gdshader`)**: `hd2d_m3_finish()` uses hyperbolic shoulder rolloff `slope / (1.0 + 0.50 * lum)` paired with directional bright-albedo damping in `light()`, preserving shadow cloth folds without blowing out highlights under AgX tonemapping.
- **Sharp Cell Border Reconstruction (`sharp_cell_enabled`)**: Smooths narrow sub-texel color borders inside the active `atlas_uv_rect` while locking ink outlines, metallic blades, and normal lookups strictly to the exact nearest-neighbor cell center.
- **Single-Event Blade Glint (`blade_glint_enabled`)**: Supply a per-frame `blade_mask` texture, `blade_axis`, and `blade_progress` (`0 -> 1`) to sweep one physically attenuated specular reflection across a blade with zero persistent emission.
- **Day/Dusk/Night Tint Sync**: Broadcast `daylight_warm_tint` to active character materials:
  - **Day**: `Vector3(1.03, 0.96, 0.82)`
  - **Dusk**: `Vector3(1.04, 0.94, 0.78)`
  - **Night**: `Vector3(0.88, 0.94, 1.06)`
- **Stencil-Locked Roof Fade (`hd2d_roof_smooth_alpha.gdshader`)**: Swap fading roof proxies to this shader under a single occlusion controller (Protocol A) so multi-tiered eaves fade smoothly without double-blending into dark overlapping bands.
