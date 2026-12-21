# Standalone Godot 4 HD-2D Reference Shaders

These three `.gdshader` files are **100% self-contained** (zero external `.gdshaderinc` includes or project global uniforms) so you can drop them directly into any Godot 4.3+ HD-2D project.

| Shader | Asset Category | Pairs With Tool | Key Defaults |
| :--- | :--- | :--- | :--- |
| `hd2d_character_volume_m3.gdshader` | 2D Characters / NPCs / Interactive Targets | `bake_normals_v2.py` | `use_m3_lighting = true`, `rim_strength = 0.0`, `grounding_ao = 0.24`, `atlas_uv_rect` |
| `hd2d_foliage_wind.gdshader` | 2.5D Layered Trees / Grass / Bushes | `cutout_clean.py` / `gemini_api_2d.py process` | `anim_fps = 6.5`, `texel_density = 68.0`, `edge_darken_ratio = 0.76`, `backlight_strength = 0.20` |
| `hd2d_surface_pixel.gdshader` | 3D Buildings / Bridges / Hard Props (`.glb`) | `glb/check_glb.py`, `glb/slim_highpoly_glb.mjs` | `virtual_texels = 580.0`, `roughness_val = 0.94`, `ground_ao_strength = 0.26` |

## Critical Import Settings (Godot 4)

For **character sprites and `_normal.png`** paired with `hd2d_character_volume_m3.gdshader`:
- `compress/mode = 0` (Lossless)
- `compress/normal_map = 0` (Disabled — we unpack custom tangent XYZ + packed Alpha bitmask manually)
- `mipmaps/generate = false`
- `process/fix_alpha_border = false` (Critical: prevents alpha bleeding from corrupting `A = 128 + (rim_q << 3) + spec_q`)

For **day/dusk/night tint syncing** on `hd2d_character_volume_m3.gdshader`, broadcast `daylight_warm_tint` once per frame to active materials:
- **Day**: `Vector3(1.03, 0.96, 0.82)`
- **Dusk**: `Vector3(1.04, 0.94, 0.78)`
- **Night**: `Vector3(0.88, 0.94, 1.06)`
