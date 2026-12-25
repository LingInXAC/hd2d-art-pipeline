# 05 · 3D Architecture & Props (Tripo / Blender → HD-2D Pixelized GLB)

Applies to **Category A** solid architectural buildings, bridges, walls, and large collision furniture. For full district layout, 12 Visual Constitution rules (`V01–V12`), 7 architectural archetypes, 2048² 4-family pixel atlases, Protocol A stencil roof fade, and coupled weather/ablation sign-off, read [08-hd2d-world-craft-lighting-weather.md](08-hd2d-world-craft-lighting-weather.md).

## 1. Six Style-Lock Rules (Prevent Plastic 3D Clash with 2D Pixel Sprites)

Even with a runtime pixelization shader (`shaders/godot4/hd2d_surface_pixel.gdshader`), broken source geometry or textures will still look jarring:

1. **Always Include an `albedo_texture`**: Untextured flat-color PBR materials bypass pixel quantization. Export a real `BaseColor` texture (plus optional `Normal` / `RM`), using baseline RGB JPEG or PNG (avoid progressive JPEG when packing GLBs).
2. **Weathered Silhouettes & Soft Bevels (Zero 90° Plastic Blocks)**: Add `0.006–0.018 m` timber/stone edge bevels, roof-tile corrugation, and varied silhouettes across the 7 archetypes (never clone one two-story box across a whole town).
3. **Delit, Desaturated Matte Palette**: Bake soft delit albedo maps (no hard baked directional black cast shadows or modern glossy paint). Keep matte roughness (`~0.94`, `metallic = 0.0`, `specular <= 0.20`) and leave `albedo_tint` neutral for per-scene color harmony.
4. **Strict Miniature Scale (`100 px = 1.0 m`, `1H = 0.9472 m`) & Grounded Origin**:
   - Adult character height: `1H = 0.9472 m` (`tier_128`); standard doorway clearance: `1.15–1.25 m`.
   - Furniture caps (R13): `stool/chair <= 0.78 H`, `couch <= 0.85 H` (seat `0.26–0.35 H`), `table <= 0.62 H`, `brazier <= 0.90 H`, `tall_furniture <= 1.38 H`.
   - Origin sits flush at bottom-center (`Y_min ≈ 0.0`), axes aligned orthogonally to world X/Z (no PCA yaw skew `> 1.5°`), zero negative-determinant mirrored node transforms.
   - Watertight manifold meshes for solid `cull_back` buildings; preserve `UV2` (`TEXCOORD_1`) with `meshes/light_baking = 0` when using atlas material/AO channels.
5. **Signboard & Submesh Discipline**: Only unique landmark buildings get one main front signboard; repeated houses/props stay sign-free. Split signboards/lanterns into `primIndex >= 1` so high-poly simplification never warps text UVs.
6. **Clean Asset Licensing & Naming**: Use only CC0 texture/mesh libraries (e.g., Poly Haven CC0) or original/licensed scans. Use ASCII English object/material names in Blender before exporting `.glb`.

## 2. Standard 5-Step GLB Intake, Slimming & Engine Policy

### Step 1 · Read-Only Geometry, UV2, R13 & Skew Inspection
```bash
# Architectural building check (with UV2, manifold/degenerate geometry, and doorway occlusion fit)
python -B scripts/hd2d_art.py glb-check ./work/inn_raw.glb \
  --fit-rect 1100,1260,360,205 --check-uv2 --check-geometry

# Furniture R13 height cap audit with shareable relative-path JSON output
python -B scripts/hd2d_art.py glb-check ./work/tea_table.glb \
  --r13-category table --unit-h 0.9472 --check-geometry --json
```
Check:
- **Triangle count**: AI high-poly exports (1M–2M tris) must be slimmed before committing to Git.
- **Uncompressed glTF**: Reject Draco/Meshopt-compressed `.glb` exports prior to processing if your inspection/runtime tooling requires raw accessors.
- **`HORIZ_NORMAL_SKEW`**: If `max_abs_skew > 1.5°`, orthorectify XZ yaw in Blender before shipping.
- **`--check-uv2`**: Verifies every primitive retains `TEXCOORD_1` (prevents atlas/AO channel loss).
- **`--check-geometry`**: Flags degenerate triangles, non-manifold edges (`> 2` faces), negative-determinant mirrored nodes, and reports `watertight` status.
- **`--r13-category`**: Enforces `1H` furniture height caps (`stool`, `chair`, `couch`, `table`, `deck`, `brazier`, `censer`, `tall_furniture`, `large`).
- **`WORLD_AABB_MIN.y` & Occlusion Gate**: Verify bottom origin and doorway fade clearance.

### Step 2 · Submesh-Preserving High-Poly Slimming (Node)
One-time setup inside `skills/hd2d-art-pipeline/scripts/glb/`: `npm install`.
```bash
# Always preview with --dry-run first, then run with --archive-dir to back up raw high-poly masters
python -B scripts/hd2d_art.py glb-slim \
  --input ./work/inn_raw.glb \
  --archive-dir ./archive/raw_glbs \
  --target-tris 75000 \
  --dry-run
```
- **Triangle budgets**: Buildings `~75,000` tris; medium statues/rocks `~35,000` tris; small furniture/props `~25,000` tris.
- **Skip rule**: Automatically skips models with `< 150,000` total tris or primary `prim[0] < 40,000` tris (never re-decimate an already clean low-poly Blender mesh).
- **Protection guarantee**: Detaches all `primIndex >= 1` (signboards/trim/lanterns) and small primitives before running `weld` + `meshoptimizer` (`lockBorder: true`) + `prune`, re-inserts them in exact slot order, writes SHA-256 backup manifest, and aborts if AABB drift exceeds `0.015 m`.

### Step 3 · Godot 4 Companion Texture VRAM Compression Policy
```bash
# Audit only (exits 1 if noncompliant)
python -B scripts/hd2d_art.py glb-vram --root ./my_godot_project/art/buildings --check

# Apply BC7/BC5/BC1 rules to .import [params], then re-import in Godot
python -B scripts/hd2d_art.py glb-vram --root ./my_godot_project/art/buildings
godot --headless --path ./my_godot_project --import
```
Slot policy enforced automatically:
- `normalTexture` → **BC5** (`compress/normal_map = 1`, `compress/high_quality = false`)
- `metallicRoughness` / `occlusion` → **BC1** (`compress/normal_map = 2`, `compress/high_quality = false`)
- `baseColor` / `emissive` → **BC7** (`compress/normal_map = 2`, `compress/high_quality = true`)
- All slots: `compress/mode = 2`, `mipmaps/generate = true`, `detect_3d/compress_to = 0`.

### Step 4 · Runtime Pixelization, Roof Cutaway & Caching
Apply `shaders/godot4/hd2d_surface_pixel.gdshader` (`virtual_texels = 580..760`, `roughness_val = 0.94`) to solid hulls, and swap fading roof cutaway proxies to `shaders/godot4/hd2d_roof_smooth_alpha.gdshader` (Godot 4.5+ stencil `231` single-layer fade + `dFdx/dFdy` untangented normal reconstruction). Use region-scoped caches so unused buildings unload when leaving a zone; never stash every `.glb` in an immortal global dictionary.

### Step 5 · Three-View In-Engine Sign-Off
Capture and inspect under the `26°` gameplay camera: (1) full front alongside an active `tier_128` hero, (2) 2× base-contact closeup (zero floating gap, clean ground AO), and (3) rear-occlusion smooth fade check when the hero walks behind the roof/eaves (zero double-blended dark bands).
