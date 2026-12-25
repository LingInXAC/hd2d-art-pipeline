# 06 · Deterministic QA Sentinels & Evidence-First Visual Review

Never ship an asset on gut feeling or a single cherry-picked frame. Run deterministic machine gates first, then perform calibrated visual inspection.

## 1. Deterministic Machine Gates (`scripts/qa_inspector.py`)

### Gate A · True PNG Header, Magenta Leak, Cloth Mask & White Islands
```bash
python -B scripts/hd2d_art.py qa inspect-cutout ./output/final_sprites --json
```
- **True `\x89PNG` header**: Rejects disguised JPEG byte streams (`FFD8FFE0`) renamed to `.png`.
- **Magenta leak (`magenta_px == 0`)**: Catches opaque `#FF00FF` review backdrop bleed.
- **Cloth mask hygiene**: Verifies dual-channel `*_cloth_mask.png` keeps `Blue == 0`.
- **Enclosed white islands**: Flags residual interior uncleaned white pockets below the head/neck zone.

### Gate B · Static Keyframe Three Sentinels, `airborne_run` & Light-Cloth Air-Gap Contrast
When using `keyframes` (`static_keyframes.py`), run independent audit verification:
```bash
python -B scripts/hd2d_art.py qa check-face-drift --direction S ...
python -B scripts/hd2d_art.py qa check-center ...
python -B scripts/hd2d_art.py qa check-face-untouched --direction S \
  --standard-png ./work/f0/standard.png --final-png ./work/f0/final.png \
  --provenance-json ./work/f0/provenance.json --shift-xy=0,0
python -B scripts/hd2d_art.py qa audit-delivery \
  --manifest ./work/delivery_manifest.json --out-dir ./work/audit
```
- **Sentinel A (`check-face-drift`)**: Verifies facial scale/features stay anchored to the canonical idle reference.
- **Sentinel B (`check-center`)**: Verifies horizontal body centering and margin safety.
- **Sentinel C (`check-face-untouched`)**: Proves `0 px` RGBA modification inside the face region after undoing the legal integer translation from `standard.png` to `final.png` — scripts must **never** paint over or filter faces. Independent `audit-delivery` fails closed unless the reviewer explicitly exports space-separated provenance SHA-256 digests from `trust_digests.json` in `ANCHOR_TRUST_SHA256` (preventing self-signed provenance spoofing).
- **Shared-Baseline Airborne Run Gate (`"airborne_run": true`)**: Allowed only on `run` action rows in `delivery_manifest.json`. Permits airborne stride frames to float within `152 <= foot_y <= 180` (`head_y > 0`), while enforcing that each `(action, direction)` row achieves `max(foot_y) == 180` so at least one frame per cycle plants firmly on the ground.
- **Light-Cloth Blue-Gray Outline Air-Gap Contrast Rule**: In `_inspect_interior_pockets()`, an enclosed transparent pocket whose border misses the strict dark-ink rule (`luma <= 64`) is still classified as a legitimate `outlined_air_gaps` pocket (never a false-positive puncture on white/pale garments) **if and only if** all three hold using exact integer arithmetic:
  1. `area >= 20 px`,
  2. `>= 78%` of border pixels have `luma <= 96`, and
  3. Mean luma of 4-neighbor inner foreground pixels is `>= 35` brighter than the border mean.
  True punctures without a contrasting outline are still rejected 100% of the time (never alter costume design just to avoid false hole alarms).
- **`hole_review` classification**: Every enclosed transparent hole is inverse-mapped back onto original 2K RGB pixels:
  - `>= 80%` original backdrop color → `source_backdrop_gap_review` (legitimate open-air gap, e.g., between arm and torso — inspect visually).
  - `< 80%` → `cloth_puncture_suspect` (unintended puncture hole — **zero tolerance**).

### Gate C · Garment Warm-Blotch, Consistency & Weapon Stance Rulers
```bash
# Cool/pale garment blotch check (use --robe-profile non_cool_robe for warm/colored outfits)
python -B scripts/hd2d_art.py qa check-robe ./work/frame_S.png --json

# Multi-frame head-height & dual-boot color parity (catches mismatched boots / shrinking heads)
python -B scripts/hd2d_art.py qa check-consistency ...

# Same-direction 4x face & ornament comparison card against canonical idle sheet
python -B scripts/hd2d_art.py qa face-parity \
  --idle-sheet ./work/idle.png --direction E \
  --item "Spear=./work/spear_E.png" --item "Sword=./work/sword_E.png" \
  --out ./work/face_parity_4x.png

# Polearm butt clearance (<= 12px) & hand spacing (>= shoulder width)
python -B scripts/hd2d_art.py qa check-spear ./work/spear_E.png --json
```

### Gate D · V2 Normal Map Contract
Automatically enforced at the end of `hd2d_art.py normals`:
- Exact W×H match, true `\x89PNG` header, `alpha_mismatch == 0` (`albedo.a >= 128` ↔ `normal.a >= 128`)
- Background pixels strictly `(128, 128, 255, 0)`
- Foreground Alpha strictly `128 + (rim_q << 3) + spec_q` (`128..248`), `nz > 0`, unit vector length in `[0.96, 1.04]`.

### Gate E · World Lighting/Weather 8-Frame Ablation
For 3D scene lighting, occlusion, and weather milestones, capture 8 identical `26°` PNG shots (`F0` Full + `F1`–`F7` toggling off one layer at a time) per [08-hd2d-world-craft-lighting-weather.md](08-hd2d-world-craft-lighting-weather.md) §6.

## 2. Human / Reviewer Calibration Checklist (Zero Flattery, Zero False FAILs)

1. **5× Chest-Shoulder Anatomy Check (Mandatory on Attacks / Weapons)**:
   Crop a 5× chest-shoulder zoom and explicitly log three lines per frame:
   - (a) Does the collar/chest face toward or away from the camera?
   - (b) Is the closest foreground sleeve attached to the weapon hand or the empty off-hand?
   - (c) Does handedness match the reference frame (`F0`)?
   A front-facing chest with a reversed foreground arm is an automatic **`FAIL`**.
2. **Full-Frame Dual-Background Review GIFs**:
   Present **every frame** in compact slow-motion GIFs alternating **dark ground** and **`#FF00FF` magenta** backgrounds (plus 4× face/hem closeups). Check side-by-side across all frames: matching boot colors (no mismatched left/right shoes), stable head height, consistent weapon length, uniform pixel sharpness, zero facial drift.
3. **Check Mechanics & Depth Sorting Before Calling `FAIL` in Engine Screenshots**:
   Before rejecting an in-engine screenshot for "clipping" or "transparency", verify scene Z/Y depth order and gameplay mechanics:
   - Expected occlusion fade (hero walking behind roof eaves) or natural depth overlap (NPC standing behind a table) → mark **"Expected mechanic/occlusion, not a defect"**.
   - Ambiguous from a single still → mark **"Needs coordinate/empty-frame verification"** instead of guessing `FAIL`.
   - Confirm true clipping/puncture only after ruling out mechanics and depth order.
4. **Stop When Passing (Anti-Over-Defense)**:
   If the subject looks cohesive, handedness and proportions match, and all hard gates exit `0`, **approve and deliver**. Do not invent defects or burn extra generation credits on `WARN` logs or `<= 4 px` non-facial corner specks invisible at 1×–2× zoom.
5. **Same-Session Refinement Cap**:
   In multi-turn image editors, refine a static master at most **2 turns** in the same thread; lock passing regions (do not re-describe them so the model doesn't repaint them). If face/style drifts, open a fresh session with clean reference anchors rather than fighting drift for 5+ turns.
