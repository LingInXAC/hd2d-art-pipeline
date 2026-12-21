"""Single source of truth for HD-2D sprite cutout, halo decontamination, and QA thresholds.

Default calibration:
- WHITE_MIN = 246 preserves pale robes, white inner collars, eye whites, and bright silver blades
  while cleanly removing pure-white (#FFFFFF) backgrounds.
- Canonical master preset targets 256px masters compiled down to tier_128 (192x192 cell,
  128px standing height, inclusive boot sole baseline y=180, 135.16 px/m).
"""

from __future__ import annotations

# Exterior flood-fill white background thresholds (0..255 sRGB)
WHITE_MIN: int = 246
MAX_CHROMA: int = 10

# Single-pass outer-edge white halo decontamination
DEFRINGE_BRIGHT_CUTOFF: int = 242
DEFRINGE_CHROMA_CUTOFF: int = 10

# Enclosed white background pocket cleanup (strictly below head/neck zone)
ENCLOSED_WHITE_MIN: int = 246
ENCLOSED_MAX_CHROMA: int = 10
HEAD_NECK_PROTECT_RATIO: float = 0.42

# Deterministic QA gate redlines
MAGENTA_R_MIN: int = 235
MAGENTA_G_MAX: int = 35
MAGENTA_B_MIN: int = 235
NEON_BLEED_MAX_RATIO: float = 0.0002  # < 0.02%
FACE_SKIN_W_MAX_DRIFT_PX: int = 2
BOOT_BASELINE_MAX_ERR_PX: int = 0
MAX_INTERIOR_HOLE_PX: int = 0

# Fixed-PPU canonical master specification
MASTER_CELL_SIZE_PX: int = 256
MASTER_STANDARD_HEIGHT_PX: int = 192
MASTER_GROUND_Y_PX: int = 240
PHYSICAL_HEIGHT_M: float = 0.947

# Canonical 8-direction row order (true 8-dir, zero horizontal mirroring)
CANONICAL_DIRECTIONS: tuple[str, ...] = ("S", "SW", "W", "NW", "N", "NE", "E", "SE")
