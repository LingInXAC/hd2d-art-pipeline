#!/usr/bin/env python3
"""Offline unit tests for core cutout, green/twilight-purple B2 despill, OKLab lock, idle breath & patching."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from core.cutout_clean import clean_cutout
from core.oklab_color_lock import lock_frames
from core.sprite_post import (
    detect_magenta_leak,
    detect_neon_guide_bleed,
    downscale_contour_preserving,
    measure_interior_holes,
)
from core.sprite_sheets import (
    BG_PRESETS,
    build_masked_patch_sheet,
    clamp_residual_green_edge,
    close_narrow_chroma_seams,
    cutout_multi_bg,
    detect_lazy_duplicate_frames,
    finish_logical_cell,
    pack_grid_sheet,
    purple_spill,
    save_true_lossless_png,
    shift_vfx_hue_preserve_core,
    split_grid_sheet,
    stitch_patched_cells,
    synthesize_zero_credit_idle_breath,
)


def _make_character_rgba(size: int = 192, robe_rgb=(60, 145, 78)) -> np.ndarray:
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    # Outline + body from y=53..180 (height=128, foot=180)
    arr[53:181, 74:118] = (24, 24, 30, 255)
    # Hair & head
    arr[55:78, 82:110] = (32, 34, 42, 255)
    # Face skin
    arr[68:88, 86:106] = (232, 186, 152, 255)
    # Robe torso & hem with realistic collar/belt/hem trim so micro-breath produces clear row shifts
    arr[89:168, 76:116] = (*robe_rgb, 255)
    arr[96:100, 82:110] = (205, 198, 182, 255)     # inner collar trim
    arr[126:131, 76:116] = (62, 48, 38, 255)       # waist sash / belt
    arr[154:158, 76:116] = (44, 52, 62, 255)       # lower hem border
    # Cool steel sword blade on right
    arr[82:142, 118:124] = (210, 222, 236, 255)
    # Dark boots ending at y=180
    arr[168:181, 78:92] = (46, 38, 34, 255)
    arr[168:181, 100:114] = (46, 38, 34, 255)
    return arr


class TestCoreAndSheets(unittest.TestCase):
    def test_twilight_purple_preserves_vivid_green_and_clears_purple_spill(self) -> None:
        fg = _make_character_rgba(192, robe_rgb=(50, 178, 72))
        bg = np.full((192, 192, 3), BG_PRESETS["twilight_purple"], dtype=np.uint8)
        comp = bg.copy()
        mask = fg[..., 3] > 0
        comp[mask] = fg[mask, :3]
        # Inject synthetic twilight-purple fringe along outer silhouette
        comp[100:120, 74] = (118, 58, 152)

        cut = cutout_multi_bg(comp, bg_mode="twilight_purple", despill=0.0)
        alpha_before = cut[..., 3].copy()
        finished, green_removed = finish_logical_cell(cut, "twilight_purple")

        self.assertEqual(green_removed, 0)
        self.assertTrue(np.array_equal(alpha_before, finished[..., 3]))
        self.assertEqual(int(purple_spill(finished).sum()), 0)
        # Interior vivid green garment pixel must remain 100% untouched
        self.assertEqual(tuple(finished[120, 95, :3].tolist()), (50, 178, 72))

    def test_chroma_green_cutout_and_b2_despill(self) -> None:
        fg = _make_character_rgba(192, robe_rgb=(176, 196, 206))
        comp = np.full((192, 192, 3), BG_PRESETS["chroma_green"], dtype=np.uint8)
        comp[fg[..., 3] > 0] = fg[fg[..., 3] > 0, :3]
        comp[110:120, 74] = (50, 140, 52)  # strong green edge fringe

        cut = cutout_multi_bg(comp, bg_mode="chroma_green", despill=0.85)
        finished, removed = finish_logical_cell(cut, "chroma_green")
        self.assertGreaterEqual(removed, 0)
        self.assertGreater(int((finished[..., 3] > 0).sum()), 2000)

    def test_split_grid_2k_gate(self) -> None:
        small = np.zeros((1024, 1024, 4), dtype=np.uint8)
        with self.assertRaises(ValueError):
            split_grid_sheet(small, 4, 4, enforce_2k=True)
        big = np.zeros((2048, 2048, 4), dtype=np.uint8)
        cells = split_grid_sheet(big, 4, 4, enforce_2k=True)
        self.assertEqual(len(cells), 16)
        self.assertEqual(cells[0].shape, (512, 512, 4))

    def test_oklab_color_lock_protects_face_and_alpha(self) -> None:
        # Use non-steel, non-high-saturation garment RGB so OKLab snaps lower robe while protecting face & steel blade
        master = _make_character_rgba(192, robe_rgb=(85, 118, 96))
        drifted = _make_character_rgba(192, robe_rgb=(91, 122, 100))
        locked, stats = lock_frames([drifted], master=master)
        self.assertEqual(stats[0]["face_changed_px"], 0)
        self.assertGreater(stats[0]["changed_px"], 0)
        # Cool steel sword blade remains untouched
        self.assertEqual(tuple(locked[0][132, 120, :3].tolist()), (210, 222, 236))
        self.assertTrue(np.array_equal(drifted[..., 3], locked[0][..., 3]))

    def test_zero_credit_idle_breath_and_lazy_detector(self) -> None:
        base = _make_character_rgba(192)
        frames = synthesize_zero_credit_idle_breath(base, neutral_col=3)
        self.assertEqual(len(frames), 4)
        self.assertTrue(np.array_equal(frames[3], base))
        issues = detect_lazy_duplicate_frames(frames, mode="idle_breath")
        self.assertEqual(issues, [])

    def test_localized_patch_preserves_untouched_sha256(self) -> None:
        base = _make_character_rgba(96, robe_rgb=(90, 110, 120))
        sheet = pack_grid_sheet([base.copy() for _ in range(4)], 2, 2, bg_rgba=(0, 0, 0, 0))
        masked = build_masked_patch_sheet(sheet, 2, 2, target_cells=[(0, 1)])
        self.assertEqual(masked.shape, sheet.shape)
        stitched, report = stitch_patched_cells(sheet, sheet.copy(), 2, 2, target_cells=[(0, 1)])
        self.assertTrue(report.passed)
        self.assertTrue(report.untouched_sha256_ok)
        self.assertEqual(stitched.shape, sheet.shape)

    def test_true_png_white_cutout_and_sprite_post_metrics(self) -> None:
        fg = _make_character_rgba(256, robe_rgb=(120, 130, 150))
        white_img = Image.new("RGB", (256, 256), (255, 255, 255))
        arr = np.array(white_img)
        arr[fg[..., 3] > 0] = fg[fg[..., 3] > 0, :3]
        cut = clean_cutout(Image.fromarray(arr), trim=False)
        cut_arr = np.array(cut)
        self.assertEqual(detect_magenta_leak(cut_arr), 0)
        self.assertLess(detect_neon_guide_bleed(cut_arr), 0.001)
        self.assertEqual(measure_interior_holes(cut_arr), 0)

        down = downscale_contour_preserving(fg, 192, 128, 180, master_stand_px=128, master_ground_y=180)
        self.assertEqual(down.shape, (192, 192, 4))

        shifted = shift_vfx_hue_preserve_core(fg, 60.0)
        self.assertEqual(shifted.shape, fg.shape)

        with tempfile.TemporaryDirectory() as td:
            p = save_true_lossless_png(fg, Path(td) / "ok.png")
            self.assertEqual(p.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_close_narrow_chroma_seams_and_clamp_residual_green_edge(self) -> None:
        arr = _make_character_rgba(192, robe_rgb=(120, 140, 160))
        # Carve one 2x3 enclosed seam inside lower robe (below 40% head protection band)
        # and one 2x3 seam inside upper head protection band (must stay untouched!)
        arr[140:143, 94:96] = (0, 0, 0, 0)
        arr[72:75, 94:96] = (0, 0, 0, 0)
        repaired, filled_xy = close_narrow_chroma_seams(arr)
        self.assertEqual(len(filled_xy), 6)
        self.assertTrue(np.all(repaired[140:143, 94:96, 3] == 255))
        # Upper head band must NEVER be modified
        self.assertTrue(np.all(repaired[72:75, 94:96, 3] == 0))

        # Inject 2 strong-green pixels on outer silhouette in lower robe + 2 in upper head
        edge_arr = _make_character_rgba(192, robe_rgb=(120, 140, 160))
        edge_arr[140:142, 74] = (40, 150, 42, 255)
        edge_arr[60:62, 74] = (40, 150, 42, 255)
        clamped, changed = clamp_residual_green_edge(edge_arr, bg_mode="chroma_green")
        self.assertEqual(len(changed), 2)
        self.assertTrue(np.all(clamped[140:142, 74, 1] <= np.maximum(clamped[140:142, 74, 0], clamped[140:142, 74, 2])))
        self.assertEqual(tuple(clamped[60, 74].tolist()), (40, 150, 42, 255))
        self.assertTrue(np.array_equal(clamped[..., 3], edge_arr[..., 3]))

        # Twilight purple must be a strict no-op
        noop_arr, noop_changed = clamp_residual_green_edge(edge_arr, bg_mode="twilight_purple")
        self.assertEqual(noop_changed, [])
        self.assertTrue(np.array_equal(noop_arr, edge_arr))


if __name__ == "__main__":
    unittest.main()
