#!/usr/bin/env python3
"""Offline unit tests for V2 soft normals, modular LA8/RGBA8 depth masks, and head offset extraction."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bake_modular_mask import bake_mat_mask_from_arrays
from bake_normals_v2 import bake_one_sheet
from extract_head_offsets import build_head_offsets_payload, extract_frame_head_center, extract_sheet_head_offsets


def _make_sprite_cell(robe_rgb=(220, 224, 232)) -> np.ndarray:
    arr = np.zeros((192, 192, 4), dtype=np.uint8)
    # Dark outer outline + torso (y=53..180, height=128)
    arr[53:181, 74:118] = (20, 22, 28, 255)
    # Dark hair crown
    arr[55:76, 82:110] = (26, 28, 34, 255)
    # Warm face skin
    arr[68:88, 86:106] = (230, 182, 148, 255)
    # Broad pale robe (tests cloth protection!)
    arr[90:166, 76:116] = (*robe_rgb, 255)
    # White cloth shoe soles inside core
    arr[171:180, 82:92] = (212, 214, 218, 255)
    arr[171:180, 100:110] = (212, 214, 218, 255)
    # Protruding bright silver sword blade outside torso core
    arr[92:134, 126:132] = (210, 218, 228, 255)
    arr[94:132, 125:126] = (28, 30, 36, 255)
    arr[112:120, 118:126] = (140, 110, 82, 255)
    return arr


class TestNormalsAndMasks(unittest.TestCase):
    def test_v2_normal_bake_contract_and_cloth_protection(self) -> None:
        cell = _make_sprite_cell()
        with tempfile.TemporaryDirectory() as td:
            src_p = Path(td) / "hero_test.png"
            qa_p = Path(td) / "qa.png"
            Image.fromarray(cell, "RGBA").save(src_p)

            info = bake_one_sheet(src_p, cell_size=192, cloth_protect="auto", align_2x2="auto", write_imports=False)
            self.assertEqual(info["grid"], [1, 1])
            self.assertTrue(info["protect_applied"]["steel"])
            self.assertLess(info["final"]["spec_steel_pct"], info["raw"]["spec_steel_pct"])

            norm = np.array(Image.open(info["normal"]), dtype=np.uint8)
            # White shoe sole inside core should be clamped <= 1
            shoe_spec = (norm[175, 86, 3] - 128) & 7
            self.assertLessEqual(int(shoe_spec), 1)
            # Protruding silver blade should stay shiny (>= 4)
            blade_spec = (norm[110, 129, 3] - 128) & 7
            self.assertGreaterEqual(int(blade_spec), 4)
            self.assertFalse(qa_p.exists())

    def test_modular_mask_la8_p4_contract(self) -> None:
        cell = _make_sprite_cell(robe_rgb=(70, 115, 165))
        with self.assertRaises(ValueError):
            bake_mat_mask_from_arrays(cell, depth_only=False, la8=True)

        fh = np.zeros((192, 192), dtype=bool)
        fh[110:120, 108:116] = True
        la_arr, stats = bake_mat_mask_from_arrays(cell, depth_only=True, la8=True, front_hand_mask=fh)
        self.assertEqual(la_arr.shape, (192, 192, 2))
        self.assertEqual(stats["format"], "LA8")
        self.assertGreater(stats["ponytail_px"], 0)
        self.assertGreater(stats["front_hand_px"], 0)
        self.assertEqual(int(la_arr[115, 112, 0]), 240)  # slot 12 * 20

    def test_extract_head_offsets_tier128(self) -> None:
        cell = _make_sprite_cell()
        hx, hy = extract_frame_head_center(cell, facing_dir="S")
        self.assertTrue(80 <= hx <= 112)
        self.assertTrue(60 <= hy <= 95)

        sheet = np.tile(cell, (8, 4, 1))
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td) / "tier_128"
            tdir.mkdir()
            Image.fromarray(sheet, "RGBA").save(tdir / "idle.png")
            meta = {
                "cell_size_px": 192,
                "standard_height_px": 128,
                "ground_y_px": 180,
                "animations": {"idle": {"file": "idle.png", "cols": 4}},
            }
            (tdir / "tier_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            payload = build_head_offsets_payload(Path(td), primary_tier="tier_128", character_id="demo_hero")
            self.assertEqual(payload["schema_version"], "hd2d_head_offsets_v1")
            self.assertEqual(len(payload["directions"]), 8)
            self.assertEqual(len(payload["head_offsets"]["idle"]["S"]), 4)

            # Direct tier_128 directory is also accepted; bad sheet dimensions are rejected
            direct = build_head_offsets_payload(tdir, primary_tier="tier_128", character_id="demo_hero")
            self.assertEqual(direct["head_offsets"], payload["head_offsets"])
            bad_sheet = np.zeros((256, 256, 4), dtype=np.uint8)
            with self.assertRaises(ValueError):
                extract_sheet_head_offsets(bad_sheet, 192, 4, anim_name="idle")


if __name__ == "__main__":
    unittest.main()
