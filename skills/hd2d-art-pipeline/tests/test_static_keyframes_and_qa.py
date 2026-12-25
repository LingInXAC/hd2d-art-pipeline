#!/usr/bin/env python3
"""Offline end-to-end tests for static_keyframes.py and qa_inspector.py."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from core.sprite_sheets import BG_PRESETS
import qa_inspector as qa
import static_keyframes as sk


def _draw_synthetic_char_on_bg(size: int, bg_rgb: tuple[int, int, int]) -> np.ndarray:
    img = np.full((size, size, 3), bg_rgb, dtype=np.uint8)
    s = size / 192.0
    def box(y0, y1, x0, x1, rgb):
        img[int(round(y0 * s)) : int(round(y1 * s)), int(round(x0 * s)) : int(round(x1 * s))] = rgb
    # Crisp dark silhouette height 128 (y=53..181)
    box(53, 181, 74, 118, (24, 26, 34))
    box(55, 76, 80, 112, (28, 30, 38))         # dark hair
    box(66, 88, 86, 106, (232, 184, 150))      # warm face skin
    box(74, 78, 90, 94, (22, 22, 28))          # left eye
    box(74, 78, 98, 102, (22, 22, 28))         # right eye
    box(89, 168, 76, 116, (112, 150, 168))     # cool garment
    box(168, 181, 78, 92, (42, 36, 34))        # left boot
    box(168, 181, 100, 114, (42, 36, 34))      # right boot
    return img


def _make_idle_sheet() -> np.ndarray:
    cell_rgb = _draw_synthetic_char_on_bg(192, (0, 177, 64))
    cell = np.zeros((192, 192, 4), dtype=np.uint8)
    fg = np.any(cell_rgb != np.array([0, 177, 64], dtype=np.uint8), axis=2)
    cell[fg, :3] = cell_rgb[fg]
    cell[fg, 3] = 255
    return np.tile(cell, (8, 4, 1))


class TestStaticKeyframesAndQA(unittest.TestCase):
    def test_qa_builtin_self_test(self) -> None:
        self.assertEqual(qa.run_self_test(), 0)

    def test_inspect_cutout_catches_fake_png_and_magenta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            clean = np.zeros((64, 64, 4), dtype=np.uint8)
            clean[16:48, 16:48] = (80, 100, 120, 255)
            Image.fromarray(clean, "RGBA").save(d / "clean.png", format="PNG")
            self.assertEqual(qa.run_inspect_cutout(d / "clean.png", json_out=True), 0)

            # Fake PNG (JPEG bytes renamed .png)
            Image.fromarray(clean[:, :, :3], "RGB").save(d / "fake.png", format="JPEG")
            self.assertEqual(qa.run_inspect_cutout(d / "fake.png", json_out=True), 1)

            # Magenta leak
            dirty = clean.copy()
            dirty[20:24, 20:24] = (255, 0, 255, 255)
            Image.fromarray(dirty, "RGBA").save(d / "magenta.png", format="PNG")
            self.assertEqual(qa.run_inspect_cutout(d / "magenta.png", json_out=True), 1)

    def test_static_keyframes_end_to_end_2k_green_and_audit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            idle_path = root / "idle.png"
            Image.fromarray(_make_idle_sheet(), "RGBA").save(idle_path, format="PNG")

            # Build 2048x2048 2x2 chroma-green grid
            cell_1024 = _draw_synthetic_char_on_bg(1024, BG_PRESETS["chroma_green"])
            sheet_2k = np.vstack([np.hstack([cell_1024, cell_1024]), np.hstack([cell_1024, cell_1024])])
            raw_path = root / "raw_2k.png"
            Image.fromarray(sheet_2k, "RGB").save(raw_path, format="PNG")

            job_path = root / "job.json"
            job = {
                "input": "raw_2k.png",
                "idle_sheet": "idle.png",
                "out_dir": "out",
                "grid": "2x2",
                "bg_mode": "chroma_green",
                "garment_profile": "cool_garment",
                "run_audit": False,
                "cells": [
                    {"cell_index": 0, "id": "stance_S", "direction": "S", "frame_kind": "startup"},
                ],
            }
            job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")

            rc = sk.main(["--job", str(job_path), "--json"])
            self.assertEqual(rc, 0)
            manifest = root / "out" / "delivery_manifest.json"
            digests_path = root / "out" / "trust_digests.json"
            preview = json.loads((root / "out" / "preview_report.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest.is_file())
            self.assertTrue(digests_path.is_file())
            self.assertTrue(preview["ok"])
            self.assertFalse(preview["trust_verified"])
            self.assertTrue((root / "out" / "stance_S" / "standard.png").is_file())
            self.assertTrue((root / "out" / "stance_S" / "final.png").is_file())

            # Sentinel C must fail closed when ANCHOR_TRUST_SHA256 is unset
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ANCHOR_TRUST_SHA256", None)
                untrusted = qa.audit_delivery(manifest, root / "out" / "audit_untrusted")
                self.assertFalse(untrusted["ok"])
                self.assertTrue(any("untrusted proof digest" in e for e in untrusted["frames"][0]["errors"]))

            # Independent audit passes once the verifier explicitly supplies the trust digest
            digests = json.loads(digests_path.read_text(encoding="utf-8"))
            trust_env = " ".join(item["sha256"] for item in digests)
            with mock.patch.dict(os.environ, {"ANCHOR_TRUST_SHA256": trust_env}):
                trusted = qa.audit_delivery(manifest, root / "out" / "audit_trusted")
                self.assertTrue(trusted["ok"])
                self.assertEqual(trusted["frames"][0]["checks"]["C"]["face_px"], 0)
                self.assertEqual(trusted["frames"][0]["checks"]["C"]["canvas_px"], 0)
                audit_report = root / "out" / "audit_trusted" / "report.json"
                self.assertTrue(audit_report.is_file())

            # Shareable JSON reports must not leak local user-home absolute paths (decoded recursively)
            user_path_re = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/)", re.I)

            def _iter_strings(obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if isinstance(k, str):
                            yield k
                        yield from _iter_strings(v)
                elif isinstance(obj, list):
                    for item in obj:
                        yield from _iter_strings(item)
                elif isinstance(obj, str):
                    yield obj

            for json_p in (
                root / "out" / "preview_report.json",
                root / "out" / "delivery_manifest.json",
                root / "out" / "audit_trusted" / "report.json",
            ):
                decoded = json.loads(json_p.read_text(encoding="utf-8"))
                for s in _iter_strings(decoded):
                    self.assertNotRegex(s, user_path_re, f"{json_p.name} leaked local user directory path")

            # Also verify build-cards anchor_qa_report.json uses relative paths in cards[]
            card_dir = root / "cards_out"
            f_png = root / "out" / "stance_S" / "final.png"
            rc_cards = qa._main([
                "build-cards",
                "--canonical-s", str(f_png),
                "--old-01-s", str(f_png),
                "--new-01-s", str(f_png),
                "--old-05-s", str(f_png),
                "--new-05-a", str(f_png),
                "--new-05-b", str(f_png),
                "--ref-n", str(f_png),
                "--old-spear", str(f_png),
                "--new-spear", str(f_png),
                "--old-butt", "60,120",
                "--old-rear-hand", "78,120",
                "--old-front-hand", "114,120",
                "--old-shoulder-width", "30",
                "--new-butt", "72,120",
                "--new-rear-hand", "78,120",
                "--new-front-hand", "114,120",
                "--new-shoulder-width", "30",
                "--out-dir", str(card_dir),
            ])
            self.assertEqual(rc_cards, 0)
            cards_rep = card_dir / "anchor_qa_report.json"
            self.assertTrue(cards_rep.is_file())
            for s in _iter_strings(json.loads(cards_rep.read_text(encoding="utf-8"))):
                self.assertNotRegex(s, user_path_re, "anchor_qa_report.json leaked local user directory path")

    def test_qa_airborne_run_gate_and_light_cloth_air_gap_contrast(self) -> None:
        # 1. Light-cloth blue-gray outline air-gap contrast rule (exact integer math)
        light_robe = np.zeros((192, 192, 4), dtype=np.uint8)
        light_robe[53:181, 70:122] = (215, 220, 228, 255)
        # 5x5 enclosed air-gap surrounded by 1px blue-gray outline (luma ~81 <= 96, delta ~138 >= 35)
        light_robe[120:127, 92:99] = (72, 82, 98, 255)
        light_robe[121:126, 93:98] = (0, 0, 0, 0)
        holes_gap, gaps = qa._inspect_interior_pockets(light_robe)
        self.assertEqual(holes_gap, [])
        self.assertEqual(len(gaps), 1)
        self.assertEqual(gaps[0]["area"], 25)

        # Unoutlined 5x5 puncture hole inside light cloth must still be rejected 100%
        punctured = np.zeros((192, 192, 4), dtype=np.uint8)
        punctured[53:181, 70:122] = (215, 220, 228, 255)
        punctured[121:126, 93:98] = (0, 0, 0, 0)
        holes_bad, gaps_bad = qa._inspect_interior_pockets(punctured)
        self.assertEqual(len(holes_bad), 1)
        self.assertEqual(gaps_bad, [])

        # 2. Airborne run integrity range (152..180) and audit_delivery row-max-180 enforcement
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            idle_path = root / "idle.png"
            idle_sheet = _make_idle_sheet()
            Image.fromarray(idle_sheet, "RGBA").save(idle_path, format="PNG")

            grounded = idle_sheet[:192, :192].copy()
            airborne = np.zeros_like(grounded)
            airborne[0 : 192 - 12, :] = grounded[12:192, :]  # lifted 12px -> foot_y=168 (within 152..180)
            too_high = np.zeros_like(grounded)
            too_high[0 : 192 - 40, :] = grounded[40:192, :]  # lifted 40px -> foot_y=140 (< 152)

            p_ground = root / "run_f0.png"
            p_air = root / "run_f1.png"
            p_high = root / "run_high.png"
            Image.fromarray(grounded, "RGBA").save(p_ground, format="PNG")
            Image.fromarray(airborne, "RGBA").save(p_air, format="PNG")
            Image.fromarray(too_high, "RGBA").save(p_high, format="PNG")

            res_air_ok = qa.check_anchor_integrity(p_air, bg_mode="green", airborne_range=(152, 180))
            self.assertTrue(res_air_ok["ok"], res_air_ok)
            self.assertEqual(res_air_ok["foot_y"], 168)

            res_air_fail = qa.check_anchor_integrity(p_high, bg_mode="green", airborne_range=(152, 180))
            self.assertFalse(res_air_fail["ok"])

            # Build minimal valid provenance files for Sentinel C
            raw_p = root / "raw_2k.png"
            Image.new("RGB", (2048, 64), (0, 177, 64)).save(raw_p, format="PNG")
            raw_sha = qa._sha(raw_p)
            trust_shas = []
            for tag, fp in (("f0", p_ground), ("f1", p_air)):
                prov = {
                    "schema_version": 1,
                    "direction": "S",
                    "raw": "raw_2k.png",
                    "raw_sha256": raw_sha,
                    "standard_sha256": qa._sha(fp),
                    "tool_version": "test_v2",
                    "processing": {"cutout": "chroma_green_b2", "resize": "nearest_128"},
                }
                pp = root / f"prov_{tag}.json"
                pp.write_text(json.dumps(prov, indent=2), encoding="utf-8")
                trust_shas.append(qa._sha(pp))

            def _row(rid, png_name, prov_name, *, action="run", airborne_flag=True):
                return {
                    "id": rid,
                    "final_png": png_name,
                    "standard_png": png_name,
                    "provenance_json": prov_name,
                    "shift_xy": [0, 0],
                    "direction": "S",
                    "frame_kind": "step",
                    "bg_mode": "green",
                    "idle_sheet": "idle.png",
                    "source_action": action,
                    "action": action,
                    "airborne_run": airborne_flag,
                }

            trust_env = " ".join(trust_shas)
            with mock.patch.dict(os.environ, {"ANCHOR_TRUST_SHA256": trust_env}):
                # Valid row: one grounded (180) + one airborne (168) -> PASS
                m_ok = root / "m_ok.json"
                m_ok.write_text(
                    json.dumps({"frames": [_row("f0", "run_f0.png", "prov_f0.json"), _row("f1", "run_f1.png", "prov_f1.json")]}),
                    encoding="utf-8",
                )
                r_ok = qa.audit_delivery(m_ok, root / "audit_ok")
                self.assertTrue(r_ok["ok"], r_ok)

                # Invalid row: all frames airborne (max foot_y=168 < 180) -> FAIL
                m_float = root / "m_float.json"
                m_float.write_text(
                    json.dumps({"frames": [_row("f1", "run_f1.png", "prov_f1.json")]}),
                    encoding="utf-8",
                )
                r_float = qa.audit_delivery(m_float, root / "audit_float")
                self.assertFalse(r_float["ok"])
                self.assertTrue(any("row max foot_y must be 180" in e for e in r_float["frames"][0]["errors"]))

                # Invalid action: airborne_run=True on walk -> FAIL
                m_walk = root / "m_walk.json"
                m_walk.write_text(
                    json.dumps({"frames": [_row("f0", "run_f0.png", "prov_f0.json", action="walk", airborne_flag=True)]}),
                    encoding="utf-8",
                )
                r_walk = qa.audit_delivery(m_walk, root / "audit_walk")
                self.assertFalse(r_walk["ok"])
                self.assertTrue(any("airborne only applies to run rows" in e for e in r_walk["frames"][0]["errors"]))


if __name__ == "__main__":
    unittest.main()
