#!/usr/bin/env python3
"""Offline unit tests for mannequin layout/gates, video interpolator guards, Gemini 2D dry-run, and GLB tools."""

from __future__ import annotations

import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
for p in (SCRIPTS_DIR, SCRIPTS_DIR / "mannequin", SCRIPTS_DIR / "glb"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import apply_vram_policy as vram
import check_glb
from core.sanitize import redact_secrets, redact_structured, validate_safe_stem
import gemini_api_2d as gem2d
import hd2d_art
import mannequin_guide_driver as mq
import replay_workflow as rw
import video_interpolator as vi

_USER_HOME_RE = re.compile(r"(?:[A-Za-z]:[/\\]Users[/\\]|/Users/|/home/)", re.I)


def _iter_json_strings(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str):
                yield k
            yield from _iter_json_strings(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_json_strings(item)
    elif isinstance(obj, str):
        yield obj


def _assert_json_has_no_user_paths(test_case: unittest.TestCase, path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    for text in _iter_json_strings(data):
        test_case.assertNotRegex(text, _USER_HOME_RE, f"{path.name} leaked local user path in decoded JSON string")


def _write_minimal_cube_glb(
    path: Path,
    *,
    height: float = 2.0,
    include_uv2: bool = False,
    negative_scale: bool = False,
    degenerate_tri: bool = False,
) -> None:
    """Write a minimal valid uncompressed binary glTF 2.0 triangle mesh (.glb)."""
    positions = np.array(
        [
            [-0.5, 0.0, -0.5],
            [0.5, 0.0, -0.5],
            [0.5, height, -0.5],
            [-0.5, height, -0.5],
            [-0.5, 0.0, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, height, 0.5],
            [-0.5, height, 0.5],
        ],
        dtype=np.float32,
    )
    tri_list = [
        0, 1, 2, 0, 2, 3,
        4, 6, 5, 4, 7, 6,
        0, 4, 5, 0, 5, 1,
        2, 6, 7, 2, 7, 3,
        0, 3, 7, 0, 7, 4,
        1, 5, 6, 1, 6, 2,
    ]
    if degenerate_tri:
        tri_list.extend([0, 0, 1])
    indices = np.array(tri_list, dtype=np.uint16)
    pos_bytes = positions.tobytes()
    idx_bytes = indices.tobytes()
    uv_bytes = np.zeros((len(positions), 2), dtype=np.float32).tobytes() if include_uv2 else b""
    bin_blob = pos_bytes + idx_bytes
    while len(bin_blob) % 4:
        bin_blob += b"\x00"
    uv_offset = len(bin_blob)
    if include_uv2:
        bin_blob += uv_bytes
        while len(bin_blob) % 4:
            bin_blob += b"\x00"

    attrs = {"POSITION": 0}
    buffer_views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
        {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
    ]
    accessors = [
        {
            "bufferView": 0,
            "componentType": 5126,
            "count": len(positions),
            "type": "VEC3",
            "min": positions.min(axis=0).tolist(),
            "max": positions.max(axis=0).tolist(),
        },
        {
            "bufferView": 1,
            "componentType": 5123,
            "count": len(indices),
            "type": "SCALAR",
        },
    ]
    if include_uv2:
        attrs["TEXCOORD_1"] = 2
        buffer_views.append({"buffer": 0, "byteOffset": uv_offset, "byteLength": len(uv_bytes)})
        accessors.append(
            {
                "bufferView": 2,
                "componentType": 5126,
                "count": len(positions),
                "type": "VEC2",
            }
        )

    node_obj: dict = {"name": "TestCube", "mesh": 0}
    if negative_scale:
        node_obj["scale"] = [-1.0, 1.0, 1.0]

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node_obj],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": attrs,
                        "indices": 1,
                        "material": 0,
                    }
                ]
            }
        ],
        "materials": [{"name": "Mat0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"name": "albedo", "uri": "cube_albedo.png"}],
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    glb = (
        struct.pack("<4sII", b"glTF", 2, total_len)
        + struct.pack("<II", len(json_bytes), 0x4E4F534A)
        + json_bytes
        + struct.pack("<II", len(bin_blob), 0x004E4942)
        + bin_blob
    )
    path.write_bytes(glb)


class TestMannequinVideoGlbGemini(unittest.TestCase):
    def test_mannequin_layouts_gates_and_pose_json(self) -> None:
        vols = mq.layout("walk_4f", "4x2")
        self.assertEqual(len(vols), 4)
        self.assertEqual(sum(len(v) for v in vols.values()), 32)
        self.assertEqual(len(mq.layout("stand_8dir", "2x2")), 2)

        mq.gate(0.0, 8, 6, 10)
        with self.assertRaises(ValueError):
            mq.gate(-0.01, 8, 6, 10)
        with self.assertRaises(ValueError):
            mq.gate(0.0, 2, 6, 10)

        with tempfile.TemporaryDirectory() as td:
            args = mq.options(
                [
                    "--out",
                    td,
                    "--head-preset",
                    "topknot",
                    "--body-preset",
                    "robe",
                    "--mode",
                    "movie_slash_4f",
                    "--pose-json",
                    str(REPO_ROOT / "examples" / "sample_pose_custom.json"),
                ]
            )
            poses = mq.pose_table(args)
            self.assertEqual(len(poses), 4)

            with self.assertRaises(ValueError):
                mq.options(["--out", td, "--head-preset", "bald", "--body-preset", "robe", "--weapon", "spear"])

            # 10 heads x 8 bodies x 5 shapes x 10 modes + dual 1A charcoal run styles
            self.assertEqual(len(mq.HEADS), 10)
            self.assertEqual(len(mq.BODIES), 8)
            self.assertEqual(len(mq.SHAPES), 5)
            self.assertEqual(len(mq.MODES), 10)
            for run_style in ("qinggong_c1m", "sprint_a_smooth"):
                r8 = mq.options([
                    "--out", td, "--head-preset", "veil_hat", "--body-preset", "cloak_long",
                    "--mode", "run_8f", "--run-style", run_style,
                ])
                self.assertEqual(len(mq.pose_table(r8)), 8)
                r4 = mq.options([
                    "--out", td, "--head-preset", "twin_buns", "--body-preset", "fur_mantle",
                    "--mode", "run_4f", "--run-style", run_style,
                ])
                self.assertEqual(len(mq.pose_table(r4)), 4)
            with self.assertRaises(ValueError):
                mq.guide_key("topknot", "robe", "young", "walk_4f", "4x2", "chroma_green", "qinggong_c1m")

        # Charcoal 1A ink pass traces silhouette & limb overlap (>0.08m) without inking eyes (region 4)
        rgb = np.full((16, 16, 3), (0, 177, 64), dtype=np.uint8)
        region = np.zeros((16, 16), dtype=np.uint8)
        depth = np.full((16, 16), 10.0, dtype=np.float32)
        region[4:12, 4:10] = 1
        depth[4:12, 4:10] = 2.0
        region[5:11, 9:13] = 2
        depth[5:11, 9:13] = 2.5
        region[6:8, 6:8] = 4  # eyes
        depth[6:8, 6:8] = 1.8
        rgb[region == 4] = (20, 20, 20)
        mq.ink_running_pose(rgb, region, depth)
        self.assertEqual(tuple(rgb[3, 5].tolist()), (35, 32, 36))   # outer silhouette ink
        self.assertEqual(tuple(rgb[7, 8].tolist()), (35, 32, 36))   # nearer limb overlap depth > 0.08m ink
        self.assertEqual(tuple(rgb[6, 6].tolist()), (20, 20, 20))   # eyes untouched

        # projection_gate & veil_gate pass valid framing and reject violations
        k_run = mq.guide_key("topknot", "robe", "young", "run_8f", "4x2", "chroma_green", "qinggong_c1m")
        mq.projection_gate(k_run, "S", 0, (112, 96), (208, 208), (104, 89))
        with self.assertRaises(ValueError):
            mq.projection_gate(k_run, "S", 0, (100, 96), (208, 208), (104, 89))

        eye_pts = {(160, 120), (162, 120)}
        skin_pts = {(158 + x, 118 + y) for x in range(6) for y in range(6)}
        bare = {"G_Eyes": eye_pts, "G_HeadSkin": skin_pts}
        stats = mq.veil_gate(bare, bare, {"hat": {(160, 100)}}, top=95, bottom=215, label="test_veil")
        self.assertEqual(stats["retained"]["G_Eyes"], 1.0)
        with self.assertRaises(ValueError):
            mq.veil_gate({"G_Eyes": set(), "G_HeadSkin": skin_pts}, bare, {}, top=95, bottom=215, label="occluded")

    def test_video_interpolator_guards_and_prepare(self) -> None:
        with self.assertRaises(ValueError):
            vi._validate_gflow_safe_cmd("gflow")
        self.assertEqual(vi._validate_gflow_safe_cmd("/usr/local/bin/my-safe-runner"), "/usr/local/bin/my-safe-runner")

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            arr = np.zeros((192, 192, 4), dtype=np.uint8)
            arr[60:181, 76:116] = (90, 110, 130, 255)
            s_p = d / "s.png"
            n_p = d / "n.png"
            Image.fromarray(arr, "RGBA").save(s_p)
            Image.fromarray(arr, "RGBA").save(n_p)

            rc = vi.main(
                [
                    "prepare",
                    "--inputs",
                    str(s_p),
                    str(n_p),
                    "--out-dir",
                    str(d / "packed"),
                    "--scale",
                    "3",
                    "--width",
                    "1280",
                    "--height",
                    "720",
                ]
            )
            self.assertEqual(rc, 0)
            manifest_path = d / "packed" / "prepare_manifest.json"
            self.assertTrue(manifest_path.is_file())
            _assert_json_has_no_user_paths(self, manifest_path)

            # Confirm --confirm-spend requires explicit --max-credits-per-clip
            packed_s = d / "packed" / "s_16x9.png"
            packed_n = d / "packed" / "n_16x9.png"
            run_manifest = d / "run_jobs.json"
            run_manifest.write_text(
                json.dumps([{"tag": "c1", "initial_frame": str(packed_s), "end_frame": str(packed_n), "out_file": str(d / "o.mp4"), "prompt": "spin", "duration": 3}]),
                encoding="utf-8",
            )
            rc_nocap = vi.main(["run", "--manifest", str(run_manifest), "--project", "p1", "--runner-cmd", "/usr/local/bin/safe-runner", "--confirm-spend"])
            self.assertEqual(rc_nocap, 2)

            # Confirm failed runner never leaks structured JSON error tokens into summary JSON
            fake_runner = d / "safe-runner.exe"
            fake_runner.write_text("stub", encoding="utf-8")
            fake_proc = subprocess.CompletedProcess(
                args=[str(fake_runner)],
                returncode=1,
                stdout="",
                stderr='{"api_key":"MOCK_RUNNER_KEY_99","cookie":"MOCK_RUNNER_COOKIE_88"}',
            )
            with mock.patch.object(vi.subprocess, "run", return_value=fake_proc):
                rc_fail = vi.main([
                    "run",
                    "--manifest", str(run_manifest),
                    "--project", "p1",
                    "--runner-cmd", str(fake_runner),
                    "--confirm-spend",
                    "--max-credits-per-clip", "9",
                ])
            self.assertEqual(rc_fail, 1)
            run_sum = d / "run_summary.json"
            self.assertTrue(run_sum.is_file())
            sum_txt = run_sum.read_text(encoding="utf-8")
            self.assertNotIn("MOCK_RUNNER_KEY_99", sum_txt)
            self.assertNotIn("MOCK_RUNNER_COOKIE_88", sum_txt)
            self.assertEqual(json.loads(sum_txt)["c1"]["error_kind"], "runner_nonzero_exit")
            _assert_json_has_no_user_paths(self, run_sum)

            # Confirm video-edit dry-run does not echo full raw command string
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc_v2v = vi.main([
                    "video-edit",
                    "--source", str(d / "base.mp4"),
                    "--prompt", "recolor cloak",
                    "--out-file", str(d / "out_v2v.mp4"),
                    "--project", "p1",
                    "--runner-cmd", "/usr/local/bin/safe-runner",
                ])
            self.assertEqual(rc_v2v, 0)
            self.assertNotIn("cmd=", buf.getvalue())

            # Confirm prep-v2v-base report writes relative/aliased paths (no user-home absolute paths)
            fdir = d / "v2v_frames"
            fdir.mkdir()
            frame_list = []
            for idx in range(24):
                img = np.full((360, 640, 3), (0, 177, 64), dtype=np.uint8)
                x0 = 260 + (idx if idx < 12 else max(0, 22 - idx)) * 3
                img[100:280, x0 : x0 + 80] = (90, 120, 150)
                fp = fdir / f"raw_{idx:04d}.png"
                Image.fromarray(img, "RGB").save(fp)
                frame_list.append(fp)
            in_mp4 = d / "src_base.mp4"
            out_mp4 = d / "out_v2v_base.mp4"
            strip_png = d / "v2v_strip.png"
            prep_rep = d / "v2v_prep_report.json"
            in_mp4.write_bytes(b"fake_mp4")
            fake_meta = {"width": 640, "height": 360, "fps": 24.0, "pix_fmt": "yuv420p", "color_space": "bt709", "color_primaries": "bt709", "color_transfer": "bt709", "color_range": "tv"}
            with mock.patch.object(vi, "probe_video_metadata", return_value=fake_meta), \
                 mock.patch.object(vi, "_encode_frames_to_mp4", side_effect=lambda *_a, **_kw: out_mp4.write_bytes(b"fake_out")), \
                 mock.patch.object(vi, "extract_video_frames", return_value=frame_list):
                vi.prepare_v2v_base_video(in_mp4, out_mp4, out_strip=strip_png, out_report=prep_rep, frames_dir=fdir)
            self.assertTrue(prep_rep.is_file())
            _assert_json_has_no_user_paths(self, prep_rep)

            # Confirm FFmpeg probe failure never leaks raw stderr tokens or absolute input path
            fake_ff_proc = subprocess.CompletedProcess(
                args=["ffmpeg"],
                returncode=1,
                stdout="",
                stderr='Error: {"api_key":"MOCK_PROBE_KEY_77","cookie":"MOCK_PROBE_COOKIE_66"}',
            )
            with mock.patch.object(vi, "find_ffprobe", return_value=None), \
                 mock.patch.object(vi, "find_ffmpeg", return_value="ffmpeg"), \
                 mock.patch.object(vi.subprocess, "run", return_value=fake_ff_proc):
                with self.assertRaises(RuntimeError) as cm_probe:
                    vi.probe_video_metadata(in_mp4)
                probe_err = str(cm_probe.exception)
                self.assertIn("ffmpeg_probe_failed", probe_err)
                self.assertNotIn("MOCK_PROBE_KEY_77", probe_err)
                self.assertNotIn("MOCK_PROBE_COOKIE_66", probe_err)
                self.assertNotIn(str(d), probe_err)

                cli_err = io.StringIO()
                with mock.patch("sys.stderr", cli_err):
                    rc_probe_cli = vi.main(["prep-v2v-base", "--input", str(in_mp4), "--out", str(d / "fail_out.mp4")])
                self.assertEqual(rc_probe_cli, 2)
                self.assertNotIn("MOCK_PROBE_KEY_77", cli_err.getvalue())
                self.assertNotIn("MOCK_PROBE_COOKIE_66", cli_err.getvalue())
                self.assertNotIn(str(d), cli_err.getvalue())

    def test_sample_video_compile_config_schema_end_to_end(self) -> None:
        sample = json.loads((REPO_ROOT / "examples" / "sample_video_compile.json").read_text(encoding="utf-8"))
        self.assertIn("crop_box", sample)
        self.assertIn("out_sheet", sample)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Materialize synthetic 1280x720 #00B140 green frames for each segment
            for seg in sample["segments"]:
                fdir = d / seg["name"]
                fdir.mkdir(parents=True, exist_ok=True)
                for idx in range(10):
                    img = np.full((720, 1280, 3), (0, 177, 64), dtype=np.uint8)
                    shift = idx * 2
                    img[200:600, 560 + shift : 720 + shift] = (96, 118, 140)
                    Image.fromarray(img, "RGB").save(fdir / f"frame_{idx:03d}.png")
                seg.pop("video_path", None)
                seg["frames_dir"] = str(fdir)
            sample["out_sheet"] = str(d / "compiled.png")
            sample["out_qa_gif"] = str(d / "compiled_qa.gif")
            sample["out_report"] = str(d / "compile_report.json")
            cfg_p = d / "compile_cfg.json"
            cfg_p.write_text(json.dumps(sample, indent=2), encoding="utf-8")
            rc_comp = vi.main(["compile", "--config", str(cfg_p)])
            self.assertEqual(rc_comp, 0)
            self.assertTrue((d / "compiled.png").is_file())
            self.assertTrue((d / "compile_report.json").is_file())
            report = json.loads((d / "compile_report.json").read_text(encoding="utf-8"))
            self.assertIn("qa", report)
            self.assertEqual(sum(len(s["picked_indices"]) for s in report["segments"]), 8)
            _assert_json_has_no_user_paths(self, d / "compile_report.json")

    def test_glb_inspect_and_vram_policy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            glb_p = d / "test_building.glb"
            _write_minimal_cube_glb(glb_p)
            self.assertEqual(check_glb.inspect_glb(glb_p, fit_rect="100,200,200,150"), 0)

            tex_p = d / "cube_albedo.png"
            Image.new("RGB", (16, 16), (120, 110, 100)).save(tex_p)
            imp_p = d / "cube_albedo.png.import"
            imp_p.write_text("[remap]\nimporter=\"texture\"\n\n[params]\ncompress/mode=0\nmipmaps/generate=false\n", encoding="utf-8")

            # Check fails before applying policy, passes after applying
            self.assertEqual(vram.main(["--root", str(d), "--check"]), 1)
            self.assertEqual(vram.main(["--root", str(d)]), 0)
            self.assertEqual(vram.main(["--root", str(d), "--check"]), 0)

    def test_glb_check_uv2_geometry_r13_and_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Clean table height 0.55m (<= 0.62 * 0.9472m = 0.587m) with TEXCOORD_1
            good_glb = d / "good_table.glb"
            _write_minimal_cube_glb(good_glb, height=0.55, include_uv2=True)
            out_buf = io.StringIO()
            with mock.patch("sys.stdout", out_buf):
                rc_ok = check_glb.main([
                    str(good_glb), "--check-uv2", "--check-geometry", "--r13-category", "table", "--json",
                ])
            self.assertEqual(rc_ok, 0)
            rep = json.loads(out_buf.getvalue())
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["uv2_audit"]["passed"])
            self.assertTrue(rep["geometry_audit"]["passed"])
            self.assertTrue(rep["geometry_audit"]["watertight"])
            self.assertTrue(rep["r13_audit"]["passed"])
            for s in _iter_json_strings(rep):
                self.assertNotRegex(s, _USER_HOME_RE)

            # Missing UV2 fails --check-uv2
            no_uv2 = d / "no_uv2.glb"
            _write_minimal_cube_glb(no_uv2, height=0.55, include_uv2=False)
            with mock.patch("sys.stdout", io.StringIO()):
                self.assertEqual(check_glb.main([str(no_uv2), "--check-uv2", "--json"]), 1)

            # Too-tall table (1.20m) fails --r13-category table
            tall = d / "tall_table.glb"
            _write_minimal_cube_glb(tall, height=1.20, include_uv2=True)
            with mock.patch("sys.stdout", io.StringIO()):
                self.assertEqual(check_glb.main([str(tall), "--r13-category", "table", "--json"]), 1)

            # Negative determinant transform or degenerate triangle fails --check-geometry
            neg_glb = d / "neg_scale.glb"
            _write_minimal_cube_glb(neg_glb, height=0.55, include_uv2=True, negative_scale=True)
            deg_glb = d / "degen.glb"
            _write_minimal_cube_glb(deg_glb, height=0.55, include_uv2=True, degenerate_tri=True)
            with mock.patch("sys.stdout", io.StringIO()):
                self.assertEqual(check_glb.main([str(neg_glb), "--check-geometry", "--json"]), 1)
                self.assertEqual(check_glb.main([str(deg_glb), "--check-geometry", "--json"]), 1)

    def test_replay_workflow_static_and_single_patch_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Build a 2x1 chroma-green 384x192 raw sheet (2 cells of 192x192)
            cell = np.full((192, 192, 3), (0, 177, 64), dtype=np.uint8)
            cell[53:181, 74:118] = (24, 26, 34)
            cell[55:76, 80:112] = (30, 32, 40)
            cell[66:88, 86:106] = (232, 184, 150)
            cell[89:168, 76:116] = (92, 126, 148)
            cell[168:181, 78:92] = (42, 36, 34)
            cell[168:181, 100:114] = (42, 36, 34)
            raw_sheet = np.hstack([cell, cell])
            raw_p = d / "raw_2x1.png"
            Image.fromarray(raw_sheet, "RGB").save(raw_p, format="PNG")
            raw_sha = rw.sha256_file(raw_p)

            manifest_p = d / "static_manifest.json"
            manifest = {
                "schema_version": 1,
                "task_kind": "static_sheet",
                "offline_demo": True,
                "source": "raw_2x1.png",
                "source_sha256": raw_sha,
                "input": "raw_2x1.png",
                "input_sha256": raw_sha,
                "action": "walk_S",
                "bg_mode": "chroma_green",
                "grid": [2, 1],
                "calls": 0,
                "boot_y": 180,
                "cell_size": [192, 192],
                "protections": {"face_box": [84, 62, 108, 90], "weapon": [], "shoes": []},
                "normal_policy": "v2",
                "output": "out_static",
                "cells": [
                    {"index": 0, "direction": "S", "frame": 0, "duration_ms": 160, "inverse": [0, 0]},
                    {"index": 1, "direction": "S", "frame": 1, "duration_ms": 160, "inverse": [0, 0]},
                ],
            }
            manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            # Dry-run succeeds with zero files written
            dry = rw.replay_manifest(manifest_p, dry_run=True)
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["actual_calls"], 0)
            self.assertFalse((d / "out_static" / "frames.png").exists())

            # Real offline replay produces frames.png + normal.png + relative receipt
            receipt = rw.replay_manifest(manifest_p)
            self.assertEqual(receipt["actual_calls"], 0)
            self.assertTrue((d / "out_static" / "frames.png").is_file())
            self.assertTrue((d / "out_static" / "normal.png").is_file())
            _assert_json_has_no_user_paths(self, manifest_p)

            # Re-running intact manifest returns cached receipt
            receipt2 = rw.replay_manifest(manifest_p)
            self.assertEqual(receipt2["signature"], receipt["signature"])

            # Single-cell patch replaces cell 1 while keeping cell 0 byte-for-byte identical
            base_rgba = np.array(Image.open(d / "out_static" / "frames.png").convert("RGBA"), dtype=np.uint8)
            cell0_before = rw.digest_array(base_rgba[:, :192])
            cell2 = cell.copy()
            cell2[110:150, 82:110] = (140, 108, 86)  # recolored lower torso in cell 1 only
            patch_raw_p = d / "patch_cell.png"
            Image.fromarray(cell2, "RGB").save(patch_raw_p, format="PNG")
            patch_sha = rw.sha256_file(patch_raw_p)
            base_sha = rw.sha256_file(d / "out_static" / "frames.png")

            patch_manifest_p = d / "patch_manifest.json"
            patch_manifest = {
                "schema_version": 1,
                "task_kind": "single_patch",
                "offline_demo": True,
                "source": "patch_cell.png",
                "source_sha256": patch_sha,
                "input": "patch_cell.png",
                "input_sha256": patch_sha,
                "base": "out_static/frames.png",
                "base_sha256": base_sha,
                "base_cols": 2,
                "target": 1,
                "action": "walk_S_patch",
                "bg_mode": "chroma_green",
                "grid": [1, 1],
                "calls": 0,
                "boot_y": 180,
                "cell_size": [192, 192],
                "protections": {"face_box": [84, 62, 108, 90], "weapon": [], "shoes": []},
                "normal_policy": "v2",
                "output": "out_patch",
                "cells": [{"index": 0, "direction": "S", "frame": 1, "duration_ms": 160, "inverse": [0, 0]}],
            }
            patch_manifest_p.write_text(json.dumps(patch_manifest, indent=2), encoding="utf-8")
            patch_rc = rw.main([str(patch_manifest_p)])
            self.assertEqual(patch_rc, 0)
            patched_rgba = np.array(Image.open(d / "out_patch" / "frames.png").convert("RGBA"), dtype=np.uint8)
            self.assertEqual(rw.digest_array(patched_rgba[:, :192]), cell0_before)
            _assert_json_has_no_user_paths(self, patch_manifest_p)

            # Tampering output after receipt triggers resume integrity failure
            (d / "out_static" / "frames.png").write_bytes(b"corrupted")
            with self.assertRaises(ValueError):
                rw.replay_manifest(manifest_p)

    def test_gemini_2d_dry_run_and_local_process(self) -> None:
        manifest = REPO_ROOT / "examples" / "sample_gemini_manifest.json"
        with tempfile.TemporaryDirectory() as td:
            # Default generate (no --dry-run, no --confirm-spend) must NEVER read key or invoke API
            with mock.patch.object(gem2d, "resolve_api_key") as m_key, mock.patch.object(gem2d, "call_gemini_image") as m_call:
                rc = gem2d.main(
                    [
                        "generate",
                        "--preset",
                        "manifest",
                        "--manifest",
                        str(manifest),
                        "--out-dir",
                        td,
                    ]
                )
                self.assertEqual(rc, 0)
                m_key.assert_not_called()
                m_call.assert_not_called()

            # Default edit (no --dry-run, no --confirm-spend) must NEVER read key or invoke API
            src_img = Path(td) / "single.png"
            Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(src_img)
            with mock.patch.object(gem2d, "resolve_api_key") as m_key, mock.patch.object(gem2d, "call_gemini_image") as m_call:
                rc_edit = gem2d.main(
                    [
                        "edit",
                        "--input-image",
                        str(src_img),
                        "--prompt",
                        "shift hue to deep slate",
                        "--out-dir",
                        td,
                    ]
                )
                self.assertEqual(rc_edit, 0)
                m_key.assert_not_called()
                m_call.assert_not_called()

            # Confirm --confirm-spend without explicit --max-calls fails closed before reading key
            with mock.patch.object(gem2d, "resolve_api_key") as m_key, mock.patch.object(gem2d, "call_gemini_image") as m_call:
                rc_gen_nocap = gem2d.main([
                    "generate", "--preset", "manifest", "--manifest", str(manifest),
                    "--out-dir", td, "--confirm-spend",
                ])
                self.assertEqual(rc_gen_nocap, 2)
                rc_edit_nocap = gem2d.main([
                    "edit", "--input-image", str(src_img), "--prompt", "recolor",
                    "--out-dir", td, "--confirm-spend",
                ])
                self.assertEqual(rc_edit_nocap, 2)
                m_key.assert_not_called()
                m_call.assert_not_called()

            # Structured SDK error must never leak raw JSON api_key/cookie fields to stderr or RuntimeError
            class _FakeClient:
                def __init__(self, **_kw):
                    self.interactions = self
                def create(self, **_kw):
                    raise ValueError('{"status":429,"api_key":"MOCK_JSON_API_VAL","cookie":"MOCK_JSON_COOKIE_VAL"}')

            fake_genai = mock.MagicMock()
            fake_genai.Client.side_effect = _FakeClient
            fake_google = mock.MagicMock(genai=fake_genai)
            err_buf = io.StringIO()
            with mock.patch.dict("sys.modules", {"google": fake_google, "google.genai": fake_genai}), \
                 mock.patch("sys.stderr", err_buf):
                with self.assertRaises(RuntimeError) as cm:
                    gem2d.call_gemini_image({"model": "gemini-nano-banana-3", "input": "x"}, api_key="k")
            self.assertNotIn("MOCK_JSON_API_VAL", str(cm.exception))
            self.assertNotIn("MOCK_JSON_COOKIE_VAL", str(cm.exception))
            self.assertNotIn("MOCK_JSON_API_VAL", err_buf.getvalue())
            self.assertNotIn("MOCK_JSON_COOKIE_VAL", err_buf.getvalue())

            # SDK client initialization error must also be sanitized (including Unicode superscript & leading-zero codes)
            self.assertEqual(gem2d._validated_http_status(429, is_rate_limit=True), "429")
            self.assertEqual(gem2d._validated_http_status("503", is_rate_limit=False), "503")
            self.assertEqual(gem2d._validated_http_status("\u00b2", is_rate_limit=False), "unknown")
            self.assertEqual(gem2d._validated_http_status("0429", is_rate_limit=False), "unknown")
            self.assertEqual(gem2d._validated_http_status(True, is_rate_limit=False), "unknown")

            def _boom_init(**_kw):
                exc = ValueError('{"api_key":"MOCK_INIT_KEY_55","cookie":"MOCK_INIT_COOKIE_44"}')
                exc.code = "\u00b2"  # Unicode superscript digit that passes str.isdigit() but fails int()
                raise exc

            fake_genai_init = mock.MagicMock()
            fake_genai_init.Client.side_effect = _boom_init
            fake_google_init = mock.MagicMock(genai=fake_genai_init)
            init_err_buf = io.StringIO()
            with mock.patch.dict("sys.modules", {"google": fake_google_init, "google.genai": fake_genai_init}), \
                 mock.patch.object(gem2d, "resolve_api_key", return_value="dummy-key"), \
                 mock.patch("sys.stderr", init_err_buf):
                with self.assertRaises(RuntimeError) as cm_init:
                    gem2d.call_gemini_image({"model": "gemini-nano-banana-3", "input": "x"}, api_key="k")
                self.assertIn("init failed (status=unknown", str(cm_init.exception))
                self.assertNotIn("MOCK_INIT_KEY_55", str(cm_init.exception))
                self.assertNotIn("MOCK_INIT_COOKIE_44", str(cm_init.exception))

                rc_init_cli = gem2d.main([
                    "edit", "--input-image", str(src_img), "--prompt", "recolor",
                    "--out-dir", td, "--confirm-spend", "--max-calls", "1",
                ])
            self.assertEqual(rc_init_cli, 1)
            self.assertNotIn("MOCK_INIT_KEY_55", init_err_buf.getvalue())
            self.assertNotIn("MOCK_INIT_COOKIE_44", init_err_buf.getvalue())
            self.assertNotIn("Traceback", init_err_buf.getvalue())

            # Exceeding --max-calls on --confirm-spend fails closed before reading key
            two_manifest = Path(td) / "two.json"
            one_entry = json.loads(manifest.read_text(encoding="utf-8"))[0]
            two_manifest.write_text(json.dumps([one_entry, dict(one_entry, id="sheet_02_extra")]), encoding="utf-8")
            with mock.patch.object(gem2d, "resolve_api_key") as m_key:
                rc_cap = gem2d.main(
                    [
                        "generate",
                        "--preset",
                        "manifest",
                        "--manifest",
                        str(two_manifest),
                        "--out-dir",
                        td,
                        "--confirm-spend",
                        "--max-calls",
                        "1",
                    ]
                )
                self.assertEqual(rc_cap, 2)
                m_key.assert_not_called()

            # Unsafe traversal stem is rejected
            with self.assertRaises(ValueError):
                validate_safe_stem("../escape", label="job_id")

            # Secret redaction helper scrubs tokens, structured JSON fields, and user home paths
            fake_tok = "AIza" + "SyUnitTestRedactionValue12345678"
            fake_home = "C:" + "\\Us" + "ers\\alice\\proj"
            cleaned = redact_secrets(
                f'Bearer secret-token-9999 key={fake_tok} {{"api_key":"MOCK_JSON_KEY","cookie":"MOCK_COOKIE"}} {fake_home}'
            )
            self.assertNotIn(fake_tok, cleaned)
            self.assertNotIn("secret-token-9999", cleaned)
            self.assertNotIn("MOCK_JSON_KEY", cleaned)
            self.assertNotIn("MOCK_COOKIE", cleaned)
            self.assertNotIn("alice", cleaned)
            struct_clean = redact_structured({"api_key": "M1", "nested": {"cookie": "M2", "ok": "safe"}})
            self.assertEqual(struct_clean["api_key"], "[REDACTED]")
            self.assertEqual(struct_clean["nested"]["cookie"], "[REDACTED]")
            self.assertEqual(struct_clean["nested"]["ok"], "safe")

            # Local 0-cost 2x2 white cutout & slicing
            sheet = np.full((256, 256, 3), 255, dtype=np.uint8)
            for oy, ox, col in ((20, 20, (180, 40, 40)), (20, 148, (40, 80, 180)), (148, 20, (40, 150, 60)), (148, 148, (180, 140, 40))):
                sheet[oy : oy + 80, ox : ox + 80] = col
            raw_p = Path(td) / "icons_2x2.png"
            Image.fromarray(sheet, "RGB").save(raw_p)
            rc2 = gem2d.main(
                [
                    "process",
                    "--input",
                    str(raw_p),
                    "--out-dir",
                    str(Path(td) / "derived"),
                    "--grid",
                    "2x2",
                    "--keys",
                    "a,b,c,d",
                    "--contact-sheet",
                    str(Path(td) / "qa.png"),
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue((Path(td) / "derived" / "a.png").is_file())
            self.assertTrue((Path(td) / "qa.png").is_file())

    def test_gemini_2d_chroma_green_twilight_purple_and_grids(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src_img = Path(td) / "sprite.png"
            Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(src_img)
            with mock.patch.object(gem2d, "resolve_api_key") as m_key, mock.patch.object(gem2d, "call_gemini_image") as m_call:
                buf_g = io.StringIO()
                with mock.patch("sys.stdout", buf_g):
                    rc_g = gem2d.main([
                        "generate", "--preset", "custom", "--job-id", "walk_vol1",
                        "--bg-mode", "chroma_green", "--grid", "4x2", "--image-size", "2K",
                        "--prompt", "HD-2D swordsman walk cycle", "--out-dir", td,
                    ])
                self.assertEqual(rc_g, 0)
                self.assertIn("#00B140", buf_g.getvalue())
                self.assertIn("4x2", buf_g.getvalue())

                buf_p = io.StringIO()
                with mock.patch("sys.stdout", buf_p):
                    rc_p = gem2d.main([
                        "generate", "--preset", "custom", "--job-id", "jade_monk",
                        "--bg-mode", "twilight_purple", "--grid", "4x4", "--image-size", "2K",
                        "--prompt", "HD-2D emerald robe stance", "--out-dir", td,
                    ])
                self.assertEqual(rc_p, 0)
                self.assertIn("#6A359C", buf_p.getvalue())
                self.assertIn("4x4", buf_p.getvalue())

                buf_e = io.StringIO()
                with mock.patch("sys.stdout", buf_e):
                    rc_e = gem2d.main([
                        "edit", "--input-image", str(src_img), "--bg-mode", "chroma_green",
                        "--prompt", "darken boots", "--out-dir", td,
                    ])
                self.assertEqual(rc_e, 0)
                self.assertIn("#00B140", buf_e.getvalue())
                m_key.assert_not_called()
                m_call.assert_not_called()

    def test_doctor_missing_parent_pkg_and_blender_error_no_arg_echo(self) -> None:
        real_find_spec = hd2d_art.importlib.util.find_spec

        def fake_find_spec(name: str):
            if name == "google.genai":
                raise ModuleNotFoundError("No module named 'google'")
            return real_find_spec(name)

        with mock.patch.object(hd2d_art.importlib.util, "find_spec", side_effect=fake_find_spec):
            self.assertFalse(hd2d_art._has_module("google.genai"))
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                self.assertEqual(hd2d_art.run_doctor(as_json=True), 0)
            data = json.loads(buf.getvalue())
            self.assertFalse(data["python_packages"]["google.genai"])

        err_buf = io.StringIO()
        with mock.patch.object(hd2d_art.shutil, "which", return_value=None), mock.patch("sys.stderr", err_buf):
            rc = hd2d_art.main(["mannequin", "--probe-arg-never-echo"])
        self.assertEqual(rc, 3)
        self.assertNotIn("--probe-arg-never-echo", err_buf.getvalue())

    def test_install_script_refuses_unrelated_overwrite(self) -> None:
        if sys.platform != "win32":
            return
        ps_script = REPO_ROOT / "scripts" / "install_local.ps1"
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            unrelated = d / "not_a_skill"
            unrelated.mkdir()
            sentinel = unrelated / "keep_me.txt"
            sentinel.write_text("precious", encoding="utf-8")

            # Must refuse -Force when target is not an existing hd2d-art-pipeline directory
            res = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script), "-TargetDir", str(unrelated), "-Force"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertTrue(sentinel.is_file())

            # Must refuse -Force when SKILL.md mentions name only in body prose (not YAML frontmatter)
            body_only = d / "fake_skill_body"
            body_only.mkdir()
            (body_only / "SKILL.md").write_text("# Docs\nname: hd2d-art-pipeline\n", encoding="utf-8")
            (body_only / "keep_body.txt").write_text("precious", encoding="utf-8")
            res_body = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script), "-TargetDir", str(body_only), "-Force"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(res_body.returncode, 0)
            self.assertTrue((body_only / "keep_body.txt").is_file())

            # Fresh install into empty target succeeds, re-install without -Force fails, re-install with -Force succeeds
            target = d / "hd2d-art-pipeline"
            r1 = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script), "-TargetDir", str(target)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertTrue((target / "SKILL.md").is_file())

            r2 = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script), "-TargetDir", str(target)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(r2.returncode, 0)

            # Simulate swap failure: override Move-Item on the 2nd call and verify old marker is restored cleanly
            (target / "old_marker.txt").write_text("v1", encoding="utf-8")
            rollback_cmd = (
                "$script:moveCalls = 0; "
                "function Move-Item { "
                "  param([string]$LiteralPath, [string]$Destination) "
                "  $script:moveCalls++; "
                "  if ($script:moveCalls -eq 2) { throw 'simulated swap failure' } "
                "  Microsoft.PowerShell.Management\\Move-Item -LiteralPath $LiteralPath -Destination $Destination "
                "}; "
                f"& '{ps_script}' -TargetDir '{target}' -Force"
            )
            r_rb = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", rollback_cmd],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(r_rb.returncode, 0)
            self.assertTrue((target / "old_marker.txt").is_file(), "Rollback must restore original target directory")
            self.assertEqual((target / "old_marker.txt").read_text(encoding="utf-8"), "v1")
            self.assertEqual(list(d.glob("*.bak.*")), [], "Backup directory should be restored back to target")

            r3 = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_script), "-TargetDir", str(target), "-Force"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            self.assertTrue((target / "scripts" / "hd2d_art.py").is_file())


if __name__ == "__main__":
    unittest.main()
