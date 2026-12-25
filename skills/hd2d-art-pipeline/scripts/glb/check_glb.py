#!/usr/bin/env python3
"""Read-only GLB geometry, UV2, R13 furniture scale, transform AABB, skew, texture, and HD-2D fit inspector.

Applies glTF 2.0 scene/node transform hierarchies (column-major matrix or TRS) so
reported WORLD_AABB_MIN / WORLD_AABB_MAX / WORLD_SIZE match Godot/Unity imported Node3D space.
"""

from __future__ import annotations

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np
from PIL import Image

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from core.sanitize import safe_report_path

FRONT_OVERHANG_MARGIN = 0.34
DEFAULT_DOOR_OFFSET_M = 0.90
DEFAULT_UNIT_H_M = 0.9472

# R13 furniture max top-height caps expressed in multiples of 1H (adult hero height).
R13_CAPS_H: dict[str, float] = {
    "stool": 0.78,
    "chair": 0.78,
    "couch": 0.85,
    "table": 0.62,
    "deck": 0.62,
    "brazier": 0.90,
    "censer": 0.90,
    "tall_furniture": 1.38,
    "large": 1.38,
}


def _quat_to_mat3(q: list[float]) -> np.ndarray:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = x * x + y * y + z * z + w * w
    if n > 0.0:
        s = 2.0 / n
    else:
        return np.eye(3, dtype=np.float64)
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float64,
    )


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
    if "scale" in node:
        sx, sy, sz = (float(v) for v in node["scale"])
        S = np.diag([sx, sy, sz, 1.0])
    else:
        S = np.eye(4, dtype=np.float64)
    if "rotation" in node:
        R = np.eye(4, dtype=np.float64)
        R[:3, :3] = _quat_to_mat3(node["rotation"])
    else:
        R = np.eye(4, dtype=np.float64)
    if "translation" in node:
        T = np.eye(4, dtype=np.float64)
        T[:3, 3] = [float(v) for v in node["translation"]]
    else:
        T = np.eye(4, dtype=np.float64)
    return T @ R @ S


def _read_accessor(j: dict[str, Any], bin_chunk: bytes, idx: int) -> np.ndarray:
    a = j["accessors"][idx]
    if "bufferView" not in a:
        raise ValueError(f"Accessor {idx} has no bufferView (sparse or Draco/Meshopt compressed mesh).")
    bv = j["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    dt_map = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    dt = dt_map[a["componentType"]]
    itemsize = np.dtype(dt).itemsize
    stride = bv.get("byteStride", nc * itemsize)
    arr = np.ndarray(
        (a["count"], nc),
        dtype=dt,
        buffer=bin_chunk,
        offset=off,
        strides=(stride, itemsize),
    )
    if a.get("normalized", False) and dt != np.float32:
        info = np.iinfo(dt)
        if info.min < 0:
            arr = np.maximum(arr.astype(np.float32) / float(info.max), -1.0)
        else:
            arr = arr.astype(np.float32) / float(info.max)
    return arr


def _audit_primitive_geometry(pos: np.ndarray, tri_indices: np.ndarray) -> tuple[int, int, int]:
    """Return (degenerate_tris, non_manifold_edges, open_boundary_edges) for indexed triangles."""
    if tri_indices.size == 0:
        return 0, 0, 0
    tris = tri_indices.reshape(-1, 3)
    same_vert = (tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0])
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area2 = np.linalg.norm(cross, axis=1)
    degen = int(np.sum(same_vert | (area2 < 1e-10)))

    # Quantize vertex positions at 0.1 mm so split UV seams still share topological edges.
    q_verts = np.rint(pos * 10000.0).astype(np.int64)
    vert_keys = [tuple(row) for row in q_verts.tolist()]
    edge_counts: Counter[tuple[tuple[int, int, int], tuple[int, int, int]]] = Counter()
    for a, b, c in tris.tolist():
        ka, kb, kc = vert_keys[a], vert_keys[b], vert_keys[c]
        for u, v in ((ka, kb), (kb, kc), (kc, ka)):
            if u == v:
                continue
            edge = (u, v) if u < v else (v, u)
            edge_counts[edge] += 1
    non_manifold = sum(1 for cnt in edge_counts.values() if cnt > 2)
    open_boundary = sum(1 for cnt in edge_counts.values() if cnt == 1)
    return degen, non_manifold, open_boundary


def inspect_glb(
    glb_path: Path,
    fit_rect: str | None = None,
    scale_ov: float | None = None,
    z_offset: float = 0.0,
    pixels_per_meter: float = 100.0,
    *,
    check_uv2: bool = False,
    check_geometry: bool = False,
    r13_category: str | None = None,
    unit_h: float = DEFAULT_UNIT_H_M,
    as_json: bool = False,
) -> int:
    if not glb_path.is_file():
        print(f"ERROR: File not found: {glb_path.name}", file=sys.stderr)
        return 1

    data = glb_path.read_bytes()
    if len(data) < 20:
        print(f"ERROR: File too small to be GLB: {glb_path.name}", file=sys.stderr)
        return 1

    magic, ver, _total = struct.unpack("<4sII", data[:12])
    if magic != b"glTF":
        print(f"ERROR: Invalid GLB magic {magic!r} in {glb_path.name}", file=sys.stderr)
        return 1

    offset = 12
    j: dict[str, Any] | None = None
    bin_chunk = b""
    while offset + 8 <= len(data):
        clen, ctype = struct.unpack("<II", data[offset : offset + 8])
        cdata = data[offset + 8 : offset + 8 + clen]
        if ctype == 0x4E4F534A:
            j = json.loads(cdata.decode("utf-8"))
        elif ctype == 0x004E4942:
            bin_chunk = cdata
        offset += 8 + clen

    if j is None:
        print(f"ERROR: Missing JSON chunk in {glb_path.name}", file=sys.stderr)
        return 1

    exts = set(j.get("extensionsUsed", [])) | set(j.get("extensionsRequired", []))
    comp_exts = exts & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}
    if comp_exts:
        print(f"ERROR: Compressed glTF extensions detected {sorted(comp_exts)}; export uncompressed GLB.", file=sys.stderr)
        return 2

    mesh_cache: dict[int, tuple[int, list[np.ndarray]]] = {}
    raw_pmin, raw_pmax = [], []
    raw_tris = 0
    total_primitives = 0
    uv2_missing_primitives: list[str] = []
    geom_degen_tris = 0
    geom_non_manifold_edges = 0
    geom_open_boundary_edges = 0

    for m_idx, m in enumerate(j.get("meshes", [])):
        m_name = str(m.get("name") or f"mesh_{m_idx}")
        m_tris = 0
        m_pos_list: list[np.ndarray] = []
        for p_idx, p in enumerate(m.get("primitives", [])):
            total_primitives += 1
            if p.get("extensions", {}).keys() & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}:
                print("ERROR: Primitive uses Draco/Meshopt compression.", file=sys.stderr)
                return 2
            attrs = p.get("attributes", {})
            if "TEXCOORD_1" not in attrs:
                uv2_missing_primitives.append(f"{m_name}[{p_idx}]")
            pos = _read_accessor(j, bin_chunk, attrs["POSITION"]).astype(np.float64, copy=False)
            mode = int(p.get("mode", 4))
            if "indices" in p:
                idx_arr = _read_accessor(j, bin_chunk, p["indices"]).reshape(-1).astype(np.int64, copy=False)
                m_tris += len(idx_arr) // 3
            else:
                idx_arr = np.arange(len(pos), dtype=np.int64)
                m_tris += len(pos) // 3
            if check_geometry and mode == 4 and len(idx_arr) >= 3:
                usable = (len(idx_arr) // 3) * 3
                d_t, nm_e, ob_e = _audit_primitive_geometry(pos, idx_arr[:usable])
                geom_degen_tris += d_t
                geom_non_manifold_edges += nm_e
                geom_open_boundary_edges += ob_e
            raw_pmin.append(pos.min(axis=0))
            raw_pmax.append(pos.max(axis=0))
            m_pos_list.append(pos)
        raw_tris += m_tris
        mesh_cache[m_idx] = (m_tris, m_pos_list)

    nodes = j.get("nodes", [])
    scenes = j.get("scenes", [])
    if scenes:
        scene_idx = j.get("scene", 0)
        root_indices = scenes[scene_idx].get("nodes", [])
    else:
        child_set = {c for n in nodes for c in n.get("children", [])}
        root_indices = [i for i in range(len(nodes)) if i not in child_set]

    world_mins, world_maxs = [], []
    scene_tris = 0
    non_identity_nodes: list[str] = []
    negative_det_nodes: list[str] = []

    def visit(n_idx: int, parent_mat: np.ndarray) -> None:
        nonlocal scene_tris
        node = nodes[n_idx]
        node_name = str(node.get("name", f"node_{n_idx}"))
        local_mat = _node_local_matrix(node)
        if not np.allclose(local_mat, np.eye(4), atol=1e-6):
            non_identity_nodes.append(node_name)
        world_mat = parent_mat @ local_mat
        if "mesh" in node and node["mesh"] in mesh_cache:
            if float(np.linalg.det(world_mat[:3, :3])) < 0.0:
                negative_det_nodes.append(node_name)
            m_tris, pos_list = mesh_cache[node["mesh"]]
            scene_tris += m_tris
            rot_scale = world_mat[:3, :3].T
            trans = world_mat[:3, 3]
            for pos in pos_list:
                wpos = pos @ rot_scale + trans
                world_mins.append(wpos.min(axis=0))
                world_maxs.append(wpos.max(axis=0))
        for ch_idx in node.get("children", []):
            visit(ch_idx, world_mat)

    for r_idx in root_indices:
        visit(r_idx, np.eye(4, dtype=np.float64))

    if not world_mins:
        if not raw_pmin:
            print(f"ERROR: No mesh vertices found in {glb_path.name}", file=sys.stderr)
            return 1
        w_min = np.min(raw_pmin, axis=0)
        w_max = np.max(raw_pmax, axis=0)
        scene_tris = raw_tris
    else:
        w_min = np.min(world_mins, axis=0)
        w_max = np.max(world_maxs, axis=0)

    w_size = w_max - w_min
    file_mb = len(data) / (1024.0 * 1024.0)

    skew_report: list[str] = []
    max_abs_skew = 0.0
    prim0 = j.get("meshes", [{}])[0].get("primitives", [{}])[0]
    if "NORMAL" in prim0.get("attributes", {}):
        nrm = _read_accessor(j, bin_chunk, prim0["attributes"]["NORMAL"]).astype(np.float64, copy=False)
        horiz_mask = np.hypot(nrm[:, 0], nrm[:, 2]) > 0.75
        hn = nrm[horiz_mask]
        if len(hn) > 200:
            ang = np.degrees(np.arctan2(hn[:, 0], hn[:, 2]))
            skew_vals = []
            for t in [0.0, 90.0, -90.0, 180.0]:
                diff = np.where(ang < 0, ang + 180.0, ang - 180.0) if t == 180.0 else ang - t
                m = np.abs(diff) < 18.0
                if m.sum() > 300:
                    med = float(np.median(diff[m]))
                    skew_report.append(f"{t:.0f}:{med:+.2f}deg")
                    skew_vals.append(med)
            max_abs_skew = max((abs(v) for v in skew_vals), default=0.0)

    materials_info = []
    for mi, mat in enumerate(j.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness", {})
        materials_info.append(
            {
                "index": mi,
                "name": mat.get("name", "?"),
                "base_color_tex": "baseColorTexture" in pbr,
                "normal_tex": "normalTexture" in mat,
                "mr_tex": "metallicRoughnessTexture" in pbr,
            }
        )

    images_info = []
    for i, img in enumerate(j.get("images", [])):
        if "bufferView" not in img:
            images_info.append({"index": i, "external_uri": img.get("uri", "?")})
            continue
        bv = j["bufferViews"][img["bufferView"]]
        raw = bin_chunk[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
        im = Image.open(io.BytesIO(raw))
        images_info.append(
            {
                "index": i,
                "name": img.get("name", "?"),
                "mime": img.get("mimeType", "?"),
                "size": list(im.size),
                "mode": im.mode,
            }
        )

    fit_info: dict[str, Any] | None = None
    if fit_rect:
        parts = [float(x.strip()) for x in fit_rect.split(",")]
        if len(parts) != 4:
            raise ValueError("--fit-rect expects 4 comma-separated gameplay pixel values: x,y,w,h")
        _rx, ry, rw, rd = parts
        inv_ppm = 1.0 / max(1e-6, pixels_per_meter)
        rect_w_m = rw * inv_ppm
        rect_d_m = rd * inv_ppm
        center_z_m = (ry + rd * 0.5) * inv_ppm
        rect_end_z_m = (ry + rd) * inv_ppm
        door_player_z = rect_end_z_m + DEFAULT_DOOR_OFFSET_M

        s = scale_ov if scale_ov is not None else (rect_w_m / max(1e-6, w_size[0]))
        scaled_w, scaled_h, scaled_d = w_size * s
        sug_y_offset = -w_min[1] * s - 0.005
        world_z_min = center_z_m + z_offset + s * w_min[2]
        world_z_max = center_z_m + z_offset + s * w_max[2]
        front_facade_z = world_z_min + max(0.25, (world_z_max - world_z_min) - FRONT_OVERHANG_MARGIN)
        gate_ok = front_facade_z <= door_player_z
        fit_info = {
            "target_rect_m": [round(rect_w_m, 4), round(rect_d_m, 4)],
            "center_z_m": round(center_z_m, 4),
            "door_player_z_m": round(door_player_z, 4),
            "scale": round(float(s), 4),
            "scaled_size_m": [round(float(scaled_w), 4), round(float(scaled_h), 4), round(float(scaled_d), 4)],
            "suggested_y_offset": round(float(sug_y_offset), 4),
            "world_z_range": [round(float(world_z_min), 4), round(float(world_z_max), 4)],
            "front_facade_z": round(float(front_facade_z), 4),
            "occlusion_gate_ok": bool(gate_ok),
        }

    gate_failures: list[str] = []
    uv2_info: dict[str, Any] | None = None
    if check_uv2:
        uv2_ok = total_primitives > 0 and len(uv2_missing_primitives) == 0
        uv2_info = {
            "passed": uv2_ok,
            "total_primitives": total_primitives,
            "missing_primitives": uv2_missing_primitives,
        }
        if not uv2_ok:
            gate_failures.append(f"UV2_MISSING({len(uv2_missing_primitives)}/{total_primitives})")

    geom_info: dict[str, Any] | None = None
    if check_geometry:
        geom_ok = geom_degen_tris == 0 and geom_non_manifold_edges == 0 and len(negative_det_nodes) == 0
        geom_info = {
            "passed": geom_ok,
            "degenerate_tris": geom_degen_tris,
            "non_manifold_edges": geom_non_manifold_edges,
            "open_boundary_edges": geom_open_boundary_edges,
            "watertight": geom_open_boundary_edges == 0,
            "negative_det_nodes": negative_det_nodes,
        }
        if not geom_ok:
            gate_failures.append(
                f"GEOMETRY_FAIL(degen={geom_degen_tris},non_manifold={geom_non_manifold_edges},neg_det={len(negative_det_nodes)})"
            )

    r13_info: dict[str, Any] | None = None
    if r13_category:
        if r13_category not in R13_CAPS_H:
            raise ValueError(f"Unsupported --r13-category {r13_category!r}")
        if unit_h <= 0.0:
            raise ValueError(f"--unit-h must be > 0, got {unit_h}")
        eff_scale = float(scale_ov) if scale_ov is not None else 1.0
        eff_height_m = float(w_size[1]) * eff_scale
        cap_h = R13_CAPS_H[r13_category]
        height_h = eff_height_m / float(unit_h)
        r13_ok = 0.0 < height_h <= cap_h + 1e-6
        r13_info = {
            "passed": r13_ok,
            "category": r13_category,
            "unit_h_m": round(float(unit_h), 4),
            "scale": round(eff_scale, 4),
            "height_m": round(eff_height_m, 4),
            "height_h": round(height_h, 4),
            "cap_h": cap_h,
            "cap_m": round(cap_h * float(unit_h), 4),
        }
        if not r13_ok:
            gate_failures.append(f"R13_EXCEEDED({r13_category}: {height_h:.3f}H > {cap_h:.2f}H)")

    report: dict[str, Any] = {
        "file": safe_report_path(glb_path),
        "file_mb": round(file_mb, 3),
        "gltf_version": ver,
        "tris": scene_tris,
        "raw_mesh_tris": raw_tris,
        "world_size": [round(float(v), 4) for v in w_size],
        "world_aabb_min": [round(float(v), 4) for v in w_min],
        "world_aabb_max": [round(float(v), 4) for v in w_max],
        "non_identity_nodes": non_identity_nodes,
        "horiz_normal_skew": skew_report,
        "max_abs_skew_deg": round(max_abs_skew, 3),
        "materials": materials_info,
        "images": images_info,
        "fit": fit_info,
        "uv2_audit": uv2_info,
        "geometry_audit": geom_info,
        "r13_audit": r13_info,
        "passed": len(gate_failures) == 0,
        "gate_failures": gate_failures,
    }

    if as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["passed"] else 1

    print(f"FILE={safe_report_path(glb_path)} ({file_mb:.2f} MB, glTF v{ver})")
    print(f"TRIS={scene_tris:,}" + (f" (raw_mesh_tris={raw_tris:,})" if scene_tris != raw_tris else ""))
    print(f"WORLD_SIZE = [{w_size[0]:.4f}, {w_size[1]:.4f}, {w_size[2]:.4f}]  (W=X, H=Y, D=Z)")
    print(f"WORLD_AABB_MIN = [{w_min[0]:.4f}, {w_min[1]:.4f}, {w_min[2]:.4f}]")
    print(f"WORLD_AABB_MAX = [{w_max[0]:.4f}, {w_max[1]:.4f}, {w_max[2]:.4f}]")
    if non_identity_nodes:
        r_size = np.max(raw_pmax, axis=0) - np.min(raw_pmin, axis=0)
        print(f"NODE_TRANSFORMS_APPLIED = {non_identity_nodes} (raw_mesh_size=[{r_size[0]:.4f}, {r_size[1]:.4f}, {r_size[2]:.4f}])")

    if w_size[1] < 0.35 * min(w_size[0], w_size[2]):
        print("WARN: Height (Y) is unusually small vs X/Z -- check if model is Z-up / lying flat!")

    if skew_report:
        status = "ORTHO_OK" if max_abs_skew <= 1.5 else f"WARN_SKEW_DETECTED(max={max_abs_skew:.2f}deg > 1.5deg, needs XZ orthorectification)"
        print(f"HORIZ_NORMAL_SKEW = {skew_report} -> {status}")

    for mat in materials_info:
        print(
            f"MAT[{mat['index']}] name={mat['name']!r} "
            f"baseColorTex={mat['base_color_tex']} "
            f"normalTex={mat['normal_tex']} "
            f"mrTex={mat['mr_tex']}"
        )

    for img in images_info:
        if "external_uri" in img:
            print(f"IMG[{img['index']}] external_uri={img['external_uri']}")
        else:
            print(f"IMG[{img['index']}] name={img['name']!r} mime={img['mime']} size={tuple(img['size'])} mode={img['mode']}")

    if fit_info:
        print("--- HD-2D FIT & OCCLUSION ESTIMATE ---")
        print(
            f"TARGET_RECT_M = {fit_info['target_rect_m'][0]:.3f}m (W) x {fit_info['target_rect_m'][1]:.3f}m (D) | "
            f"center_z={fit_info['center_z_m']:.3f}m | door_player_z~={fit_info['door_player_z_m']:.3f}m"
        )
        sw, sh, sd = fit_info["scaled_size_m"]
        print(f"SCALE={fit_info['scale']:.3f} -> SCALED_SIZE = {sw:.3f}m (W) x {sh:.3f}m (H) x {sd:.3f}m (D)")
        print(f"SUGGESTED_Y_OFFSET ~= {fit_info['suggested_y_offset']:.4f} (grounds WORLD_AABB_MIN.y with 5mm embed)")
        print(
            f"OCCLUSION_GATE (z_offset={z_offset:+.3f}): world_z={fit_info['world_z_range']} "
            f"front_facade_z={fit_info['front_facade_z']:.3f} <= door_player_z({fit_info['door_player_z_m']:.3f}) -> "
            f"{'OK' if fit_info['occlusion_gate_ok'] else 'WARN_MAY_FADE_AT_DOOR'}"
        )

    if uv2_info:
        print(
            f"UV2_AUDIT = {'PASS' if uv2_info['passed'] else 'FAIL'} "
            f"(primitives={uv2_info['total_primitives']}, missing={uv2_info['missing_primitives']})"
        )
    if geom_info:
        print(
            f"GEOMETRY_AUDIT = {'PASS' if geom_info['passed'] else 'FAIL'} "
            f"(degen_tris={geom_info['degenerate_tris']}, non_manifold_edges={geom_info['non_manifold_edges']}, "
            f"open_boundary_edges={geom_info['open_boundary_edges']}, watertight={geom_info['watertight']}, "
            f"neg_det_nodes={geom_info['negative_det_nodes']})"
        )
    if r13_info:
        print(
            f"R13_AUDIT = {'PASS' if r13_info['passed'] else 'FAIL'} "
            f"(category={r13_info['category']}, height={r13_info['height_m']:.4f}m = {r13_info['height_h']:.3f}H "
            f"<= {r13_info['cap_h']:.2f}H [{r13_info['cap_m']:.4f}m], 1H={r13_info['unit_h_m']:.4f}m)"
        )

    return 0 if report["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect GLB geometry, UV2, R13 furniture height, transforms, skew, textures, and HD-2D fit."
    )
    parser.add_argument("glb", type=Path, help="Path to .glb file")
    parser.add_argument("--fit-rect", type=str, default=None, help="Gameplay pixel rect 'x,y,w,h'")
    parser.add_argument("--scale", type=float, default=None, help="Override uniform scale for --fit-rect / --r13-category")
    parser.add_argument("--z-offset", type=float, default=0.0, help="z_offset in meters for --fit-rect check")
    parser.add_argument("--ppm", type=float, default=100.0, help="Gameplay pixels per meter (default 100.0)")
    parser.add_argument("--check-uv2", action="store_true", help="Fail if any mesh primitive is missing TEXCOORD_1 (UV2)")
    parser.add_argument(
        "--check-geometry",
        action="store_true",
        help="Scan degenerate triangles, non-manifold edges, open boundaries, and negative-determinant transforms",
    )
    parser.add_argument(
        "--r13-category",
        choices=sorted(R13_CAPS_H),
        default=None,
        help="Check world Y height against HD-2D R13 furniture height cap (in multiples of --unit-h)",
    )
    parser.add_argument(
        "--unit-h",
        type=float,
        default=DEFAULT_UNIT_H_M,
        help=f"Adult hero world height 1H in meters (default {DEFAULT_UNIT_H_M})",
    )
    parser.add_argument("--json", action="store_true", help="Emit shareable JSON report with relative path (zero local user paths)")
    parsed = parser.parse_args(argv)
    return inspect_glb(
        parsed.glb,
        parsed.fit_rect,
        parsed.scale,
        parsed.z_offset,
        parsed.ppm,
        check_uv2=parsed.check_uv2,
        check_geometry=parsed.check_geometry,
        r13_category=parsed.r13_category,
        unit_h=parsed.unit_h,
        as_json=parsed.json,
    )


if __name__ == "__main__":
    raise SystemExit(main())
