#!/usr/bin/env python3
"""Read-only GLB geometry, scene-transform AABB, skew, texture, and HD-2D fit inspector.

Applies glTF 2.0 scene/node transform hierarchies (column-major matrix or TRS) so
reported WORLD_AABB_MIN / WORLD_AABB_MAX / WORLD_SIZE match Godot/Unity imported Node3D space.
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

FRONT_OVERHANG_MARGIN = 0.34
DEFAULT_DOOR_OFFSET_M = 0.90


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


def _node_local_matrix(node: dict) -> np.ndarray:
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


def _read_accessor(j: dict, bin_chunk: bytes, idx: int) -> np.ndarray:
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


def inspect_glb(
    glb_path: Path,
    fit_rect: str | None = None,
    scale_ov: float | None = None,
    z_offset: float = 0.0,
    pixels_per_meter: float = 100.0,
) -> int:
    if not glb_path.is_file():
        print(f"ERROR: File not found: {glb_path}", file=sys.stderr)
        return 1

    data = glb_path.read_bytes()
    if len(data) < 20:
        print(f"ERROR: File too small to be GLB: {glb_path}", file=sys.stderr)
        return 1

    magic, ver, _total = struct.unpack("<4sII", data[:12])
    if magic != b"glTF":
        print(f"ERROR: Invalid GLB magic {magic!r} in {glb_path}", file=sys.stderr)
        return 1

    offset = 12
    j: dict | None = None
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
        print(f"ERROR: Missing JSON chunk in {glb_path}", file=sys.stderr)
        return 1

    exts = set(j.get("extensionsUsed", [])) | set(j.get("extensionsRequired", []))
    comp_exts = exts & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}
    if comp_exts:
        print(f"ERROR: Compressed glTF extensions detected {sorted(comp_exts)}; export uncompressed GLB.", file=sys.stderr)
        return 2

    mesh_cache: dict[int, tuple[int, list[np.ndarray]]] = {}
    raw_pmin, raw_pmax = [], []
    raw_tris = 0
    for m_idx, m in enumerate(j.get("meshes", [])):
        m_tris = 0
        m_pos_list: list[np.ndarray] = []
        for p in m.get("primitives", []):
            if p.get("extensions", {}).keys() & {"KHR_draco_mesh_compression", "EXT_meshopt_compression"}:
                print("ERROR: Primitive uses Draco/Meshopt compression.", file=sys.stderr)
                return 2
            pos = _read_accessor(j, bin_chunk, p["attributes"]["POSITION"]).astype(np.float64, copy=False)
            if "indices" in p:
                idx_acc = j["accessors"][p["indices"]]
                m_tris += idx_acc["count"] // 3
            else:
                m_tris += len(pos) // 3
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

    def visit(n_idx: int, parent_mat: np.ndarray) -> None:
        nonlocal scene_tris
        node = nodes[n_idx]
        local_mat = _node_local_matrix(node)
        if not np.allclose(local_mat, np.eye(4), atol=1e-6):
            non_identity_nodes.append(f"{node.get('name', f'node_{n_idx}')}")
        world_mat = parent_mat @ local_mat
        if "mesh" in node and node["mesh"] in mesh_cache:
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
            print(f"ERROR: No mesh vertices found in {glb_path}", file=sys.stderr)
            return 1
        w_min = np.min(raw_pmin, axis=0)
        w_max = np.max(raw_pmax, axis=0)
        scene_tris = raw_tris
    else:
        w_min = np.min(world_mins, axis=0)
        w_max = np.max(world_maxs, axis=0)

    w_size = w_max - w_min
    file_mb = len(data) / (1024.0 * 1024.0)

    print(f"FILE={glb_path} ({file_mb:.2f} MB, glTF v{ver})")
    print(f"TRIS={scene_tris:,}" + (f" (raw_mesh_tris={raw_tris:,})" if scene_tris != raw_tris else ""))
    print(f"WORLD_SIZE = [{w_size[0]:.4f}, {w_size[1]:.4f}, {w_size[2]:.4f}]  (W=X, H=Y, D=Z)")
    print(f"WORLD_AABB_MIN = [{w_min[0]:.4f}, {w_min[1]:.4f}, {w_min[2]:.4f}]")
    print(f"WORLD_AABB_MAX = [{w_max[0]:.4f}, {w_max[1]:.4f}, {w_max[2]:.4f}]")
    if non_identity_nodes:
        r_size = np.max(raw_pmax, axis=0) - np.min(raw_pmin, axis=0)
        print(f"NODE_TRANSFORMS_APPLIED = {non_identity_nodes} (raw_mesh_size=[{r_size[0]:.4f}, {r_size[1]:.4f}, {r_size[2]:.4f}])")

    if w_size[1] < 0.35 * min(w_size[0], w_size[2]):
        print("WARN: Height (Y) is unusually small vs X/Z -- check if model is Z-up / lying flat!")

    prim0 = j.get("meshes", [{}])[0].get("primitives", [{}])[0]
    if "NORMAL" in prim0.get("attributes", {}):
        nrm = _read_accessor(j, bin_chunk, prim0["attributes"]["NORMAL"]).astype(np.float64, copy=False)
        horiz_mask = np.hypot(nrm[:, 0], nrm[:, 2]) > 0.75
        hn = nrm[horiz_mask]
        if len(hn) > 200:
            ang = np.degrees(np.arctan2(hn[:, 0], hn[:, 2]))
            skew_report = []
            skew_vals = []
            for t in [0.0, 90.0, -90.0, 180.0]:
                diff = np.where(ang < 0, ang + 180.0, ang - 180.0) if t == 180.0 else ang - t
                m = np.abs(diff) < 18.0
                if m.sum() > 300:
                    med = float(np.median(diff[m]))
                    skew_report.append(f"{t:.0f}:{med:+.2f}deg")
                    skew_vals.append(med)
            max_abs_skew = max((abs(v) for v in skew_vals), default=0.0)
            status = "ORTHO_OK" if max_abs_skew <= 1.5 else f"WARN_SKEW_DETECTED(max={max_abs_skew:.2f}deg > 1.5deg, needs XZ orthorectification)"
            print(f"HORIZ_NORMAL_SKEW = {skew_report} -> {status}")

    for mi, mat in enumerate(j.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness", {})
        print(
            f"MAT[{mi}] name={mat.get('name', '?')!r} "
            f"baseColorTex={'baseColorTexture' in pbr} "
            f"normalTex={'normalTexture' in mat} "
            f"mrTex={'metallicRoughnessTexture' in pbr}"
        )

    for i, img in enumerate(j.get("images", [])):
        if "bufferView" not in img:
            print(f"IMG[{i}] external_uri={img.get('uri', '?')}")
            continue
        bv = j["bufferViews"][img["bufferView"]]
        raw = bin_chunk[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
        im = Image.open(io.BytesIO(raw))
        print(f"IMG[{i}] name={img.get('name', '?')!r} mime={img.get('mimeType', '?')} size={im.size} mode={im.mode}")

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

        print("--- HD-2D FIT & OCCLUSION ESTIMATE ---")
        print(f"TARGET_RECT_M = {rect_w_m:.3f}m (W) x {rect_d_m:.3f}m (D) | center_z={center_z_m:.3f}m | door_player_z~={door_player_z:.3f}m")
        print(f"SCALE={s:.3f} -> SCALED_SIZE = {scaled_w:.3f}m (W) x {scaled_h:.3f}m (H) x {scaled_d:.3f}m (D)")
        print(f"SUGGESTED_Y_OFFSET ~= {sug_y_offset:.4f} (grounds WORLD_AABB_MIN.y with 5mm embed)")
        print(
            f"OCCLUSION_GATE (z_offset={z_offset:+.3f}): world_z=[{world_z_min:.3f}, {world_z_max:.3f}] "
            f"front_facade_z={front_facade_z:.3f} <= door_player_z({door_player_z:.3f}) -> {'OK' if gate_ok else 'WARN_MAY_FADE_AT_DOOR'}"
        )

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect GLB geometry, transforms, skew, textures, and HD-2D fit.")
    parser.add_argument("glb", type=Path, help="Path to .glb file")
    parser.add_argument("--fit-rect", type=str, default=None, help="Gameplay pixel rect 'x,y,w,h'")
    parser.add_argument("--scale", type=float, default=None, help="Override uniform scale for --fit-rect check")
    parser.add_argument("--z-offset", type=float, default=0.0, help="z_offset in meters for --fit-rect check")
    parser.add_argument("--ppm", type=float, default=100.0, help="Gameplay pixels per meter (default 100.0)")
    parsed = parser.parse_args(argv)
    return inspect_glb(parsed.glb, parsed.fit_rect, parsed.scale, parsed.z_offset, parsed.ppm)


if __name__ == "__main__":
    raise SystemExit(main())
