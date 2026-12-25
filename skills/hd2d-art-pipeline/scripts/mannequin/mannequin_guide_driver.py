"""Headless Blender 4.5..5.3+ decoupled mannequin pose guide driver.

Geometry and pose stay in canonical world space across all 8 orthographic cameras (12 deg elevation).
Supports 10 decoupled head presets x 8 body garment presets x 5 body shapes, dual 1A charcoal-inked
run styles (`qinggong_c1m`, `sprint_a_smooth`), chroma_green (#00B140) or twilight_purple (#6A359C)
backgrounds, custom --pose-json targets, projection framing gates, veil eye-window visibility gates,
and strict world_tip_min_z >= 0 anti-ground-clipping gates.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

HEADS = (
    "bald",
    "topknot",
    "scholar_cap",
    "bamboo_hat",
    "female_bun",
    "veil_hat",
    "silver_horn",
    "wild_mane",
    "low_cap",
    "twin_buns",
)
BODIES = (
    "robe",
    "martial_pants",
    "monk_robe",
    "skirt_robe",
    "fur_mantle",
    "wide_sleeve_robe",
    "cloak_long",
    "cloak_short",
)
SHAPES = {
    "young": (1.0, 1.0, 1.0),
    "female": (0.91, 0.94, 0.96),
    "strong": (1.14, 1.07, 1.04),
    "elder": (0.97, 0.98, 0.92),
    "child": (0.80, 0.79, 0.75),
}
BACKGROUNDS = {"chroma_green": (0, 177, 64), "twilight_purple": (106, 53, 156)}
MODES = (
    "movie_slash_4f",
    "scholar_bow_4f",
    "scholar_tea_4f",
    "stand_8dir",
    "walk_4f",
    "run_4f",
    "run_8f",
    "guard_4f",
    "hit_4f",
    "roll_8f",
)
DIRS = ("S", "SW", "W", "NW", "N", "NE", "E", "SE")
QUARTETS = (("S", "SE", "E", "NE"), ("N", "NW", "W", "SW"))
W, H = 144, 162
SCALE = 54.5

RUN_STYLES = ("legacy", "qinggong_c1m", "sprint_a_smooth")


def guide_key(head_preset, body_preset, shape, mode, grid, bg_mode, run_style: str = "legacy"):
    base = head_preset, body_preset, shape, mode, grid, bg_mode
    if run_style == "legacy":
        return base
    if run_style not in RUN_STYLES or mode not in ("run_4f", "run_8f"):
        raise ValueError(f"Invalid run style {run_style} for {mode}")
    return (*base, run_style)


def layout(mode: str, grid: str):
    """Row-major (direction, frame) cells shared by Blender, tasks, and compilers."""
    if mode == "stand_8dir" and grid == "2x2":
        return {v: [(d, 0) for d in directions] for v, directions in zip(("vol_a", "vol_b"), (DIRS[:4], DIRS[4:]))}
    if grid == "4x2":
        if mode == "walk_4f":
            return {chr(65 + i // 2): [(d, f) for d in DIRS[i : i + 2] for f in range(4)] for i in range(0, 8, 2)}
        if mode == "run_8f":
            return {d: [(d, f) for f in range(8)] for d in DIRS}
        if mode == "movie_slash_4f":
            return {str(i): [(d, i) for d in DIRS] for i in range(4)}
        if mode in MODES[1:3]:
            return {"0": [(d, f) for d in ("SE", "SW") for f in range(4)]}
    if grid == "4x4" and mode in ("walk_4f", "run_4f", "guard_4f", "hit_4f", "roll_8f"):
        halves = (("1", 0), ("2", 4)) if mode == "roll_8f" else (("", 0),)
        return {
            v + part: [(d, f) for d in directions for f in range(start, start + 4)]
            for v, directions in zip("AB", QUARTETS)
            for part, start in halves
        }
    raise ValueError(f"Unsupported mode/grid: {mode}/{grid}")


def gate(world_tip_min_z: float, source_margin: int, final_margin: int, below_boot_px: int) -> None:
    if not math.isfinite(world_tip_min_z) or world_tip_min_z < 0:
        raise ValueError(f"world_tip_min_z={world_tip_min_z}")
    if min(source_margin, final_margin) < 4 or below_boot_px > 36:
        raise ValueError(f"unsafe framing {source_margin=} {final_margin=} {below_boot_px=}")


def projection_gate(key, direction, frame, lo, hi, origin) -> None:
    """Enforce deterministic camera framing boundaries for standard locomotion and combat modes."""
    mode = key[3]
    if mode in MODES[:3]:
        return
    if mode == "roll_8f":
        left, top = (int(v) + 4 for v in origin)
        right, bottom = left + 118, top + 118
    else:
        left, right = (108, 212) if mode in ("walk_4f", "run_8f") else (101, 219)
        top, bottom = 93, 211
    for edge, delta in (("left", lo[0] - left), ("right", right - hi[0]), ("top", lo[1] - top), ("bottom", bottom - hi[1])):
        if delta < 0:
            raise ValueError(f"{(key, direction, frame, edge)} exceeded by {-delta}px")


def veil_gate(full, bare, crown, top: int, bottom: int, label):
    """Compare actual first-hit surface IDs in the same 320px camera (never RGB) to guarantee visible eyes."""
    if not bare["G_Eyes"] or not bare["G_HeadSkin"]:
        raise ValueError(f"{label}: empty bare eye/skin reference")

    def counts(hits):
        return {name + "_px": len(pixels) for name, pixels in hits.items()}

    eyes = full["G_Eyes"]
    retained = {name: len(full[name] & pixels) / len(pixels) for name, pixels in bare.items()}
    stats = dict(full=counts(full), bare=counts(bare), crown=counts(crown), retained=retained)
    if retained["G_Eyes"] != 1 or retained["G_HeadSkin"] < 0.85:
        raise ValueError(f"{label}: veil occlusion {stats}")
    extent = bottom - top
    band = [top + int(0.13 * extent), top + int(0.33 * extent)]
    lock = [top, top + int(0.40 * extent)]
    rows = [y for _x, y in eyes]
    stats.update(eye_rows=[min(rows), max(rows)], anchor_band=band, idle_lock=lock)
    if not all(a <= min(rows) <= max(rows) <= b for a, b in (band, lock)):
        raise ValueError(f"{label}: eye rows outside protected region {stats}")
    return stats


def options(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--head-preset", choices=HEADS, required=True)
    p.add_argument("--body-preset", choices=BODIES, required=True)
    p.add_argument("--shape", choices=SHAPES, default="young")
    p.add_argument("--bg-mode", choices=BACKGROUNDS, default="chroma_green")
    p.add_argument("--mode", choices=MODES, default=MODES[0])
    p.add_argument("--grid", choices=("2x2", "4x2", "4x4"))
    p.add_argument("--pose-json", type=Path)
    p.add_argument("--run-style", choices=RUN_STYLES, default="legacy")
    p.add_argument("--weapon", default=None)
    args = p.parse_args(argv)
    weapon = args.weapon or ("sword" if args.mode == MODES[0] else "none")
    if weapon != ("sword" if args.mode == MODES[0] else "none"):
        raise ValueError("Unsupported weapon (spear, staff and polearm not covered yet; contributions welcome)")
    if not args.grid:
        args.grid = (
            "2x2" if args.mode == "stand_8dir" else "4x2" if args.mode in (*MODES[:3], "run_8f") else "4x4"
        )
    layout(args.mode, args.grid)
    guide_key(args.head_preset, args.body_preset, args.shape, args.mode, args.grid, args.bg_mode, args.run_style)
    return args


def update():
    bpy.context.view_layer.update()


def mesh(o):
    a = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
    local = rig.matrix_world.inverted() @ a.matrix_world
    return [local @ v.co for v in a.data.vertices]


def rot(axis, deg):
    return Quaternion(V(axis), math.radians(deg))


def twist(yaw, pitch):
    return rot((1, 0, 0), pitch) @ rot((0, 0, 1), yaw)


def orient(n, q):
    b = pb[n]
    parent = (
        (b.parent.matrix.to_quaternion() @ b.parent.bone.matrix_local.to_quaternion().inverted())
        if b.parent
        else Quaternion()
    )
    b.rotation_quaternion = (
        b.bone.matrix_local.to_quaternion().inverted()
        @ parent.inverted()
        @ q
        @ b.bone.matrix_local.to_quaternion()
    ).normalized()
    update()


def point(n, v):
    b = pb[n].bone
    orient(n, (b.tail_local - b.head_local).normalized().rotation_difference(V(v).normalized()))


POSES = [
    ((0.00, 0.12, 0.530), -9, -10, 9, 5, (-0.105, 0.007), (0.105, 0.243), (-0.82, -0.57, 0.015), (-0.575, -0.674, 0.469), (0.13, 0.095, 0.988), (0.289, -0.392, 0.431)),
    ((-0.018, -0.113, 0.360), 26, 22, 16, 6, (-0.185, -0.522), (0.196, 0.348), (-0.64, -0.70, -0.33), (-0.52, -0.84, 0.105), (0.248, -0.785, 0.457), (0.243, -0.083, 0.130)),
    ((-0.038, -0.167, 0.280), 39, 25, 20, 8, (-0.185, -0.522), (0.196, 0.348), (-0.52, -0.735, -0.515), (-0.52, -0.735, -0.515), (-0.295, -0.91, -0.304), (0.254, -0.019, 0.126)),
    ((-0.004, -0.302, 0.486), 12, 13, 5, 4, (-0.185, -0.522), (0.17, -0.135), (-0.52, -0.53, -0.68), (-0.42, -0.62, -0.68), (0.09, -0.82, -0.49), (0.241, -0.072, 0.129)),
]


def soles():
    return {side: [v - pb["Foot." + side].head for v in mesh(bpy.data.objects["G_Foot_" + side])] for side in "LR"}


def bend(a, end, pole, l1, l2):
    d = end - a
    length = d.length
    assert abs(l1 - l2) < length < l1 + l2, (length, a, end)
    along = (l1 * l1 - l2 * l2 + length * length) / (2 * length)
    return a + d.normalized() * along + (pole - pole.project(d)).normalized() * math.sqrt(l1 * l1 - along * along)


def slash(poses, i, body, sole_pts):
    root, hip, yaw, lean, nod, front, rear, ru, rl, blade, palm = poses[i]
    pb["Hips"].location = pb["Hips"].bone.matrix_local.to_quaternion().inverted() @ (V(root) - V((0, 0, 0.60)))
    orient("Hips", twist(hip, 0))
    orient("Spine", twist((yaw + hip) / 2, lean * 0.75))
    for n in ["Chest", "UpperChest"]:
        orient(n, twist(yaw, lean))
    orient("Neck", twist(0, lean * 0.7))
    orient("Head", twist(0, nod))
    for side in "LR":
        orient("Shoulder." + side, twist(yaw, lean))
        if side == "R":
            u, l = ru, rl
        else:
            start = pb["UpperArm.L"].head.copy()
            target = V(root) + V(palm)
            elbow = bend(start, target, V((0.36, 0.10, -0.96) if i == 0 else (0.87, 0.85, 0)), 0.23, 0.26)
            u, l = elbow - start, target - elbow
        point("UpperArm." + side, u)
        point("LowerArm." + side, l)
        point("Hand." + side, l)
        a = pb["UpperLeg." + side].head.copy()
        yaw_foot = ([18, 62, 62, 34] if side == "L" else [-14, -9, -9, -9])[i]
        roll = 21 if (i == 0 and side == "L") else 0
        fq = rot((0, 0, 1), yaw_foot) @ rot((1, 0, 0), roll)
        rise = 0.000002 - min((fq @ v).z for v in sole_pts[side])
        ankle = V((*(rear if side == "L" else front), rise))
        pole = rot((0, 0, 1), yaw_foot) @ V((0, -1, 0.03))
        knee = bend(a, ankle, pole, 0.26, 0.23)
        point("UpperLeg." + side, knee - a)
        point("LowerLeg." + side, ankle - knee)
        orient("Foot." + side, fq)
        assert (pb["Foot." + side].head - ankle).length < 1e-5
    update()
    parts = meshes(body)
    b = pb["Hand.R"]
    grip = (b.head + b.tail) * 0.5
    direction = V(blade).normalized()
    tip = grip + direction * 0.92
    guard = grip + direction * 0.074
    cross = direction.cross(V((1, 0, 0))).normalized() * 0.078
    parts["hilt"] = solid(
        lambda bm: (
            add_capsule(bm, grip - direction * 0.155, grip + direction * 0.103, 0.022, 0.023),
            add_capsule(bm, guard - cross, guard + cross, 0.022, 0.022),
        )
    )
    parts["blade"] = solid(lambda bm: add_capsule(bm, guard, tip, 0.027, 0.012))
    return parts


def geometry(bm):
    bm.verts.index_update()
    v = [p.co.copy() for p in bm.verts]
    f = [tuple(t.index for t in p.verts) for p in bm.faces]
    bm.free()
    return v, f


def solid(fn):
    bm = bmesh.new()
    fn(bm)
    return geometry(bm)


def hull(pts):
    def make(bm):
        bmesh.ops.convex_hull(bm, input=[bm.verts.new(v) for v in pts])

    return solid(make)


def tree_of(parts):
    vs, fs, ids = [], [], []
    for n, (v, f) in parts.items():
        k = len(vs)
        vs.extend(v)
        fs.extend(tuple(k + j for j in face) for face in f)
        ids.extend([n] * len(f))
    return BVHTree.FromPolygons(vs, fs), ids, vs


def meshes(body):
    return {o.name: (mesh(o), [tuple(f.vertices) for f in o.data.polygons]) for o in body}


def rings(center, levels, n=16):
    return hull([center + V((a * math.cos(t), b * math.sin(t), z)) for a, b, z in levels for t in np.arange(n) * (2 * math.pi / n)])


def scholar(kind, i, body, row):
    tea = kind == "tea"
    tilt, dist, z = row
    for n in ("Spine", "Chest", "UpperChest", "Neck", "Head", "Shoulder.L", "Shoulder.R"):
        orient(n, twist(0, tilt + (9 if i == 2 and n == "Head" else 0)))
    for side, s in [("L", 1), ("R", -1)]:
        a = pb["UpperArm." + side].head.copy()
        palm = V((s * (0.25 if not tea and i == 0 else 0.043), -dist + (0.012 if tea and s > 0 else 0), z + (0.029 if s > 0 else 0)))
        elbow = bend(a, palm, V((s * 0.8, 0.2, -1)), 0.23, 0.26)
        point("UpperArm." + side, elbow - a)
        point("LowerArm." + side, palm - elbow)
        point("Hand." + side, palm - elbow)
    parts = meshes(body)
    for side in "RL":
        p = pb["LowerArm." + side].head
        w = pb["Hand." + side].head.lerp(p, 0.22)
        if side == "L":
            center = sum(parts["G_Hand_L"][0], V()) / len(parts["G_Hand_L"][0])
            parts["G_Hand_L"] = solid(lambda bm: add_sphere(bm, center, 0.055, 0.056, 0.048))
        parts["sleeve" + side] = hull(
            [v + V((0.091 * math.cos(t), 0.091 * math.sin(t), dz)) for v, dz in [(p, 0.06), (p, -0.115), (w, 0.045), (w, -0.116)] for t in np.arange(12) * math.pi / 6]
        )
    if tea:
        c = sum(parts["G_Hand_R"][0], V()) / len(parts["G_Hand_R"][0])
        parts["cup"] = rings(c, [(0.055, 0.055, 0.035), (0.105, 0.105, 0.142)])
        parts["tea"] = rings(c, [(0.086, 0.086, 0.143), (0.086, 0.086, 0.148)])
    return parts


WALK = [
    (10, -11, 5, 2, 0, 0, (28, 15, -9, -24, -8, 0), (-14, -28, 19, 23, 47, 7)),
    (2, -3, 4, 1, 0, 0, (5, -10, 0, -7, 14, 0), (32, -31, 26, 7, 33, 3)),
]
RUN = [
    (13, -16, 16, 4, 0, 0, (46, 9, -5, -48, 9, 0), (-21, -79, 57, 47, 118, 16)),
    (7, -9, 19, 6, 0, 0, (29, -19, 0, -28, 36, 0), (13, -102, 71, 31, 113, 12)),
    (-4, 6, 15, 4, 0, 0, (-6, -33, 25, 12, 86, 10), (57, -38, 39, -14, 55, 0)),
    (-12, 15, 13, 3, 0, 0.046, (-29, -47, 48, 45, 116, 16), (67, 7, 5, -51, 6, 0)),
]


def alternating(rows):
    return rows + [(-hip, -yaw, lean, nod, roll, z, left, right) for hip, yaw, lean, nod, roll, z, right, left in rows]


# Pelvis travel in metres. The last limb component is upper arm lateral spread.
C1_ARM_M_1A = alternating(
    [
        (4, -6, 24, 3, 0, 0.000, (22, -24, -2, -12, 24, 8, 0.31), (16, -98, 62, 10, 52, 12, 0.31)),
        (-7, 10, 22, 2, 0, 0.029, (-22, -52, 38, 22, 72, 15, 0.31), (54, -22, 18, -38, -10, -1, 0.34)),
        (-12, 16, 20, 2, 0, 0.055, (-40, -76, 54, 36, 92, 16, 0.31), (62, 18, -6, -58, -28, -3, 0.37)),
        (-5, 8, 22, 3, 0, 0.026, (-12, -88, 58, 12, 60, 12, 0.31), (40, 14, -8, -34, -6, 0, 0.34)),
    ]
)
SPRINT_A_SMOOTH_1A = alternating(
    [
        (5, -7, 27, 4, 0, 0.000, (24, -28, -2, -16, 56, 10, 0.30), (16, -104, 66, 14, 88, 15, 0.29)),
        (-8, 11, 25, 3, 0, 0.026, (-22, -52, 38, 18, 96, 16, 0.29), (56, -26, 20, -34, 34, 5, 0.30)),
        (-14, 17, 23, 2, 0, 0.050, (-38, -80, 56, 28, 106, 18, 0.29), (64, 16, -6, -58, 20, 3, 0.31)),
        (-6, 8, 25, 3, 0, 0.024, (-12, -92, 60, 12, 82, 14, 0.29), (42, 12, -8, -36, 38, 6, 0.30)),
    ]
)
RUN_POSES = {"qinggong_c1m": (C1_ARM_M_1A, 0.36), "sprint_a_smooth": (SPRINT_A_SMOOTH_1A, 0.40)}


MOTION = {
    "movie_slash_4f": POSES,
    "scholar_bow_4f": [(0, 0.085, 0.57), (4, 0.365, 1.0), (27, 0.53, 0.92), (2, 0.22, 0.69)],
    "scholar_tea_4f": [(0, 0.31, 0.78), (5, 0.44, 0.94), (14, 0.535, 0.95), (2, 0.34, 0.83)],
    "stand_8dir": [(0, 0, 2, 1, 0, 0, (7, -7, 0, -6, 14, 2), (6, -6, 0, -4, 12, 2))],
    "walk_4f": alternating(WALK),
    "run_4f": alternating([RUN[0], RUN[2]]),
    "run_8f": alternating(RUN),
    "guard_4f": [
        (6, -11, 7, 2, 0, 0, (24, 4, 0, 10, 77, 13), (3, -21, 3, 29, 85, 18)),
        (10, -18, 12, 6, 0, 0, (31, -4, 0, 36, 126, 22), (10, -32, 7, 51, 143, 20)),
        (12, -23, 15, 8, 0, 0, (37, -7, 0, 46, 148, 25), (13, -35, 7, 63, 159, 21)),
        (9, -17, 11, 5, 0, 0, (30, -2, 0, 31, 118, 21), (8, -29, 6, 43, 131, 18)),
    ],
    "hit_4f": [
        (5, -8, 8, 1, 0, 0, (27, 4, 0, 26, 76, 10), (9, -25, 0, 14, 87, 12)),
        (-6, 26, -21, -25, 0, 0, (29, 10, -7, -26, 13, 0), (8, -29, 4, -31, 28, 0)),
        (-9, 17, -8, 6, 0, 0, (43, -4, 0, 3, 46, 13), (18, -41, 6, -19, 26, 2)),
        (1, 4, 24, 29, 0, 0, (54, -22, 0, 26, 126, 22), (30, -53, 9, 11, 66, 12)),
    ],
    "roll_8f": [
        (8, -12, 14, 6, 0, 0, (35, -4, 0, 14, 47, 4), (1, -32, 21, 32, 69, 6)),
        (12, -23, 44, 40, 0, 0, (63, -27, 0, 59, 68, 7), (1, -53, 43, 82, 95, 9)),
        (11, -25, 43, 58, 41, 0, (88, -34, 21, 72, 130, 13), (37, -60, 57, 97, 131, 14)),
        (7, -19, 34, 53, 102, 0, (99, -42, 38, 72, 148, 14), (82, -54, 50, 80, 149, 18)),
        (0, -10, 27, 50, 175, 0, (95, -41, 30, 63, 129, 15), (100, -32, 35, 72, 134, 14)),
        (-7, 7, 32, 48, 241, 0, (89, -43, 18, 58, 99, 9), (85, -33, 15, 64, 96, 9)),
        (-8, 13, 41, 23, 317, 0, (73, -48, 8, 48, 74, 7), (49, -59, 24, 33, 65, 4)),
        (-4, 9, 20, 7, 360, 0, (47, -13, 0, 19, 53, 4), (12, -43, 22, -8, 30, 3)),
    ],
}


def pose_table(args):
    original = MOTION[args.mode]
    style = getattr(args, "run_style", "legacy")
    if style != "legacy":
        if style not in RUN_POSES or args.mode not in ("run_4f", "run_8f"):
            raise ValueError(f"Invalid run style {style} for {args.mode}")
        cycle = RUN_POSES[style][0]
        original = cycle if args.mode == "run_8f" else cycle[::2]
    if not args.pose_json:
        return original
    data = json.loads(args.pose_json.read_text("utf-8"))
    weapon = "sword" if args.mode == MODES[0] else "none"
    rows = data.get("poses")

    def complete(value, model):
        if isinstance(model, (list, tuple)):
            return isinstance(value, list) and len(value) == len(model) and all(complete(v, m) for v, m in zip(value, model))
        return type(value) in (int, float) and math.isfinite(value)

    if data.get("weapon", weapon) != weapon or not complete(rows, original):
        raise ValueError(f"{args.mode}: {len(original)} complete joint target rows required")
    return rows


def locomotion(row, body, shape, pelvis_ratio: float = 0.0):
    hip, yaw, lean, nod, roll, flight, right, left = row
    if shape == "elder":
        lean, nod = lean + 9, nod + 5
    orient("Hips", twist(hip, lean * pelvis_ratio))
    orient("Spine", twist((hip + yaw) / 2, lean * (0.80 if pelvis_ratio else 0.6)))
    for bone in ("Chest", "UpperChest", "Shoulder.L", "Shoulder.R"):
        orient(bone, twist(yaw, lean))
    orient("Neck", twist(yaw * 0.35, (nod + lean) * 0.5))
    orient("Head", twist(0, nod))
    for side, sign, limb in (("R", -1, right), ("L", 1, left)):
        thigh, shin, toe, arm, forearm, inward, lat = limb if pelvis_ratio else (*limb, 0.29)

        def swing(angle, lateral):
            a = math.radians(angle)
            return (lateral, -math.sin(a), -math.cos(a))

        point("UpperLeg." + side, swing(thigh, sign * 0.023))
        point("LowerLeg." + side, swing(shin, -sign * 0.041))
        orient("Foot." + side, rot((0, 0, 1), sign * 6) @ rot((1, 0, 0), toe))
        point("UpperArm." + side, swing(arm, sign * lat))
        lower = swing(forearm, -sign * math.tan(math.radians(inward)))
        point("LowerArm." + side, lower)
        point("Hand." + side, lower)
    return meshes(body)


def png(path: Path, rgb: np.ndarray) -> None:
    def uint(i):
        return struct.pack(">I", i)

    def chunk(k, v):
        return uint(len(v)) + k + v + uint(zlib.crc32(k + v))

    h, w = rgb.shape[:2]
    data = b"".join(b"\0" + r.tobytes() for r in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", uint(w) + uint(h) + bytes([8, 2, 0, 0, 0])) + chunk(b"IDAT", zlib.compress(data)) + chunk(b"IEND", b""))


def dress(parts, args):
    head_pose = pb["Head"].matrix @ pb["Head"].bone.matrix_local.inverted()
    head = lambda x, y, z: head_pose @ V((x, y, z))
    if args.head_preset != "topknot":
        for name in ("G_Hairpin", "G_Topknot"):
            parts.pop(name, None)
    if args.head_preset == "bald":
        parts.pop("G_HairBack", None)
    elif args.head_preset == "female_bun":
        parts["G_HairBun"] = solid(lambda bm: add_sphere(bm, head(0, 0.12, 1.49), 0.123, 0.115, 0.105))
        parts["G_HairPin"] = solid(lambda bm: add_capsule(bm, head(-0.16, 0.11, 1.47), head(0.18, 0.11, 1.525), 0.012, 0.017))
    elif args.head_preset == "scholar_cap":
        parts["cap"] = hull([head(a * x, b * y, z) for x in [-1, 1] for y in [-1, 1] for a, b, z in [(0.18, 0.17, 1.38), (0.155, 0.142, 1.587)]])
    elif args.head_preset in ("bamboo_hat", "veil_hat"):
        veil = args.head_preset == "veil_hat"
        brim, peak = (1.458, 1.612) if veil else (1.385, 1.57)
        parts["hat_crown" if veil else "hat"] = hull([head(r * math.cos(t), r * math.sin(t), z) for r, z in [(0.35, brim), (0.055, peak)] for t in np.arange(24) * math.pi / 12])
        if veil:
            for label, sign in (("left", 1), ("right", -1)):
                parts["hat_veil_" + label] = hull(
                    [
                        head(sign * (x + dx), y, z)
                        for dx in (-0.008, 0.008)
                        for x, y, z in ((0.345, -0.01, brim), (0.225, 0.25, brim), (0.353, 0.055, 0.92), (0.247, 0.29, 0.88))
                    ]
                )
            parts["hat_veil_back"] = hull(
                [head(sign * x, y + dy, z) for sign in (-1, 1) for dy in (-0.009, 0.009) for x, y, z in ((0.225, 0.248, brim), (0.25, 0.31, 0.84))]
            )
    elif args.head_preset == "silver_horn":
        def crescent(bm):
            for s in (-1, 1):
                curve = [
                    (head(s * x, y, z), r)
                    for x, y, z, r in (
                        (0, -0.103, 1.448, 0.044),
                        (0.144, -0.075, 1.475, 0.051),
                        (0.246, -0.026, 1.554, 0.038),
                        (0.273, 0.008, 1.654, 0.018),
                        (0.237, 0.018, 1.707, 0.005),
                    )
                ]
                for (a, r), (b, t) in zip(curve, curve[1:]):
                    add_capsule(bm, a, b, r, t)

        parts["hat_horn_arch"] = solid(crescent)
        for label, s in (("left", 1), ("right", -1)):
            parts["hat_tassel_" + label] = solid(lambda bm: add_capsule(bm, head(0.219 * s, -0.04, 1.535), head(0.25 * s, -0.045, 1.126), 0.015, 0.037))
    elif args.head_preset == "wild_mane":
        def mane(bm):
            add_sphere(bm, head(0, 0.115, 1.327), 0.266, 0.195, 0.235)
            for s in (-1, 1):
                for x, z in ((0.315, 1.456), (0.337, 1.215), (0.263, 0.968), (0.16, 0.87)):
                    add_capsule(bm, head(0.15 * s, 0.145, 1.314), head(s * x, 0.222, z), 0.105, 0.014)

        parts["G_HairMane"] = solid(mane)
    elif args.head_preset == "low_cap":
        parts["cap_low"] = hull(
            [head(a * math.cos(t), b * math.sin(t), z) for a, b, z in ((0.226, 0.207, 1.372), (0.22, 0.19, 1.437), (0.126, 0.12, 1.507)) for t in np.arange(24) * math.pi / 12]
        )
    elif args.head_preset == "twin_buns":
        for label, s in (("Left", 1), ("Right", -1)):
            parts["G_HairBun" + label] = solid(lambda bm: add_sphere(bm, head(0.189 * s, 0.052, 1.461), 0.104, 0.096, 0.107))

    if args.body_preset not in ("martial_pants", "cloak_short"):
        hip = pb["Hips"].head
        skirt = args.body_preset == "skirt_robe"
        hem = []
        for side in "LR":
            knee = pb["LowerLeg." + side].head
            p = knee.lerp(pb["Foot." + side].head, 0.34 if skirt else 0.16)
            hem.append(V((p.x, p.y, max(0.11, p.z))))
        parts["hem"] = hull([p + V((r * math.cos(t), r * math.sin(t), dz)) for p, r, dz in [(hip, 0.19, 0.09), *((a, 0.155 if skirt else 0.137, 0) for a in hem)] for t in np.arange(16) * math.pi / 8])
        if args.body_preset == "monk_robe":
            chest_pose = pb["Chest"].matrix @ pb["Chest"].bone.matrix_local.inverted()
            parts["kasaya"] = solid(lambda bm: add_capsule(bm, chest_pose @ V((0.14, -0.1, 1.01)), hip + V((-0.14, -0.13, 0.03)), 0.075, 0.085))
    chest = pb["Chest"].matrix @ pb["Chest"].bone.matrix_local.inverted()
    if args.body_preset == "fur_mantle":
        def mantle(bm):
            for t in np.arange(16) * math.pi / 8:
                add_sphere(bm, chest @ V((0.227 * math.cos(t), 0.16 * math.sin(t), 1.01 + 0.067 * math.sin(t))), 0.128, 0.089, 0.103)

        parts["mantle"] = solid(mantle)
    elif args.body_preset == "wide_sleeve_robe":
        for side in "LR":
            arm = pb["LowerArm." + side]
            tuck = args.mode == "roll_8f"
            radius, drop = (0.063, 0.033) if tuck else (0.14, 0.228)
            parts["sleeve" + side] = hull(
                [p + V((radius * math.cos(t), radius * math.sin(t), dz)) for p in (arm.head, arm.head.lerp(arm.tail, 0.88)) for dz in (0.04, -drop) for t in np.arange(12) * math.pi / 6]
            )
    elif args.body_preset in ("cloak_long", "cloak_short"):
        long = args.body_preset == "cloak_long"
        back = [chest @ V((s * 0.235, 0.105, 1.026)) for s in (-1, 1)]
        for side, s in (("L", 1), ("R", -1)):
            knee = pb["LowerLeg." + side].head
            hem_z = knee.lerp(pb["Foot." + side].head, 0.3).z if long else 0.66
            back.append(V((s * (0.3 if long else 0.265), 0.33 if long else 0.226, hem_z)))
        parts["cloak_back" if long else "shawl_back"] = hull([p + V((0, dy, 0)) for p in back for dy in (-0.023, 0.023)])
    return parts


def ink_running_pose(rgb: np.ndarray, region: np.ndarray, depth: np.ndarray) -> None:
    """Trace 1px #232024 charcoal ink outside silhouette + nearer side of limb overlaps (never eyes)."""
    ink = np.zeros(region.shape, dtype=bool)
    for axis in (0, 1):
        for step in (-1, 1):
            other = np.roll(region, step, axis)
            ink |= (region == 0) & (other != 0)
            ink |= (
                (region != 0)
                & (other != 0)
                & (region != other)
                & (region != 4)
                & (other != 4)
                & (np.roll(depth, step, axis) - depth > 0.08)
            )
    rgb[ink] = (35, 32, 36)


def render(parts, direction, yaw, args, frame):
    tree, names, vs = tree_of(parts)
    minimum = min(v.z for v in vs)
    az, el = math.radians(yaw), math.radians(12)
    right = V((math.cos(az), math.sin(az), 0))
    look = V((-math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el)))
    down = look.cross(right)
    coords = np.array([(v.dot(right), v.dot(down)) for v in vs]) * SCALE + (160, 200)
    lo = np.floor(coords.min(0)).astype(int)
    hi = np.ceil(coords.max(0)).astype(int)
    source_margin = int(min(lo.min(), 320 - hi.max()))
    w, h = (W, H) if args.mode in MODES[:3] else ((112, 126) if args.grid == "4x2" else (126, 126))
    origin = (lo + hi) // 2 - (w // 2, h // 2)
    if args.mode not in MODES[:3] and args.mode != "roll_8f":
        origin[0] = 160 - w // 2
        origin[1] = 200 - h + 15
    final_margin = int(min((lo - origin).min(), (origin + (w, h) - hi).min()))
    key = guide_key(args.head_preset, args.body_preset, args.shape, args.mode, args.grid, args.bg_mode, args.run_style)
    projection_gate(key, direction, frame, lo, hi, origin)

    def bottom(prefix):
        return max(v.dot(down) * SCALE + 200 for n, (verts, _) in parts.items() if n.startswith(prefix) for v in verts)

    boot = bottom("G_Foot")
    below = max(0, int(math.ceil(bottom("blade") - boot))) if "blade" in parts else 0
    gate(minimum, source_margin, final_margin, below)
    canvas = np.full((320, 320, 3), BACKGROUNDS[args.bg_mode], "uint8")
    colors = {
        "hat": (206, 163, 88),
        "hat_crown": (206, 163, 88),
        "cap": (58, 66, 80),
        "cap_low": (69, 81, 102),
        "hat_horn_arch": (192, 199, 210),
        "hat_tassel_left": (187, 196, 208),
        "hat_tassel_right": (187, 196, 208),
        **{"hat_veil_" + s: (247, 239, 215) for s in ("left", "right", "back")},
        "mantle": (142, 130, 115),
        "shawl_back": (145, 153, 165),
        "cloak_back": (145, 153, 165),
        "blade": (250, 204, 21),
        "hilt": (156, 96, 36),
        "cup": (245, 191, 80),
        "tea": (140, 56, 29),
    }
    head_rows = []
    outlined = args.run_style != "legacy"
    if outlined:
        region = np.zeros(canvas.shape[:2], dtype=np.uint8)
        depth = np.full(region.shape, 1e9, dtype=np.float32)
    compare = not outlined and args.head_preset == "veil_hat" and direction in ("S", "SW", "SE")

    def landmarks():
        return {"G_Eyes": set(), "G_HeadSkin": set()}

    visible, bare, crown = landmarks(), landmarks(), landmarks()
    controls = []
    if compare:
        for prefix, hits in (("hat_", bare), ("hat_veil_", crown)):
            bvh, ids, _ = tree_of({k: v for k, v in parts.items() if not k.startswith(prefix)})
            controls.append((bvh, ids, hits))

    for y in range(lo[1], hi[1]):
        for x in range(lo[0], hi[0]):
            ray = -look * 6 + right * ((x + 0.5 - 160) / SCALE) + down * ((y + 0.5 - 200) / SCALE)
            _, normal, index, distance = tree.ray_cast(ray, look)
            for bvh, ids, hits in controls:
                other = bvh.ray_cast(ray, look)[2]
                if other is not None and ids[other] in hits:
                    hits[ids[other]].add((x, y))
            if index is None:
                continue
            name = names[index]
            if compare and name in visible:
                visible[name].add((x, y))
            if name.startswith(("G_Head", "G_Hair", "G_Top", "cap", "hat")):
                head_rows.append(y)
            rgb, part = colors.get(name, (211, 218, 227)), 1
            if name.endswith(("_R", "eR")):
                rgb, part = (249, 115, 22), 2
            elif name.endswith(("_L", "eL")):
                rgb, part = (6, 182, 212), 3
            elif name.startswith(("G_Hair", "G_Eyes", "G_Top")):
                rgb, part = (48, 53, 64), 4
            if outlined:
                region[y, x], depth[y, x] = part, distance
                rgb = {1: (218, 224, 232), 4: (36, 40, 48)}.get(part, rgb)
                canvas[y, x] = np.multiply(rgb, 0.70 + 0.30 * max(0, normal.z))
            else:
                canvas[y, x] = np.multiply(rgb, 0.68 + 0.32 * max(0, normal.z))
    if outlined:
        ink_running_pose(canvas, region, depth)
    x, y = origin
    crop = canvas[y : y + h, x : x + w]
    ys = np.where(np.any(crop != BACKGROUNDS[args.bg_mode], axis=2))[0]
    if not ys.size:
        raise ValueError("empty projection")
    extra = dict(projection=lo.tolist() + hi.tolist(), origin=origin.tolist())
    if compare:
        extra["veil"] = veil_gate(visible, bare, crown, int(ys.min() + y), int(ys.max() + y), (key, direction, frame))
    return crop, dict(
        **extra,
        direction=direction,
        world_tip_min_z=minimum,
        source_margin=source_margin,
        final_margin=final_margin,
        below_boot_px=below,
        boot_y=boot - y,
        top=min(head_rows, default=None),
        silhouette_top=int(ys.min() + y),
        inverse=(origin - [160, 200]).tolist(),
        head_top_z=max(v.z for k, (verts, _) in parts.items() if k.startswith(("G_Head", "G_Hair", "G_Top", "cap", "hat")) for v in verts),
    )


def main(args):
    global rig, pb
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rig, params = factory.build_parametric_rig(3.0)
    running = args.run_style != "legacy"
    base = "martial_pants" if running or args.body_preset in ("martial_pants", "cloak_short") else "robe"
    body, _ = factory.build_mannequin_and_archetype(rig, params, base, False)
    rig.scale = SHAPES[args.shape]
    pb = rig.pose.bones
    update()
    sole_pts = soles()
    poses = pose_table(args)
    movie = args.mode == MODES[0]
    volumes = layout(args.mode, args.grid)
    views = [view for view in factory.TRUE_8_DIRS if any((view[0], 0) in cells for cells in volumes.values())]
    results, crops = [], {}
    base_lift_z = 0.0
    for i, pose in enumerate(poses):
        if movie:
            parts = slash(poses, i, body, sole_pts)
        elif args.mode in MODES[1:3]:
            if i == 0:
                z0 = min(v.z for o in body if o.name.startswith("G_Foot") for v in mesh(o))
                pb["Hips"].location = pb["Hips"].bone.matrix_local.to_quaternion().inverted() @ V((0, 0, 0.000002 - z0))
                update()
            parts = scholar("tea" if "tea" in args.mode else "bow", i, body, pose)
        else:
            ratio = RUN_POSES[args.run_style][1] if running else 0.0
            parts = locomotion(pose, body, args.shape, ratio)
        if running:
            for name in ("G_Topknot", "G_Hairpin", "G_HairBack", "G_Hair"):
                parts.pop(name, None)
        else:
            dress(parts, args)
        if args.mode not in MODES[:3]:
            turn = rot((1, 0, 0), pose[4])
            rolling = args.mode == "roll_8f"
            floor, support = min(
                ((turn @ v).z, name)
                for name, (verts, _) in parts.items()
                if rolling or name.startswith("G_Foot")
                for v in verts
            )
            if rolling and support.startswith("sleeve"):
                raise ValueError(f"roll frame {i} supported by {support}")
            if running:
                if i == 0:
                    base_lift_z = -floor + 2e-6
                dz = max(base_lift_z + pose[5], -floor + 2e-6)
            else:
                dz = pose[5] + 0.000002 - floor
            lift = V((0, 0, dz))
            parts = {k: ([turn @ v + lift for v in vertices], faces) for k, (vertices, faces) in parts.items()}
        world = {k: ([rig.matrix_world @ v for v in vertices], faces) for k, (vertices, faces) in parts.items()}
        for direction, yaw in views:
            crop, row = render(world, direction, yaw, args, i)
            if args.mode == "roll_8f":
                row["support"] = support
            if running:
                row.update(pelvis_lift_z=dz, wave_z=pose[5], floor_before_lift=floor)
            results.append(dict(row, frame=i, topknot="G_Topknot" in parts))
            crops[direction, i] = crop
    args.out.mkdir(parents=True, exist_ok=True)
    cols, rows = map(int, args.grid.split("x"))
    for vol, keys in volumes.items():
        cells = [crops[k] for k in keys]
        if args.mode not in MODES[:3]:
            cw, ch = (680, 765) if args.grid == "4x2" else (2048 // cols, 2048 // rows)
            cells = [c[np.arange(ch)[:, None] * len(c) // ch, np.arange(cw) * c.shape[1] // cw] for c in cells]
        sheet = np.vstack([np.hstack(cells[j : j + cols]) for j in range(0, len(keys), cols)])
        if args.mode in MODES[:3]:
            sheet = sheet.repeat(4, 0).repeat(4, 1)
        png(args.out / f"{args.mode}_{vol}.png", sheet)
    (args.out / "guide.json").write_text(
        json.dumps(
            dict(
                blender=bpy.app.version_string,
                grid=args.grid,
                volumes=volumes,
                poses=poses,
                cache_key=guide_key(args.head_preset, args.body_preset, args.shape, args.mode, args.grid, args.bg_mode, args.run_style),
                mode=args.mode,
                head=args.head_preset,
                body=args.body_preset,
                shape=args.shape,
                rig_scale=list(rig.scale),
                bg=args.bg_mode,
                rows=results,
            ),
            indent=2,
        ),
        "utf-8",
    )
    print("GUIDE_OK", len(results), min(r["world_tip_min_z"] for r in results))


if __name__ == "__main__":
    if "--" not in sys.argv:
        options(sys.argv[1:])
        raise SystemExit("Run inside headless Blender: blender -b --factory-startup --python-exit-code 1 --python mannequin_guide_driver.py -- <args>")
    import bmesh
    import bpy
    from mathutils import Quaternion, Vector as V
    from mathutils.bvhtree import BVHTree

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rig_primitives as factory
    from rig_primitives import add_capsule, add_sphere

    main(options(sys.argv[sys.argv.index("--") + 1 :]))
