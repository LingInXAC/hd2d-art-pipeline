"""Pure Blender parametric mannequin skeleton & silhouette geometry primitives.

Extracted standalone for headless Blender 4.5..5.3+ guide generation with zero external project deps.
Left/Right limb color coding:
- Character Right (-X) = Coral Orange (#F97316)
- Character Left  (+X) = Sky Cyan (#06B6D4)
"""

from __future__ import annotations

import math

import bmesh
import bpy
from mathutils import Vector

TRUE_8_DIRS = [
    ("S", 0.0),
    ("SW", 45.0),
    ("W", 90.0),
    ("NW", 135.0),
    ("N", 180.0),
    ("NE", -135.0),
    ("E", -90.0),
    ("SE", -45.0),
]


def make_cel_material(name: str, rgb: tuple[float, float, float]):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    dot = nt.nodes.new("ShaderNodeVectorMath")
    dot.operation = "DOT_PRODUCT"
    dot.inputs[1].default_value = Vector((0.35, -0.78, 0.52)).normalized()
    nt.links.new(geom.outputs["Normal"], dot.inputs[0])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -1.0
    mr.inputs["From Max"].default_value = 1.0
    nt.links.new(dot.outputs["Value"], mr.inputs["Value"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.28
    ramp.color_ramp.elements[0].color = (rgb[0] * 0.58, rgb[1] * 0.56, rgb[2] * 0.64, 1.0)
    ramp.color_ramp.elements[1].position = 0.48
    ramp.color_ramp.elements[1].color = (rgb[0], rgb[1], rgb[2], 1.0)
    e2 = ramp.color_ramp.elements.new(0.84)
    e2.color = (min(1.0, rgb[0] * 1.16), min(1.0, rgb[1] * 1.16), min(1.0, rgb[2] * 1.16), 1.0)
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def add_capsule(bm, p0, p1, r0: float, r1: float, segs: int = 16) -> None:
    v0 = Vector(p0)
    v1 = Vector(p1)
    d = v1 - v0
    length = d.length
    if length < 1e-5:
        return
    z_axis = d.normalized()
    up = Vector((0.0, 0.0, 1.0)) if abs(z_axis.z) < 0.9 else Vector((1.0, 0.0, 0.0))
    x_axis = up.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rings = []
    steps = [
        (0.0, 0.001),
        (0.06, r0 * 0.72),
        (0.18, r0),
        (0.82, r1),
        (0.94, r1 * 0.72),
        (1.0, 0.001),
    ]
    for t, r in steps:
        c = v0 + d * t
        ring = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            pt = c + x_axis * (r * math.cos(ang)) + y_axis * (r * math.sin(ang))
            ring.append(bm.verts.new(pt))
        rings.append(ring)
    for ri in range(len(rings) - 1):
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((rings[ri][i], rings[ri][ni], rings[ri + 1][ni], rings[ri + 1][i]))


def add_sphere(bm, center, rx: float, ry: float, rz: float, segs: int = 20, rings: int = 14) -> None:
    res = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
    c = Vector(center)
    for v in res["verts"]:
        v.co = Vector((v.co.x * rx + c.x, v.co.y * ry + c.y, v.co.z * rz + c.z))


def attach_mesh_to_bone(rig, bone_name: str, obj_name: str, builder_fn, mat):
    bm = bmesh.new()
    builder_fn(bm)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(obj_name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(obj_name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = rig
    mod = obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(mesh.vertices))), 1.0, "REPLACE")
    obj.data.materials.append(mat)
    return obj


def rig_proportions(head_ratio: float) -> dict[str, float]:
    """Return vertical landmarks & head dimensions for 2.5 vs 3.0 head-to-body ratios."""
    if head_ratio <= 2.65:
        return {
            "hips_z": 0.52,
            "spine_z": 0.63,
            "chest_z": 0.74,
            "uchest_z": 0.85,
            "neck_z": 0.92,
            "head_base_z": 0.97,
            "head_top_z": 1.47,
            "shoulder_z": 0.89,
            "head_cx_z": 1.21,
            "head_rx": 0.232,
            "head_ry": 0.218,
            "head_rz": 0.242,
            "arm_len1": 0.37,
            "arm_len2": 0.56,
            "hand_x": 0.67,
            "knee_z": 0.30,
            "ankle_z": 0.10,
        }
    return {
        "hips_z": 0.60,
        "spine_z": 0.72,
        "chest_z": 0.84,
        "uchest_z": 0.96,
        "neck_z": 1.04,
        "head_base_z": 1.10,
        "head_top_z": 1.50,
        "shoulder_z": 0.99,
        "head_cx_z": 1.29,
        "head_rx": 0.195,
        "head_ry": 0.185,
        "head_rz": 0.205,
        "arm_len1": 0.40,
        "arm_len2": 0.60,
        "hand_x": 0.72,
        "knee_z": 0.34,
        "ankle_z": 0.11,
    }


def build_parametric_rig(head_ratio: float = 3.0):
    p = rig_proportions(head_ratio)
    arm = bpy.data.armatures.new("HD2DGuideRig")
    rig = bpy.data.objects.new("HD2DGuideRig", arm)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.edit_bones

    def add_b(name, head, tail, parent=None, conn=False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent:
            b.parent = eb[parent]
            b.use_connect = conn
        return b

    add_b("Hips", (0.0, 0.0, p["hips_z"]), (0.0, 0.0, p["spine_z"]))
    add_b("Spine", (0.0, 0.0, p["spine_z"]), (0.0, 0.0, p["chest_z"]), "Hips", True)
    add_b("Chest", (0.0, 0.0, p["chest_z"]), (0.0, 0.0, p["uchest_z"]), "Spine", True)
    add_b("UpperChest", (0.0, 0.0, p["uchest_z"]), (0.0, 0.0, p["neck_z"]), "Chest", True)
    add_b("Neck", (0.0, 0.0, p["neck_z"]), (0.0, 0.0, p["head_base_z"]), "UpperChest", True)
    add_b("Head", (0.0, 0.0, p["head_base_z"]), (0.0, 0.0, p["head_top_z"]), "Neck", True)

    sz = p["shoulder_z"]
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        add_b(f"Shoulder.{side}", (sgn * 0.05, 0.0, sz), (sgn * 0.17, 0.0, sz), "UpperChest", False)
        add_b(f"UpperArm.{side}", (sgn * 0.17, 0.0, sz), (sgn * p["arm_len1"], 0.0, sz), f"Shoulder.{side}", True)
        add_b(f"LowerArm.{side}", (sgn * p["arm_len1"], 0.0, sz), (sgn * p["arm_len2"], 0.0, sz), f"UpperArm.{side}", True)
        add_b(f"Hand.{side}", (sgn * p["arm_len2"], 0.0, sz), (sgn * p["hand_x"], 0.0, sz), f"LowerArm.{side}", True)

        add_b(f"UpperLeg.{side}", (sgn * 0.12, 0.0, p["hips_z"]), (sgn * 0.12, 0.0, p["knee_z"]), "Hips", False)
        add_b(f"LowerLeg.{side}", (sgn * 0.12, 0.0, p["knee_z"]), (sgn * 0.12, 0.0, p["ankle_z"]), f"UpperLeg.{side}", True)
        add_b(f"Foot.{side}", (sgn * 0.12, 0.0, p["ankle_z"]), (sgn * 0.12, -0.14, 0.02), f"LowerLeg.{side}", True)
        add_b(f"Toe.{side}", (sgn * 0.12, -0.14, 0.02), (sgn * 0.12, -0.22, 0.02), f"Foot.{side}", True)

    bpy.ops.object.mode_set(mode="OBJECT")
    return rig, p


def build_mannequin_and_archetype(rig, p: dict[str, float], archetype: str = "robe", include_scabbard: bool = False):
    """Build color-coded mannequin + silhouette guide."""
    m_torso = make_cel_material("M_Torso", (0.74, 0.78, 0.84))
    m_trim = make_cel_material("M_Trim", (0.30, 0.48, 0.47))
    m_belt = make_cel_material("M_Belt", (0.45, 0.30, 0.18))
    m_skin = make_cel_material("M_Skin", (0.92, 0.80, 0.68))
    m_hair = make_cel_material("M_Hair", (0.14, 0.15, 0.20))
    m_pin = make_cel_material("M_Hairpin", (0.70, 0.84, 0.80))
    m_eye = make_cel_material("M_Eye", (0.06, 0.06, 0.09))
    m_right = make_cel_material("M_Right_Orange", (0.976, 0.451, 0.086))
    m_right_dark = make_cel_material("M_Right_OrangeDark", (0.74, 0.30, 0.05))
    m_left = make_cel_material("M_Left_Cyan", (0.024, 0.714, 0.831))
    m_left_dark = make_cel_material("M_Left_CyanDark", (0.02, 0.48, 0.62))
    m_scabbard = make_cel_material("M_Scabbard_DarkBrown", (0.290, 0.196, 0.122))
    m_scab_gold = make_cel_material("M_Scabbard_Gold", (0.84, 0.65, 0.22))
    m_armor_plate = make_cel_material("M_ArmorPlate", (0.48, 0.52, 0.58))
    m_drape = make_cel_material("M_Drape", (0.68, 0.50, 0.26))

    hz = p["head_cx_z"]
    hrx, hry, hrz = p["head_rx"], p["head_ry"], p["head_rz"]
    objs = []

    objs.append(attach_mesh_to_bone(rig, "Head", "G_HeadSkin", lambda bm: add_sphere(bm, (0, 0, hz), hrx, hry, hrz), m_skin))
    if archetype != "monk_robe":
        objs.append(attach_mesh_to_bone(rig, "Head", "G_HairBack", lambda bm: add_sphere(bm, (0, 0.036, hz + 0.045), hrx * 1.10, hry * 1.08, hrz * 1.02), m_hair))
        objs.append(attach_mesh_to_bone(rig, "Head", "G_Topknot", lambda bm: add_sphere(bm, (0, 0.025, hz + hrz * 1.30), hrx * 0.45, hry * 0.45, hrz * 0.38), m_hair))
        objs.append(attach_mesh_to_bone(
            rig, "Head", "G_Hairpin",
            lambda bm: add_capsule(bm, (-hrx * 0.85, 0.02, hz + hrz * 1.24), (hrx * 0.85, 0.02, hz + hrz * 1.24), 0.015, 0.015, 10),
            m_pin,
        ))

    eye_y = -hry * 0.94

    def build_eyes(bm):
        add_sphere(bm, (-hrx * 0.33, eye_y, hz - 0.005), 0.024, 0.016, 0.030, 12, 8)
        add_sphere(bm, (hrx * 0.33, eye_y, hz - 0.005), 0.024, 0.016, 0.030, 12, 8)
        add_capsule(bm, (-hrx * 0.48, eye_y, hz + 0.036), (-hrx * 0.18, eye_y - 0.003, hz + 0.032), 0.012, 0.012, 8)
        add_capsule(bm, (hrx * 0.18, eye_y - 0.003, hz + 0.032), (hrx * 0.48, eye_y, hz + 0.036), 0.012, 0.012, 8)

    objs.append(attach_mesh_to_bone(rig, "Head", "G_Eyes", build_eyes, m_eye))

    torso_bot = p["hips_z"] + 0.06
    torso_top = p["neck_z"] + 0.02
    objs.append(attach_mesh_to_bone(rig, "Chest", "G_Torso", lambda bm: add_capsule(bm, (0, 0, torso_bot), (0, 0, torso_top), 0.168, 0.178, 20), m_torso))
    objs.append(attach_mesh_to_bone(rig, "Hips", "G_Pelvis", lambda bm: add_sphere(bm, (0, 0, p["hips_z"] + 0.02), 0.178, 0.148, 0.132, 18, 12), m_torso))
    objs.append(attach_mesh_to_bone(rig, "Spine", "G_Belt", lambda bm: add_sphere(bm, (0, 0, p["spine_z"]), 0.186, 0.156, 0.044, 18, 10), m_belt if archetype != "robe" else m_trim))

    if archetype == "armor":
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            objs.append(attach_mesh_to_bone(
                rig, f"Shoulder.{side}", f"G_Pauldron_{side}",
                lambda bm, s=sgn: add_sphere(bm, (s * 0.21, 0.0, p["shoulder_z"] + 0.03), 0.115, 0.105, 0.095, 14, 10),
                m_armor_plate,
            ))
        objs.append(attach_mesh_to_bone(
            rig, "Chest", "G_Breastplate",
            lambda bm: add_sphere(bm, (0.0, -0.04, (p["chest_z"] + p["uchest_z"]) * 0.5), 0.195, 0.155, 0.145, 16, 12),
            m_armor_plate,
        ))
    elif archetype == "monk_robe":
        objs.append(attach_mesh_to_bone(
            rig, "Chest", "G_ShoulderDrape",
            lambda bm: add_capsule(bm, (0.14, -0.06, p["shoulder_z"] + 0.02), (-0.14, -0.08, p["hips_z"] + 0.02), 0.075, 0.085, 14),
            m_drape,
        ))

    sz = p["shoulder_z"]
    sleeve_r = 0.098 if archetype == "robe" else 0.088
    for side, sgn, mat_main, mat_end in (
        ("L", 1.0, m_left, m_left_dark),
        ("R", -1.0, m_right, m_right_dark),
    ):
        objs.append(attach_mesh_to_bone(
            rig, f"UpperArm.{side}", f"G_UA_{side}",
            lambda bm, s=sgn: add_capsule(bm, (s * 0.16, 0, sz), (s * (p["arm_len1"] + 0.01), 0, sz), 0.080, sleeve_r),
            mat_main,
        ))
        objs.append(attach_mesh_to_bone(
            rig, f"LowerArm.{side}", f"G_LA_{side}",
            lambda bm, s=sgn: add_capsule(bm, (s * (p["arm_len1"] - 0.01), 0, sz), (s * (p["arm_len2"] + 0.01), 0, sz), sleeve_r, sleeve_r * 1.06),
            mat_main,
        ))
        objs.append(attach_mesh_to_bone(
            rig, f"Hand.{side}", f"G_Hand_{side}",
            lambda bm, s=sgn: add_sphere(bm, (s * (p["arm_len2"] + 0.06), 0, sz), 0.065, 0.055, 0.055),
            mat_end,
        ))
        objs.append(attach_mesh_to_bone(
            rig, f"UpperLeg.{side}", f"G_UL_{side}",
            lambda bm, s=sgn: add_capsule(bm, (s * 0.12, 0, p["hips_z"] + 0.01), (s * 0.12, 0, p["knee_z"] - 0.01), 0.095, 0.082),
            mat_main,
        ))
        objs.append(attach_mesh_to_bone(
            rig, f"LowerLeg.{side}", f"G_LL_{side}",
            lambda bm, s=sgn: add_capsule(bm, (s * 0.12, 0, p["knee_z"] + 0.01), (s * 0.12, 0, p["ankle_z"] - 0.01), 0.078, 0.062),
            mat_main,
        ))
        objs.append(attach_mesh_to_bone(
            rig, f"Foot.{side}", f"G_Foot_{side}",
            lambda bm, s=sgn: add_capsule(bm, (s * 0.12, 0.04, 0.055), (s * 0.12, -0.18, 0.048), 0.062, 0.058),
            mat_end,
        ))

    scab_mouth = Vector((0.175, -0.09, p["hips_z"] + 0.06))
    scab_tail = Vector((0.285, 0.42, p["hips_z"] - 0.24))
    scab_meta = {"mouth_rest": scab_mouth, "tail_rest": scab_tail}
    if include_scabbard:
        objs.append(attach_mesh_to_bone(
            rig, "Hips", "G_Scabbard_L",
            lambda bm: add_capsule(bm, scab_mouth, scab_tail, 0.028, 0.022, 12),
            m_scabbard,
        ))
        objs.append(attach_mesh_to_bone(
            rig, "Hips", "G_Scabbard_L_Cap",
            lambda bm: (
                add_sphere(bm, scab_mouth, 0.035, 0.035, 0.035, 10, 8),
                add_sphere(bm, scab_tail, 0.028, 0.028, 0.028, 10, 8),
            ),
            m_scab_gold,
        ))

    return objs, scab_meta
