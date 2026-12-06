"""
High-Detail Real-World-Scale Diversified Beach Trash GLB Generator (Blender 5.3+)
=================================================================================
Generates 29 high-detail 3D beach litter assets (.glb) at 100% exact real-world
metric dimensions (1 unit = 1 meter), covering all 7 global classes and all 19
sub-classes of TUN-MED-MAR-UAV-LITTER.

Strict Google Maps Photorealistic 3D Maps (Model3DElement) Compatibility:
  - Pure core glTF 2.0 PBR materials ONLY (Base Color, Metallic, Roughness)
  - NO Draco compression
  - NO KHR_* material extensions (no transmission, clearcoat, IOR, sheen)
  - Multi-part geometry + realistic labels/stripes/hollow cavities/cut wood ends
  - Grounded flush at local Z = 0 (Y-up auto-converted by glTF exporter)
"""

import json
import math
import os
import random
import bpy
import bmesh
from mathutils import Euler, Vector

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
GLB_DIR = os.path.join(ROOT_DIR, "assets", "glb")
GLB_THERMAL_DIR = os.path.join(ROOT_DIR, "assets", "glb_thermal")
CATALOG_PATH = os.path.join(ROOT_DIR, "assets", "trash_catalog.json")
os.makedirs(GLB_DIR, exist_ok=True)
os.makedirs(GLB_THERMAL_DIR, exist_ok=True)

# LWIR Radiometric Calibration (8-14 um) matching YOSEEN Ironbow LUT (10 C -> 65 C)
TEMP_MIN_C = 10.0
TEMP_MAX_C = 65.0
SKY_TEMP_C = 4.0


def calc_thermal_norm(temp_c, emissivity):
    """Apparent LWIR radiometric temp normalized to [0.03, 0.98] for Ironbow LUT."""
    t_app = emissivity * temp_c + (1.0 - emissivity) * SKY_TEMP_C
    norm = (t_app - TEMP_MIN_C) / (TEMP_MAX_C - TEMP_MIN_C)
    return max(0.03, min(0.98, norm))


def make_thermal_pbr_mat(name, temp_c, emissivity):
    """
    Core glTF 2.0 material encoding normalized apparent LWIR temperature into
    unlit emissive luminance (emissiveFactor, zero KHR extensions!) so the
    browser's YOSEEN Ironbow SVG LUT maps every material to its exact heat color.
    """
    lum = calc_thermal_norm(temp_c, emissivity)
    # Apply slight sRGB inverse so after WebGL sRGB encoding, screen luminance == lum
    lin = lum ** 2.2
    mat = bpy.data.materials.new(name + "_IR")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (lin * 0.15, lin * 0.15, lin * 0.15, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 1.0
    bsdf.inputs["Emission Color"].default_value = (lin, lin, lin, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 1.0
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_core_pbr_mat(name, rgba, metallic=0.0, roughness=0.65):
    """Pure glTF 2.0 core PBR material (zero KHR extensions!)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*rgba[:3], 1.0)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def set_smooth(mesh):
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def add_box(bm, size, pos, rot=(0, 0, 0), mat_idx=0):
    ret = bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=ret["verts"])
    if any(rot):
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Euler(rot, "XYZ").to_matrix(), verts=ret["verts"])
    bmesh.ops.translate(bm, vec=pos, verts=ret["verts"])
    vset = set(ret["verts"])
    for f in bm.faces:
        if all(v in vset for v in f.verts):
            f.material_index = mat_idx


def create_lathe(bm, profile_rz, segments=32, mat_indices=None, crush=0.0, seed=0, cap_top=True):
    rng = random.Random(seed)
    dent_ang = rng.uniform(0, 2 * math.pi)
    z_min = min(p[1] for p in profile_rz)
    z_max = max(p[1] for p in profile_rz)
    z_span = max(1e-4, z_max - z_min)
    rings = []
    for r, z in profile_rz:
        zn = (z - z_min) / z_span
        mid = math.sin(zn * math.pi) ** 1.3
        ring = []
        for s in range(segments):
            ang = 2.0 * math.pi * s / segments
            sc = 1.0
            if crush > 0.0:
                a_rel = ang - dent_ang
                squash = 1.0 - crush * 0.54 * mid * (math.cos(a_rel) ** 2)
                bulge = 1.0 + crush * 0.28 * mid * (math.sin(a_rel) ** 2)
                crease = 1.0 - crush * 0.10 * mid * math.sin(a_rel * 3.0 + zn * 6.0)
                sc = squash * bulge * crease
            ring.append(bm.verts.new((r * sc * math.cos(ang), r * sc * math.sin(ang), z)))
        rings.append(ring)
    for i in range(len(rings) - 1):
        mi = mat_indices[i] if mat_indices and i < len(mat_indices) else 0
        for s in range(segments):
            sn = (s + 1) % segments
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
            f.material_index = mi
    bm.faces.new(list(reversed(rings[0]))).material_index = mat_indices[0] if mat_indices else 0
    if cap_top:
        bm.faces.new(rings[-1]).material_index = mat_indices[-1] if mat_indices else 0


def create_crumpled_sheet(bm, rx, ry, height, seed=0, mat_idx=0, stripe_mat=None):
    rng = random.Random(seed)
    p1, p2, p3 = rng.uniform(0, 10), rng.uniform(0, 10), rng.uniform(0, 10)
    n_rings, n_segs = 12, 36
    center = bm.verts.new((0.0, 0.0, height))
    rings = []
    for ir in range(1, n_rings + 1):
        t = ir / n_rings
        ring = []
        for s in range(n_segs):
            ang = 2.0 * math.pi * s / n_segs
            mod = (
                1.0
                + 0.22 * math.sin(ang * 2 + p1)
                + 0.14 * math.cos(ang * 3 + p2)
                + 0.07 * math.sin(ang * 5 + p3)
            )
            env = math.sin((1.0 - t) * math.pi * 0.5)
            z = max(
                0.002,
                height * (env ** 1.12)
                + 0.24 * height * env * math.sin(ang * 4 + t * 6.0 + p1)
                + 0.12 * height * env * math.cos(ang * 7 - t * 4.5 + p2),
            )
            ring.append(bm.verts.new((rx * t * mod * math.cos(ang), ry * t * mod * math.sin(ang), z)))
        rings.append(ring)
    for s in range(n_segs):
        f = bm.faces.new((center, rings[0][s], rings[0][(s + 1) % n_segs]))
        f.material_index = mat_idx
    for ir in range(n_rings - 1):
        for s in range(n_segs):
            sn = (s + 1) % n_segs
            f = bm.faces.new((rings[ir][s], rings[ir + 1][s], rings[ir + 1][sn], rings[ir][sn]))
            if stripe_mat is not None and (ir % 3 == 1):
                f.material_index = stripe_mat
            else:
                f.material_index = mat_idx


def create_rope_coil(bm, outer_r, tube_r, turns, height, seed=0, mat_idx=0):
    rng = random.Random(seed)
    n_pts = 72
    sides = 10
    pts = []
    for i in range(n_pts):
        t = i / (n_pts - 1)
        ang = t * turns * 2.0 * math.pi
        rad = outer_r * (0.24 + 0.76 * t) + outer_r * 0.08 * math.sin(t * 15 + seed)
        x = rad * math.cos(ang) + rng.uniform(-tube_r, tube_r) * 0.5
        y = rad * math.sin(ang) + rng.uniform(-tube_r, tube_r) * 0.5
        z = tube_r + height * abs(math.sin(ang * 1.35))
        pts.append(Vector((x, y, z)))
    rings = []
    for k, pt in enumerate(pts):
        tang = (pts[min(k + 1, n_pts - 1)] - pts[max(k - 1, 0)]).normalized()
        ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
        u = tang.cross(ref).normalized()
        v = tang.cross(u).normalized()
        ring = []
        for s in range(sides):
            a = 2.0 * math.pi * s / sides
            ring.append(bm.verts.new(pt + u * (tube_r * math.cos(a)) + v * (tube_r * math.sin(a))))
        rings.append(ring)
    for k in range(len(rings) - 1):
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm.faces.new((rings[k][s], rings[k + 1][s], rings[k + 1][sn], rings[k][sn]))
            f.material_index = mat_idx
    bm.faces.new(list(reversed(rings[0]))).material_index = mat_idx
    bm.faces.new(rings[-1]).material_index = mat_idx


def finalize_and_export(bm, name, mats, glb_filename, temp_c, emissivity, rotate_euler=(0, 0, 0), smooth=True):
    if any(rotate_euler):
        bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Euler(rotate_euler, "XYZ").to_matrix(), verts=bm.verts)
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    z0 = min(zs)
    bmesh.ops.translate(bm, vec=(-cx, -cy, -z0), verts=bm.verts)

    dim_x = round((max(xs) - min(xs)) * 100.0, 1)
    dim_y = round((max(ys) - min(ys)) * 100.0, 1)
    dim_z = round((max(zs) - min(zs)) * 100.0, 1)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    for m in mats:
        obj.data.materials.append(m)
    bpy.context.scene.collection.objects.link(obj)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # 1. Export photorealistic RGB GLB
    out_path = os.path.join(GLB_DIR, glb_filename)
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_materials="EXPORT",
        export_draco_mesh_compression_enable=False,
        export_yup=True,
    )

    # 2. Swap materials to physically-calibrated LWIR radiometric equivalents & export Thermal GLB
    # Give multi-part objects realistic per-part thermal contrast (e.g. bare aluminum rim colder than painted side!)
    obj.data.materials.clear()
    for idx_m, m in enumerate(mats):
        m_name = m.name.lower()
        part_temp = temp_c
        part_eps = emissivity
        if "alubare" in m_name or "tinsteel" in m_name or "scrapsteel" in m_name:
            part_eps = 0.14  # Bare metal reflects cold sky -> starkly cold deep blue!
        elif "foil" in m_name:
            part_eps = 0.30
        elif "darkin" in m_name or "inside" in m_name:
            part_temp = temp_c - 3.5  # Shaded cavity is cooler
        elif "cap" in m_name or "label" in m_name:
            part_temp = temp_c + 1.5
        elif "stripe" in m_name:
            part_temp = temp_c - 4.0  # White stripe reflects more sunlight than red towel
        obj.data.materials.append(make_thermal_pbr_mat(f"{name}_m{idx_m}", part_temp, part_eps))

    out_ir_path = os.path.join(GLB_THERMAL_DIR, glb_filename)
    bpy.ops.export_scene.gltf(
        filepath=out_ir_path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_materials="EXPORT",
        export_draco_mesh_compression_enable=False,
        export_yup=True,
    )
    return [dim_x, dim_y, dim_z], os.path.getsize(out_path)


def build_all_models():
    specs = []

    def build(meta, builder_fn):
        clear_scene()
        bm = bmesh.new()
        mats, rot, smooth = builder_fn(bm)
        dims_cm, fsize = finalize_and_export(
            bm, meta["id"], mats, meta["file"],
            meta["temp_c"], meta["emissivity"],
            rotate_euler=rot, smooth=smooth,
        )
        entry = dict(meta)
        entry["dimensions_cm"] = {"length": dims_cm[0], "width": dims_cm[1], "height": dims_cm[2]}
        entry["apparent_temp_c"] = round(meta["emissivity"] * meta["temp_c"] + (1.0 - meta["emissivity"]) * SKY_TEMP_C, 1)
        entry["file_size_bytes"] = fsize
        specs.append(entry)

    # =========================================================================
    # CLASS 0: CARDBOARD (5 detailed hollow/multi-material models)
    # =========================================================================
    def b_cb_box(bm):
        m_out = make_core_pbr_mat("CardboardOut", (0.48, 0.32, 0.17), 0.0, 0.88)
        m_in = make_core_pbr_mat("CardboardDarkIn", (0.28, 0.18, 0.09), 0.0, 0.94)
        m_tape = make_core_pbr_mat("PackingTape", (0.72, 0.62, 0.42), 0.0, 0.35)
        w, d, h, t = 0.38, 0.26, 0.16, 0.008
        # Hollow open carton walls
        add_box(bm, (w, d, t), (0, 0, t * 0.5), mat_idx=1)
        add_box(bm, (w, t, h), (0, -d * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (w, t, h), (0, d * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (t, d, h), (-w * 0.5, 0, h * 0.5), mat_idx=0)
        add_box(bm, (t, d, h), (w * 0.5, 0, h * 0.5), mat_idx=0)
        # Side packing tape strip
        add_box(bm, (w + 0.004, 0.048, 0.003), (0, 0, 0.002), mat_idx=2)
        # 4 open flaps (2 long angled outward, 2 short folded)
        for sgn in (-1, 1):
            add_box(bm, (w, d * 0.48, t), (0, sgn * d * 0.62, h + 0.032), rot=(sgn * 0.58, 0, 0), mat_idx=0)
            add_box(bm, (w * 0.32, d * 0.94, t), (sgn * w * 0.58, 0, h + 0.025), rot=(0, -sgn * 0.42, 0), mat_idx=0)
        return [m_out, m_in, m_tape], (0, 0, 0), False

    build({
        "id": "cb_box_open", "file": "01_cardboard_box_open.glb",
        "global_id": 0, "global_class": "Cardboard", "sub_id": 14, "sub_class": "Cardboard box", "sub_class_fr": "Boîte en carton",
        "temp_c": 40.5, "emissivity": 0.91,
    }, b_cb_box)

    def b_cb_carton(bm):
        m_w = make_core_pbr_mat("CartonWhite", (0.88, 0.87, 0.82), 0.0, 0.50)
        m_g = make_core_pbr_mat("CartonGreen", (0.08, 0.48, 0.22), 0.0, 0.45)
        m_c = make_core_pbr_mat("CartonCap", (0.95, 0.95, 0.95), 0.0, 0.32)
        add_box(bm, (0.070, 0.070, 0.175), (0, 0, 0.0875), mat_idx=0)
        add_box(bm, (0.072, 0.072, 0.068), (0, 0, 0.095), mat_idx=1)
        # Gable roof top + plastic pour cap
        add_box(bm, (0.070, 0.048, 0.030), (0, 0.012, 0.185), rot=(0.55, 0, 0), mat_idx=0)
        add_box(bm, (0.070, 0.048, 0.030), (0, -0.012, 0.185), rot=(-0.55, 0, 0), mat_idx=0)
        add_box(bm, (0.070, 0.008, 0.016), (0, 0, 0.204), mat_idx=1)
        add_box(bm, (0.022, 0.022, 0.014), (0.015, 0.018, 0.194), rot=(0.55, 0, 0), mat_idx=2)
        return [m_w, m_g, m_c], (math.pi * 0.5, 0, 0), False

    build({
        "id": "cb_milk_carton", "file": "02_cardboard_milk_carton.glb",
        "global_id": 0, "global_class": "Cardboard", "sub_id": 12, "sub_class": "Cardboard packet", "sub_class_fr": "Paquet en carton",
        "temp_c": 39.5, "emissivity": 0.90,
    }, b_cb_carton)

    def b_cb_pizza(bm):
        m_b = make_core_pbr_mat("PizzaBox", (0.64, 0.51, 0.36), 0.0, 0.82)
        m_r = make_core_pbr_mat("PizzaPrint", (0.76, 0.12, 0.08), 0.0, 0.65)
        m_in = make_core_pbr_mat("PizzaInside", (0.50, 0.38, 0.24), 0.0, 0.88)
        w, h, t = 0.32, 0.038, 0.006
        add_box(bm, (w, w, t), (0, 0, t * 0.5), mat_idx=2)
        add_box(bm, (w, t, h), (0, -w * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (w, t, h), (0, w * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (t, w, h), (-w * 0.5, 0, h * 0.5), mat_idx=0)
        add_box(bm, (t, w, h), (w * 0.5, 0, h * 0.5), mat_idx=0)
        # Slightly open top lid with printed red emblem
        add_box(bm, (w, w, t), (0, 0.03, 0.068), rot=(-0.22, 0, 0), mat_idx=0)
        add_box(bm, (0.14, 0.14, 0.002), (0, 0.03, 0.072), rot=(-0.22, 0, 0), mat_idx=1)
        return [m_b, m_r, m_in], (0, 0, 0), False

    build({
        "id": "cb_pizza_box", "file": "03_cardboard_pizza_box.glb",
        "global_id": 0, "global_class": "Cardboard", "sub_id": 14, "sub_class": "Cardboard box", "sub_class_fr": "Boîte en carton",
        "temp_c": 41.0, "emissivity": 0.91,
    }, b_cb_pizza)

    def b_cb_sheet(bm):
        m = make_core_pbr_mat("CardboardSheet", (0.44, 0.29, 0.15), 0.0, 0.90)
        bmesh.ops.create_grid(bm, x_segments=10, y_segments=7, size=0.21)
        for v in bm.verts:
            v.co.y *= 0.68
            v.co.z = 0.008 + 0.016 * math.sin(v.co.x * 11.0) * math.cos(v.co.y * 6.0)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.005)
        return [m], (0, 0, 0), True

    build({
        "id": "cb_sheet", "file": "04_cardboard_sheet_torn.glb",
        "global_id": 0, "global_class": "Cardboard", "sub_id": 13, "sub_class": "Cardboard paper", "sub_class_fr": "Papier carton",
        "temp_c": 40.5, "emissivity": 0.91,
    }, b_cb_sheet)

    def b_cig_pack(bm):
        m_w = make_core_pbr_mat("CigWhite", (0.92, 0.91, 0.88), 0.0, 0.40)
        m_r = make_core_pbr_mat("CigRed", (0.80, 0.06, 0.05), 0.0, 0.38)
        m_g = make_core_pbr_mat("CigGold", (0.85, 0.72, 0.28), 0.75, 0.30)
        add_box(bm, (0.055, 0.088, 0.023), (0, 0, 0.0115), mat_idx=0)
        add_box(bm, (0.056, 0.032, 0.024), (0, 0.028, 0.0115), mat_idx=1)
        add_box(bm, (0.0565, 0.006, 0.0245), (0, 0.010, 0.0115), mat_idx=2)
        return [m_w, m_r, m_g], (0, 0, 0), False

    build({
        "id": "cb_cigarette_pack", "file": "05_cigarette_pack.glb",
        "global_id": 0, "global_class": "Cardboard", "sub_id": 15, "sub_class": "Cigarette pack", "sub_class_fr": "Paquet de cigarettes",
        "temp_c": 41.5, "emissivity": 0.90,
    }, b_cig_pack)

    # =========================================================================
    # CLASS 1: FABRICS (3 detailed cloth models)
    # =========================================================================
    def b_fab_tshirt(bm):
        m_n = make_core_pbr_mat("FabricNavy", (0.05, 0.11, 0.28), 0.0, 0.92)
        m_c = make_core_pbr_mat("FabricTrim", (0.82, 0.84, 0.88), 0.0, 0.88)
        create_crumpled_sheet(bm, 0.24, 0.20, 0.078, seed=11, mat_idx=0)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.005)
        # Subtle collar ring fold
        create_rope_coil(bm, 0.065, 0.008, 1.0, 0.005, seed=12, mat_idx=1)
        return [m_n, m_c], (0, 0, 0), True

    build({
        "id": "fab_tshirt", "file": "06_fabric_tshirt.glb",
        "global_id": 1, "global_class": "Fabrics", "sub_id": 11, "sub_class": "Fabric / underwear", "sub_class_fr": "Tissu / lingerie",
        "temp_c": 54.5, "emissivity": 0.93,
    }, b_fab_tshirt)

    def b_fab_towel(bm):
        m_r = make_core_pbr_mat("TowelCoral", (0.74, 0.13, 0.14), 0.0, 0.92)
        m_w = make_core_pbr_mat("TowelStripe", (0.90, 0.88, 0.84), 0.0, 0.92)
        create_crumpled_sheet(bm, 0.34, 0.24, 0.058, seed=22, mat_idx=0, stripe_mat=1)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.007)
        return [m_r, m_w], (0, 0, 0), True

    build({
        "id": "fab_towel", "file": "07_fabric_beach_towel.glb",
        "global_id": 1, "global_class": "Fabrics", "sub_id": 11, "sub_class": "Fabric / underwear", "sub_class_fr": "Tissu / lingerie",
        "temp_c": 52.0, "emissivity": 0.93,
    }, b_fab_towel)

    def b_fab_scrap(bm):
        m = make_core_pbr_mat("FabricWhite", (0.84, 0.82, 0.78), 0.0, 0.92)
        create_crumpled_sheet(bm, 0.16, 0.13, 0.052, seed=33)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.004)
        return [m], (0, 0, 0), True

    build({
        "id": "fab_cloth_scrap", "file": "08_fabric_cloth_scrap.glb",
        "global_id": 1, "global_class": "Fabrics", "sub_id": 11, "sub_class": "Fabric / underwear", "sub_class_fr": "Tissu / lingerie",
        "temp_c": 42.5, "emissivity": 0.92,
    }, b_fab_scrap)

    # =========================================================================
    # CLASS 2: GLASS (3 high-res bottles + multi-faceted shards)
    # =========================================================================
    def b_glass_green(bm):
        m_g = make_core_pbr_mat("GlassGreen", (0.04, 0.34, 0.10), 0.08, 0.06)
        m_l = make_core_pbr_mat("WineLabel", (0.88, 0.85, 0.76), 0.0, 0.65)
        m_f = make_core_pbr_mat("NeckFoil", (0.75, 0.60, 0.18), 0.82, 0.25)
        prof = [
            (0.036, 0.0), (0.038, 0.012), (0.038, 0.055), (0.0385, 0.145),
            (0.038, 0.168), (0.031, 0.205), (0.015, 0.242), (0.0152, 0.285), (0.014, 0.295),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0, 2, 2], seed=41)
        return [m_g, m_l, m_f], (math.pi * 0.5, 0, 0), True

    build({
        "id": "glass_bottle_green", "file": "09_glass_bottle_green.glb",
        "global_id": 2, "global_class": "Glass", "sub_id": 7, "sub_class": "Glass bottle", "sub_class_fr": "Bouteille en verre",
        "temp_c": 36.5, "emissivity": 0.92,
    }, b_glass_green)

    def b_glass_amber(bm):
        m_a = make_core_pbr_mat("GlassAmber", (0.40, 0.15, 0.02), 0.08, 0.06)
        m_l = make_core_pbr_mat("BeerLabel", (0.86, 0.72, 0.16), 0.0, 0.52)
        prof = [
            (0.029, 0.0), (0.031, 0.010), (0.031, 0.042), (0.0315, 0.105),
            (0.031, 0.118), (0.024, 0.152), (0.013, 0.188), (0.0135, 0.230),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0, 0], seed=42)
        return [m_a, m_l], (math.pi * 0.5, 0, 0), True

    build({
        "id": "glass_bottle_amber", "file": "10_glass_bottle_amber.glb",
        "global_id": 2, "global_class": "Glass", "sub_id": 7, "sub_class": "Glass bottle", "sub_class_fr": "Bouteille en verre",
        "temp_c": 37.5, "emissivity": 0.92,
    }, b_glass_amber)

    def b_broken_glass(bm):
        m_g = make_core_pbr_mat("GlassShardG", (0.12, 0.58, 0.22), 0.08, 0.05)
        m_c = make_core_pbr_mat("GlassShardC", (0.76, 0.92, 0.88), 0.08, 0.05)
        rng = random.Random(43)
        for k in range(8):
            ox, oy = rng.uniform(-0.075, 0.075), rng.uniform(-0.075, 0.075)
            sr = rng.uniform(0.024, 0.056)
            a0 = rng.uniform(0, 6.28)
            pts = [(ox + sr * rng.uniform(0.45, 1.15) * math.cos(a0 + j * 1.55),
                    oy + sr * rng.uniform(0.45, 1.15) * math.sin(a0 + j * 1.55)) for j in range(4)]
            vb = [bm.verts.new((p[0], p[1], 0.0)) for p in pts]
            vt = [bm.verts.new((p[0], p[1], 0.008)) for p in pts]
            mi = k % 2
            bm.faces.new(list(reversed(vb))).material_index = mi
            bm.faces.new(vt).material_index = mi
            for j in range(4):
                jn = (j + 1) % 4
                bm.faces.new((vb[j], vb[jn], vt[jn], vt[j])).material_index = mi
        return [m_g, m_c], (0, 0, 0), False

    build({
        "id": "glass_broken_shards", "file": "11_broken_glass_shards.glb",
        "global_id": 2, "global_class": "Glass", "sub_id": 8, "sub_class": "Broken glass", "sub_class_fr": "Bris / éclat de verre",
        "temp_c": 36.2, "emissivity": 0.92,
    }, b_broken_glass)

    # =========================================================================
    # CLASS 3: METAL (4 detailed metallic cans & scrap)
    # =========================================================================
    def b_can_intact(bm):
        m_alu = make_core_pbr_mat("AluBare", (0.84, 0.86, 0.88), 0.98, 0.18)
        m_red = make_core_pbr_mat("CanRed", (0.80, 0.04, 0.04), 0.72, 0.22)
        m_str = make_core_pbr_mat("CanWhiteBand", (0.94, 0.94, 0.94), 0.35, 0.28)
        prof = [
            (0.025, 0.0), (0.033, 0.008), (0.033, 0.045), (0.0332, 0.068),
            (0.033, 0.104), (0.028, 0.114), (0.029, 0.116), (0.025, 0.113),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 1, 2, 1, 0, 0, 0], seed=51)
        return [m_alu, m_red, m_str], (math.pi * 0.5, 0, 0), True

    build({
        "id": "metal_can_intact", "file": "12_metal_can_intact.glb",
        "global_id": 3, "global_class": "Metal", "sub_id": 9, "sub_class": "Metal can", "sub_class_fr": "Canette en métal",
        "temp_c": 45.5, "emissivity": 0.28,
    }, b_can_intact)

    def b_can_crushed(bm):
        m_alu = make_core_pbr_mat("AluBare", (0.84, 0.86, 0.88), 0.98, 0.18)
        m_blu = make_core_pbr_mat("CanBlue", (0.04, 0.22, 0.78), 0.72, 0.22)
        m_str = make_core_pbr_mat("CanSilverBand", (0.90, 0.92, 0.95), 0.85, 0.22)
        prof = [
            (0.025, 0.0), (0.033, 0.008), (0.033, 0.046), (0.033, 0.066),
            (0.033, 0.104), (0.028, 0.114), (0.029, 0.116), (0.025, 0.113),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 1, 2, 1, 0, 0, 0], crush=0.76, seed=52)
        return [m_alu, m_blu, m_str], (math.pi * 0.5, 0, 0), True

    build({
        "id": "metal_can_crushed", "file": "13_metal_can_crushed.glb",
        "global_id": 3, "global_class": "Metal", "sub_id": 9, "sub_class": "Metal can", "sub_class_fr": "Canette en métal",
        "temp_c": 44.5, "emissivity": 0.16,
    }, b_can_crushed)

    def b_tin_can(bm):
        m_tin = make_core_pbr_mat("TinSteel", (0.76, 0.77, 0.79), 0.95, 0.26)
        m_lbl = make_core_pbr_mat("TinLabel", (0.86, 0.68, 0.12), 0.05, 0.50)
        prof = [
            (0.037, 0.0), (0.0385, 0.006), (0.038, 0.015), (0.0385, 0.035),
            (0.038, 0.055), (0.0385, 0.075), (0.038, 0.098), (0.039, 0.108), (0.036, 0.110),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 1, 1, 1, 0, 0], seed=53)
        return [m_tin, m_lbl], (0, 0, 0), True

    build({
        "id": "metal_tin_food_can", "file": "14_metal_tin_food_can.glb",
        "global_id": 3, "global_class": "Metal", "sub_id": 9, "sub_class": "Metal can", "sub_class_fr": "Canette en métal",
        "temp_c": 45.0, "emissivity": 0.22,
    }, b_tin_can)

    def b_metal_scrap(bm):
        m_r = make_core_pbr_mat("ScrapRust", (0.40, 0.22, 0.13), 0.78, 0.58)
        m_s = make_core_pbr_mat("ScrapSteel", (0.58, 0.60, 0.62), 0.92, 0.34)
        add_box(bm, (0.34, 0.085, 0.014), (0, 0, 0.007), mat_idx=0)
        add_box(bm, (0.11, 0.085, 0.095), (-0.115, 0, 0.050), rot=(0, 0.22, 0), mat_idx=0)
        add_box(bm, (0.22, 0.022, 0.022), (0.05, 0.02, 0.024), rot=(0, 0, 0.18), mat_idx=1)
        return [m_r, m_s], (0, 0, 0), False

    build({
        "id": "metal_scrap_parts", "file": "15_metal_scrap_parts.glb",
        "global_id": 3, "global_class": "Metal", "sub_id": 10, "sub_class": "Metal parts", "sub_class_fr": "Pièces métalliques",
        "temp_c": 48.0, "emissivity": 0.38,
    }, b_metal_scrap)

    # =========================================================================
    # CLASS 4: OTHER (3 high-res marine ropes & contoured flip-flop)
    # =========================================================================
    def b_rope_teal(bm):
        m = make_core_pbr_mat("RopeTeal", (0.03, 0.54, 0.48), 0.0, 0.76)
        create_rope_coil(bm, 0.22, 0.011, 3.0, 0.026, seed=61)
        return [m], (0, 0, 0), True

    build({
        "id": "other_rope_teal", "file": "16_marine_rope_coil_teal.glb",
        "global_id": 4, "global_class": "Other", "sub_id": 19, "sub_class": "Ropes", "sub_class_fr": "Cordes",
        "temp_c": 51.5, "emissivity": 0.91,
    }, b_rope_teal)

    def b_rope_hemp(bm):
        m = make_core_pbr_mat("RopeHemp", (0.50, 0.39, 0.22), 0.0, 0.90)
        create_rope_coil(bm, 0.26, 0.013, 2.6, 0.024, seed=62)
        return [m], (0, 0, 0), True

    build({
        "id": "other_rope_hemp", "file": "17_marine_rope_hemp.glb",
        "global_id": 4, "global_class": "Other", "sub_id": 19, "sub_class": "Ropes", "sub_class_fr": "Cordes",
        "temp_c": 42.0, "emissivity": 0.90,
    }, b_rope_hemp)

    def b_flipflop(bm):
        m_sole = make_core_pbr_mat("FlipFlopSole", (0.05, 0.14, 0.38), 0.0, 0.65)
        m_strap = make_core_pbr_mat("FlipFlopStrap", (0.90, 0.22, 0.14), 0.0, 0.55)
        n = 28
        bv, tv = [], []
        for i in range(n):
            a = 2.0 * math.pi * i / n
            x = 0.135 * math.cos(a)
            y = 0.052 * math.sin(a) * (1.0 + 0.16 * math.cos(a) - 0.08 * math.sin(2 * a))
            bv.append(bm.verts.new((x, y, 0.0)))
            tv.append(bm.verts.new((x, y, 0.018)))
        bm.faces.new(list(reversed(bv))).material_index = 0
        bm.faces.new(tv).material_index = 0
        for i in range(n):
            inext = (i + 1) % n
            bm.faces.new((bv[i], bv[inext], tv[inext], tv[i])).material_index = 0
        add_box(bm, (0.012, 0.012, 0.036), (0.072, 0.0, 0.034), mat_idx=1)
        for side in (-1, 1):
            add_box(bm, (0.095, 0.014, 0.008), (0.028, side * 0.026, 0.042), rot=(side * 0.38, 0.25, side * 0.45), mat_idx=1)
        return [m_sole, m_strap], (0, 0, 0), True

    build({
        "id": "other_rubber_flipflop", "file": "18_rubber_flipflop.glb",
        "global_id": 4, "global_class": "Other", "sub_id": 19, "sub_class": "Ropes / Rubber debris", "sub_class_fr": "Autres déchets (tong)",
        "temp_c": 57.5, "emissivity": 0.93,
    }, b_flipflop)

    # =========================================================================
    # CLASS 5: PLASTIC (8 high-res models across all 6 sub-classes)
    # =========================================================================
    def b_pet_1500(bm):
        m_b = make_core_pbr_mat("PETBlue", (0.58, 0.85, 0.99), 0.04, 0.10)
        m_l = make_core_pbr_mat("PETLabel", (0.84, 0.06, 0.06), 0.0, 0.32)
        m_c = make_core_pbr_mat("PETCap", (0.04, 0.24, 0.86), 0.0, 0.30)
        prof = [
            (0.037, 0.0), (0.044, 0.014), (0.044, 0.055), (0.041, 0.066),
            (0.044, 0.078), (0.044, 0.095), (0.0445, 0.175), (0.042, 0.205),
            (0.034, 0.242), (0.015, 0.282), (0.018, 0.286), (0.016, 0.290), (0.016, 0.310),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 2, 2], seed=71)
        return [m_b, m_l, m_c], (math.pi * 0.5, 0, 0), True

    build({
        "id": "plastic_bottle_1500ml", "file": "19_plastic_bottle_1500ml.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 1, "sub_class": "Plastic bottle", "sub_class_fr": "Bouteille en plastique",
        "temp_c": 53.0, "emissivity": 0.91,
    }, b_pet_1500)

    def b_pet_500_crushed(bm):
        m_g = make_core_pbr_mat("PETGreen", (0.14, 0.70, 0.28), 0.04, 0.12)
        m_l = make_core_pbr_mat("PETLabelW", (0.94, 0.94, 0.90), 0.0, 0.40)
        m_c = make_core_pbr_mat("PETCapG", (0.06, 0.45, 0.14), 0.0, 0.32)
        prof = [
            (0.028, 0.0), (0.033, 0.010), (0.033, 0.055), (0.0335, 0.115),
            (0.033, 0.135), (0.025, 0.168), (0.014, 0.192), (0.015, 0.210),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0, 2], crush=0.68, seed=72)
        return [m_g, m_l, m_c], (math.pi * 0.5, 0, 0), True

    build({
        "id": "plastic_bottle_crushed", "file": "20_plastic_bottle_crushed.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 1, "sub_class": "Plastic bottle", "sub_class_fr": "Bouteille en plastique",
        "temp_c": 54.0, "emissivity": 0.91,
    }, b_pet_500_crushed)

    def b_bottle_cap(bm):
        m = make_core_pbr_mat("BottleCap", (0.90, 0.10, 0.08), 0.0, 0.30)
        prof = [(0.015, 0.0), (0.0156, 0.004), (0.0155, 0.014), (0.014, 0.016)]
        create_lathe(bm, prof, segments=24, seed=73)
        return [m], (0, 0, 0), True

    build({
        "id": "plastic_bottle_cap", "file": "21_plastic_bottle_cap.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 2, "sub_class": "Bottle cap", "sub_class_fr": "Bouchon de bouteille",
        "temp_c": 55.5, "emissivity": 0.92,
    }, b_bottle_cap)

    def b_bag_black(bm):
        m = make_core_pbr_mat("BagBlack", (0.032, 0.036, 0.042), 0.0, 0.28)
        create_crumpled_sheet(bm, 0.26, 0.20, 0.148, seed=74)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.004)
        return [m], (0, 0, 0), True

    build({
        "id": "plastic_bag_black", "file": "22_plastic_bag_black.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 3, "sub_class": "Plastic bag", "sub_class_fr": "Sac en plastique",
        "temp_c": 62.0, "emissivity": 0.93,
    }, b_bag_black)

    def b_bag_blue(bm):
        m = make_core_pbr_mat("BagBlue", (0.04, 0.34, 0.84), 0.0, 0.34)
        create_crumpled_sheet(bm, 0.21, 0.17, 0.118, seed=75)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.004)
        return [m], (0, 0, 0), True

    build({
        "id": "plastic_bag_blue", "file": "23_plastic_bag_blue.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 3, "sub_class": "Plastic bag", "sub_class_fr": "Sac en plastique",
        "temp_c": 55.0, "emissivity": 0.91,
    }, b_bag_blue)

    def b_wrapper(bm):
        m = make_core_pbr_mat("WrapperFoil", (0.92, 0.56, 0.04), 0.58, 0.18)
        bmesh.ops.create_grid(bm, x_segments=14, y_segments=10, size=0.11)
        for v in bm.verts:
            v.co.y *= 0.68
            v.co.z = 0.012 + 0.012 * math.sin(v.co.x * 36.0) * math.cos(v.co.y * 32.0)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.002)
        return [m], (0, 0, 0), True

    build({
        "id": "plastic_wrapper_foil", "file": "24_plastic_wrapper_foil.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 4, "sub_class": "Plastic wrapper", "sub_class_fr": "Emballage en plastique",
        "temp_c": 50.0, "emissivity": 0.35,
    }, b_wrapper)

    def b_cup(bm):
        m = make_core_pbr_mat("CupWhite", (0.92, 0.93, 0.94), 0.0, 0.26)
        m_r = make_core_pbr_mat("CupStripe", (0.84, 0.12, 0.12), 0.0, 0.30)
        prof = [
            (0.027, 0.0), (0.029, 0.005), (0.035, 0.055), (0.037, 0.075),
            (0.040, 0.110), (0.043, 0.115), (0.038, 0.112),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0], crush=0.32, seed=77)
        return [m, m_r], (math.pi * 0.5, 0, 0), True

    build({
        "id": "plastic_cup_disposable", "file": "25_plastic_cup_disposable.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 5, "sub_class": "Plastic cup", "sub_class_fr": "Gobelet en plastique",
        "temp_c": 39.5, "emissivity": 0.88,
    }, b_cup)

    def b_other_plastic(bm):
        m_b = make_core_pbr_mat("PlasticCrate", (0.03, 0.28, 0.72), 0.0, 0.42)
        m_r = make_core_pbr_mat("PlasticRim", (0.02, 0.20, 0.56), 0.0, 0.48)
        w, d, h, t = 0.38, 0.26, 0.24, 0.016
        add_box(bm, (w, d, t), (0, 0, t * 0.5), mat_idx=0)
        for zh in (0.055, 0.135, 0.215):
            add_box(bm, (w, t, 0.048), (0, -d * 0.5, zh), mat_idx=0)
            add_box(bm, (w, t, 0.048), (0, d * 0.5, zh), mat_idx=0)
            add_box(bm, (t, d, 0.048), (-w * 0.5, 0, zh), mat_idx=0)
            add_box(bm, (t, d, 0.048), (w * 0.5, 0, zh), mat_idx=0)
        for cx in (-w * 0.48, w * 0.48):
            for cy in (-d * 0.48, d * 0.48):
                add_box(bm, (0.028, 0.028, h), (cx, cy, h * 0.5), mat_idx=1)
        return [m_b, m_r], (0, 0, 0), False

    build({
        "id": "plastic_crate_container", "file": "26_plastic_jerrycan_crate.glb",
        "global_id": 5, "global_class": "Plastic", "sub_id": 6, "sub_class": "Other plastic", "sub_class_fr": "Autre format de plastique",
        "temp_c": 55.0, "emissivity": 0.92,
    }, b_other_plastic)

    # =========================================================================
    # CLASS 6: WOOD (3 detailed multi-material wood models)
    # =========================================================================
    def b_wood_crate(bm):
        m_w = make_core_pbr_mat("WoodCrate", (0.46, 0.33, 0.20), 0.0, 0.86)
        m_d = make_core_pbr_mat("WoodCorner", (0.32, 0.22, 0.13), 0.0, 0.90)
        w, d, h = 0.50, 0.32, 0.22
        for cx in (-w * 0.46, w * 0.46):
            for cy in (-d * 0.46, d * 0.46):
                add_box(bm, (0.032, 0.032, h), (cx, cy, h * 0.5), mat_idx=1)
        for fy in (-0.11, 0.0, 0.11):
            add_box(bm, (w, 0.085, 0.015), (0, fy, 0.008), mat_idx=0)
        for zh in (0.055, 0.148):
            add_box(bm, (w, 0.015, 0.054), (0, -d * 0.49, zh), mat_idx=0)
            add_box(bm, (w, 0.015, 0.054), (0, d * 0.49, zh), mat_idx=0)
            add_box(bm, (0.015, d, 0.054), (-w * 0.49, 0, zh), mat_idx=0)
            add_box(bm, (0.015, d, 0.054), (w * 0.49, 0, zh), mat_idx=0)
        return [m_w, m_d], (0, 0, 0), False

    build({
        "id": "wood_fish_crate", "file": "27_wooden_fish_crate.glb",
        "global_id": 6, "global_class": "Wood", "sub_id": 16, "sub_class": "Wooden box", "sub_class_fr": "Boîte en bois",
        "temp_c": 41.5, "emissivity": 0.89,
    }, b_wood_crate)

    def b_wood_planks(bm):
        m1 = make_core_pbr_mat("WoodPlank1", (0.40, 0.30, 0.20), 0.0, 0.88)
        m2 = make_core_pbr_mat("WoodPlank2", (0.50, 0.42, 0.32), 0.0, 0.90)
        add_box(bm, (0.62, 0.11, 0.026), (0, 0, 0.013), mat_idx=0)
        add_box(bm, (0.40, 0.085, 0.022), (0.05, 0.08, 0.024), rot=(0.04, 0.03, 0.42), mat_idx=1)
        return [m1, m2], (0, 0, 0), False

    build({
        "id": "wood_planks_pieces", "file": "28_wood_planks_pieces.glb",
        "global_id": 6, "global_class": "Wood", "sub_id": 17, "sub_class": "Wood pieces", "sub_class_fr": "Tronçons de bois",
        "temp_c": 41.0, "emissivity": 0.89,
    }, b_wood_planks)

    def b_wood_trunk(bm):
        m_bark = make_core_pbr_mat("WoodBark", (0.24, 0.18, 0.12), 0.0, 0.94)
        m_cut = make_core_pbr_mat("WoodCutEnd", (0.58, 0.46, 0.30), 0.0, 0.84)
        segs, rings = 20, 16
        length, rad = 0.85, 0.092
        rverts = []
        for i in range(segs + 1):
            t = i / segs
            x = (t - 0.5) * length
            y_off = 0.06 * length * math.sin(t * math.pi)
            ring = []
            for j in range(rings):
                ang = 2.0 * math.pi * j / rings
                knot = 1.0 + 0.09 * math.sin(ang * 3 + t * 8) + 0.04 * math.cos(ang * 6)
                ring.append(bm.verts.new((x, y_off + rad * knot * math.cos(ang), rad * knot * math.sin(ang))))
            rverts.append(ring)
        for i in range(segs):
            for j in range(rings):
                jn = (j + 1) % rings
                bm.faces.new((rverts[i][j], rverts[i + 1][j], rverts[i + 1][jn], rverts[i][jn])).material_index = 0
        bm.faces.new(list(reversed(rverts[0]))).material_index = 1
        bm.faces.new(rverts[-1]).material_index = 1
        return [m_bark, m_cut], (0, 0, 0), True

    build({
        "id": "wood_trunk_section", "file": "29_tree_trunk_section.glb",
        "global_id": 6, "global_class": "Wood", "sub_id": 18, "sub_class": "Tree trunk sections", "sub_class_fr": "Tronçons d'arbre",
        "temp_c": 40.0, "emissivity": 0.90,
    }, b_wood_trunk)

    with open(CATALOG_PATH, "w", encoding="utf-8") as f:
        json.dump({"total_models": len(specs), "models": specs}, f, indent=2, ensure_ascii=False)
    print(f"EXPORTED {len(specs)} high-detail core-PBR real-scale GLB models to {GLB_DIR}")


if __name__ == "__main__":
    build_all_models()
