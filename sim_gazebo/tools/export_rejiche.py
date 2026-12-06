"""Export Ayoub's Rejiche Beach Blender scene (Cad/blender_rejiche_beach/rejiche_beach_sim.blend) to Gazebo assets.
Run with Blender 5.3 (the .blend is only read, never saved):

    blender -b Cad/blender_rejiche_beach/rejiche_beach_sim.blend --python sim_gazebo/tools/export_rejiche.py

Gazebo cannot read Blender's procedural shaders, so the RGB look of every material (the Principled BSDF base colour,
driven by noise in Object coordinates) is baked to textures with an Emission bake:
  - terrain: 2 cm/px over the litter field (112 x 46 m patch) + a coarse texture for the rest of the 3.6 km terrain,
  - sea surface: one texture,
  - the 29 litter prototypes: one texture each; the 240 litter pieces become instances (their Blender poses),
  - stones / dune scrub / posidonia / palms / villas: each object baked into its own cell of one atlas per class
    (before joining, so the Object-coordinate noise is unchanged), then joined into one mesh per class.
Coordinates: Gazebo = Blender - (ORIGIN_X, ORIGIN_Y, ground z there), so the survey mission (x 2..32, y 2..18) lies
in the dense litter zone above the waterline and the take-off point is on the ground at z = 0.
Far terrain, sea, stones and posidonia are decimated on export to keep the repo small (litter and the patch are not).
Writes sim_gazebo/models/rejiche_beach/{meshes/*.obj, materials/textures/*.jpg} and parts.json (read by make_sdf.py).
"""
import json
import math
import os

import bmesh
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "models", "rejiche_beach")
ORIGIN_X, ORIGIN_Y = -16.0, 6.0           # Blender point that becomes the Gazebo origin (home)
PATCH = (-56.0, 56.0, -6.0, 40.0)         # high-res terrain patch, Blender x0, x1, y0, y1 [m]
PATCH_PX = 50                             # px per m (2 cm/px)
DECIMATE = {"stones": 0.35, "posidonia": 0.5}   # mesh size for the repo; terrain_rest 0.2, sea 0.05 (see main)
BG = {"stones": "Rejiche_Stone", "scrub": "Dune_Scrub", "posidonia": "Posidonia_Oceanica", "palms": "Rejiche_Palm",
      "villas": "Rejiche_Villa"}


def setup_render():
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for dev in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = dev
            prefs.get_devices()
            if any(d.type == dev for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == dev
                sc.cycles.device = "GPU"
                print("bake device", dev)
                break
        except TypeError:
            continue
    sc.cycles.samples = 1
    sc.render.bake.margin = 4
    sc.render.bake.use_clear = False


def emission_material(mat, img):
    """Copy of mat whose output is Emission(base colour chain) and whose active node is an image texture (bake target)."""
    m = mat.copy()
    nt = m.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    em = nt.nodes.new("ShaderNodeEmission")
    bc = bsdf.inputs["Base Color"]
    if bc.is_linked:
        nt.links.new(bc.links[0].from_socket, em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = bc.default_value
    for n in nt.nodes:
        if n.type == "OUTPUT_MATERIAL":
            n.is_active_output = False
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.target = "ALL"
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    out.is_active_output = True
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    for n in nt.nodes:
        n.select = False
    tex.select = True
    nt.nodes.active = tex
    return m


def bake(obj, img):
    """Bake obj's base colours into img through obj's active UV map (only pixels under its UVs are written)."""
    for i, slot in enumerate(obj.material_slots):
        if slot.material:
            obj.material_slots[i].material = emission_material(slot.material, img)
    if not obj.material_slots:
        return
    for o in bpy.context.scene.objects:            # bake only sees this object: fast scene sync
        o.hide_render = o is not obj
    uvs = obj.data.uv_layers
    for l in uvs:
        l.active_render = l == uvs.active
    bpy.ops.object.select_all(action="DESELECT")
    obj.hide_viewport = False
    obj.hide_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="EMIT")


def new_image(name, w, h):
    img = bpy.data.images.new(name, w, h)
    img.generated_color = (0.5, 0.5, 0.5, 1)
    return img


def save_jpg(img, name, quality=88):
    path = os.path.join(OUT, "materials", "textures", name + ".jpg")
    img.filepath_raw = path
    img.file_format = "JPEG"
    bpy.context.scene.render.image_settings.quality = quality
    img.save(filepath=path, quality=quality)
    return f"materials/textures/{name}.jpg"


def planar_uv(obj, name, x0, x1, y0, y1):
    me = obj.data
    uv = me.uv_layers.new(name=name)
    co = np.array([v.co[:] for v in me.vertices])
    vi = np.zeros(len(me.loops), int)
    me.loops.foreach_get("vertex_index", vi)
    u = (co[vi, 0] - x0) / (x1 - x0)
    v = (co[vi, 1] - y0) / (y1 - y0)
    uv.data.foreach_set("uv", np.c_[u, v].ravel())
    return uv


def smart_uv(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.02)
    bpy.ops.object.mode_set(mode="OBJECT")


def export_obj(obj, name, uv_name=None, ratio=None):
    if ratio:                                          # collapse decimation keeps the UVs; applied on export
        obj.modifiers.new("decimate", "DECIMATE").ratio = ratio
    if uv_name:
        obj.data.uv_layers.active = obj.data.uv_layers[uv_name]
        for i, l in enumerate(obj.data.uv_layers):
            l.active_render = l.name == uv_name
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    path = os.path.join(OUT, "meshes", name + ".obj")
    bpy.ops.wm.obj_export(filepath=path, export_selected_objects=True, apply_modifiers=True, export_uv=True,
                          export_normals=True, export_materials=False, forward_axis="Y", up_axis="Z",
                          export_triangulated_mesh=True)
    return f"meshes/{name}.obj"


def split_faces(obj, inside):
    """Duplicate obj; keep the faces whose centre satisfies inside(x, y) in the first, the rest in the second."""
    other = obj.copy()
    other.data = obj.data.copy()
    bpy.context.collection.objects.link(other)
    for ob, keep_inside in ((obj, True), (other, False)):
        bm = bmesh.new()
        bm.from_mesh(ob.data)
        drop = [f for f in bm.faces if inside(*f.calc_center_median().xy) != keep_inside]
        bmesh.ops.delete(bm, geom=drop, context="FACES")
        bm.to_mesh(ob.data)
        bm.free()
    return obj, other


def main():
    os.makedirs(os.path.join(OUT, "meshes"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "materials", "textures"), exist_ok=True)
    setup_render()
    def unexclude(lc):
        lc.exclude = False
        lc.hide_viewport = False
        for c in lc.children:
            unexclude(c)
    unexclude(bpy.context.view_layer.layer_collection)
    for o in bpy.context.scene.objects:
        o.hide_viewport = False
        o.hide_set(False)
    terrain = bpy.data.objects["Rejiche_Beach_Terrain"]
    co = np.array([v.co[:] for v in terrain.data.vertices])
    z0 = float(co[np.argmin(np.hypot(co[:, 0] - ORIGIN_X, co[:, 1] - ORIGIN_Y)), 2])
    offset = (-ORIGIN_X, -ORIGIN_Y, -z0)
    parts = {"source": "Cad/blender_rejiche_beach/rejiche_beach_sim.blend", "offset_m": offset,
             "note": "Gazebo xyz = Blender xyz + offset", "static": [], "litter": []}

    # terrain: high-res patch + coarse rest
    x0, x1, y0, y1 = PATCH
    planar_uv(terrain, "patch", x0, x1, y0, y1)
    dims = terrain.dimensions
    cx0, cx1 = co[:, 0].min(), co[:, 0].max()
    cy0, cy1 = co[:, 1].min(), co[:, 1].max()
    planar_uv(terrain, "coarse", cx0, cx1, cy0, cy1)
    hi = new_image("terrain_patch", int((x1 - x0) * PATCH_PX), int((y1 - y0) * PATCH_PX))
    terrain.data.uv_layers.active = terrain.data.uv_layers["patch"]
    bake(terrain, hi)
    lo = new_image("terrain_coarse", 2048, int(2048 * (cy1 - cy0) / (cx1 - cx0)))
    terrain.data.uv_layers.active = terrain.data.uv_layers["coarse"]
    for slot in terrain.material_slots:                    # retarget the bake image
        for n in slot.material.node_tree.nodes:
            if n.type == "TEX_IMAGE":
                n.image = lo
    for l in terrain.data.uv_layers:
        l.active_render = l.name == "coarse"
    bpy.ops.object.bake(type="EMIT")
    patch, rest = split_faces(terrain, lambda x, y: x0 <= x <= x1 and y0 <= y <= y1)
    parts["static"].append({"name": "terrain_patch", "mesh": export_obj(patch, "terrain_patch", "patch"),
                            "texture": save_jpg(hi, "terrain_patch"), "collision": True})
    parts["static"].append({"name": "terrain_rest", "mesh": export_obj(rest, "terrain_rest", "coarse", 0.2),
                            "texture": save_jpg(lo, "terrain_rest"), "collision": True})
    print("terrain done", dims[:])

    sea = bpy.data.objects["Mediterranean_Sea_Surface"]
    sco = np.array([v.co[:] for v in sea.data.vertices])
    planar_uv(sea, "sea", sco[:, 0].min(), sco[:, 0].max(), sco[:, 1].min(), sco[:, 1].max())
    simg = new_image("sea", 2048, 1036)
    bake(sea, simg)
    parts["static"].append({"name": "sea", "mesh": export_obj(sea, "sea", "sea", 0.05), "texture": save_jpg(simg, "sea"),
                            "collision": False})

    # litter prototypes: one texture each, instances by pose
    protos = sorted(bpy.data.collections["00_Trash_Prototypes"].all_objects, key=lambda o: o.name)
    for p in protos:
        smart_uv(p)
        img = new_image(p.name, 512, 512)
        bake(p, img)
        key = p.name[len("Proto_"):]
        export_obj(p, "proto_" + key)
        save_jpg(img, "proto_" + key)
    meta = {}
    mpath = os.path.join(os.path.dirname(bpy.data.filepath), "rejiche_metadata.json")
    if os.path.exists(mpath):
        with open(mpath) as f:
            meta = {o["name"]: o for o in json.load(f)["litter_objects"]}
    for o in sorted(bpy.data.collections["04_TUNMED_Litter_Objects"].all_objects, key=lambda o: o.name):
        key = o.data.name[len("ProtoMesh_"):]
        loc, rot, scl = o.matrix_world.decompose()
        e = rot.to_euler("XYZ")
        m = meta.get(o.name, {})
        parts["litter"].append({
            "name": o.name, "proto": key, "mesh": f"meshes/proto_{key}.obj", "texture": f"materials/textures/proto_{key}.jpg",
            "pose": [round(loc.x + offset[0], 4), round(loc.y + offset[1], 4), round(loc.z + offset[2], 4),
                     round(e.x, 5), round(e.y, 5), round(e.z, 5)],
            "scale": [round(s, 5) for s in scl], "class": m.get("global_class", ""), "sub_class": m.get("sub_class", "")})
    print("litter done", len(parts["litter"]))

    # natural background + villas: bake each object into its own atlas cell, then join per class
    for cls, prefix in BG.items():
        objs = sorted((o for o in bpy.data.objects if o.name.startswith(prefix) and o.type == "MESH"), key=lambda o: o.name)
        n = math.ceil(math.sqrt(len(objs)))
        size = 2048
        atlas = new_image("atlas_" + cls, size, size)
        for i, o in enumerate(objs):
            smart_uv(o)
            uv = o.data.uv_layers.active.data
            a = np.zeros(len(uv) * 2)
            uv.foreach_get("uv", a)
            a = a.reshape(-1, 2) * (0.96 / n) + (np.array([i % n, i // n]) + 0.02) / n
            uv.foreach_set("uv", a.ravel())
            bake(o, atlas)
        bpy.ops.object.select_all(action="DESELECT")
        for o in objs:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]
        bpy.ops.object.join()
        j = bpy.context.view_layer.objects.active
        parts["static"].append({"name": cls, "mesh": export_obj(j, cls, ratio=DECIMATE.get(cls)), "texture": save_jpg(atlas, cls),
                                "collision": False, "objects": len(objs)})
        print(cls, len(objs))

    with open(os.path.join(OUT, "parts.json"), "w", newline="\n") as f:
        json.dump(parts, f, indent=1)
    print("parts.json written; offset", offset)


main()
