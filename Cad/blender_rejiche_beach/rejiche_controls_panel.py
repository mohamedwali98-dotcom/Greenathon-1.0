"""
Rejiche Beach Interactive Controls Panel (Blender 5.3+)
=======================================================
Adds a 'Rejiche Sim' tab to the 3D Viewport N-panel (press N -> Rejiche Sim)
giving real-time interactive control over:
  - 1-click Sensor Mode switching (RGB / Thermal Ironbow / White-Hot / TUN-MED Mask)
  - Live Solar-Thermal Physics (Irradiance W/m^2, Sun Elevation/Azimuth, Air Temp,
    Sky Temp, Wind Cooling + Time-of-Day presets)
  - Beach Selection Area (X min/max, Y min/max + live wireframe boundary guide)
  - Variable Spatial Density (Natural Hotspots / Shoreline Wrack / Uniform Grid,
    Hotspot count, Clustering strength, Buried ratio, Seed)
  - Per-Class & Total Litter Counts across all 7 TUN-MED classes (29 real-scale models)

Auto-registers when opened inside rejiche_beach_sim.blend (if Python auto-execution
is enabled), or click 'Run Script' once in Blender's Text Editor.
"""

import math
import random
import bpy
import bmesh
from mathutils import Euler, Vector

GLOBAL_CLASS_NAMES = [
    (0, "Cardboard"),
    (1, "Fabrics"),
    (2, "Glass"),
    (3, "Metal"),
    (4, "Other"),
    (5, "Plastic"),
    (6, "Wood"),
]


# =============================================================================
# ANALYTICAL REJICHE TOPOGRAPHY (Exact match with build_rejiche_world.py)
# =============================================================================
def shoreline_offset(x: float) -> float:
    coast_curve = 4.2 * math.tanh((x / 125.0) ** 2) - 1.4
    organic = (
        0.95 * math.sin(x * 0.042 + 0.8)
        + 0.45 * math.cos(x * 0.105 - 0.5)
        + 0.18 * math.sin(x * 0.23 + 1.1)
    )
    return coast_curve + organic


def beach_height(x: float, y: float) -> float:
    y_rel = y - shoreline_offset(x)
    if y_rel < 0.0:
        base_z = 0.048 * y_rel - 0.00055 * (y_rel ** 2)
    elif y_rel < 35.0:
        t = y_rel / 35.0
        base_z = 1.65 * (t ** 0.94) + 0.14 * math.sin(t * math.pi)
    else:
        d = y_rel - 35.0
        dune_rise = 2.6 * (1.0 - math.exp(-d / 18.0)) + 2.8 * (1.0 - math.exp(-d / 95.0))
        dune_undul = (
            0.58 * math.sin(x * 0.055 + y * 0.065)
            + 0.34 * math.cos(x * 0.11 - y * 0.09)
        ) * min(1.0, d / 10.0) * math.exp(-d / 160.0)
        base_z = 1.65 + dune_rise + dune_undul

    if 0.0 <= y_rel < 38.0:
        damp = min(1.0, y_rel / 4.0) * min(1.0, max(0.0, (38.0 - y_rel) / 4.0))
        macro = (
            0.055 * math.sin(x * 0.16 + y * 0.11)
            + 0.032 * math.cos(x * 0.31 - y * 0.22)
        )
        base_z += macro * damp
    return base_z


def beach_normal(x: float, y: float, eps: float = 0.15) -> Vector:
    dz_dx = (beach_height(x + eps, y) - beach_height(x - eps, y)) / (2.0 * eps)
    dz_dy = (beach_height(x, y + eps) - beach_height(x, y - eps)) / (2.0 * eps)
    return Vector((-dz_dx, -dz_dy, 1.0)).normalized()


def place_on_sand(obj, x, y, sink=0.0, yaw=0.0, tilt_align=0.94, extra_euler=(0.0, 0.0, 0.0)):
    z = beach_height(x, y) - sink
    n = beach_normal(x, y)
    up = Vector((0.0, 0.0, 1.0))
    blended_n = up.lerp(n, tilt_align).normalized()
    q_align = up.rotation_difference(blended_n)
    q_yaw = Euler((0.0, 0.0, yaw), "XYZ").to_quaternion()
    q_extra = Euler(extra_euler, "XYZ").to_quaternion()
    obj.location = (x, y, z)
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = q_align @ q_yaw @ q_extra


# =============================================================================
# LIVE SHADER & AREA GUIDE SYNC CALLBACKS
# =============================================================================
def sync_thermal_physics(self, context):
    ng = bpy.data.node_groups.get("Thermal_Environment_Params")
    if ng is None:
        return
    el = math.radians(self.sun_elevation)
    az = math.radians(self.sun_azimuth)
    sdir = Vector((
        math.cos(el) * math.sin(az),
        math.cos(el) * math.cos(az),
        math.sin(el),
    )).normalized()

    def set_val(name, v):
        node = ng.nodes.get(name)
        if node is not None:
            node.outputs[0].default_value = float(v)

    set_val("Sun_Irradiance_Wm2", self.sun_irradiance)
    set_val("Ambient_Air_C", self.ambient_air_c)
    set_val("Sky_Temp_C", self.sky_temp_c)
    set_val("Wind_Cooling", self.wind_cooling)
    set_val("Sun_Dir_X", sdir.x)
    set_val("Sun_Dir_Y", sdir.y)
    set_val("Sun_Dir_Z", sdir.z)

    # Also update World Sky sun angle & strength for RGB consistency
    world = context.scene.world
    if world and world.use_nodes:
        sky = world.node_tree.nodes.get("Rejiche_Sky_Texture")
        bg = world.node_tree.nodes.get("Rejiche_Sky_BG")
        if sky is not None:
            sky.sun_elevation = el
            sky.sun_rotation = az
        if bg is not None:
            # Scale sky brightness gently with irradiance (dim at night, bright at noon)
            bg.inputs["Strength"].default_value = 0.001 + 0.021 * max(0.0, min(1.2, self.sun_irradiance / 900.0))


def sync_area_guide(self, context):
    obj = bpy.data.objects.get("Selection_Area_Guide")
    if obj is None:
        return
    obj.hide_viewport = not self.show_area_guide
    x0 = min(self.area_x_min, self.area_x_max - 2.0)
    x1 = max(self.area_x_max, x0 + 2.0)
    y0 = min(self.area_y_min, self.area_y_max - 2.0)
    y1 = max(self.area_y_max, y0 + 2.0)

    bm = bmesh.new()
    pts = []
    n_seg = 24
    for i in range(n_seg + 1):
        x = x0 + (x1 - x0) * (i / n_seg)
        y = shoreline_offset(x) + y0
        pts.append((x, y, beach_height(x, y) + 0.12))
    for i in range(1, n_seg + 1):
        x = x1
        yr = y0 + (y1 - y0) * (i / n_seg)
        y = shoreline_offset(x) + yr
        pts.append((x, y, beach_height(x, y) + 0.12))
    for i in range(1, n_seg + 1):
        x = x1 - (x1 - x0) * (i / n_seg)
        y = shoreline_offset(x) + y1
        pts.append((x, y, beach_height(x, y) + 0.12))
    for i in range(1, n_seg):
        x = x0
        yr = y1 - (y1 - y0) * (i / n_seg)
        y = shoreline_offset(x) + yr
        pts.append((x, y, beach_height(x, y) + 0.12))
    bverts = [bm.verts.new(p) for p in pts]
    for i in range(len(bverts)):
        bm.edges.new((bverts[i], bverts[(i + 1) % len(bverts)]))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


# =============================================================================
# PROPERTIES
# =============================================================================
class RejicheSimSettings(bpy.types.PropertyGroup):
    # Solar & Thermal Physics
    sun_irradiance: bpy.props.FloatProperty(
        name="Sun Irradiance (W/m²)", default=900.0, min=0.0, max=1150.0, step=100,
        description="Shortwave solar irradiance hitting Rejiche beach (0 = night, 900 = noon sun)",
        update=sync_thermal_physics,
    )
    sun_elevation: bpy.props.FloatProperty(
        name="Sun Elevation (°)", default=46.0, min=4.0, max=85.0,
        description="Sun altitude above horizon affecting surface incidence N·L_sun",
        update=sync_thermal_physics,
    )
    sun_azimuth: bpy.props.FloatProperty(
        name="Sun Azimuth (°)", default=212.0, min=0.0, max=360.0,
        description="Sun compass azimuth around Rejiche coastline",
        update=sync_thermal_physics,
    )
    ambient_air_c: bpy.props.FloatProperty(
        name="Air Temp (°C)", default=30.0, min=8.0, max=46.0,
        description="Ambient coastal air temperature",
        update=sync_thermal_physics,
    )
    sky_temp_c: bpy.props.FloatProperty(
        name="Sky LWIR Temp (°C)", default=4.0, min=-20.0, max=26.0,
        description="Effective downwelling sky temp reflected by low-emissivity metals (~4 C clear, ~18 C overcast)",
        update=sync_thermal_physics,
    )
    wind_cooling: bpy.props.FloatProperty(
        name="Wind Cooling", default=0.20, min=0.0, max=1.0,
        description="Coastal breeze convective cooling factor",
        update=sync_thermal_physics,
    )

    # Selection Area
    area_x_min: bpy.props.FloatProperty(name="X Min (m)", default=-48.0, min=-66.0, max=60.0, update=sync_area_guide)
    area_x_max: bpy.props.FloatProperty(name="X Max (m)", default=48.0, min=-60.0, max=66.0, update=sync_area_guide)
    area_y_min: bpy.props.FloatProperty(name="Inland Min (m)", default=2.2, min=1.0, max=30.0, update=sync_area_guide)
    area_y_max: bpy.props.FloatProperty(name="Inland Max (m)", default=33.0, min=4.0, max=36.0, update=sync_area_guide)
    show_area_guide: bpy.props.BoolProperty(name="Show Area Guide", default=True, update=sync_area_guide)

    # Spatial Distribution
    dist_mode: bpy.props.EnumProperty(
        name="Distribution",
        items=[
            ("HOTSPOTS", "Natural Hotspots + Full Area", "Variable densities across the full selected area + stone crevices"),
            ("WRACK", "Shoreline Wrack", "Concentrated near waterline & Posidonia wrack mats, tapering inland"),
            ("UNIFORM", "Uniform Grid", "Evenly spaced stratified distribution across the selected area"),
        ],
        default="HOTSPOTS",
    )
    num_hotspots: bpy.props.IntProperty(name="Hotspots", default=8, min=1, max=16)
    cluster_strength: bpy.props.FloatProperty(name="Clustering", default=0.58, min=0.0, max=1.0)
    between_stones_ratio: bpy.props.FloatProperty(
        name="Between Stones", default=0.28, min=0.0, max=0.85,
        description="Fraction of litter nestled directly between & beside coastal stones inside the selected area",
    )
    buried_ratio: bpy.props.FloatProperty(name="Partly Buried", default=0.16, min=0.0, max=0.55)
    seed: bpy.props.IntProperty(name="Random Seed", default=2026, min=0, max=999999)

    # Per-Class Counts (all 7 TUN-MED global classes)
    count_cardboard: bpy.props.IntProperty(name="0 Cardboard", default=28, min=0, max=200)
    count_fabrics: bpy.props.IntProperty(name="1 Fabrics", default=24, min=0, max=200)
    count_glass: bpy.props.IntProperty(name="2 Glass", default=26, min=0, max=200)
    count_metal: bpy.props.IntProperty(name="3 Metal", default=30, min=0, max=200)
    count_other: bpy.props.IntProperty(name="4 Other (Ropes)", default=24, min=0, max=200)
    count_plastic: bpy.props.IntProperty(name="5 Plastic", default=84, min=0, max=400)
    count_wood: bpy.props.IntProperty(name="6 Wood", default=24, min=0, max=200)


# =============================================================================
# OPERATORS
# =============================================================================
class REJICHE_OT_SetSensorMode(bpy.types.Operator):
    bl_idname = "rejiche.set_sensor_mode"
    bl_label = "Switch Sensor View Layer"
    vl_name: bpy.props.StringProperty()

    def execute(self, context):
        vl = context.scene.view_layers.get(self.vl_name)
        if vl is None:
            self.report({"WARNING"}, f"View Layer {self.vl_name} not found")
            return {"CANCELLED"}
        for layer in context.scene.view_layers:
            layer.use = (layer.name == self.vl_name)
        context.window.view_layer = vl
        is_rgb = (self.vl_name == "01_RGB_Environment")
        context.scene.view_settings.view_transform = "AgX" if is_rgb else "Standard"
        context.scene.view_settings.exposure = 0.0
        context.scene.cycles.use_denoising = is_rgb
        return {"FINISHED"}


class REJICHE_OT_SolarPreset(bpy.types.Operator):
    bl_idname = "rejiche.solar_preset"
    bl_label = "Apply Solar Physics Preset"
    preset: bpy.props.StringProperty()

    def execute(self, context):
        s = context.scene.rejiche_sim
        if self.preset == "NOON":
            s.sun_irradiance, s.sun_elevation, s.sun_azimuth = 900.0, 52.0, 205.0
            s.ambient_air_c, s.sky_temp_c, s.wind_cooling = 30.0, 4.0, 0.20
        elif self.preset == "MORNING":
            s.sun_irradiance, s.sun_elevation, s.sun_azimuth = 450.0, 22.0, 118.0
            s.ambient_air_c, s.sky_temp_c, s.wind_cooling = 25.0, 5.0, 0.15
        elif self.preset == "OVERCAST":
            s.sun_irradiance, s.sun_elevation, s.sun_azimuth = 200.0, 42.0, 210.0
            s.ambient_air_c, s.sky_temp_c, s.wind_cooling = 26.0, 17.0, 0.35
        elif self.preset == "NIGHT":
            s.sun_irradiance, s.sun_elevation, s.sun_azimuth = 0.0, 5.0, 210.0
            s.ambient_air_c, s.sky_temp_c, s.wind_cooling = 21.0, 2.0, 0.10
        sync_thermal_physics(s, context)
        return {"FINISHED"}


class REJICHE_OT_ClassPreset(bpy.types.Operator):
    bl_idname = "rejiche.class_preset"
    bl_label = "Apply Class Count Preset"
    preset: bpy.props.StringProperty()

    def execute(self, context):
        s = context.scene.rejiche_sim
        presets = {
            "TUNMED":   (28, 24, 26, 30, 24, 84, 24),   # 240 realistic TUN-MED proportions (rocks + open sand)
            "EQUAL":    (30, 30, 30, 30, 30, 30, 30),   # 210 perfectly balanced across all 7 classes
            "DENSE":    (40, 34, 34, 40, 32, 160, 32),  # 372 high-density survey
            "SPARSE":   (10, 8,  9,  10, 8,  30, 8),    # 83 clean sparse beach
        }
        vals = presets.get(self.preset, presets["TUNMED"])
        (s.count_cardboard, s.count_fabrics, s.count_glass, s.count_metal,
         s.count_other, s.count_plastic, s.count_wood) = vals
        return {"FINISHED"}


class REJICHE_OT_RegenerateLitter(bpy.types.Operator):
    bl_idname = "rejiche.regenerate_litter"
    bl_label = "Regenerate Trash Distribution"
    bl_description = "Respawn all trash items inside the selected Rejiche beach area with current densities & per-class counts"

    def execute(self, context):
        s = context.scene.rejiche_sim
        proto_col = bpy.data.collections.get("00_Trash_Prototypes")
        trash_col = bpy.data.collections.get("04_TUNMED_Litter_Objects")
        if proto_col is None or trash_col is None:
            self.report({"ERROR"}, "Required Rejiche collections not found in scene")
            return {"CANCELLED"}

        # Gather 29 prototypes grouped by global_class_id
        by_class = {g: [] for g in range(7)}
        for obj in proto_col.objects:
            gid = int(obj.get("global_class_id", 5))
            by_class[gid].append(obj)
        for g in range(7):
            by_class[g].sort(key=lambda o: o.name)

        # Clear existing litter instances cleanly
        subcols = {}
        for gid, gname in GLOBAL_CLASS_NAMES:
            cname = f"Litter_{gid}_{gname}"
            scol = bpy.data.collections.get(cname)
            if scol is None:
                scol = bpy.data.collections.new(cname)
                trash_col.children.link(scol)
            subcols[gid] = scol
            for obj in list(scol.objects):
                bpy.data.objects.remove(obj, do_unlink=True)

        # Collect coastal stones in scene with accurate tight radii for crevice placement & collision
        stones = []
        nat_col = bpy.data.collections.get("02_Rejiche_Natural_BG")
        if nat_col:
            for obj in nat_col.objects:
                if obj.get("is_beach_stone") or obj.name.startswith("Rejiche_Stone") or obj.name.startswith("Rejiche_Limestone"):
                    rad = float(obj.get("stone_radius", max(obj.dimensions.x, obj.dimensions.y) * 0.5))
                    stones.append((obj.location.x, obj.location.y, rad))

        x0 = min(s.area_x_min, s.area_x_max - 2.0)
        x1 = max(s.area_x_max, x0 + 2.0)
        y0 = min(s.area_y_min, s.area_y_max - 2.0)
        y1 = max(s.area_y_max, y0 + 2.0)

        counts = {
            0: s.count_cardboard,
            1: s.count_fabrics,
            2: s.count_glass,
            3: s.count_metal,
            4: s.count_other,
            5: s.count_plastic,
            6: s.count_wood,
        }

        local_rng = random.Random(s.seed)
        spawn_queue = []
        for gid in range(7):
            protos = by_class[gid]
            if not protos:
                continue
            for k in range(counts[gid]):
                spawn_queue.append(protos[k % len(protos)])
        local_rng.shuffle(spawn_queue)

        # Compute crevices directly BETWEEN stones inside the selected area
        in_area_stones = [
            (sx, sy, sr) for (sx, sy, sr) in stones
            if (x0 - 1.5) <= sx <= (x1 + 1.5)
            and (y0 - 1.5) <= (sy - shoreline_offset(sx)) <= (y1 + 1.5)
            and sr >= 0.14
        ]
        crevices = []
        for i in range(len(in_area_stones)):
            sx1, sy1, sr1 = in_area_stones[i]
            for j in range(i + 1, len(in_area_stones)):
                sx2, sy2, sr2 = in_area_stones[j]
                d = math.hypot(sx2 - sx1, sy2 - sy1)
                gap = d - (sr1 + sr2)
                if 0.18 <= gap <= 1.65:
                    t = (sr1 + 0.5 * gap) / max(1e-4, d)
                    mx = sx1 + (sx2 - sx1) * t + local_rng.uniform(-0.10, 0.10)
                    my = sy1 + (sy2 - sy1) * t + local_rng.uniform(-0.10, 0.10)
                    my_rel = my - shoreline_offset(mx)
                    if x0 <= mx <= x1 and y0 <= my_rel <= y1:
                        crevices.append((mx, my, gap))
        for sx, sy, sr in in_area_stones:
            if sr >= 0.28:
                ang = local_rng.uniform(0, 2.0 * math.pi)
                off = sr + local_rng.uniform(0.18, 0.45)
                px, py = sx + off * math.cos(ang), sy + off * math.sin(ang)
                if x0 <= px <= x1 and y0 <= (py - shoreline_offset(px)) <= y1:
                    crevices.append((px, py, 0.55))
        local_rng.shuffle(crevices)
        crevice_cursor = 0

        # Generate variable-density hotspots spread across the full selected area
        hotspots = []
        span_x = x1 - x0
        span_y = y1 - y0
        for hi in range(s.num_hotspots):
            # Stratify hotspot X slightly so hotspots span the entire selected beach length
            seg0 = x0 + (hi / s.num_hotspots) * span_x
            seg1 = x0 + ((hi + 1) / s.num_hotspots) * span_x
            cx = local_rng.uniform(seg0 + 0.08 * (seg1 - seg0), seg1 - 0.08 * (seg1 - seg0))
            cy = local_rng.uniform(y0 + 0.10 * span_y, y1 - 0.10 * span_y)
            sx = local_rng.uniform(3.2, max(3.6, span_x * 0.12))
            sy = local_rng.uniform(2.6, max(3.0, span_y * 0.20))
            w = local_rng.uniform(0.7, 1.9)
            hotspots.append((cx, cy, sx, sy, w))
        hs_weights = [h[4] for h in hotspots]

        placed_xy = []

        def is_clear(x, y, item_r=0.18, min_gap=0.32, rock_margin=0.04):
            for px, py, pr in placed_xy:
                if math.hypot(x - px, y - py) < (pr + item_r + min_gap):
                    return False
            for ox, oy, orad in stones:
                if math.hypot(x - ox, y - oy) < (orad * 1.03 + item_r * 1.02 + rock_margin):
                    return False
            return True

        n_total = len(spawn_queue)
        cols_grid = max(1, int(math.sqrt(max(1, n_total) * (span_x / max(1.0, span_y)))))
        rows_grid = max(1, math.ceil(max(1, n_total) / cols_grid))
        strat_cells = [(gx, gy) for gx in range(cols_grid) for gy in range(rows_grid)]
        local_rng.shuffle(strat_cells)
        strat_cursor = 0
        crevice_placed = 0

        for idx, proto in enumerate(spawn_queue):
            gid = int(proto.get("global_class_id", 5))
            ir = max(0.06, 0.5 * math.hypot(proto.dimensions.x, proto.dimensions.y))
            chosen = None
            in_crevice = False

            # First try placing between stones according to between_stones_ratio
            if local_rng.random() < s.between_stones_ratio and crevice_cursor < len(crevices):
                for _ in range(min(30, len(crevices) - crevice_cursor)):
                    cx, cy, gap = crevices[crevice_cursor]
                    crevice_cursor += 1
                    if ir * 1.4 <= gap + 0.25 and is_clear(cx, cy, item_r=ir, min_gap=0.16, rock_margin=0.04):
                        chosen = (cx, cy)
                        in_crevice = True
                        crevice_placed += 1
                        break

            if chosen is None:
                for min_gap in (0.42, 0.24, 0.10):
                    for _ in range(28):
                        if s.dist_mode == "HOTSPOTS" and local_rng.random() < s.cluster_strength:
                            cx, cy, sx, sy, _ = local_rng.choices(hotspots, weights=hs_weights, k=1)[0]
                            tx = max(x0, min(x1, local_rng.gauss(cx, sx)))
                            ty_rel = max(y0, min(y1, local_rng.gauss(cy, sy)))
                        elif s.dist_mode == "WRACK":
                            tx = local_rng.uniform(x0, x1)
                            u = local_rng.random()
                            ty_rel = y0 + (y1 - y0) * (u ** 2.3)
                        else:
                            gx, gy = strat_cells[strat_cursor % len(strat_cells)]
                            strat_cursor += 1
                            tx = x0 + (gx + local_rng.uniform(0.10, 0.90)) * (span_x / cols_grid)
                            ty_rel = y0 + (gy + local_rng.uniform(0.10, 0.90)) * (span_y / rows_grid)
                        ty = shoreline_offset(tx) + ty_rel
                        if is_clear(tx, ty, item_r=ir, min_gap=min_gap):
                            chosen = (tx, ty)
                            break
                    if chosen is not None:
                        break
            if chosen is None:
                tx = local_rng.uniform(x0, x1)
                ty = shoreline_offset(tx) + local_rng.uniform(y0, y1)
                chosen = (tx, ty)

            pid = proto.get("proto_id", proto.name)
            obj = bpy.data.objects.new(f"Litter_{idx:03d}_{pid}", proto.data)
            obj.pass_index = gid
            sc = local_rng.uniform(0.92, 1.12)
            obj.scale = (sc, sc, sc)

            rm = proto.get("rest_mode", "flat")
            yaw = local_rng.uniform(0.0, 2.0 * math.pi)
            if rm == "roll":
                extra = (local_rng.uniform(-0.14, 0.14), local_rng.uniform(-0.18, 0.18), 0.0)
            elif rm == "box":
                if local_rng.random() < 0.22:
                    extra = (local_rng.choice([math.pi * 0.5, -math.pi * 0.5]) + local_rng.uniform(-0.12, 0.12),
                             local_rng.uniform(-0.15, 0.15), 0.0)
                else:
                    extra = (local_rng.uniform(-0.10, 0.10), local_rng.uniform(-0.10, 0.10), 0.0)
            else:
                extra = (local_rng.uniform(-0.10, 0.10), local_rng.uniform(-0.10, 0.10), 0.0)

            buried = local_rng.random() < s.buried_ratio
            sink = float(proto.get("default_sink", 0.008)) * sc + (0.022 if buried else 0.0)
            place_on_sand(obj, chosen[0], chosen[1], sink=sink, yaw=yaw, tilt_align=0.94, extra_euler=extra)
            for k in ("proto_id", "global_class_id", "global_class", "sub_class_id", "sub_class", "sub_class_fr"):
                if k in proto:
                    obj[k] = proto[k]
            obj["partly_buried"] = buried
            obj["between_stones"] = in_crevice
            subcols[gid].objects.link(obj)
            placed_xy.append((chosen[0], chosen[1], ir))

        sync_area_guide(s, context)
        self.report({"INFO"}, f"Spawned {n_total} trash items ({crevice_placed} between stones) across Rejiche Beach")
        return {"FINISHED"}


# =============================================================================
# 3D VIEWPORT N-PANEL UI
# =============================================================================
class REJICHE_PT_ControlPanel(bpy.types.Panel):
    bl_label = "Rejiche Beach Thermal & Litter Sim"
    bl_idname = "REJICHE_PT_control_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Rejiche Sim"

    def draw(self, context):
        layout = self.layout
        s = context.scene.rejiche_sim

        # 1. Sensor Mode 1-Click Switcher
        box = layout.box()
        box.label(text="Sensor Mode (View Layer)", icon="CAMERA_DATA")
        row = box.row(align=True)
        op = row.operator("rejiche.set_sensor_mode", text="RGB")
        op.vl_name = "01_RGB_Environment"
        op = row.operator("rejiche.set_sensor_mode", text="Ironbow IR")
        op.vl_name = "03_Thermal_IR_Ironbow"
        row2 = box.row(align=True)
        op = row2.operator("rejiche.set_sensor_mode", text="White-Hot")
        op.vl_name = "02_Thermal_IR_WhiteHot"
        op = row2.operator("rejiche.set_sensor_mode", text="TUN-MED Mask")
        op.vl_name = "04_Semantic_Mask_TUNMED"

        # 2. Live Solar-Thermal Physics
        box = layout.box()
        box.label(text="Solar & Thermal Physics (Live)", icon="LIGHT_SUN")
        box.prop(s, "sun_irradiance", slider=True)
        row = box.row(align=True)
        row.prop(s, "sun_elevation", text="Elev")
        row.prop(s, "sun_azimuth", text="Azim")
        row = box.row(align=True)
        row.prop(s, "ambient_air_c", text="Air C")
        row.prop(s, "sky_temp_c", text="Sky C")
        box.prop(s, "wind_cooling", slider=True)
        row_p = box.row(align=True)
        for label, key in [("Noon", "NOON"), ("Morn", "MORNING"), ("Cloud", "OVERCAST"), ("Night", "NIGHT")]:
            op = row_p.operator("rejiche.solar_preset", text=label)
            op.preset = key

        # 3. Beach Area Selection
        box = layout.box()
        box.label(text="Beach Selection Area (m)", icon="MESH_GRID")
        row = box.row(align=True)
        row.prop(s, "area_x_min")
        row.prop(s, "area_x_max")
        row = box.row(align=True)
        row.prop(s, "area_y_min")
        row.prop(s, "area_y_max")
        area_m2 = max(1.0, (s.area_x_max - s.area_x_min) * (s.area_y_max - s.area_y_min))
        row = box.row()
        row.prop(s, "show_area_guide")
        row.label(text=f"{area_m2:.0f} m²")

        # 4. Spatial Density & Distribution
        box = layout.box()
        box.label(text="Spatial Density & Stone Crevices", icon="POINTCLOUD_DATA")
        box.prop(s, "dist_mode", text="")
        if s.dist_mode == "HOTSPOTS":
            row = box.row(align=True)
            row.prop(s, "num_hotspots")
            row.prop(s, "cluster_strength", slider=True)
        box.prop(s, "between_stones_ratio", slider=True)
        row = box.row(align=True)
        row.prop(s, "buried_ratio", slider=True)
        row.prop(s, "seed")

        # 5. Per-Class Item Counts (7 TUN-MED Classes)
        box = layout.box()
        total = (
            s.count_cardboard + s.count_fabrics + s.count_glass + s.count_metal
            + s.count_other + s.count_plastic + s.count_wood
        )
        dens = (total / area_m2) * 100.0
        box.label(text=f"Litter Counts: {total} items ({dens:.1f}/100m²)", icon="OUTLINER_OB_GROUP_INSTANCE")
        col = box.column(align=True)
        col.prop(s, "count_cardboard")
        col.prop(s, "count_fabrics")
        col.prop(s, "count_glass")
        col.prop(s, "count_metal")
        col.prop(s, "count_other")
        col.prop(s, "count_plastic")
        col.prop(s, "count_wood")

        row_cp = box.row(align=True)
        for lbl, key in [("TUN-MED", "TUNMED"), ("Equal", "EQUAL"), ("Dense", "DENSE"), ("Sparse", "SPARSE")]:
            op = row_cp.operator("rejiche.class_preset", text=lbl)
            op.preset = key

        row_go = layout.row()
        row_go.scale_y = 1.45
        row_go.operator("rejiche.regenerate_litter", icon="FILE_REFRESH")


CLASSES = (
    RejicheSimSettings,
    REJICHE_OT_SetSensorMode,
    REJICHE_OT_SolarPreset,
    REJICHE_OT_ClassPreset,
    REJICHE_OT_RegenerateLitter,
    REJICHE_PT_ControlPanel,
)


def register():
    for cls in CLASSES:
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
        bpy.utils.register_class(cls)
    bpy.types.Scene.rejiche_sim = bpy.props.PointerProperty(type=RejicheSimSettings)


def unregister():
    if hasattr(bpy.types.Scene, "rejiche_sim"):
        del bpy.types.Scene.rejiche_sim
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass


if __name__ == "__main__":
    register()
