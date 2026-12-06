"""
Rejiche Beach (Mahdia, Tunisia) Physics-Based Thermal & Multi-Sensor World (Blender 5.3+)
=========================================================================================
Recreates Plage de Rejiche, Mahdia Governorate, Tunisia (35.4670 N, 11.0490 E — official
study site of TUN-MED-MAR-UAV-LITTER) as a pure environment (no drone rig, no flight path)
with photorealistic Mediterranean PBR materials AND real solar-radiative + LWIR (8-14 um)
material thermal physics.

Key Features:
  1. Rejiche Coastal Environment:
     - Wide pale-golden & luminous white fine sandy beach with gentle bathymetry
     - Crystal-clear shallow turquoise-to-cobalt Mediterranean sea & shore foam
     - Posidonia oceanica seagrass banquettes / wrack mats along the shoreline
     - Scattered coastal limestone outcrops, low rolling sand dunes, coastal shrubs,
       date palms, and distant low whitewashed Mahdia coastal villas
     - Seamless horizon terrain (+-750 m beach / +-900 m sea)
  2. Real Material Solar-Radiative + LWIR Thermal Engine:
     - Shared 'Thermal_Environment_Params' node group (Sun Irradiance W/m2, Ambient Air C,
       Sky Radiometric Temp C, Wind Cooling, 3D Sun Vector) updating all materials live!
     - Shared 'Thermal_IR_Radiometry' node group modeling per-material:
         * Shortwave solar absorptance (alpha_s)
         * Thermal impedance / heat capacity (R_th)
         * Surface sun-angle incidence N.L_sun (with wind ripples & mesh normals)
         * Evaporative cooling (sea, wet swash sand, wet Posidonia, vegetation)
         * Ambient Occlusion crevice & underside cooling
         * LWIR emissivity (epsilon) + grazing-angle Fresnel sky reflection (4 C sky)
     - Calibrated YOSEEN Ironbow palette (deep electric royal blue -> indigo -> violet ->
       magenta -> crimson -> fiery orange -> golden yellow -> luminous yellow-white)
  3. All 29 High-Detail Real-World-Scale Trash Models (1 BU = 1 m):
     - Covers all 7 global classes (0-6) and all 19 sub-classes (1-19) of TUN-MED-MAR-UAV-LITTER
     - Multi-part PBR + per-part thermal shaders (e.g. cold bare aluminum rim vs painted can)
     - Natural thrown random rotations (0-360 yaw, organic tilt/roll, ~16% partly buried),
       strictly grounded on sand via analytical beach_height(x, y) & beach_normal(x, y)
  4. Variable-Density Distribution & Interactive Controls:
     - Default Natural Hotspots distribution (varying densities across coastal zones)
     - Supports selectable beach area, per-class counts, total count, and distribution mode
     - Embeds interactive 'Rejiche Sim' 3D Viewport N-panel script inside the .blend file
  5. 4 One-Click View Layers + Linear AOVs:
     - 01_RGB_Environment, 02_Thermal_IR_WhiteHot, 03_Thermal_IR_Ironbow, 04_Semantic_Mask_TUNMED
"""

import json
import math
import os
import random
import bpy
import bmesh
from mathutils import Euler, Vector

# =============================================================================
# CONFIGURATION & CONSTANTS
# =============================================================================
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(OUTPUT_DIR, "rejiche_beach_sim.blend")
META_PATH = os.path.join(OUTPUT_DIR, "rejiche_metadata.json")
PANEL_SCRIPT_PATH = os.path.join(OUTPUT_DIR, "rejiche_controls_panel.py")
LOG_PATH = os.path.join(OUTPUT_DIR, "_build_log.txt")

SEED = 2026
rng = random.Random(SEED)

# Physical Thermal & Solar Environment Defaults (Midday Summer Sun at Rejiche, Mahdia 35.47 N)
DEFAULT_SUN_IRRADIANCE = 900.0   # W/m^2 direct + diffuse Mediterranean noon sun
DEFAULT_AMBIENT_AIR_C = 30.0     # deg C coastal air temp
DEFAULT_SKY_TEMP_C = 4.0         # deg C clear Mediterranean sky LWIR apparent temp
DEFAULT_WIND_COOLING = 0.20      # 0..1 convective breeze cooling factor
DEFAULT_SUN_ELEV_DEG = 46.0      # Sun elevation above horizon (degrees)
DEFAULT_SUN_AZIM_DEG = 212.0     # Sun azimuth (degrees)

# LWIR Apparent Temperature Display Window (8-14 um -> YOSEEN Ironbow)
TEMP_MIN_C = 14.0
TEMP_MAX_C = 58.0

# TUN-MED-MAR-UAV-LITTER Global Classes (0..6) + Environment Background (7..10)
GLOBAL_CLASSES = {
    0: ("Cardboard",    (0.95, 0.48, 0.04)),  # Orange
    1: ("Fabrics",      (0.92, 0.12, 0.62)),  # Magenta-Pink
    2: ("Glass",        (0.10, 0.88, 0.28)),  # Bright Green
    3: ("Metal",        (0.95, 0.10, 0.10)),  # Crimson Red
    4: ("Other",        (0.58, 0.15, 0.95)),  # Purple
    5: ("Plastic",      (0.02, 0.68, 1.00)),  # Cyan-Blue
    6: ("Wood",         (0.92, 0.82, 0.05)),  # Yellow
    # Environment background
    7: ("Ocean",        (0.01, 0.03, 0.12)),
    8: ("Sand",         (0.14, 0.12, 0.08)),
    9: ("Natural_BG",   (0.04, 0.18, 0.05)),  # Posidonia, rocks, dunes, scrub, palms
    10: ("Architecture",(0.24, 0.24, 0.28)),  # Distant Rejiche coastal villas
}

# Default Initial Distribution: 240 items across full selected area (stone crevices + open rock-free sand)
DEFAULT_CLASS_COUNTS = {
    0: 28,  # Cardboard
    1: 24,  # Fabrics
    2: 26,  # Glass
    3: 30,  # Metal
    4: 24,  # Other (ropes & rubber)
    5: 84,  # Plastic (all 6 sub-classes)
    6: 24,  # Wood
}

DEFAULT_AREA = {
    "x_min": -48.0,
    "x_max": 48.0,
    "y_min": 2.2,    # meters inland from local shoreline_offset(x)
    "y_max": 33.0,   # up to the toe of the backshore dunes
}


def srgb_hex_to_linear(hex_str):
    """Convert sRGB #RRGGBB hex string to Blender linear RGBA tuple."""
    h = hex_str.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0

    def to_lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (to_lin(r), to_lin(g), to_lin(b), 1.0)


def sun_dir_from_deg(elev_deg, azim_deg):
    el = math.radians(elev_deg)
    az = math.radians(azim_deg)
    return Vector((
        math.cos(el) * math.sin(az),
        math.cos(el) * math.cos(az),
        math.sin(el),
    )).normalized()


# =============================================================================
# REJICHE BEACH (MAHDIA) COASTAL TOPOGRAPHY (Analytical Heightfield)
# =============================================================================
def shoreline_offset(x: float) -> float:
    """Gentle natural Rejiche-Mahdia coastline curve along X (bounded smoothly)."""
    coast_curve = 4.2 * math.tanh((x / 125.0) ** 2) - 1.4
    organic = (
        0.95 * math.sin(x * 0.042 + 0.8)
        + 0.45 * math.cos(x * 0.105 - 0.5)
        + 0.18 * math.sin(x * 0.23 + 1.1)
    )
    return coast_curve + organic


def beach_height(x: float, y: float) -> float:
    """
    Plage de Rejiche (Mahdia) beach profile Z(x, y) in meters:
      y_rel < 0        : Very gentle shallow Mediterranean sandy seabed (classic Mahdia shelf)
      0 <= y_rel < 4.5 : Smooth glossy wet intertidal swash zone
      4.5 <= y_rel < 35: Wide fine pale-golden/white sandy beach (gentle 3% slope)
      y_rel >= 35      : Low natural rolling coastal sand dunes & Sahel coastal terrace
    """
    y_rel = y - shoreline_offset(x)
    if y_rel < 0.0:
        base_z = 0.048 * y_rel - 0.00055 * (y_rel ** 2)
    elif y_rel < 35.0:
        t = y_rel / 35.0
        base_z = 1.65 * (t ** 0.94) + 0.14 * math.sin(t * math.pi)
    else:
        # Low natural Mediterranean sand dunes rising smoothly to +4.2..+6.5 m
        d = y_rel - 35.0
        dune_rise = 2.6 * (1.0 - math.exp(-d / 18.0)) + 2.8 * (1.0 - math.exp(-d / 95.0))
        dune_undul = (
            0.58 * math.sin(x * 0.055 + y * 0.065)
            + 0.34 * math.cos(x * 0.11 - y * 0.09)
        ) * min(1.0, d / 10.0) * math.exp(-d / 160.0)
        base_z = 1.65 + dune_rise + dune_undul

    # Subtle natural wind-blown micro-undulations on dry beach sand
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


def ocean_height(x: float, y: float) -> float:
    """Gentle crystalline Mahdia Mediterranean sea swell & fine surface ripples."""
    y_rel = y - shoreline_offset(x)
    depth_fac = max(0.10, min(1.0, -y_rel / 16.0))
    swell1 = 0.11 * math.sin(y_rel * 0.52 + 0.28 * math.sin(x * 0.09))
    swell2 = 0.05 * math.cos(y_rel * 1.18 - x * 0.16)
    chop = 0.022 * math.sin(x * 0.80 + y_rel * 1.75) + 0.015 * math.cos(x * 1.35 - y_rel * 1.50)
    return 0.075 + (swell1 + swell2 + chop) * depth_fac


def make_nonuniform_axis(core_min, core_max, core_steps, outer_min, outer_max, outer_steps_each):
    left = [
        core_min - (core_min - outer_min) * ((i / outer_steps_each) ** 2.1)
        for i in range(outer_steps_each, 0, -1)
    ]
    core = [
        core_min + (core_max - core_min) * (i / core_steps)
        for i in range(core_steps + 1)
    ]
    right = [
        core_max + (outer_max - core_max) * ((i / outer_steps_each) ** 2.1)
        for i in range(1, outer_steps_each + 1)
    ]
    return left + core + right


# =============================================================================
# SHADER NODE HELPERS (Blender 5.3 Safe)
# =============================================================================
def get_mix_sockets(mix_node):
    dt = mix_node.data_type
    sock_type = {"FLOAT": "VALUE", "RGBA": "RGBA", "VECTOR": "VECTOR"}[dt]
    fac = next(s for s in mix_node.inputs if s.name == "Factor" and s.type == "VALUE")
    in_a = next(s for s in mix_node.inputs if s.name == "A" and s.type == sock_type)
    in_b = next(s for s in mix_node.inputs if s.name == "B" and s.type == sock_type)
    out = next(s for s in mix_node.outputs if s.name == "Result" and s.type == sock_type)
    return fac, in_a, in_b, out


def add_math(nt, op, a=None, b=None, clamp=False, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    n.location = loc
    if a is not None:
        if isinstance(a, (int, float)):
            n.inputs[0].default_value = float(a)
        else:
            nt.links.new(a, n.inputs[0])
    if b is not None:
        if isinstance(b, (int, float)):
            n.inputs[1].default_value = float(b)
        else:
            nt.links.new(b, n.inputs[1])
    return n


def add_mix_rgba(nt, fac, col_a, col_b, blend_type="MIX", clamp=True, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend_type
    n.clamp_factor = clamp
    n.clamp_result = clamp
    n.location = loc
    s_fac, s_a, s_b, s_out = get_mix_sockets(n)
    if isinstance(fac, (int, float)):
        s_fac.default_value = float(fac)
    else:
        nt.links.new(fac, s_fac)
    if isinstance(col_a, (tuple, list)):
        s_a.default_value = tuple(col_a) if len(col_a) == 4 else (*col_a, 1.0)
    else:
        nt.links.new(col_a, s_a)
    if isinstance(col_b, (tuple, list)):
        s_b.default_value = tuple(col_b) if len(col_b) == 4 else (*col_b, 1.0)
    else:
        nt.links.new(col_b, s_b)
    return n, s_out


def add_mix_float(nt, fac, a, b, clamp=True, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "FLOAT"
    n.clamp_factor = clamp
    n.location = loc
    s_fac, s_a, s_b, s_out = get_mix_sockets(n)
    if isinstance(fac, (int, float)):
        s_fac.default_value = float(fac)
    else:
        nt.links.new(fac, s_fac)
    if isinstance(a, (int, float)):
        s_a.default_value = float(a)
    else:
        nt.links.new(a, s_a)
    if isinstance(b, (int, float)):
        s_b.default_value = float(b)
    else:
        nt.links.new(b, s_b)
    return n, s_out


# =============================================================================
# PHYSICS-BASED SOLAR-RADIATIVE + LWIR (8-14 um) THERMAL NODE GROUPS
# =============================================================================
def build_thermal_env_params_group():
    """
    Shared 'Thermal_Environment_Params' node group:
    Changing Sun Irradiance, Ambient Air Temp, Wind Cooling, Sky Temp, or Sun Direction
    here instantaneously updates the physical thermal equilibrium of EVERY material!
    """
    ng = bpy.data.node_groups.new("Thermal_Environment_Params", "ShaderNodeTree")
    for name, stype in [
        ("Sun Irradiance Norm", "NodeSocketFloat"),
        ("Ambient Air C", "NodeSocketFloat"),
        ("Sky Temp C", "NodeSocketFloat"),
        ("Wind Cooling", "NodeSocketFloat"),
        ("Sun Dir", "NodeSocketVector"),
    ]:
        ng.interface.new_socket(name=name, in_out="OUTPUT", socket_type=stype)

    g_out = ng.nodes.new("NodeGroupOutput")
    g_out.location = (420, 0)

    def make_val(node_name, val, loc):
        v = ng.nodes.new("ShaderNodeValue")
        v.name = node_name
        v.label = node_name
        v.outputs[0].default_value = float(val)
        v.location = loc
        return v

    v_irr = make_val("Sun_Irradiance_Wm2", DEFAULT_SUN_IRRADIANCE, (-320, 260))
    irr_norm = add_math(ng, "DIVIDE", v_irr.outputs[0], 900.0, loc=(-80, 260))
    ng.links.new(irr_norm.outputs["Value"], g_out.inputs["Sun Irradiance Norm"])

    v_air = make_val("Ambient_Air_C", DEFAULT_AMBIENT_AIR_C, (-320, 120))
    ng.links.new(v_air.outputs[0], g_out.inputs["Ambient Air C"])

    v_sky = make_val("Sky_Temp_C", DEFAULT_SKY_TEMP_C, (-320, 0))
    ng.links.new(v_sky.outputs[0], g_out.inputs["Sky Temp C"])

    v_wind = make_val("Wind_Cooling", DEFAULT_WIND_COOLING, (-320, -120))
    ng.links.new(v_wind.outputs[0], g_out.inputs["Wind Cooling"])

    sdir = sun_dir_from_deg(DEFAULT_SUN_ELEV_DEG, DEFAULT_SUN_AZIM_DEG)
    v_sx = make_val("Sun_Dir_X", sdir.x, (-320, -240))
    v_sy = make_val("Sun_Dir_Y", sdir.y, (-320, -340))
    v_sz = make_val("Sun_Dir_Z", sdir.z, (-320, -440))

    comb = ng.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-80, -320)
    ng.links.new(v_sx.outputs[0], comb.inputs["X"])
    ng.links.new(v_sy.outputs[0], comb.inputs["Y"])
    ng.links.new(v_sz.outputs[0], comb.inputs["Z"])
    ng.links.new(comb.outputs["Vector"], g_out.inputs["Sun Dir"])
    return ng


def build_thermal_radiometry_group():
    """
    Shared 'Thermal_IR_Radiometry' node group implementing real solar-wave + LWIR physics:
      T_surf = T_air + dT_evap
               + alpha_s * R_th * I_norm * (0.22 + 0.88 * max(N.L_sun, 0)) * (1 - 0.35 * Wind)
               - 4.2 * (1 - AO) + micro_noise
      eps_eff = max(0.04, emissivity * (1 - 0.24 * Facing^3))
      T_app   = eps_eff * T_surf + (1 - eps_eff) * T_sky
      Mapped through the exact YOSEEN Infrared Ironbow palette (deep electric royal blue ->
      indigo -> violet -> magenta -> crimson -> fiery orange -> golden yellow -> yellow-white).
    """
    ng = bpy.data.node_groups.new("Thermal_IR_Radiometry", "ShaderNodeTree")

    def add_in(name, stype, default=None, min_v=None, max_v=None):
        s = ng.interface.new_socket(name=name, in_out="INPUT", socket_type=stype)
        if default is not None:
            s.default_value = default
        if min_v is not None:
            s.min_value = min_v
        if max_v is not None:
            s.max_value = max_v
        return s

    def add_out(name, stype):
        return ng.interface.new_socket(name=name, in_out="OUTPUT", socket_type=stype)

    add_in("Solar Absorptance", "NodeSocketFloat", 0.55, 0.02, 1.0)
    add_in("Thermal Impedance", "NodeSocketFloat", 24.0, 0.0, 60.0)
    add_in("Evaporative Offset C", "NodeSocketFloat", 0.0, -20.0, 10.0)
    add_in("Temp Variation C", "NodeSocketFloat", 1.8, 0.0, 12.0)
    add_in("Noise Scale", "NodeSocketFloat", 2.5, 0.01, 200.0)
    add_in("Emissivity", "NodeSocketFloat", 0.91, 0.04, 1.0)
    add_in("Normal Override", "NodeSocketVector", (0.0, 0.0, 0.0))

    add_out("Temp Norm", "NodeSocketFloat")
    add_out("Ironbow Color", "NodeSocketColor")
    add_out("Apparent Temp C", "NodeSocketFloat")
    add_out("Physical Temp C", "NodeSocketFloat")
    add_out("Effective Emissivity", "NodeSocketFloat")

    g_in = ng.nodes.new("NodeGroupInput")
    g_in.location = (-1600, 0)
    g_out = ng.nodes.new("NodeGroupOutput")
    g_out.location = (1320, 0)

    env = ng.nodes.new("ShaderNodeGroup")
    env.node_tree = bpy.data.node_groups["Thermal_Environment_Params"]
    env.location = (-1600, -340)

    geom = ng.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1600, 420)

    # Normal selection (bumped override if non-zero, else geometry normal)
    vlen = ng.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    vlen.location = (-1380, 260)
    ng.links.new(g_in.outputs["Normal Override"], vlen.inputs[0])
    has_ov = add_math(ng, "GREATER_THAN", vlen.outputs["Value"], 0.01, loc=(-1220, 260))

    mix_n = ng.nodes.new("ShaderNodeMix")
    mix_n.data_type = "VECTOR"
    mix_n.location = (-1040, 360)
    s_fac, s_a, s_b, s_norm_out = get_mix_sockets(mix_n)
    ng.links.new(has_ov.outputs["Value"], s_fac)
    ng.links.new(geom.outputs["Normal"], s_a)
    ng.links.new(g_in.outputs["Normal Override"], s_b)

    # Solar incidence: max(dot(N, L_sun), 0)
    dot_sun = ng.nodes.new("ShaderNodeVectorMath")
    dot_sun.operation = "DOT_PRODUCT"
    dot_sun.location = (-840, 440)
    ng.links.new(s_norm_out, dot_sun.inputs[0])
    ng.links.new(env.outputs["Sun Dir"], dot_sun.inputs[1])

    cos_inc = add_math(ng, "MAXIMUM", dot_sun.outputs["Value"], 0.0, loc=(-660, 440))
    direct_term = add_math(ng, "MULTIPLY", cos_inc.outputs["Value"], 0.88, loc=(-500, 440))
    total_inc = add_math(ng, "ADD", direct_term.outputs["Value"], 0.22, loc=(-340, 440))

    # Wind convective cooling factor: (1 - 0.35 * wind)
    wind_mul = add_math(ng, "MULTIPLY", env.outputs["Wind Cooling"], 0.35, clamp=True, loc=(-660, 260))
    wind_fac = add_math(ng, "SUBTRACT", 1.0, wind_mul.outputs["Value"], clamp=True, loc=(-500, 260))

    # Solar flux factor = I_norm * total_inc * wind_fac
    flux_1 = add_math(ng, "MULTIPLY", env.outputs["Sun Irradiance Norm"], total_inc.outputs["Value"], loc=(-160, 400))
    flux_eff = add_math(ng, "MULTIPLY", flux_1.outputs["Value"], wind_fac.outputs["Value"], loc=(0, 360))

    # Material solar heating = alpha_s * R_th * flux_eff
    mat_gain = add_math(ng, "MULTIPLY", g_in.outputs["Solar Absorptance"], g_in.outputs["Thermal Impedance"], loc=(-160, 200))
    solar_heat_c = add_math(ng, "MULTIPLY", mat_gain.outputs["Value"], flux_eff.outputs["Value"], loc=(180, 300))

    # Ambient Occlusion crevice & underside cooling (-4.2 C in deep contact shadows)
    ao = ng.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.55
    ao.location = (-660, 40)
    ao_inv = add_math(ng, "SUBTRACT", 1.0, ao.outputs["AO"], clamp=True, loc=(-460, 40))
    ao_cool = add_math(ng, "MULTIPLY", ao_inv.outputs["Value"], -4.2, loc=(-280, 40))

    # Micro-scale surface thermal heterogeneity
    noise = ng.nodes.new("ShaderNodeTexNoise")
    noise.location = (-660, -160)
    noise.inputs["Detail"].default_value = 5.5
    noise.inputs["Roughness"].default_value = 0.60
    ng.links.new(geom.outputs["Position"], noise.inputs["Vector"])
    ng.links.new(g_in.outputs["Noise Scale"], noise.inputs["Scale"])
    n_center = add_math(ng, "SUBTRACT", noise.outputs["Fac"], 0.5, loc=(-460, -160))
    n_amp = add_math(ng, "MULTIPLY", n_center.outputs["Value"], 2.0, loc=(-280, -160))
    n_delta = add_math(ng, "MULTIPLY", n_amp.outputs["Value"], g_in.outputs["Temp Variation C"], loc=(-100, -160))

    # Physical surface temperature T_surf
    t_base = add_math(ng, "ADD", env.outputs["Ambient Air C"], g_in.outputs["Evaporative Offset C"], loc=(180, 120))
    t_1 = add_math(ng, "ADD", t_base.outputs["Value"], solar_heat_c.outputs["Value"], loc=(340, 220))
    t_2 = add_math(ng, "ADD", t_1.outputs["Value"], ao_cool.outputs["Value"], loc=(480, 180))
    t_surf = add_math(ng, "ADD", t_2.outputs["Value"], n_delta.outputs["Value"], loc=(620, 140))

    # Grazing-angle Fresnel emissivity drop
    lw = ng.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    lw.location = (-660, -400)
    fres_pow = add_math(ng, "POWER", lw.outputs["Facing"], 3.0, clamp=True, loc=(-460, -400))
    fres_drop = add_math(ng, "MULTIPLY", fres_pow.outputs["Value"], 0.24, loc=(-280, -400))
    one_m_drop = add_math(ng, "SUBTRACT", 1.0, fres_drop.outputs["Value"], clamp=True, loc=(-100, -400))
    eps_eff = add_math(ng, "MULTIPLY", g_in.outputs["Emissivity"], one_m_drop.outputs["Value"], clamp=True, loc=(120, -400))
    eps_safe = add_math(ng, "MAXIMUM", eps_eff.outputs["Value"], 0.04, loc=(300, -400))

    # Apparent LWIR radiometric temperature: T_app = eps_eff * T_surf + (1 - eps_eff) * T_sky
    _, t_app = add_mix_float(
        ng, eps_safe.outputs["Value"],
        env.outputs["Sky Temp C"], t_surf.outputs["Value"],
        clamp=True, loc=(760, 40),
    )

    t_shift = add_math(ng, "SUBTRACT", t_app, TEMP_MIN_C, loc=(920, 100))
    t_norm = add_math(ng, "DIVIDE", t_shift.outputs["Value"], (TEMP_MAX_C - TEMP_MIN_C), clamp=True, loc=(1060, 100))

    # Exact YOSEEN Infrared Ironbow Palette (sRGB reference -> accurate linear RGB stops)
    ramp = ng.nodes.new("ShaderNodeValToRGB")
    ramp.location = (1020, -160)
    cr = ramp.color_ramp
    cr.interpolation = "LINEAR"
    yoseen_stops = [
        (0.00, srgb_hex_to_linear("#07005c")),  # Coldest: Deep electric royal blue (bare metal / cold sea)
        (0.18, srgb_hex_to_linear("#19009e")),  # Rich electric royal blue (Mediterranean sea)
        (0.34, srgb_hex_to_linear("#5600a8")),  # Deep violet-indigo (wet sand, glass, Posidonia)
        (0.48, srgb_hex_to_linear("#a8008c")),  # Vivid magenta-purple (cardboard, wood, sand shade)
        (0.62, srgb_hex_to_linear("#e01e40")),  # Fiery crimson-red (sunlit dry sand crests)
        (0.76, srgb_hex_to_linear("#ff6c00")),  # Vibrant orange (PET bottles, crates, ropes, fabrics)
        (0.89, srgb_hex_to_linear("#ffd400")),  # Blazing golden yellow (dark fabrics, rubber)
        (0.96, srgb_hex_to_linear("#fff69e")),  # Luminous yellow-white (sun-baked black plastic bags)
        (1.00, srgb_hex_to_linear("#ffffff")),  # Peak white-hot
    ]
    cr.elements[0].position = yoseen_stops[0][0]
    cr.elements[0].color = yoseen_stops[0][1]
    cr.elements[1].position = yoseen_stops[-1][0]
    cr.elements[1].color = yoseen_stops[-1][1]
    for pos, col in yoseen_stops[1:-1]:
        el = cr.elements.new(pos)
        el.color = col

    ng.links.new(t_norm.outputs["Value"], ramp.inputs["Fac"])
    ng.links.new(t_norm.outputs["Value"], g_out.inputs["Temp Norm"])
    ng.links.new(ramp.outputs["Color"], g_out.inputs["Ironbow Color"])
    ng.links.new(t_app, g_out.inputs["Apparent Temp C"])
    ng.links.new(t_surf.outputs["Value"], g_out.inputs["Physical Temp C"])
    ng.links.new(eps_safe.outputs["Value"], g_out.inputs["Effective Emissivity"])
    return ng


def build_dual_sensor_output_group():
    """Shared 'Dual_Sensor_Output' node group: AOVs + 1-click View Layer sensor switching."""
    ng = bpy.data.node_groups.new("Dual_Sensor_Output", "ShaderNodeTree")

    ng.interface.new_socket(name="RGB Shader", in_out="INPUT", socket_type="NodeSocketShader")
    s_tn = ng.interface.new_socket(name="Temp Norm", in_out="INPUT", socket_type="NodeSocketFloat")
    s_tn.default_value = 0.5
    s_ib = ng.interface.new_socket(name="Ironbow Color", in_out="INPUT", socket_type="NodeSocketColor")
    s_ib.default_value = (0.5, 0.2, 0.1, 1.0)
    s_em = ng.interface.new_socket(name="Emissivity", in_out="INPUT", socket_type="NodeSocketFloat")
    s_em.default_value = 0.9
    s_sm = ng.interface.new_socket(name="Semantic Color", in_out="INPUT", socket_type="NodeSocketColor")
    s_sm.default_value = (0.0, 0.0, 0.0, 1.0)
    ng.interface.new_socket(name="Surface", in_out="OUTPUT", socket_type="NodeSocketShader")

    g_in = ng.nodes.new("NodeGroupInput")
    g_in.location = (-900, 0)
    g_out = ng.nodes.new("NodeGroupOutput")
    g_out.location = (900, 0)

    for aov_name, in_sock, out_sock, x_loc in [
        ("Thermal_Temp_Norm", "Temp Norm", "Value", -400),
        ("Thermal_Ironbow",   "Ironbow Color", "Color", -200),
        ("Emissivity",        "Emissivity", "Value", 0),
        ("Semantic_Mask",     "Semantic Color", "Color", 200),
    ]:
        aov = ng.nodes.new("ShaderNodeOutputAOV")
        aov.aov_name = aov_name
        aov.location = (x_loc, -340)
        ng.links.new(g_in.outputs[in_sock], aov.inputs[out_sock])

    attr = ng.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "VIEW_LAYER"
    attr.attribute_name = "sensor_mode"
    attr.location = (-900, 360)

    comb_wh = ng.nodes.new("ShaderNodeCombineColor")
    comb_wh.location = (-520, 120)
    for ch in ("Red", "Green", "Blue"):
        ng.links.new(g_in.outputs["Temp Norm"], comb_wh.inputs[ch])

    em_wh = ng.nodes.new("ShaderNodeEmission")
    em_wh.location = (-320, 120)
    ng.links.new(comb_wh.outputs["Color"], em_wh.inputs["Color"])

    em_ib = ng.nodes.new("ShaderNodeEmission")
    em_ib.location = (-320, -20)
    ng.links.new(g_in.outputs["Ironbow Color"], em_ib.inputs["Color"])

    em_sm = ng.nodes.new("ShaderNodeEmission")
    em_sm.location = (-320, -160)
    ng.links.new(g_in.outputs["Semantic Color"], em_sm.inputs["Color"])

    gt_1 = add_math(ng, "GREATER_THAN", attr.outputs["Fac"], 0.5, loc=(-200, 420))
    gt_2 = add_math(ng, "GREATER_THAN", attr.outputs["Fac"], 1.5, loc=(80, 420))
    gt_3 = add_math(ng, "GREATER_THAN", attr.outputs["Fac"], 2.5, loc=(360, 420))

    m1 = ng.nodes.new("ShaderNodeMixShader")
    m1.location = (20, 160)
    ng.links.new(gt_1.outputs["Value"], m1.inputs["Fac"])
    ng.links.new(g_in.outputs["RGB Shader"], m1.inputs[1])
    ng.links.new(em_wh.outputs["Emission"], m1.inputs[2])

    m2 = ng.nodes.new("ShaderNodeMixShader")
    m2.location = (300, 120)
    ng.links.new(gt_2.outputs["Value"], m2.inputs["Fac"])
    ng.links.new(m1.outputs["Shader"], m2.inputs[1])
    ng.links.new(em_ib.outputs["Emission"], m2.inputs[2])

    m3 = ng.nodes.new("ShaderNodeMixShader")
    m3.location = (580, 80)
    ng.links.new(gt_3.outputs["Value"], m3.inputs["Fac"])
    ng.links.new(m2.outputs["Shader"], m3.inputs[1])
    ng.links.new(em_sm.outputs["Emission"], m3.inputs[2])

    ng.links.new(m3.outputs["Shader"], g_out.inputs["Surface"])
    return ng


def wire_dual_sensor(
    mat, bsdf, alpha_s, r_th, evap_c, temp_var, noise_scale, emissivity, class_id,
    normal_socket=None,
):
    nt = mat.node_tree
    out = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
    if out is None:
        out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (840, 0)

    therm = nt.nodes.new("ShaderNodeGroup")
    therm.node_tree = bpy.data.node_groups["Thermal_IR_Radiometry"]
    therm.location = (180, -340)

    def set_or_link(sock_name, val):
        if isinstance(val, (int, float)):
            therm.inputs[sock_name].default_value = float(val)
        else:
            nt.links.new(val, therm.inputs[sock_name])

    set_or_link("Solar Absorptance", alpha_s)
    set_or_link("Thermal Impedance", r_th)
    set_or_link("Evaporative Offset C", evap_c)
    therm.inputs["Temp Variation C"].default_value = float(temp_var)
    therm.inputs["Noise Scale"].default_value = float(noise_scale)
    set_or_link("Emissivity", emissivity)
    if normal_socket is not None:
        nt.links.new(normal_socket, therm.inputs["Normal Override"])

    dual = nt.nodes.new("ShaderNodeGroup")
    dual.node_tree = bpy.data.node_groups["Dual_Sensor_Output"]
    dual.location = (520, 0)

    nt.links.new(bsdf.outputs["BSDF"], dual.inputs["RGB Shader"])
    nt.links.new(therm.outputs["Temp Norm"], dual.inputs["Temp Norm"])
    nt.links.new(therm.outputs["Ironbow Color"], dual.inputs["Ironbow Color"])
    nt.links.new(therm.outputs["Effective Emissivity"], dual.inputs["Emissivity"])
    sem_col = GLOBAL_CLASSES[class_id][1]
    dual.inputs["Semantic Color"].default_value = (*sem_col, 1.0)
    nt.links.new(dual.outputs["Surface"], out.inputs["Surface"])

    mat["global_class_id"] = class_id
    mat["global_class"] = GLOBAL_CLASSES[class_id][0]
    if isinstance(alpha_s, (int, float)):
        mat["solar_absorptance"] = float(alpha_s)
    if isinstance(r_th, (int, float)):
        mat["thermal_impedance"] = float(r_th)
    if isinstance(emissivity, (int, float)):
        mat["lwir_emissivity"] = float(emissivity)
    return therm, dual


# =============================================================================
# MATERIAL LIBRARY (Rejiche Environment + Real-Physics Per-Part Litter Shaders)
# =============================================================================
def create_materials():
    mats = {}

    # 1. REJICHE BEACH SAND (Luminous pale-golden + white Mahdia sand, wet evaporative swash, wind ripples)
    m = bpy.data.materials.new("Mat_Rejiche_Sand")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 120)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1450, 100)
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_xyz.location = (-1250, 260)
    nt.links.new(geom.outputs["Position"], sep_xyz.inputs["Vector"])

    shore_noise = nt.nodes.new("ShaderNodeTexNoise")
    shore_noise.location = (-1250, 40)
    shore_noise.inputs["Scale"].default_value = 0.18
    shore_noise.inputs["Detail"].default_value = 4.5
    nt.links.new(geom.outputs["Position"], shore_noise.inputs["Vector"])

    sn_shift = add_math(nt, "SUBTRACT", shore_noise.outputs["Fac"], 0.5, loc=(-1020, 40))
    sn_amp = add_math(nt, "MULTIPLY", sn_shift.outputs["Value"], 0.18, loc=(-860, 40))
    z_noisy = add_math(nt, "ADD", sep_xyz.outputs["Z"], sn_amp.outputs["Value"], loc=(-700, 180))

    dry_map = nt.nodes.new("ShaderNodeMapRange")
    dry_map.location = (-500, 180)
    dry_map.clamp = True
    dry_map.interpolation_type = "SMOOTHSTEP"
    dry_map.inputs["From Min"].default_value = 0.12
    dry_map.inputs["From Max"].default_value = 0.48
    nt.links.new(z_noisy.outputs["Value"], dry_map.inputs["Value"])
    dry_fac = dry_map.outputs["Result"]

    n_macro = nt.nodes.new("ShaderNodeTexNoise")
    n_macro.location = (-1000, 460)
    n_macro.inputs["Scale"].default_value = 0.09
    n_macro.inputs["Detail"].default_value = 5.0
    nt.links.new(geom.outputs["Position"], n_macro.inputs["Vector"])

    n_grain = nt.nodes.new("ShaderNodeTexNoise")
    n_grain.location = (-1000, -180)
    n_grain.inputs["Scale"].default_value = 64.0
    n_grain.inputs["Detail"].default_value = 9.0
    n_grain.inputs["Roughness"].default_value = 0.78
    nt.links.new(geom.outputs["Position"], n_grain.inputs["Vector"])

    wave_rip = nt.nodes.new("ShaderNodeTexWave")
    wave_rip.location = (-1000, -420)
    wave_rip.wave_type = "BANDS"
    wave_rip.bands_direction = "Y"
    wave_rip.wave_profile = "SIN"
    wave_rip.inputs["Scale"].default_value = 1.65
    wave_rip.inputs["Distortion"].default_value = 4.2
    wave_rip.inputs["Detail"].default_value = 3.5
    nt.links.new(geom.outputs["Position"], wave_rip.inputs["Vector"])

    # Signature Rejiche / Mahdia luminous fine pale-golden & white sand patches
    _, dry_patch = add_mix_rgba(
        nt, n_macro.outputs["Fac"],
        (0.55, 0.45, 0.29, 1.0), (0.76, 0.68, 0.52, 1.0),
        loc=(-620, 460),
    )
    _, dry_col = add_mix_rgba(
        nt, n_grain.outputs["Fac"],
        dry_patch, (0.46, 0.37, 0.23, 1.0),
        loc=(-340, 460),
    )
    _, wet_col = add_mix_rgba(
        nt, n_grain.outputs["Fac"],
        (0.16, 0.12, 0.07, 1.0), (0.26, 0.21, 0.13, 1.0),
        loc=(-340, 260),
    )
    _, sand_col = add_mix_rgba(nt, dry_fac, wet_col, dry_col, loc=(-60, 340))
    nt.links.new(sand_col, bsdf.inputs["Base Color"])

    _, sand_rough = add_mix_float(nt, dry_fac, 0.12, 0.88, loc=(-80, 140))
    nt.links.new(sand_rough, bsdf.inputs["Roughness"])

    wet_fac = add_math(nt, "SUBTRACT", 1.0, dry_fac, clamp=True, loc=(-240, 20))
    coat_w = add_math(nt, "MULTIPLY", wet_fac.outputs["Value"], 0.92, loc=(-60, 20))
    nt.links.new(coat_w.outputs["Value"], bsdf.inputs["Coat Weight"])
    bsdf.inputs["Coat Roughness"].default_value = 0.05

    rip_dry = add_math(nt, "MULTIPLY", wave_rip.outputs["Fac"], dry_fac, loc=(-560, -340))
    bump_rip = nt.nodes.new("ShaderNodeBump")
    bump_rip.location = (-320, -340)
    bump_rip.inputs["Strength"].default_value = 0.34
    bump_rip.inputs["Distance"].default_value = 0.045
    nt.links.new(rip_dry.outputs["Value"], bump_rip.inputs["Height"])

    bump_grain = nt.nodes.new("ShaderNodeBump")
    bump_grain.location = (-80, -340)
    bump_grain.inputs["Strength"].default_value = 0.22
    bump_grain.inputs["Distance"].default_value = 0.008
    nt.links.new(n_grain.outputs["Fac"], bump_grain.inputs["Height"])
    nt.links.new(bump_rip.outputs["Normal"], bump_grain.inputs["Normal"])
    nt.links.new(bump_grain.outputs["Normal"], bsdf.inputs["Normal"])

    # Physical thermal transition: Wet evaporative swash -> Hot dry wind-rippled Rejiche sand
    _, sand_alpha = add_mix_float(nt, dry_fac, 0.65, 0.50, loc=(-120, -520))
    _, sand_rth   = add_mix_float(nt, dry_fac, 7.0,  26.5, loc=(-120, -620))
    _, sand_evap  = add_mix_float(nt, dry_fac, -5.2,  0.0, loc=(-120, -720))
    _, sand_emiss = add_mix_float(nt, dry_fac, 0.95, 0.91, loc=(-120, -820))
    wire_dual_sensor(
        m, bsdf, sand_alpha, sand_rth, sand_evap, 2.2, 0.32, sand_emiss, class_id=8,
        normal_socket=bump_rip.outputs["Normal"],
    )
    mats["sand"] = m

    # 2. MEDITERRANEAN SEA (Crystal Mahdia turquoise shallows -> deep cobalt + lacy foam)
    m = bpy.data.materials.new("Mat_Rejiche_Sea")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 120)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    geom.location = (-1250, 100)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1040, 260)
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    shallow_map = nt.nodes.new("ShaderNodeMapRange")
    shallow_map.location = (-800, 280)
    shallow_map.clamp = True
    shallow_map.inputs["From Min"].default_value = -52.0
    shallow_map.inputs["From Max"].default_value = 2.0
    nt.links.new(sep.outputs["Y"], shallow_map.inputs["Value"])

    n_foam = nt.nodes.new("ShaderNodeTexNoise")
    n_foam.location = (-1000, -40)
    n_foam.inputs["Scale"].default_value = 1.35
    n_foam.inputs["Detail"].default_value = 8.0
    n_foam.inputs["Roughness"].default_value = 0.65
    nt.links.new(geom.outputs["Position"], n_foam.inputs["Vector"])

    foam_zone = nt.nodes.new("ShaderNodeMapRange")
    foam_zone.location = (-800, 80)
    foam_zone.clamp = True
    foam_zone.inputs["From Min"].default_value = -4.0
    foam_zone.inputs["From Max"].default_value = 2.2
    nt.links.new(sep.outputs["Y"], foam_zone.inputs["Value"])

    foam_prod = add_math(nt, "MULTIPLY", foam_zone.outputs["Result"], n_foam.outputs["Fac"], loc=(-580, 40))
    foam_ramp = nt.nodes.new("ShaderNodeMapRange")
    foam_ramp.location = (-380, 40)
    foam_ramp.clamp = True
    foam_ramp.interpolation_type = "SMOOTHSTEP"
    foam_ramp.inputs["From Min"].default_value = 0.30
    foam_ramp.inputs["From Max"].default_value = 0.58
    nt.links.new(foam_prod.outputs["Value"], foam_ramp.inputs["Value"])
    foam_fac = foam_ramp.outputs["Result"]

    _, water_col = add_mix_rgba(
        nt, shallow_map.outputs["Result"],
        (0.004, 0.055, 0.165, 1.0),  # Deep Mahdia Mediterranean azure
        (0.025, 0.340, 0.360, 1.0),  # Crystal clear turquoise Rejiche shallows
        loc=(-440, 260),
    )
    _, ocean_col = add_mix_rgba(nt, foam_fac, water_col, (0.88, 0.92, 0.94, 1.0), loc=(-160, 260))
    nt.links.new(ocean_col, bsdf.inputs["Base Color"])

    _, ocean_rough = add_mix_float(nt, foam_fac, 0.03, 0.52, loc=(-160, 100))
    nt.links.new(ocean_rough, bsdf.inputs["Roughness"])
    bsdf.inputs["IOR"].default_value = 1.333
    bsdf.inputs["Specular IOR Level"].default_value = 0.70
    _, trans_w = add_mix_float(nt, foam_fac, 0.38, 0.0, loc=(-160, -40))
    nt.links.new(trans_w, bsdf.inputs["Transmission Weight"])

    n_rip1 = nt.nodes.new("ShaderNodeTexNoise")
    n_rip1.location = (-780, -280)
    n_rip1.inputs["Scale"].default_value = 2.4
    n_rip1.inputs["Detail"].default_value = 7.0
    nt.links.new(geom.outputs["Position"], n_rip1.inputs["Vector"])

    bump_w = nt.nodes.new("ShaderNodeBump")
    bump_w.location = (-200, -260)
    bump_w.inputs["Strength"].default_value = 0.18
    bump_w.inputs["Distance"].default_value = 0.05
    nt.links.new(n_rip1.outputs["Fac"], bump_w.inputs["Height"])
    nt.links.new(bump_w.outputs["Normal"], bsdf.inputs["Normal"])

    # Seawater: high heat capacity (R_th=2.8), strong evaporative/thermal buffer (-8.5 C), eps=0.96
    # -> Deep electric royal blue with subtle violet wave crests matching YOSEEN reference!
    wire_dual_sensor(
        m, bsdf, 0.90, 2.8, -8.5, 1.2, 0.55, 0.96, class_id=7,
        normal_socket=bump_w.outputs["Normal"],
    )
    mats["ocean"] = m

    # Helper for PBR + Physics-Based Thermal Materials
    def make_phys_mat(
        name, color_a, color_b, roughness, alpha_s, r_th, emissivity, class_id,
        evap_c=0.0, metallic=0.0, ior=1.45, transmission=0.0, coat=0.0,
        bump_strength=0.10, noise_scale=10.0, temp_var=1.6, thermal_noise=4.0,
        thin_wall=False,
    ):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (160, 120)

        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-860, 120)
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.location = (-640, 120)
        n.inputs["Scale"].default_value = noise_scale
        n.inputs["Detail"].default_value = 6.0
        n.inputs["Roughness"].default_value = 0.62
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])

        _, col = add_mix_rgba(nt, n.outputs["Fac"], color_a, color_b, loc=(-320, 220))
        nt.links.new(col, bsdf.inputs["Base Color"])

        if isinstance(roughness, tuple):
            _, r_out = add_mix_float(nt, n.outputs["Fac"], roughness[0], roughness[1], loc=(-320, 40))
            nt.links.new(r_out, bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = float(roughness)

        bsdf.inputs["Metallic"].default_value = float(metallic)
        bsdf.inputs["IOR"].default_value = float(ior)
        bsdf.inputs["Transmission Weight"].default_value = float(transmission)
        bsdf.inputs["Coat Weight"].default_value = float(coat)
        if thin_wall and "Thin Wall" in bsdf.inputs:
            bsdf.inputs["Thin Wall"].default_value = True

        bump_out = None
        if bump_strength > 0.0:
            bp = nt.nodes.new("ShaderNodeBump")
            bp.location = (-160, -140)
            bp.inputs["Strength"].default_value = float(bump_strength)
            bp.inputs["Distance"].default_value = 0.012
            nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
            nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
            bump_out = bp.outputs["Normal"]

        wire_dual_sensor(
            mat, bsdf, alpha_s, r_th, evap_c, temp_var, thermal_noise, emissivity,
            class_id=class_id, normal_socket=bump_out,
        )
        return mat

    # 3. NATURAL REJICHE BACKGROUND MATERIALS
    mats["posidonia_wet"] = make_phys_mat(
        "Mat_BG_Posidonia_Wet", (0.045, 0.032, 0.018), (0.11, 0.08, 0.045),
        roughness=(0.60, 0.85), alpha_s=0.74, r_th=11.0, evap_c=-4.8, emissivity=0.95,
        class_id=9, coat=0.22, bump_strength=0.45, noise_scale=22.0, temp_var=1.8, thermal_noise=2.5,
    )
    mats["posidonia_dry"] = make_phys_mat(
        "Mat_BG_Posidonia_Dry", (0.18, 0.14, 0.08), (0.32, 0.25, 0.15),
        roughness=(0.82, 0.96), alpha_s=0.66, r_th=20.0, evap_c=-1.0, emissivity=0.93,
        class_id=9, bump_strength=0.50, noise_scale=24.0, temp_var=2.2, thermal_noise=3.0,
    )
    mats["limestone"] = make_phys_mat(
        "Mat_BG_Limestone_Rock", (0.38, 0.33, 0.25), (0.60, 0.53, 0.42),
        roughness=(0.76, 0.92), alpha_s=0.46, r_th=16.5, evap_c=0.0, emissivity=0.92,
        class_id=9, bump_strength=0.68, noise_scale=11.0, temp_var=2.2, thermal_noise=1.8,
    )
    mats["limestone_dark"] = make_phys_mat(
        "Mat_BG_Limestone_Cobble", (0.22, 0.19, 0.16), (0.38, 0.33, 0.27),
        roughness=(0.74, 0.90), alpha_s=0.56, r_th=17.5, evap_c=0.0, emissivity=0.93,
        class_id=9, bump_strength=0.72, noise_scale=13.0, temp_var=2.2, thermal_noise=2.2,
    )
    mats["limestone_wet"] = make_phys_mat(
        "Mat_BG_Limestone_Wet", (0.14, 0.12, 0.09), (0.24, 0.20, 0.15),
        roughness=(0.24, 0.46), coat=0.55, alpha_s=0.66, r_th=10.5, evap_c=-4.2, emissivity=0.95,
        class_id=9, bump_strength=0.42, noise_scale=8.0, temp_var=1.8, thermal_noise=2.0,
    )
    mats["dune_scrub"] = make_phys_mat(
        "Mat_BG_Coastal_Scrub", (0.06, 0.14, 0.04), (0.16, 0.24, 0.08),
        roughness=(0.68, 0.88), alpha_s=0.68, r_th=10.0, evap_c=-3.8, emissivity=0.96,
        class_id=9, bump_strength=0.30, noise_scale=18.0, temp_var=1.5, thermal_noise=3.0,
    )
    mats["palm_trunk"] = make_phys_mat(
        "Mat_BG_Palm_Trunk", (0.16, 0.11, 0.07), (0.28, 0.21, 0.14),
        roughness=(0.84, 0.96), alpha_s=0.62, r_th=15.0, evap_c=-1.0, emissivity=0.93,
        class_id=9, bump_strength=0.55, noise_scale=14.0, temp_var=1.8, thermal_noise=2.5,
    )
    mats["palm_frond"] = make_phys_mat(
        "Mat_BG_Palm_Frond", (0.04, 0.16, 0.03), (0.12, 0.26, 0.06),
        roughness=(0.45, 0.68), alpha_s=0.62, r_th=9.5, evap_c=-3.5, emissivity=0.96,
        class_id=9, bump_strength=0.22, noise_scale=12.0, temp_var=1.4, thermal_noise=2.5,
    )
    mats["villa_white"] = make_phys_mat(
        "Mat_BG_Mahdia_Stucco", (0.80, 0.80, 0.77), (0.90, 0.89, 0.85),
        roughness=(0.72, 0.86), alpha_s=0.26, r_th=18.0, evap_c=0.0, emissivity=0.91,
        class_id=10, bump_strength=0.14, noise_scale=8.0, temp_var=1.5, thermal_noise=1.2,
    )
    mats["villa_blue"] = make_phys_mat(
        "Mat_BG_Mahdia_Blue", (0.04, 0.26, 0.62), (0.08, 0.36, 0.76),
        roughness=0.48, alpha_s=0.62, r_th=20.0, evap_c=0.0, emissivity=0.92,
        class_id=10, bump_strength=0.06, noise_scale=10.0, temp_var=1.4, thermal_noise=2.0,
    )

    # =========================================================================
    # LITTER MATERIALS (Real Solar Absorptance alpha_s + Thermal Impedance R_th + LWIR eps)
    # =========================================================================

    # --- CLASS 0: CARDBOARD (Warm magenta-purple ~34-37 C apparent) ---
    mats["cb_out"] = make_phys_mat(
        "Mat_0_Cardboard_Kraft", (0.44, 0.29, 0.15), (0.54, 0.38, 0.21),
        roughness=(0.82, 0.94), alpha_s=0.52, r_th=20.0, emissivity=0.91, class_id=0,
        bump_strength=0.22, noise_scale=24.0, temp_var=1.6, thermal_noise=4.5,
    )
    mats["cb_in"] = make_phys_mat(
        "Mat_0_Cardboard_Inside", (0.24, 0.16, 0.08), (0.32, 0.22, 0.12),
        roughness=0.94, alpha_s=0.45, r_th=14.0, evap_c=-2.0, emissivity=0.92, class_id=0,
        bump_strength=0.24, noise_scale=24.0, temp_var=1.2, thermal_noise=4.5,
    )
    mats["cb_tape"] = make_phys_mat(
        "Mat_0_Packing_Tape", (0.68, 0.58, 0.38), (0.78, 0.68, 0.46),
        roughness=0.30, coat=0.35, alpha_s=0.48, r_th=24.0, emissivity=0.88, class_id=0,
        bump_strength=0.05, noise_scale=18.0,
    )
    mats["cb_white"] = make_phys_mat(
        "Mat_0_Carton_White", (0.86, 0.85, 0.80), (0.94, 0.93, 0.88),
        roughness=0.48, alpha_s=0.28, r_th=20.0, emissivity=0.90, class_id=0,
        bump_strength=0.08, noise_scale=16.0,
    )
    mats["cb_green"] = make_phys_mat(
        "Mat_0_Carton_Green", (0.06, 0.44, 0.20), (0.12, 0.54, 0.26),
        roughness=0.44, alpha_s=0.58, r_th=22.0, emissivity=0.90, class_id=0,
        bump_strength=0.08, noise_scale=16.0,
    )
    mats["cb_red"] = make_phys_mat(
        "Mat_0_Carton_Red", (0.76, 0.08, 0.06), (0.88, 0.16, 0.10),
        roughness=0.42, alpha_s=0.60, r_th=22.0, emissivity=0.90, class_id=0,
        bump_strength=0.06, noise_scale=16.0,
    )
    mats["cb_gold"] = make_phys_mat(
        "Mat_0_Cig_GoldFoil", (0.82, 0.68, 0.22), (0.92, 0.78, 0.32),
        roughness=0.26, metallic=0.80, alpha_s=0.35, r_th=18.0, emissivity=0.30, class_id=0,
        bump_strength=0.04, noise_scale=20.0,
    )

    # --- CLASS 1: FABRICS (High solar absorption on dark cloth -> hot golden-orange; white cooler!) ---
    mats["fab_navy"] = make_phys_mat(
        "Mat_1_Fabric_Navy", (0.04, 0.09, 0.24), (0.08, 0.15, 0.34),
        roughness=(0.86, 0.96), alpha_s=0.86, r_th=34.0, emissivity=0.93, class_id=1,
        bump_strength=0.32, noise_scale=42.0, temp_var=2.0, thermal_noise=5.0,
    )
    mats["fab_coral"] = make_phys_mat(
        "Mat_1_Fabric_Coral", (0.72, 0.11, 0.13), (0.84, 0.18, 0.18),
        roughness=(0.84, 0.95), alpha_s=0.74, r_th=32.0, emissivity=0.93, class_id=1,
        bump_strength=0.34, noise_scale=40.0, temp_var=2.0, thermal_noise=5.0,
    )
    mats["fab_white"] = make_phys_mat(
        "Mat_1_Fabric_White", (0.82, 0.80, 0.76), (0.92, 0.90, 0.86),
        roughness=(0.85, 0.96), alpha_s=0.32, r_th=22.0, emissivity=0.92, class_id=1,
        bump_strength=0.30, noise_scale=40.0, temp_var=1.5, thermal_noise=5.0,
    )

    # --- CLASS 2: GLASS (Transmits sun -> low alpha_s -> cool rich violet-purple ~29-32 C!) ---
    mats["glass_green"] = make_phys_mat(
        "Mat_2_Glass_Green", (0.04, 0.36, 0.11), (0.08, 0.48, 0.16),
        roughness=0.05, ior=1.52, transmission=0.88, coat=0.5, alpha_s=0.20, r_th=15.0,
        emissivity=0.92, class_id=2, bump_strength=0.02, noise_scale=8.0, thin_wall=True,
    )
    mats["glass_amber"] = make_phys_mat(
        "Mat_2_Glass_Amber", (0.42, 0.16, 0.02), (0.56, 0.24, 0.04),
        roughness=0.06, ior=1.52, transmission=0.82, coat=0.5, alpha_s=0.26, r_th=16.0,
        emissivity=0.92, class_id=2, bump_strength=0.02, noise_scale=8.0, thin_wall=True,
    )
    mats["glass_clear"] = make_phys_mat(
        "Mat_2_Glass_Clear", (0.78, 0.94, 0.90), (0.90, 0.98, 0.96),
        roughness=0.04, ior=1.52, transmission=0.94, coat=0.5, alpha_s=0.14, r_th=14.0,
        emissivity=0.92, class_id=2, bump_strength=0.01, noise_scale=8.0, thin_wall=True,
    )
    mats["glass_label"] = make_phys_mat(
        "Mat_2_Glass_Label", (0.86, 0.82, 0.72), (0.92, 0.88, 0.78),
        roughness=0.60, alpha_s=0.35, r_th=18.0, emissivity=0.90, class_id=2,
        bump_strength=0.06, noise_scale=20.0,
    )
    mats["glass_foil"] = make_phys_mat(
        "Mat_2_Glass_NeckFoil", (0.78, 0.62, 0.18), (0.88, 0.72, 0.28),
        roughness=0.22, metallic=0.88, alpha_s=0.26, r_th=16.0, emissivity=0.22, class_id=2,
        bump_strength=0.05, noise_scale=22.0,
    )

    # --- CLASS 3: METAL (Low LWIR emissivity reflects 4 C sky -> STARK DEEP ROYAL BLUE!) ---
    mats["alu_bare"] = make_phys_mat(
        "Mat_3_Metal_AluBare", (0.82, 0.84, 0.87), (0.92, 0.94, 0.96),
        roughness=(0.14, 0.24), metallic=0.98, alpha_s=0.20, r_th=18.0, emissivity=0.14,
        class_id=3, bump_strength=0.06, noise_scale=18.0, temp_var=1.0, thermal_noise=6.0,
    )
    mats["can_red"] = make_phys_mat(
        "Mat_3_Metal_CanRed", (0.78, 0.04, 0.04), (0.90, 0.08, 0.08),
        roughness=0.20, metallic=0.72, coat=0.40, alpha_s=0.48, r_th=22.0, emissivity=0.30,
        class_id=3, bump_strength=0.04, noise_scale=16.0, temp_var=1.2, thermal_noise=6.0,
    )
    mats["can_blue"] = make_phys_mat(
        "Mat_3_Metal_CanBlue", (0.04, 0.22, 0.78), (0.08, 0.32, 0.88),
        roughness=0.20, metallic=0.74, coat=0.40, alpha_s=0.50, r_th=22.0, emissivity=0.24,
        class_id=3, bump_strength=0.04, noise_scale=16.0, temp_var=1.2, thermal_noise=6.0,
    )
    mats["can_white"] = make_phys_mat(
        "Mat_3_Metal_CanWhite", (0.90, 0.91, 0.93), (0.96, 0.96, 0.98),
        roughness=0.26, metallic=0.35, coat=0.30, alpha_s=0.30, r_th=20.0, emissivity=0.34,
        class_id=3, bump_strength=0.04, noise_scale=16.0,
    )
    mats["tin_label"] = make_phys_mat(
        "Mat_3_Metal_TinLabel", (0.84, 0.66, 0.12), (0.92, 0.76, 0.20),
        roughness=0.48, metallic=0.06, alpha_s=0.45, r_th=20.0, emissivity=0.86, class_id=3,
        bump_strength=0.06, noise_scale=18.0,
    )
    mats["scrap_rust"] = make_phys_mat(
        "Mat_3_Metal_ScrapRust", (0.36, 0.18, 0.10), (0.50, 0.26, 0.14),
        roughness=(0.56, 0.78), metallic=0.74, alpha_s=0.68, r_th=24.0, emissivity=0.48,
        class_id=3, bump_strength=0.32, noise_scale=22.0, temp_var=1.8, thermal_noise=5.0,
    )

    # --- CLASS 4: OTHER (Marine ropes & sun-baked rubber flip-flop) ---
    mats["rope_teal"] = make_phys_mat(
        "Mat_4_Other_RopeTeal", (0.03, 0.50, 0.46), (0.08, 0.64, 0.56),
        roughness=(0.68, 0.84), alpha_s=0.72, r_th=30.0, emissivity=0.91, class_id=4,
        bump_strength=0.42, noise_scale=36.0, temp_var=1.8, thermal_noise=6.0,
    )
    mats["rope_hemp"] = make_phys_mat(
        "Mat_4_Other_RopeHemp", (0.46, 0.36, 0.20), (0.58, 0.46, 0.28),
        roughness=(0.82, 0.94), alpha_s=0.54, r_th=21.0, emissivity=0.90, class_id=4,
        bump_strength=0.46, noise_scale=36.0, temp_var=1.6, thermal_noise=6.0,
    )
    mats["flipflop_sole"] = make_phys_mat(
        "Mat_4_Other_RubberSole", (0.04, 0.10, 0.28), (0.08, 0.16, 0.38),
        roughness=0.68, alpha_s=0.88, r_th=35.0, emissivity=0.93, class_id=4,
        bump_strength=0.18, noise_scale=28.0, temp_var=1.8, thermal_noise=5.0,
    )
    mats["flipflop_strap"] = make_phys_mat(
        "Mat_4_Other_RubberStrap", (0.86, 0.18, 0.10), (0.94, 0.28, 0.16),
        roughness=0.52, alpha_s=0.70, r_th=30.0, emissivity=0.92, class_id=4,
        bump_strength=0.12, noise_scale=24.0,
    )

    # --- CLASS 5: PLASTIC (Strong solar response: black bags BLAZE yellow-white, PET/crates orange!) ---
    mats["pet_blue"] = make_phys_mat(
        "Mat_5_Plastic_PET_Blue", (0.54, 0.84, 0.99), (0.72, 0.92, 1.00),
        roughness=0.07, ior=1.49, transmission=0.82, coat=0.45, alpha_s=0.64, r_th=32.0,
        emissivity=0.91, class_id=5, bump_strength=0.02, noise_scale=8.0, thin_wall=True,
    )
    mats["pet_green"] = make_phys_mat(
        "Mat_5_Plastic_PET_Green", (0.12, 0.68, 0.26), (0.20, 0.80, 0.34),
        roughness=0.09, ior=1.49, transmission=0.74, coat=0.40, alpha_s=0.70, r_th=32.0,
        emissivity=0.91, class_id=5, bump_strength=0.02, noise_scale=8.0, thin_wall=True,
    )
    mats["pet_label"] = make_phys_mat(
        "Mat_5_Plastic_LabelRed", (0.82, 0.05, 0.05), (0.92, 0.12, 0.08),
        roughness=0.28, coat=0.28, alpha_s=0.74, r_th=33.0, emissivity=0.91, class_id=5,
        bump_strength=0.03, noise_scale=14.0,
    )
    mats["pet_cap_blue"] = make_phys_mat(
        "Mat_5_Plastic_CapBlue", (0.04, 0.24, 0.86), (0.08, 0.34, 0.94),
        roughness=0.28, alpha_s=0.76, r_th=34.0, emissivity=0.92, class_id=5,
        bump_strength=0.04, noise_scale=16.0,
    )
    mats["pet_cap_red"] = make_phys_mat(
        "Mat_5_Plastic_CapRed", (0.88, 0.08, 0.06), (0.96, 0.16, 0.10),
        roughness=0.28, alpha_s=0.76, r_th=34.0, emissivity=0.92, class_id=5,
        bump_strength=0.04, noise_scale=16.0,
    )
    mats["bag_black"] = make_phys_mat(
        "Mat_5_Plastic_BagBlack", (0.020, 0.022, 0.026), (0.048, 0.052, 0.060),
        roughness=(0.24, 0.40), coat=0.28, alpha_s=0.95, r_th=40.0, emissivity=0.93,
        class_id=5, bump_strength=0.22, noise_scale=16.0, temp_var=2.2, thermal_noise=5.0,
    )
    mats["bag_blue"] = make_phys_mat(
        "Mat_5_Plastic_BagBlue", (0.03, 0.30, 0.80), (0.10, 0.44, 0.92),
        roughness=(0.28, 0.44), coat=0.22, alpha_s=0.76, r_th=36.0, emissivity=0.92,
        class_id=5, bump_strength=0.18, noise_scale=16.0, temp_var=2.0, thermal_noise=5.0,
    )
    mats["wrapper_foil"] = make_phys_mat(
        "Mat_5_Plastic_WrapperFoil", (0.92, 0.54, 0.04), (0.98, 0.24, 0.08),
        roughness=0.16, metallic=0.62, coat=0.50, alpha_s=0.52, r_th=28.0, emissivity=0.34,
        class_id=5, bump_strength=0.26, noise_scale=22.0, temp_var=1.8, thermal_noise=8.0,
    )
    mats["cup_white"] = make_phys_mat(
        "Mat_5_Plastic_CupWhite", (0.88, 0.90, 0.92), (0.96, 0.96, 0.98),
        roughness=0.22, transmission=0.28, coat=0.30, alpha_s=0.34, r_th=22.0,
        emissivity=0.89, class_id=5, bump_strength=0.03, noise_scale=12.0,
    )
    mats["crate_blue"] = make_phys_mat(
        "Mat_5_Plastic_CrateBlue", (0.03, 0.28, 0.74), (0.07, 0.38, 0.86),
        roughness=0.38, alpha_s=0.74, r_th=34.0, emissivity=0.92, class_id=5,
        bump_strength=0.08, noise_scale=12.0,
    )
    mats["crate_dark"] = make_phys_mat(
        "Mat_5_Plastic_CrateRim", (0.02, 0.18, 0.54), (0.04, 0.26, 0.66),
        roughness=0.44, alpha_s=0.78, r_th=34.0, emissivity=0.92, class_id=5,
        bump_strength=0.10, noise_scale=12.0,
    )

    # --- CLASS 6: WOOD (Moderate solar heating, weathered driftwood -> warm magenta-purple) ---
    mats["wood_crate"] = make_phys_mat(
        "Mat_6_Wood_Crate", (0.42, 0.30, 0.18), (0.54, 0.42, 0.28),
        roughness=(0.78, 0.92), alpha_s=0.54, r_th=21.0, emissivity=0.89, class_id=6,
        bump_strength=0.34, noise_scale=14.0, temp_var=1.8, thermal_noise=3.5,
    )
    mats["wood_dark"] = make_phys_mat(
        "Mat_6_Wood_Corner", (0.28, 0.20, 0.12), (0.38, 0.28, 0.18),
        roughness=(0.82, 0.94), alpha_s=0.60, r_th=21.0, emissivity=0.90, class_id=6,
        bump_strength=0.38, noise_scale=14.0, temp_var=1.8, thermal_noise=3.5,
    )
    mats["wood_plank"] = make_phys_mat(
        "Mat_6_Wood_Plank", (0.48, 0.40, 0.30), (0.60, 0.52, 0.40),
        roughness=(0.80, 0.94), alpha_s=0.48, r_th=20.0, emissivity=0.89, class_id=6,
        bump_strength=0.38, noise_scale=14.0, temp_var=1.8, thermal_noise=3.5,
    )
    mats["wood_bark"] = make_phys_mat(
        "Mat_6_Wood_Bark", (0.20, 0.15, 0.10), (0.32, 0.25, 0.18),
        roughness=(0.84, 0.96), alpha_s=0.58, r_th=19.0, emissivity=0.90, class_id=6,
        bump_strength=0.52, noise_scale=10.0, temp_var=2.0, thermal_noise=3.0,
    )
    mats["wood_cut"] = make_phys_mat(
        "Mat_6_Wood_CutEnd", (0.56, 0.44, 0.28), (0.66, 0.54, 0.36),
        roughness=0.84, alpha_s=0.44, r_th=18.0, emissivity=0.89, class_id=6,
        bump_strength=0.28, noise_scale=16.0,
    )

    return mats


# =============================================================================
# WORLD SKY & DUAL-MODE ENVIRONMENT SHADER (Blender 5.3 MULTIPLE_SCATTERING)
# =============================================================================
def setup_world(scene):
    world = bpy.data.worlds.new("World_Rejiche_Mediterranean")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (800, 0)

    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.name = "Rejiche_Sky_Texture"
    sky.location = (-520, 260)
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = True
    sky.sun_size = math.radians(0.65)
    sky.sun_intensity = 0.90
    sky.sun_elevation = math.radians(DEFAULT_SUN_ELEV_DEG)
    sky.sun_rotation = math.radians(DEFAULT_SUN_AZIM_DEG)
    sky.altitude = 5.0
    sky.air_density = 1.12
    sky.aerosol_density = 1.20
    sky.ozone_density = 1.25

    bg_rgb = nt.nodes.new("ShaderNodeBackground")
    bg_rgb.name = "Rejiche_Sky_BG"
    bg_rgb.location = (-160, 260)
    bg_rgb.inputs["Strength"].default_value = 0.022
    nt.links.new(sky.outputs["Color"], bg_rgb.inputs["Color"])

    # Cold clear sky for Thermal White-Hot & YOSEEN Ironbow
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-720, -120)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-540, -120)
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    horiz = nt.nodes.new("ShaderNodeMapRange")
    horiz.location = (-360, -120)
    horiz.clamp = True
    horiz.inputs["From Min"].default_value = 0.0
    horiz.inputs["From Max"].default_value = 0.65
    horiz.inputs["To Min"].default_value = 0.10
    horiz.inputs["To Max"].default_value = 0.01
    nt.links.new(sep.outputs["Z"], horiz.inputs["Value"])

    bg_wh = nt.nodes.new("ShaderNodeBackground")
    bg_wh.location = (-120, -60)
    comb = nt.nodes.new("ShaderNodeCombineColor")
    comb.location = (-220, -60)
    for ch in ("Red", "Green", "Blue"):
        nt.links.new(horiz.outputs["Result"], comb.inputs[ch])
    nt.links.new(comb.outputs["Color"], bg_wh.inputs["Color"])

    # Deep YOSEEN royal blue cold sky background
    bg_ib = nt.nodes.new("ShaderNodeBackground")
    bg_ib.location = (-120, -200)
    bg_ib.inputs["Color"].default_value = srgb_hex_to_linear("#07005c")

    bg_sm = nt.nodes.new("ShaderNodeBackground")
    bg_sm.location = (-120, -340)
    bg_sm.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)

    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "VIEW_LAYER"
    attr.attribute_name = "sensor_mode"
    attr.location = (-500, 480)

    gt1 = add_math(nt, "GREATER_THAN", attr.outputs["Fac"], 0.5, loc=(-120, 480))
    gt2 = add_math(nt, "GREATER_THAN", attr.outputs["Fac"], 1.5, loc=(140, 480))
    gt3 = add_math(nt, "GREATER_THAN", attr.outputs["Fac"], 2.5, loc=(400, 480))

    m1 = nt.nodes.new("ShaderNodeMixShader")
    m1.location = (120, 160)
    ng_l = nt.links
    ng_l.new(gt1.outputs["Value"], m1.inputs["Fac"])
    ng_l.new(bg_rgb.outputs["Background"], m1.inputs[1])
    ng_l.new(bg_wh.outputs["Background"], m1.inputs[2])

    m2 = nt.nodes.new("ShaderNodeMixShader")
    m2.location = (360, 100)
    ng_l.new(gt2.outputs["Value"], m2.inputs["Fac"])
    ng_l.new(m1.outputs["Shader"], m2.inputs[1])
    ng_l.new(bg_ib.outputs["Background"], m2.inputs[2])

    m3 = nt.nodes.new("ShaderNodeMixShader")
    m3.location = (580, 40)
    ng_l.new(gt3.outputs["Value"], m3.inputs["Fac"])
    ng_l.new(m2.outputs["Shader"], m3.inputs[1])
    ng_l.new(bg_sm.outputs["Background"], m3.inputs[2])

    ng_l.new(m3.outputs["Shader"], out.inputs["Surface"])


# =============================================================================
# GEOMETRY UTILITIES
# =============================================================================
def make_collection(name, parent=None):
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def set_smooth(mesh):
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()


def build_grid_heightfield(name, xs, ys, z_func, mat, col, pass_index=0):
    bm = bmesh.new()
    verts = []
    for y in ys:
        row = []
        for x in xs:
            row.append(bm.verts.new((x, y, z_func(x, y))))
        verts.append(row)
    for iy in range(len(ys) - 1):
        for ix in range(len(xs) - 1):
            bm.faces.new((
                verts[iy][ix],
                verts[iy][ix + 1],
                verts[iy + 1][ix + 1],
                verts[iy + 1][ix],
            ))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mat)
    obj.pass_index = pass_index
    col.objects.link(obj)
    return obj


def place_on_sand(obj, x, y, sink=0.0, yaw=0.0, tilt_align=0.92, extra_euler=(0.0, 0.0, 0.0)):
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


def create_rock_mesh(name, radius, seed_val):
    local_rng = random.Random(seed_val)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=radius)
    p1, p2, p3 = local_rng.uniform(0, 6), local_rng.uniform(0, 6), local_rng.uniform(0, 6)
    sx, sy, sz = local_rng.uniform(0.95, 1.45), local_rng.uniform(0.85, 1.25), local_rng.uniform(0.45, 0.72)
    for v in bm.verts:
        nx, ny, nz = v.co.normalized()
        disp = (
            1.0
            + 0.22 * math.sin(nx * 3.8 + p1) * math.cos(ny * 3.2 + p2)
            + 0.12 * math.sin(nz * 6.5 + p3)
            + local_rng.uniform(-0.04, 0.04)
        )
        v.co = Vector((v.co.x * sx * disp, v.co.y * sy * disp, v.co.z * sz * disp))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def create_posidonia_mat_mesh(name, rx, ry, seed_val):
    """Organic shoreline-stretched Posidonia oceanica seagrass banquette mound."""
    local_rng = random.Random(seed_val)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=18, y_segments=12, size=1.0)
    p1, p2, p3, p4 = [local_rng.uniform(0, 6.28) for _ in range(4)]
    bend = local_rng.uniform(-0.22, 0.22)
    for v in bm.verts:
        u, w = v.co.x, v.co.y
        ang = math.atan2(w, u)
        # Irregular organic coastline ribbon shape (no symmetric 3-lobe pattern)
        edge_jit = (
            0.90
            + 0.14 * math.sin(ang * 2.0 + p1)
            + 0.08 * math.cos(ang * 4.0 + p2)
            + 0.06 * math.sin(ang * 5.0 + p3)
            + 0.05 * math.cos(ang * 7.0 + p4)
        )
        r = math.hypot(u, w)
        x_pos = u * rx * edge_jit
        y_pos = w * ry * edge_jit + bend * (u ** 2) * ry
        falloff = max(0.0, 1.0 - (r / max(0.25, 0.94 * edge_jit)) ** 2.2)
        h = (
            0.095 * (falloff ** 1.15)
            + 0.028 * falloff * math.sin(u * 11.0 + p1) * math.cos(w * 9.0 + p2)
            + 0.015 * falloff * math.cos(u * 19.0 - w * 14.0 + p3)
        )
        v.co = Vector((x_pos, y_pos, max(0.0, h)))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def build_coastal_scrub_mesh(name, radius, seed_val):
    """Low Mediterranean coastal marram grass / dune shrub tuft."""
    local_rng = random.Random(seed_val)
    bm = bmesh.new()
    n_blades = 26
    for i in range(n_blades):
        ang = local_rng.uniform(0, 2 * math.pi)
        lean = local_rng.uniform(0.28, 0.92)
        h = radius * local_rng.uniform(0.65, 1.25)
        w = radius * local_rng.uniform(0.06, 0.11)
        ox = local_rng.uniform(-radius * 0.25, radius * 0.25)
        oy = local_rng.uniform(-radius * 0.25, radius * 0.25)
        dx, dy = math.cos(ang), math.sin(ang)
        px, py = -dy * w, dx * w
        v0 = bm.verts.new((ox - px, oy - py, 0.0))
        v1 = bm.verts.new((ox + px, oy + py, 0.0))
        v2 = bm.verts.new((ox + dx * h * lean * 0.55 + px * 0.7, oy + dy * h * lean * 0.55 + py * 0.7, h * 0.62))
        v3 = bm.verts.new((ox + dx * h * lean * 0.55 - px * 0.7, oy + dy * h * lean * 0.55 - py * 0.7, h * 0.62))
        v4 = bm.verts.new((ox + dx * h * lean, oy + dy * h * lean, h))
        bm.faces.new((v0, v1, v2, v3))
        bm.faces.new((v3, v2, v4))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    return mesh


def build_palm_tree(name, x, y, height, seed_val, mats, col):
    local_rng = random.Random(seed_val)
    bm = bmesh.new()
    segs = 14
    rings = 10
    lean_x = local_rng.uniform(-0.85, 0.85)
    lean_y = local_rng.uniform(-1.1, 0.3)
    ring_verts = []
    for i in range(segs + 1):
        t = i / segs
        cx = lean_x * (t ** 1.5)
        cy = lean_y * (t ** 1.5)
        cz = height * t
        rad = 0.28 * (1.0 - 0.52 * t) + (0.025 if i % 2 == 0 else 0.0)
        rv = []
        for j in range(rings):
            a = 2.0 * math.pi * j / rings
            rv.append(bm.verts.new((cx + rad * math.cos(a), cy + rad * math.sin(a), cz)))
        ring_verts.append(rv)
    for i in range(segs):
        for j in range(rings):
            jn = (j + 1) % rings
            f = bm.faces.new((ring_verts[i][j], ring_verts[i][jn], ring_verts[i + 1][jn], ring_verts[i + 1][j]))
            f.material_index = 0
    top = Vector((lean_x, lean_y, height))
    n_fronds = 13
    for k in range(n_fronds):
        ang = 2.0 * math.pi * k / n_fronds + local_rng.uniform(-0.18, 0.18)
        pitch = local_rng.uniform(-0.12, 0.58)
        flen = local_rng.uniform(2.3, 3.1)
        dx, dy = math.cos(ang), math.sin(ang)
        px, py = -dy, dx
        prev_pair = None
        for s in range(7):
            u = s / 6.0
            r_out = flen * u
            z_arc = top.z + flen * (math.sin(pitch) * u - 0.52 * (u ** 2.1))
            half_w = 0.40 * math.sin(u * math.pi) + 0.04
            c = Vector((top.x + dx * r_out, top.y + dy * r_out, z_arc))
            v_l = bm.verts.new((c.x - px * half_w, c.y - py * half_w, c.z - 0.06 * half_w))
            v_r = bm.verts.new((c.x + px * half_w, c.y + py * half_w, c.z - 0.06 * half_w))
            if prev_pair is not None:
                f = bm.faces.new((prev_pair[0], prev_pair[1], v_r, v_l))
                f.material_index = 1
            prev_pair = (v_l, v_r)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth(mesh)
    obj = bpy.data.objects.new(name, mesh)
    obj.data.materials.append(mats["palm_trunk"])
    obj.data.materials.append(mats["palm_frond"])
    obj.location = (x, y, beach_height(x, y) - 0.15)
    obj.pass_index = 9
    col.objects.link(obj)
    return obj


def build_rejiche_backdrop(mats, col_nat, col_arch):
    """
    Natural Rejiche coastal backdrop:
      - Dense Posidonia oceanica seagrass banquettes along the shoreline wrack zone
      - Scattered coastal limestone outcrops
      - Low backshore dune shrubs & Tunisian date palms
      - Distant low whitewashed Mahdia coastal villas behind the dune line (y ~ 56..68 m)
    """
    occupied = []

    # 1. Posidonia oceanica banquettes (organic elongated Mahdia-Rejiche Mediterranean seagrass ribbons)
    for pi in range(38):
        px = -60.0 + pi * 3.3 + rng.uniform(-1.1, 1.1)
        is_wet = (pi % 3 != 0)
        py = shoreline_offset(px) + (rng.uniform(0.9, 3.4) if is_wet else rng.uniform(3.6, 6.8))
        rx = rng.uniform(1.15, 2.55)
        ry = rng.uniform(0.32, 0.72)
        mesh = create_posidonia_mat_mesh(f"Posidonia_Mat_{pi:02d}", rx, ry, SEED + 200 + pi)
        obj = bpy.data.objects.new(f"Posidonia_Oceanica_{pi:02d}", mesh)
        obj.data.materials.append(mats["posidonia_wet"] if is_wet else mats["posidonia_dry"])
        place_on_sand(obj, px, py, sink=0.014, yaw=rng.uniform(-0.22, 0.22), tilt_align=0.96)
        obj.pass_index = 9
        col_nat.objects.link(obj)

    # 2. Rich Mediterranean Limestone Stone Beds, Coastal Outcrops & Scattered Beach Cobbles
    #    Creates natural multi-scale stone clusters across the entire selected area (including
    #    a foreground stone cluster around (0, 11.6) so trash sits right between stones!)
    stone_records = []  # list of (x, y, xy_radius, cluster_id)
    stone_idx = 0

    def add_stone(sx, sy, rad, cluster_id=-1, forced_mat=None):
        nonlocal stone_idx
        mesh = create_rock_mesh(f"Rejiche_Stone_{stone_idx:03d}", rad, SEED + 400 + stone_idx)
        obj = bpy.data.objects.new(f"Rejiche_Stone_{stone_idx:03d}", mesh)
        y_rel = sy - shoreline_offset(sx)
        if forced_mat is not None:
            m_stone = forced_mat
        elif y_rel < 4.8:
            m_stone = mats["limestone_wet"]
        elif stone_idx % 3 == 0:
            m_stone = mats["limestone_dark"]
        else:
            m_stone = mats["limestone"]
        obj.data.materials.append(m_stone)
        # Measure true horizontal footprint radius from mesh vertices
        eff_r = max(0.05, max(math.hypot(v.co.x, v.co.y) for v in mesh.vertices))
        place_on_sand(obj, sx, sy, sink=rad * 0.26, yaw=rng.uniform(0, 6.28), tilt_align=0.65)
        obj.pass_index = 9
        obj["is_beach_stone"] = True
        obj["stone_radius"] = float(eff_r)
        obj["stone_cluster_id"] = int(cluster_id)
        col_nat.objects.link(obj)
        stone_records.append((sx, sy, eff_r, cluster_id))
        stone_idx += 1
        return eff_r

    # 2a. Curated Foreground Multi-Material & Stone-Crevice Showcase Patch around (0.0, 11.6)
    #     Carefully spaced stones leaving natural pockets/gaps right in Cam_Trash_Closeup!
    fg_stones = [
        # (x, y_rel, rad)
        (-1.12, 11.75, 0.30), (-0.42, 12.22, 0.24), (0.38, 12.15, 0.28),
        (1.38, 12.05, 0.32),  (-1.42, 10.92, 0.26), (-0.52, 10.55, 0.23),
        (0.45, 10.58, 0.25),  (1.42, 10.75, 0.22),  (-0.02, 11.68, 0.18),
        (-0.85, 12.65, 0.20), (0.92, 12.72, 0.23),  (-1.68, 11.55, 0.18),
        (1.75, 11.42, 0.18),  (-0.18, 12.90, 0.16), (0.12, 10.15, 0.15),
    ]
    for fx, fy_rel, fr in fg_stones:
        add_stone(fx, shoreline_offset(fx) + fy_rel, fr, cluster_id=0)

    # 2b. 10 Multi-Scale Natural Coastal Stone Patches distributed along the FULL selected area
    #     (cx, cy_rel, n_boulders, n_cobbles, n_pebbles, spread_r)
    rock_clusters = [
        (-42.0,  7.5, 3, 8, 7, 3.6),
        (-34.0, 22.0, 2, 7, 6, 3.2),
        (-24.0, 11.0, 3, 9, 8, 3.8),
        (-16.0, 27.0, 2, 7, 6, 3.2),
        (-11.0,  6.0, 3, 8, 7, 3.4),
        ( -6.5, 19.5, 2, 7, 6, 3.0),
        ( 10.5,  7.5, 3, 9, 7, 3.6),
        ( 15.0, 24.5, 2, 8, 6, 3.3),
        ( 26.0, 13.5, 3, 9, 8, 3.8),
        ( 37.0, 23.0, 2, 8, 6, 3.4),
        ( 42.5,  7.0, 3, 8, 7, 3.6),
    ]
    for cid, (cx, cy_rel, n_b, n_c, n_p, spread) in enumerate(rock_clusters, start=1):
        local_stones = []

        def place_cluster_stone(r_min, r_max, r_spread_scale, min_gap):
            rad = rng.uniform(r_min, r_max)
            for _ in range(30):
                ang = rng.uniform(0, 2.0 * math.pi)
                dist = spread * r_spread_scale * (rng.random() ** 0.6)
                sx = cx + dist * math.cos(ang)
                sy = shoreline_offset(sx) + max(1.8, min(33.5, cy_rel + dist * 0.72 * math.sin(ang)))
                if all(math.hypot(sx - ox, sy - oy) > (orad + rad * 1.15 + min_gap) for ox, oy, orad in local_stones):
                    eff = add_stone(sx, sy, rad, cluster_id=cid)
                    local_stones.append((sx, sy, eff))
                    return True
            return False

        # Boulders spaced with 0.45..1.2 m gaps so litter can wedge naturally between them
        for _ in range(n_b):
            place_cluster_stone(0.45, 0.92, 0.58, min_gap=0.45)
        for _ in range(n_c):
            place_cluster_stone(0.18, 0.38, 0.95, min_gap=0.22)
        for _ in range(n_p):
            place_cluster_stone(0.08, 0.16, 1.18, min_gap=0.10)

    # 2c. Scattered solo coastal stones & pebbles across the open sand (full selected area)
    for _ in range(62):
        sx = rng.uniform(-48.0, 48.0)
        sy = shoreline_offset(sx) + rng.uniform(2.0, 33.0)
        # Keep tight center of showcase uncluttered by accidental giant random rocks
        if math.hypot(sx, sy - shoreline_offset(0.0) - 11.5) < 2.8:
            continue
        rad = rng.uniform(0.09, 0.28)
        if all(math.hypot(sx - ox, sy - oy) > (orad + rad + 0.15) for ox, oy, orad, _ in stone_records):
            add_stone(sx, sy, rad, cluster_id=-1)

    # 2d. Edge headland boulders framing far west & east borders
    for bx, by_rel, brad in [
        (-56, 4, 1.8), (-53, 8, 1.35), (-51, 5, 1.05),
        (52, 5, 1.55), (55, 9, 1.25), (58, 3, 1.95), (51, 13, 0.95),
    ]:
        add_stone(bx, shoreline_offset(bx) + by_rel, brad, cluster_id=-2)

    occupied = [(sx, sy, sr, cid) for sx, sy, sr, cid in stone_records]

    # 3. Natural backshore sand dune scrub & marram grass tufts (y_rel ~ 34..54 m)
    for si in range(72):
        sx = rng.uniform(-75.0, 75.0)
        sy = shoreline_offset(sx) + rng.uniform(34.5, 56.0)
        rad = rng.uniform(0.55, 1.35)
        mesh = build_coastal_scrub_mesh(f"Dune_Scrub_{si:02d}", rad, SEED + 600 + si)
        obj = bpy.data.objects.new(f"Dune_Scrub_{si:02d}", mesh)
        obj.data.materials.append(mats["dune_scrub"])
        place_on_sand(obj, sx, sy, sink=0.04, yaw=rng.uniform(0, 6.28), tilt_align=0.4)
        obj.pass_index = 9
        col_nat.objects.link(obj)

    # 4. Scattered Tunisian coastal date palms along the backshore dune ridge
    palm_xs = [-62, -48, -36, -21, -8, 12, 27, 41, 56, 68]
    for idx, px in enumerate(palm_xs):
        py = shoreline_offset(px) + rng.uniform(39.0, 48.0)
        h = rng.uniform(6.2, 8.8)
        build_palm_tree(f"Rejiche_Palm_{idx:02d}", px, py, h, SEED + 800 + idx, mats, col_nat)

    # 5. Subtle distant low whitewashed Mahdia coastal villas behind dunes (y ~ 58..72 m)
    villa_specs = [
        (-54, 62, 13, 9, 4.6), (-30, 66, 15, 10, 5.4), (-6, 64, 12, 9, 4.4),
        (22, 65, 14, 10, 5.0), (48, 62, 13, 9, 4.5),
    ]
    for vi, (vx, vy, vw, vd, vh) in enumerate(villa_specs):
        bm = bmesh.new()
        # Ground floor main volume + coastal terrace plinth
        add_box(bm, (vw + 2.4, vd + 3.0, 0.65), (0, -0.6, 0.32), mat_idx=2)
        add_box(bm, (vw, vd, vh), (0, 0, vh * 0.5 + 0.3), mat_idx=0)
        # Parapet cornice & stepped upper roof room (classic Tunisian Sahel architecture)
        add_box(bm, (vw + 0.35, vd + 0.35, 0.55), (0, 0, vh + 0.52), mat_idx=0)
        if vi % 2 == 0:
            add_box(bm, (vw * 0.48, vd * 0.52, 2.3), (-vw * 0.16, vd * 0.12, vh + 1.6), mat_idx=0)
            add_box(bm, (vw * 0.50, vd * 0.54, 0.30), (-vw * 0.16, vd * 0.12, vh + 2.8), mat_idx=0)
        # Low whitewashed courtyard garden wall facing beach
        add_box(bm, (vw + 3.4, 0.35, 1.35), (0, -vd * 0.5 - 2.6, 0.68), mat_idx=0)
        # Blue Tunisian coastal shutters & sea-facing doorway
        add_box(bm, (1.45, 0.18, 2.35), (0.0, -vd * 0.5 - 0.04, 1.50), mat_idx=1)
        for wx in (-vw * 0.32, vw * 0.32):
            add_box(bm, (1.20, 0.18, 1.45), (wx, -vd * 0.5 - 0.04, vh * 0.58 + 0.3), mat_idx=1)
        mesh = bpy.data.meshes.new(f"Rejiche_Villa_{vi:02d}")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"Rejiche_Villa_{vi:02d}", mesh)
        obj.data.materials.append(mats["villa_white"])
        obj.data.materials.append(mats["villa_blue"])
        obj.data.materials.append(mats["limestone"])
        obj.location = (vx, vy, beach_height(vx, vy) - 0.45)
        obj.rotation_euler = (0, 0, rng.uniform(-0.08, 0.08))
        obj.pass_index = 10
        col_arch.objects.link(obj)

    return occupied


# =============================================================================
# ALL 29 REAL-WORLD-SCALE DIVERSIFIED TRASH PROTOTYPES (1 BU = 1 m)
# =============================================================================
def create_lathe(bm, profile_rz, segments=32, mat_indices=None, crush=0.0, seed=0, cap_top=True):
    local_rng = random.Random(seed)
    dent_ang = local_rng.uniform(0, 2 * math.pi)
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
    local_rng = random.Random(seed)
    p1, p2, p3 = local_rng.uniform(0, 10), local_rng.uniform(0, 10), local_rng.uniform(0, 10)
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
    local_rng = random.Random(seed)
    n_pts = 72
    sides = 10
    pts = []
    for i in range(n_pts):
        t = i / (n_pts - 1)
        ang = t * turns * 2.0 * math.pi
        rad = outer_r * (0.24 + 0.76 * t) + outer_r * 0.08 * math.sin(t * 15 + seed)
        x = rad * math.cos(ang) + local_rng.uniform(-tube_r, tube_r) * 0.5
        y = rad * math.sin(ang) + local_rng.uniform(-tube_r, tube_r) * 0.5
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


def build_29_trash_prototypes(mats, proto_col):
    """
    Creates all 29 real-world-dimension trash prototype objects inside proto_col
    (exact 1 BU = 1 m, centered in XY, resting flush at local Z = 0).
    Returns dict: global_class_id -> list of prototype metadata dicts.
    """
    by_class = {g: [] for g in range(7)}
    all_protos = []

    def register(proto_id, gid, sub_id, sub_en, sub_fr, rest_mode, default_sink, builder_fn):
        bm = bmesh.new()
        mat_list, bake_rot, smooth = builder_fn(bm)
        if any(bake_rot):
            bmesh.ops.rotate(bm, cent=(0, 0, 0), matrix=Euler(bake_rot, "XYZ").to_matrix(), verts=bm.verts)
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        zs = [v.co.z for v in bm.verts]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        z0 = min(zs)
        bmesh.ops.translate(bm, vec=(-cx, -cy, -z0), verts=bm.verts)
        dims_cm = [
            round((max(xs) - min(xs)) * 100.0, 1),
            round((max(ys) - min(ys)) * 100.0, 1),
            round((max(zs) - min(zs)) * 100.0, 1),
        ]
        mesh = bpy.data.meshes.new(f"ProtoMesh_{proto_id}")
        bm.to_mesh(mesh)
        bm.free()
        if smooth:
            set_smooth(mesh)
        obj = bpy.data.objects.new(f"Proto_{proto_id}", mesh)
        for m in mat_list:
            obj.data.materials.append(m)
        obj.pass_index = gid
        obj["proto_id"] = proto_id
        obj["global_class_id"] = gid
        obj["global_class"] = GLOBAL_CLASSES[gid][0]
        obj["sub_class_id"] = sub_id
        obj["sub_class"] = sub_en
        obj["sub_class_fr"] = sub_fr
        obj["rest_mode"] = rest_mode
        obj["default_sink"] = float(default_sink)
        obj["dims_cm"] = json.dumps(dims_cm)
        proto_col.objects.link(obj)
        entry = {
            "obj": obj,
            "proto_id": proto_id,
            "gid": gid,
            "sub_id": sub_id,
            "sub_en": sub_en,
            "sub_fr": sub_fr,
            "rest_mode": rest_mode,
            "default_sink": default_sink,
            "dims_cm": dims_cm,
        }
        by_class[gid].append(entry)
        all_protos.append(entry)

    # --- CLASS 0: CARDBOARD (5 models) ---
    def b_cb_box(bm):
        w, d, h, t = 0.38, 0.26, 0.16, 0.008
        add_box(bm, (w, d, t), (0, 0, t * 0.5), mat_idx=1)
        add_box(bm, (w, t, h), (0, -d * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (w, t, h), (0, d * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (t, d, h), (-w * 0.5, 0, h * 0.5), mat_idx=0)
        add_box(bm, (t, d, h), (w * 0.5, 0, h * 0.5), mat_idx=0)
        add_box(bm, (w + 0.004, 0.048, 0.003), (0, 0, 0.002), mat_idx=2)
        for sgn in (-1, 1):
            add_box(bm, (w, d * 0.48, t), (0, sgn * d * 0.62, h + 0.032), rot=(sgn * 0.58, 0, 0), mat_idx=0)
            add_box(bm, (w * 0.32, d * 0.94, t), (sgn * w * 0.58, 0, h + 0.025), rot=(0, -sgn * 0.42, 0), mat_idx=0)
        return [mats["cb_out"], mats["cb_in"], mats["cb_tape"]], (0, 0, 0), False

    register("01_cardboard_box_open", 0, 14, "Cardboard box", "Boîte en carton", "box", 0.012, b_cb_box)

    def b_cb_carton(bm):
        add_box(bm, (0.070, 0.070, 0.175), (0, 0, 0.0875), mat_idx=0)
        add_box(bm, (0.072, 0.072, 0.068), (0, 0, 0.095), mat_idx=1)
        add_box(bm, (0.070, 0.048, 0.030), (0, 0.012, 0.185), rot=(0.55, 0, 0), mat_idx=0)
        add_box(bm, (0.070, 0.048, 0.030), (0, -0.012, 0.185), rot=(-0.55, 0, 0), mat_idx=0)
        add_box(bm, (0.070, 0.008, 0.016), (0, 0, 0.204), mat_idx=1)
        add_box(bm, (0.022, 0.022, 0.014), (0.015, 0.018, 0.194), rot=(0.55, 0, 0), mat_idx=2)
        return [mats["cb_white"], mats["cb_green"], mats["cup_white"]], (math.pi * 0.5, 0, 0), False

    register("02_cardboard_milk_carton", 0, 12, "Cardboard packet", "Paquet en carton", "roll", 0.008, b_cb_carton)

    def b_cb_pizza(bm):
        w, h, t = 0.32, 0.038, 0.006
        add_box(bm, (w, w, t), (0, 0, t * 0.5), mat_idx=2)
        add_box(bm, (w, t, h), (0, -w * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (w, t, h), (0, w * 0.5, h * 0.5), mat_idx=0)
        add_box(bm, (t, w, h), (-w * 0.5, 0, h * 0.5), mat_idx=0)
        add_box(bm, (t, w, h), (w * 0.5, 0, h * 0.5), mat_idx=0)
        add_box(bm, (w, w, t), (0, 0.03, 0.068), rot=(-0.22, 0, 0), mat_idx=0)
        add_box(bm, (0.14, 0.14, 0.002), (0, 0.03, 0.072), rot=(-0.22, 0, 0), mat_idx=1)
        return [mats["cb_out"], mats["cb_red"], mats["cb_in"]], (0, 0, 0), False

    register("03_cardboard_pizza_box", 0, 14, "Cardboard box", "Boîte en carton", "flat", 0.008, b_cb_pizza)

    def b_cb_sheet(bm):
        bmesh.ops.create_grid(bm, x_segments=10, y_segments=7, size=0.21)
        for v in bm.verts:
            v.co.y *= 0.68
            v.co.z = 0.008 + 0.016 * math.sin(v.co.x * 11.0) * math.cos(v.co.y * 6.0)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.005)
        return [mats["cb_out"]], (0, 0, 0), True

    register("04_cardboard_sheet_torn", 0, 13, "Cardboard paper", "Papier carton", "flat", 0.005, b_cb_sheet)

    def b_cig_pack(bm):
        add_box(bm, (0.055, 0.088, 0.023), (0, 0, 0.0115), mat_idx=0)
        add_box(bm, (0.056, 0.032, 0.024), (0, 0.028, 0.0115), mat_idx=1)
        add_box(bm, (0.0565, 0.006, 0.0245), (0, 0.010, 0.0115), mat_idx=2)
        return [mats["cb_white"], mats["cb_red"], mats["cb_gold"]], (0, 0, 0), False

    register("05_cigarette_pack", 0, 15, "Cigarette pack", "Paquet de cigarettes", "flat", 0.004, b_cig_pack)

    # --- CLASS 1: FABRICS (3 models) ---
    def b_fab_tshirt(bm):
        create_crumpled_sheet(bm, 0.24, 0.20, 0.078, seed=11, mat_idx=0)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.005)
        create_rope_coil(bm, 0.065, 0.008, 1.0, 0.005, seed=12, mat_idx=1)
        return [mats["fab_navy"], mats["fab_white"]], (0, 0, 0), True

    register("06_fabric_tshirt", 1, 11, "Fabric / underwear", "Tissu / lingerie", "drape", 0.006, b_fab_tshirt)

    def b_fab_towel(bm):
        create_crumpled_sheet(bm, 0.34, 0.24, 0.058, seed=22, mat_idx=0, stripe_mat=1)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.007)
        return [mats["fab_coral"], mats["fab_white"]], (0, 0, 0), True

    register("07_fabric_beach_towel", 1, 11, "Fabric / underwear", "Tissu / lingerie", "drape", 0.006, b_fab_towel)

    def b_fab_scrap(bm):
        create_crumpled_sheet(bm, 0.16, 0.13, 0.052, seed=33, mat_idx=0)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.004)
        return [mats["fab_white"]], (0, 0, 0), True

    register("08_fabric_cloth_scrap", 1, 11, "Fabric / underwear", "Tissu / lingerie", "drape", 0.005, b_fab_scrap)

    # --- CLASS 2: GLASS (3 models) ---
    def b_glass_green(bm):
        prof = [
            (0.036, 0.0), (0.038, 0.012), (0.038, 0.055), (0.0385, 0.145),
            (0.038, 0.168), (0.031, 0.205), (0.015, 0.242), (0.0152, 0.285), (0.014, 0.295),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0, 2, 2], seed=41)
        return [mats["glass_green"], mats["glass_label"], mats["glass_foil"]], (math.pi * 0.5, 0, 0), True

    register("09_glass_bottle_green", 2, 7, "Glass bottle", "Bouteille en verre", "roll", 0.010, b_glass_green)

    def b_glass_amber(bm):
        prof = [
            (0.029, 0.0), (0.031, 0.010), (0.031, 0.042), (0.0315, 0.105),
            (0.031, 0.118), (0.024, 0.152), (0.013, 0.188), (0.0135, 0.230),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0, 0], seed=42)
        return [mats["glass_amber"], mats["glass_label"]], (math.pi * 0.5, 0, 0), True

    register("10_glass_bottle_amber", 2, 7, "Glass bottle", "Bouteille en verre", "roll", 0.009, b_glass_amber)

    def b_broken_glass(bm):
        local_rng = random.Random(43)
        for k in range(8):
            ox, oy = local_rng.uniform(-0.075, 0.075), local_rng.uniform(-0.075, 0.075)
            sr = local_rng.uniform(0.024, 0.056)
            a0 = local_rng.uniform(0, 6.28)
            pts = [(ox + sr * local_rng.uniform(0.45, 1.15) * math.cos(a0 + j * 1.55),
                    oy + sr * local_rng.uniform(0.45, 1.15) * math.sin(a0 + j * 1.55)) for j in range(4)]
            vb = [bm.verts.new((p[0], p[1], 0.0)) for p in pts]
            vt = [bm.verts.new((p[0], p[1], 0.008)) for p in pts]
            mi = k % 2
            bm.faces.new(list(reversed(vb))).material_index = mi
            bm.faces.new(vt).material_index = mi
            for j in range(4):
                jn = (j + 1) % 4
                bm.faces.new((vb[j], vb[jn], vt[jn], vt[j])).material_index = mi
        return [mats["glass_green"], mats["glass_clear"]], (0, 0, 0), False

    register("11_broken_glass_shards", 2, 8, "Broken glass", "Bris / éclat de verre", "flat", 0.003, b_broken_glass)

    # --- CLASS 3: METAL (4 models) ---
    def b_can_intact(bm):
        prof = [
            (0.025, 0.0), (0.033, 0.008), (0.033, 0.045), (0.0332, 0.068),
            (0.033, 0.104), (0.028, 0.114), (0.029, 0.116), (0.025, 0.113),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 1, 2, 1, 0, 0, 0], seed=51)
        return [mats["alu_bare"], mats["can_red"], mats["can_white"]], (math.pi * 0.5, 0, 0), True

    register("12_metal_can_intact", 3, 9, "Metal can", "Canette en métal", "roll", 0.009, b_can_intact)

    def b_can_crushed(bm):
        prof = [
            (0.025, 0.0), (0.033, 0.008), (0.033, 0.046), (0.033, 0.066),
            (0.033, 0.104), (0.028, 0.114), (0.029, 0.116), (0.025, 0.113),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 1, 0, 1, 0, 0, 0], crush=0.76, seed=52)
        return [mats["alu_bare"], mats["can_blue"]], (math.pi * 0.5, 0, 0), True

    register("13_metal_can_crushed", 3, 9, "Metal can", "Canette en métal", "flat", 0.006, b_can_crushed)

    def b_tin_can(bm):
        prof = [
            (0.037, 0.0), (0.0385, 0.006), (0.038, 0.015), (0.0385, 0.035),
            (0.038, 0.055), (0.0385, 0.075), (0.038, 0.098), (0.039, 0.108), (0.036, 0.110),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 1, 1, 1, 0, 0], seed=53)
        return [mats["alu_bare"], mats["tin_label"]], (math.pi * 0.5, 0, 0), True

    register("14_metal_tin_food_can", 3, 9, "Metal can", "Canette en métal", "roll", 0.010, b_tin_can)

    def b_metal_scrap(bm):
        add_box(bm, (0.34, 0.085, 0.014), (0, 0, 0.007), mat_idx=0)
        add_box(bm, (0.11, 0.085, 0.095), (-0.115, 0, 0.050), rot=(0, 0.22, 0), mat_idx=0)
        add_box(bm, (0.22, 0.022, 0.022), (0.05, 0.02, 0.024), rot=(0, 0, 0.18), mat_idx=1)
        return [mats["scrap_rust"], mats["alu_bare"]], (0, 0, 0), False

    register("15_metal_scrap_parts", 3, 10, "Metal parts", "Pièces métalliques", "flat", 0.008, b_metal_scrap)

    # --- CLASS 4: OTHER (3 models) ---
    def b_rope_teal(bm):
        create_rope_coil(bm, 0.22, 0.011, 3.0, 0.026, seed=61)
        return [mats["rope_teal"]], (0, 0, 0), True

    register("16_marine_rope_coil_teal", 4, 19, "Ropes", "Cordes", "drape", 0.007, b_rope_teal)

    def b_rope_hemp(bm):
        create_rope_coil(bm, 0.26, 0.013, 2.6, 0.024, seed=62)
        return [mats["rope_hemp"]], (0, 0, 0), True

    register("17_marine_rope_hemp", 4, 19, "Ropes", "Cordes", "drape", 0.007, b_rope_hemp)

    def b_flipflop(bm):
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
        return [mats["flipflop_sole"], mats["flipflop_strap"]], (0, 0, 0), True

    register("18_rubber_flipflop", 4, 19, "Ropes / Rubber debris", "Autres déchets (tong)", "flat", 0.005, b_flipflop)

    # --- CLASS 5: PLASTIC (8 models across all 6 sub-classes) ---
    def b_pet_1500(bm):
        prof = [
            (0.037, 0.0), (0.044, 0.014), (0.044, 0.055), (0.041, 0.066),
            (0.044, 0.078), (0.044, 0.095), (0.0445, 0.175), (0.042, 0.205),
            (0.034, 0.242), (0.015, 0.282), (0.018, 0.286), (0.016, 0.290), (0.016, 0.310),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 0, 0, 0, 1, 0, 0, 0, 2, 2, 2], seed=71)
        return [mats["pet_blue"], mats["pet_label"], mats["pet_cap_blue"]], (math.pi * 0.5, 0, 0), True

    register("19_plastic_bottle_1500ml", 5, 1, "Plastic bottle", "Bouteille en plastique", "roll", 0.012, b_pet_1500)

    def b_pet_500_crushed(bm):
        prof = [
            (0.028, 0.0), (0.033, 0.010), (0.033, 0.055), (0.0335, 0.115),
            (0.033, 0.135), (0.025, 0.168), (0.014, 0.192), (0.015, 0.210),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0, 2], crush=0.68, seed=72)
        return [mats["pet_green"], mats["cb_white"], mats["pet_cap_blue"]], (math.pi * 0.5, 0, 0), True

    register("20_plastic_bottle_crushed", 5, 1, "Plastic bottle", "Bouteille en plastique", "flat", 0.008, b_pet_500_crushed)

    def b_bottle_cap(bm):
        prof = [(0.015, 0.0), (0.0156, 0.004), (0.0155, 0.014), (0.014, 0.016)]
        create_lathe(bm, prof, segments=24, seed=73)
        return [mats["pet_cap_red"]], (0, 0, 0), True

    register("21_plastic_bottle_cap", 5, 2, "Bottle cap", "Bouchon de bouteille", "flat", 0.003, b_bottle_cap)

    def b_bag_black(bm):
        create_crumpled_sheet(bm, 0.28, 0.22, 0.155, seed=74)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.004)
        return [mats["bag_black"]], (0, 0, 0), True

    register("22_plastic_bag_black", 5, 3, "Plastic bag", "Sac en plastique", "drape", 0.008, b_bag_black)

    def b_bag_blue(bm):
        create_crumpled_sheet(bm, 0.23, 0.18, 0.125, seed=75)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.004)
        return [mats["bag_blue"]], (0, 0, 0), True

    register("23_plastic_bag_blue", 5, 3, "Plastic bag", "Sac en plastique", "drape", 0.007, b_bag_blue)

    def b_wrapper(bm):
        bmesh.ops.create_grid(bm, x_segments=14, y_segments=10, size=0.115)
        for v in bm.verts:
            v.co.y *= 0.68
            v.co.z = 0.012 + 0.012 * math.sin(v.co.x * 36.0) * math.cos(v.co.y * 32.0)
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.002)
        return [mats["wrapper_foil"]], (0, 0, 0), True

    register("24_plastic_wrapper_foil", 5, 4, "Plastic wrapper", "Emballage en plastique", "flat", 0.004, b_wrapper)

    def b_cup(bm):
        prof = [
            (0.027, 0.0), (0.029, 0.005), (0.035, 0.055), (0.037, 0.075),
            (0.040, 0.110), (0.043, 0.115), (0.038, 0.112),
        ]
        create_lathe(bm, prof, segments=32, mat_indices=[0, 0, 1, 0, 0, 0], crush=0.32, seed=77)
        return [mats["cup_white"], mats["pet_label"]], (math.pi * 0.5, 0, 0), True

    register("25_plastic_cup_disposable", 5, 5, "Plastic cup", "Gobelet en plastique", "roll", 0.007, b_cup)

    def b_other_plastic(bm):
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
        return [mats["crate_blue"], mats["crate_dark"]], (0, 0, 0), False

    register("26_plastic_crate_container", 5, 6, "Other plastic", "Autre format de plastique", "box", 0.015, b_other_plastic)

    # --- CLASS 6: WOOD (3 models) ---
    def b_wood_crate(bm):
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
        return [mats["wood_crate"], mats["wood_dark"]], (0, 0, 0), False

    register("27_wooden_fish_crate", 6, 16, "Wooden box", "Boîte en bois", "box", 0.015, b_wood_crate)

    def b_wood_planks(bm):
        add_box(bm, (0.62, 0.11, 0.026), (0, 0, 0.013), mat_idx=0)
        add_box(bm, (0.40, 0.085, 0.022), (0.05, 0.08, 0.024), rot=(0.04, 0.03, 0.42), mat_idx=1)
        return [mats["wood_crate"], mats["wood_plank"]], (0, 0, 0), False

    register("28_wood_planks_pieces", 6, 17, "Wood pieces", "Tronçons de bois", "flat", 0.008, b_wood_planks)

    def b_wood_trunk(bm):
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
        return [mats["wood_bark"], mats["wood_cut"]], (0, 0, 0), True

    register("29_tree_trunk_section", 6, 18, "Tree trunk sections", "Tronçons d'arbre", "roll", 0.025, b_wood_trunk)

    return by_class, all_protos


# =============================================================================
# VARIABLE-DENSITY HOTSPOT SPAWNER (Natural Thrown Rotations & Surface Grounding)
# =============================================================================
def spawn_trash_instance(proto_entry, idx, x, y, subcol, local_rng, forced_buried=None):
    src = proto_entry["obj"]
    obj = bpy.data.objects.new(f"Litter_{idx:03d}_{proto_entry['proto_id']}", src.data)
    gid = proto_entry["gid"]
    obj.pass_index = gid

    # Natural slight real-world size variation (+-10%) while preserving metric scale (1 BU = 1 m)
    sc = local_rng.uniform(0.92, 1.12)
    obj.scale = (sc, sc, sc)

    # Natural thrown random rotations depending on resting geometry
    rm = proto_entry["rest_mode"]
    yaw = local_rng.uniform(0.0, 2.0 * math.pi)
    if rm == "roll":
        # Bottles/cans/logs lying naturally on their side, rolled randomly around their long axis
        extra = (local_rng.uniform(-0.14, 0.14), local_rng.uniform(-0.18, 0.18), 0.0)
    elif rm == "box":
        # Open crates/boxes mostly upright, ~20% tipped slightly or tossed on side
        if local_rng.random() < 0.22:
            extra = (local_rng.choice([math.pi * 0.5, -math.pi * 0.5]) + local_rng.uniform(-0.12, 0.12),
                     local_rng.uniform(-0.15, 0.15), 0.0)
        else:
            extra = (local_rng.uniform(-0.10, 0.10), local_rng.uniform(-0.10, 0.10), 0.0)
    elif rm == "drape":
        extra = (local_rng.uniform(-0.08, 0.08), local_rng.uniform(-0.08, 0.08), 0.0)
    else:
        extra = (local_rng.uniform(-0.12, 0.12), local_rng.uniform(-0.12, 0.12), 0.0)

    partly_buried = forced_buried if forced_buried is not None else (local_rng.random() < 0.16)
    sink = proto_entry["default_sink"] * sc + (0.022 if partly_buried else 0.0)

    place_on_sand(obj, x, y, sink=sink, yaw=yaw, tilt_align=0.94, extra_euler=extra)

    obj["proto_id"] = proto_entry["proto_id"]
    obj["global_class_id"] = gid
    obj["global_class"] = GLOBAL_CLASSES[gid][0]
    obj["sub_class_id"] = proto_entry["sub_id"]
    obj["sub_class"] = proto_entry["sub_en"]
    obj["sub_class_fr"] = proto_entry["sub_fr"]
    obj["partly_buried"] = bool(partly_buried)
    subcol.objects.link(obj)

    return obj, {
        "name": obj.name,
        "proto_id": proto_entry["proto_id"],
        "global_class_id": gid,
        "global_class": GLOBAL_CLASSES[gid][0],
        "sub_class_id": proto_entry["sub_id"],
        "sub_class": proto_entry["sub_en"],
        "sub_class_fr": proto_entry["sub_fr"],
        "dimensions_cm": proto_entry["dims_cm"],
        "location": [round(v, 3) for v in obj.location],
        "partly_buried": bool(partly_buried),
    }


def compute_stone_crevices(stone_records, area_cfg, local_rng):
    """
    Computes natural physical pockets BETWEEN adjacent limestone stones and tucked beside
    coastal boulders inside area_cfg so trash can rest organically wedged among stones.
    """
    x_min, x_max = area_cfg["x_min"], area_cfg["x_max"]
    y_min, y_max = area_cfg["y_min"], area_cfg["y_max"]

    in_area = []
    for sx, sy, sr, cid in stone_records:
        y_rel = sy - shoreline_offset(sx)
        if (x_min - 1.5) <= sx <= (x_max + 1.5) and (y_min - 1.5) <= y_rel <= (y_max + 1.5) and sr >= 0.14:
            in_area.append((sx, sy, sr, cid))

    crevices = []
    n = len(in_area)
    # 1. Midpoint gaps directly BETWEEN neighboring stones (0.20 m .. 1.65 m surface-to-surface gap)
    for i in range(n):
        x1, y1, r1, _ = in_area[i]
        for j in range(i + 1, n):
            x2, y2, r2, _ = in_area[j]
            d = math.hypot(x2 - x1, y2 - y1)
            gap = d - (r1 + r2)
            if 0.18 <= gap <= 1.65:
                # Weighted midpoint slightly toward the surface gap center
                t = (r1 + 0.5 * gap) / max(1e-4, d)
                mx = x1 + (x2 - x1) * t + local_rng.uniform(-0.10, 0.10)
                my = y1 + (y2 - y1) * t + local_rng.uniform(-0.10, 0.10)
                my_rel = my - shoreline_offset(mx)
                if x_min <= mx <= x_max and y_min <= my_rel <= y_max:
                    crevices.append((mx, my, gap))
    # 2. Tucked pockets immediately alongside medium/large boulders
    for sx, sy, sr, _ in in_area:
        if sr >= 0.28:
            for _ in range(2):
                ang = local_rng.uniform(0, 2.0 * math.pi)
                offset = sr + local_rng.uniform(0.18, 0.45)
                px = sx + offset * math.cos(ang)
                py = sy + offset * math.sin(ang)
                py_rel = py - shoreline_offset(px)
                if x_min <= px <= x_max and y_min <= py_rel <= y_max:
                    crevices.append((px, py, 0.55))

    local_rng.shuffle(crevices)
    return crevices


def populate_variable_density_trash(by_class, trash_subcols, stone_records, area_cfg, class_counts):
    """
    Redistributes trash naturally across the ENTIRE selected area AND traps ~34% of litter
    between and beside the Rejiche coastal limestone stones:
      - Foreground multi-material + stone-crevice showcase cluster around (0.0, 11.6)
      - ~34% wedged directly BETWEEN stones across all 11 rocky patches
      - ~40% across 8 variable-density coastal hotspots spanning west-to-east & shore-to-dunes
      - ~26% stratified full-area coastal scatter so every zone along the selected area has litter
    """
    local_rng = random.Random(SEED + 77)
    x_min, x_max = area_cfg["x_min"], area_cfg["x_max"]
    y_min, y_max = area_cfg["y_min"], area_cfg["y_max"]

    # 8 varied-density hotspots covering the entire selected area (X: -48..+48, Y_rel: 2.2..33)
    hotspots = [
        (-40.0,  8.5, 6.5, 4.2, 0.14),   # Far-west shoreline wrack & rocks
        (-30.0, 23.0, 7.0, 5.0, 0.11),   # West backshore sand & stones
        (-18.0, 12.5, 6.5, 4.8, 0.14),   # Mid-west beach cluster
        ( -4.0, 25.0, 6.8, 4.5, 0.11),   # Central backshore dune trap
        (  0.0, 11.6, 5.2, 3.8, 0.13),   # Central rocky foreground pocket
        ( 14.0,  8.0, 6.5, 4.2, 0.13),   # Mid-east wrack & rocks
        ( 26.0, 18.5, 7.2, 5.2, 0.13),   # East mid-beach cluster
        ( 40.0, 12.0, 6.2, 5.0, 0.11),   # Far-east coastal pocket
    ]

    placed_xy = []  # (x, y, item_radius)
    records = []
    idx = 0

    def proto_radius(proto_entry):
        dims = proto_entry["dims_cm"]
        return max(0.06, 0.5 * math.hypot(dims[0], dims[1]) / 100.0)

    def is_clear(x, y, item_r=0.18, min_trash_gap=0.38, rock_margin=0.05):
        for px, py, pr in placed_xy:
            if math.hypot(x - px, y - py) < (pr + item_r + min_trash_gap):
                return False
        for sx, sy, sr, _ in stone_records:
            # Exact non-clipping stone clearance (allows snug crevice placement with zero overlap!)
            if math.hypot(x - sx, y - sy) < (sr * 1.03 + item_r * 1.02 + rock_margin):
                return False
        return True

    # 1. Seed natural foreground multi-material trash nestled cleanly BETWEEN the foreground stones
    showcase_specs = [
        (5, "22_plastic_bag_black",     -0.54, 11.36),  # Wedged cleanly between western & central stones
        (3, "12_metal_can_intact",       0.08, 11.12),  # Between central & front stones
        (3, "13_metal_can_crushed",      0.66, 11.52),  # Between right-center stones
        (2, "09_glass_bottle_green",    -0.96, 11.15),  # Nestled between western stones
        (5, "19_plastic_bottle_1500ml",  0.34, 11.24),  # Between center & right stones
        (1, "07_fabric_beach_towel",    -1.08, 10.12),  # Draped in front of western stones
        (0, "01_cardboard_box_open",     1.08, 11.34),  # Resting cleanly between eastern stones (zero overlap)
        (6, "27_wooden_fish_crate",     -1.66, 12.32),  # Beside northwestern stones
        (4, "16_marine_rope_coil_teal",  0.88, 12.22),  # Between upper-right stones
        (4, "18_rubber_flipflop",       -0.06, 12.26),  # Wedged between (-0.42,12.22) and (0.38,12.15)
        (5, "23_plastic_bag_blue",       0.20, 12.78),  # Tucked behind central stones
        (5, "24_plastic_wrapper_foil",  -0.78, 12.24),  # Cleanly between (-1.12,11.75) and (-0.42,12.22)
        (0, "05_cigarette_pack",        -0.36, 11.04),  # Near green bottle & stone
        (2, "10_glass_bottle_amber",     0.95, 10.48),  # Between (0.45,10.58) and (1.42,10.75)
    ]
    remaining_counts = dict(class_counts)
    for gid, p_id, sx, sy_rel in showcase_specs:
        if remaining_counts.get(gid, 0) <= 0:
            continue
        proto = next((p for p in by_class[gid] if p["proto_id"] == p_id), by_class[gid][0])
        ir = proto_radius(proto)
        wx = sx
        wy = shoreline_offset(wx) + sy_rel
        # Nudge slightly if needed to guarantee zero stone clipping
        if not is_clear(wx, wy, item_r=ir, min_trash_gap=0.06, rock_margin=0.03):
            for _ in range(24):
                cand_x = sx + local_rng.uniform(-0.22, 0.22)
                cand_y = shoreline_offset(cand_x) + sy_rel + local_rng.uniform(-0.22, 0.22)
                if is_clear(cand_x, cand_y, item_r=ir, min_trash_gap=0.06, rock_margin=0.03):
                    wx, wy = cand_x, cand_y
                    break
        _, rec = spawn_trash_instance(proto, idx, wx, wy, trash_subcols[gid], local_rng, forced_buried=False)
        rec["between_stones"] = True
        placed_xy.append((wx, wy, ir))
        records.append(rec)
        remaining_counts[gid] -= 1
        idx += 1

    # 2. Compute natural crevices BETWEEN stones across the full selected area
    crevices = compute_stone_crevices(stone_records, area_cfg, local_rng)
    crevice_cursor = 0

    # 3. Build remaining spawn queue interleaved across all 7 classes & 29 prototypes
    spawn_queue = []
    for gid in range(7):
        cnt = max(0, int(remaining_counts.get(gid, 0)))
        protos = by_class[gid]
        for k in range(cnt):
            spawn_queue.append(protos[k % len(protos)])
    local_rng.shuffle(spawn_queue)

    # Stratified grid cells across the entire selected area for rock-free open-sand coverage
    n_gx, n_gy = 14, 5
    grid_cells = [(ix, iy) for ix in range(n_gx) for iy in range(n_gy)]
    local_rng.shuffle(grid_cells)
    grid_cursor = 0
    cell_w = (x_max - x_min) / n_gx
    cell_h = (y_max - y_min) / n_gy

    def is_open_sand(x, y, rock_clear=1.9):
        for sx, sy, sr, _ in stone_records:
            if sr >= 0.16 and math.hypot(x - sx, y - sy) < (sr + rock_clear):
                return False
        return True

    hs_weights = [h[4] for h in hotspots]
    for proto in spawn_queue:
        ir = proto_radius(proto)
        chosen = None
        in_crevice = False
        roll = local_rng.random()

        # ~27% placed directly BETWEEN / nestled beside limestone stones (~75-80 items incl. showcase)
        if roll < 0.27 and crevice_cursor < len(crevices):
            for _ in range(min(30, len(crevices) - crevice_cursor)):
                cx, cy, gap = crevices[crevice_cursor]
                crevice_cursor += 1
                if ir * 1.4 <= gap + 0.25 and is_clear(cx, cy, item_r=ir, min_trash_gap=0.18, rock_margin=0.04):
                    chosen = (cx, cy)
                    in_crevice = True
                    break

        # ~38% specifically targeting rock-free open-sand stretches across every sector of the selected area!
        if chosen is None and roll < 0.65:
            for rock_buf, min_gap in ((2.1, 0.75), (1.4, 0.50), (0.6, 0.30)):
                for _ in range(32):
                    gx, gy = grid_cells[grid_cursor % len(grid_cells)]
                    grid_cursor += 1
                    tx = x_min + (gx + local_rng.uniform(0.08, 0.92)) * cell_w
                    ty_rel = y_min + (gy + local_rng.uniform(0.08, 0.92)) * cell_h
                    ty = shoreline_offset(tx) + ty_rel
                    if is_open_sand(tx, ty, rock_clear=rock_buf) and is_clear(tx, ty, item_r=ir, min_trash_gap=min_gap):
                        chosen = (tx, ty)
                        break
                if chosen is not None:
                    break

        # ~35% (and fallback) across 8 variable-density coastal hotspots spanning west-to-east & shore-to-dunes
        if chosen is None:
            for min_gap in (0.48, 0.28, 0.14):
                for _ in range(28):
                    cx, cy_rel, sx, sy, _ = local_rng.choices(hotspots, weights=hs_weights, k=1)[0]
                    tx = max(x_min, min(x_max, local_rng.gauss(cx, sx)))
                    ty_rel = max(y_min, min(y_max, local_rng.gauss(cy_rel, sy)))
                    ty = shoreline_offset(tx) + ty_rel
                    if is_clear(tx, ty, item_r=ir, min_trash_gap=min_gap):
                        chosen = (tx, ty)
                        break
                if chosen is not None:
                    break

        if chosen is None:
            tx = local_rng.uniform(x_min, x_max)
            ty = shoreline_offset(tx) + local_rng.uniform(y_min, y_max)
            chosen = (tx, ty)

        _, rec = spawn_trash_instance(proto, idx, chosen[0], chosen[1], trash_subcols[proto["gid"]], local_rng)
        rec["between_stones"] = in_crevice
        placed_xy.append((chosen[0], chosen[1], ir))
        records.append(rec)
        idx += 1

    return records


def build_selection_area_guide(area_cfg, col):
    """Viewport-only wireframe boundary showing the active litter selection zone (never renders!)."""
    bm = bmesh.new()
    x0, x1 = area_cfg["x_min"], area_cfg["x_max"]
    y0, y1 = area_cfg["y_min"], area_cfg["y_max"]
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

    mesh = bpy.data.meshes.new("Selection_Area_Guide_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Selection_Area_Guide", mesh)
    obj.hide_render = True
    obj.display_type = "WIRE"
    obj.show_in_front = True
    col.objects.link(obj)
    return obj


# =============================================================================
# STATIC INSPECTION CAMERAS (NO DRONE RIG / NO FLIGHT PATH)
# =============================================================================
def build_static_cameras(col, scene):
    def add_cam(name, focal_mm, loc, target):
        cd = bpy.data.cameras.new(name)
        cd.lens = focal_mm
        cd.sensor_width = 36.0
        cd.clip_start = 0.08
        cd.clip_end = 2600.0
        co = bpy.data.objects.new(name, cd)
        co.location = loc
        direction = Vector(target) - Vector(loc)
        co.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        col.objects.link(co)
        return co

    # 1. Wide Establishing Coastal Overview of Rejiche Beach (sea + Posidonia + hotspots + dunes)
    cam_overview = add_cam(
        "Cam_Overview_Rejiche", focal_mm=26.0,
        loc=(-58.0, -20.0, 17.5), target=(4.0, 15.0, 1.5),
    )
    # 2. High Wide Top-Down showing variable-density hotspots across the beach
    cam_top_wide = add_cam(
        "Cam_TopDown_Wide", focal_mm=24.0,
        loc=(0.0, 14.5, 42.0), target=(0.0, 14.5, 1.0),
    )
    # 3. Medium Top-Down over central hotspot (12 m AGL nadir UAV perspective, static camera)
    zc = beach_height(0.0, 11.5)
    cam_top_hot = add_cam(
        "Cam_TopDown_Hotspot", focal_mm=30.0,
        loc=(0.0, 11.5, zc + 10.0), target=(0.0, 11.5, zc),
    )
    # 4. Close-Up Multi-Material Physics Showcase (proving metal vs glass vs black bag vs cardboard vs wood)
    cam_closeup = add_cam(
        "Cam_Trash_Closeup", focal_mm=42.0,
        loc=(-0.15, 7.6, zc + 2.45), target=(-0.10, 11.45, zc + 0.08),
    )

    scene.camera = cam_overview
    return {
        "overview": cam_overview,
        "top_wide": cam_top_wide,
        "top_hotspot": cam_top_hot,
        "closeup": cam_closeup,
    }


# =============================================================================
# RENDER ENGINE, VIEW LAYERS & AOVs
# =============================================================================
def configure_render_and_view_layers(scene, proto_col):
    scene.render.engine = "CYCLES"
    try:
        cp = bpy.context.preferences.addons["cycles"].preferences
        cp.compute_device_type = "OPTIX"
        cp.get_devices()
        gpu_found = False
        for d in cp.devices:
            if d.type == "OPTIX":
                d.use = True
                gpu_found = True
            else:
                d.use = False
        scene.cycles.device = "GPU" if gpu_found else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.cycles.samples = 96
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 6

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.0

    vl_specs = [
        ("01_RGB_Environment",      0.0),
        ("02_Thermal_IR_WhiteHot",  1.0),
        ("03_Thermal_IR_Ironbow",   2.0),
        ("04_Semantic_Mask_TUNMED", 3.0),
    ]

    base_vl = scene.view_layers[0]
    base_vl.name = vl_specs[0][0]
    all_vls = [base_vl]
    for name, _ in vl_specs[1:]:
        all_vls.append(scene.view_layers.new(name=name))

    aov_defs = [
        ("Thermal_Temp_Norm", "VALUE"),
        ("Thermal_Ironbow",   "COLOR"),
        ("Emissivity",        "VALUE"),
        ("Semantic_Mask",     "COLOR"),
    ]

    for vl, (_, mode_val) in zip(all_vls, vl_specs):
        vl["sensor_mode"] = float(mode_val)
        vl.use_pass_z = True
        vl.use_pass_object_index = True
        for aov_name, aov_type in aov_defs:
            a = vl.aovs.add()
            a.name = aov_name
            a.type = aov_type
        # Exclude hidden prototype library from every View Layer
        lc = vl.layer_collection.children.get(proto_col.name)
        if lc is not None:
            lc.exclude = True


def embed_controls_panel():
    """Embed rejiche_controls_panel.py into the .blend file with auto-register enabled."""
    if not os.path.exists(PANEL_SCRIPT_PATH):
        return False
    with open(PANEL_SCRIPT_PATH, "r", encoding="utf-8") as f:
        code = f.read()
    txt = bpy.data.texts.new("rejiche_controls_panel.py")
    txt.from_string(code)
    txt.use_module = True
    return True


# =============================================================================
# MAIN ASSEMBLY
# =============================================================================
def main():
    try:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene

        # 1. Shared Solar-Radiative + LWIR Thermal Node Groups & Materials
        build_thermal_env_params_group()
        build_thermal_radiometry_group()
        build_dual_sensor_output_group()
        mats = create_materials()
        setup_world(scene)

        # 2. Scene Collections
        col_protos = make_collection("00_Trash_Prototypes")
        col_env = make_collection("01_Rejiche_Terrain_Sea")
        col_nat = make_collection("02_Rejiche_Natural_BG")
        col_arch = make_collection("03_Rejiche_Coastal_Backdrop")
        col_trash = make_collection("04_TUNMED_Litter_Objects")
        col_cams = make_collection("05_Static_Cameras")

        trash_subcols = {}
        for gid in range(7):
            gname = GLOBAL_CLASSES[gid][0]
            trash_subcols[gid] = make_collection(f"Litter_{gid}_{gname}", parent=col_trash)

        # 3. Seamless Rejiche Beach Terrain & Mediterranean Sea (wide skirts eliminating any horizon seam)
        beach_xs = make_nonuniform_axis(-68.0, 68.0, 180, -1800.0, 1800.0, 38)
        beach_ys = make_nonuniform_axis(-18.0, 62.0, 150, -140.0, 1800.0, 36)
        build_grid_heightfield(
            "Rejiche_Beach_Terrain", beach_xs, beach_ys, beach_height,
            mat=mats["sand"], col=col_env, pass_index=8,
        )

        ocean_xs = make_nonuniform_axis(-68.0, 68.0, 150, -1900.0, 1900.0, 38)
        ocean_ys = make_nonuniform_axis(-40.0, 12.0, 90, -1900.0, 22.0, 36)
        build_grid_heightfield(
            "Mediterranean_Sea_Surface", ocean_xs, ocean_ys, ocean_height,
            mat=mats["ocean"], col=col_env, pass_index=7,
        )

        # 4. Natural Rejiche Backdrop (Posidonia, limestone rocks, dunes, palms, distant villas)
        occupied = build_rejiche_backdrop(mats, col_nat, col_arch)

        # 5. Build All 29 Real-Scale Trash Prototypes & Populate Variable-Density Hotspots
        by_class, all_protos = build_29_trash_prototypes(mats, col_protos)
        records = populate_variable_density_trash(
            by_class, trash_subcols, occupied, DEFAULT_AREA, DEFAULT_CLASS_COUNTS,
        )
        build_selection_area_guide(DEFAULT_AREA, col_env)

        # 6. Static Inspection Cameras ONLY (no drone rig, no flight path)
        build_static_cameras(col_cams, scene)

        # 7. Configure Cycles OptiX GPU + 4 View Layers + Linear AOVs
        configure_render_and_view_layers(scene, col_protos)

        # 8. Embed Interactive Blender N-Panel Script
        panel_embedded = embed_controls_panel()

        bpy.context.view_layer.update()
        bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

        counts_by_global = {GLOBAL_CLASSES[g][0]: 0 for g in range(7)}
        for r in records:
            counts_by_global[r["global_class"]] += 1

        metadata = {
            "site": "Plage de Rejiche (Rejiche Beach), Mahdia, Tunisia",
            "coordinates": {"lat": 35.4670, "lon": 11.0490},
            "blend_file": os.path.basename(BLEND_PATH),
            "blender_version": bpy.app.version_string,
            "dataset_taxonomy": "TUN-MED-MAR-UAV-LITTER (7 global classes, 19 sub-classes, 29 real-scale prototypes)",
            "drone_or_flight_path_included": False,
            "interactive_panel_embedded": panel_embedded,
            "thermal_physics_model": {
                "spectral_band_um": [8.0, 14.0],
                "palette": "YOSEEN Infrared Ironbow",
                "display_window_c": [TEMP_MIN_C, TEMP_MAX_C],
                "default_sun_irradiance_wm2": DEFAULT_SUN_IRRADIANCE,
                "default_ambient_air_c": DEFAULT_AMBIENT_AIR_C,
                "default_sky_temp_c": DEFAULT_SKY_TEMP_C,
                "default_wind_cooling": DEFAULT_WIND_COOLING,
                "sun_elevation_deg": DEFAULT_SUN_ELEV_DEG,
                "sun_azimuth_deg": DEFAULT_SUN_AZIM_DEG,
            },
            "default_area_m": DEFAULT_AREA,
            "distribution_mode": "HOTSPOTS",
            "prototype_count": len(all_protos),
            "counts_by_global_class": counts_by_global,
            "total_litter_objects": len(records),
            "litter_objects": records,
        }
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        between_stones_cnt = sum(1 for r in records if r.get("between_stones"))
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write(
                f"SUCCESS\nBlend: {BLEND_PATH}\nPrototypes: {len(all_protos)}\n"
                f"Coastal Stones: {len(occupied)}\n"
                f"Total Litter: {len(records)} (Between Stones: {between_stones_cnt})\n"
                f"Counts: {counts_by_global}\n"
                f"Panel Embedded: {panel_embedded}\n"
            )
    except Exception as exc:
        import traceback
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write("ERROR\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
