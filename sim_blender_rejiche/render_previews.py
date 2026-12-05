"""
Render Verification Previews for Rejiche Beach Physics-Based Thermal World (Blender 5.3+)
=========================================================================================
Renders 10 Cycles GPU OptiX verification images covering RGB, YOSEEN Ironbow LWIR,
White-Hot LWIR, and 7-class TUN-MED semantic mask across overview, wide top-down,
hotspot nadir, and multi-material close-up cameras.
"""

import os
import traceback
import bpy

ROOT = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(ROOT, "rejiche_beach_sim.blend")
OUT_DIR = os.path.join(ROOT, "previews")
LOG_PATH = os.path.join(ROOT, "_render_log.txt")
os.makedirs(OUT_DIR, exist_ok=True)


def render_view(scene, cam_name, vl_name, filename, samples=48, res=(1024, 576)):
    cam = bpy.data.objects[cam_name]
    scene.camera = cam
    for layer in scene.view_layers:
        layer.use = (layer.name == vl_name)
    if bpy.context.window is not None:
        bpy.context.window.view_layer = scene.view_layers[vl_name]

    is_rgb = (vl_name == "01_RGB_Environment")
    scene.view_settings.view_transform = "AgX" if is_rgb else "Standard"
    scene.view_settings.exposure = 0.0
    scene.cycles.use_denoising = is_rgb
    scene.cycles.samples = samples if is_rgb else 16
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]

    out_path = os.path.join(OUT_DIR, filename)
    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)
    return out_path


def main():
    try:
        bpy.ops.wm.open_mainfile(filepath=BLEND_PATH)
        scene = bpy.context.scene

        jobs = [
            ("Cam_Overview_Rejiche", "01_RGB_Environment",      "01_overview_rgb.png",             64),
            ("Cam_Overview_Rejiche", "03_Thermal_IR_Ironbow",   "02_overview_thermal_ironbow.png", 24),
            ("Cam_TopDown_Wide",     "01_RGB_Environment",      "03_topdown_wide_rgb.png",         56),
            ("Cam_TopDown_Wide",     "03_Thermal_IR_Ironbow",   "04_topdown_wide_ironbow.png",     24),
            ("Cam_TopDown_Hotspot",  "01_RGB_Environment",      "05_hotspot_rgb.png",              56),
            ("Cam_TopDown_Hotspot",  "03_Thermal_IR_Ironbow",   "06_hotspot_ironbow.png",          24),
            ("Cam_TopDown_Hotspot",  "02_Thermal_IR_WhiteHot",  "07_hotspot_whitehot.png",         24),
            ("Cam_TopDown_Hotspot",  "04_Semantic_Mask_TUNMED", "08_hotspot_semantic.png",         16),
            ("Cam_Trash_Closeup",    "01_RGB_Environment",      "09_closeup_rgb.png",              72),
            ("Cam_Trash_Closeup",    "03_Thermal_IR_Ironbow",   "10_closeup_thermal_ironbow.png",  28),
        ]

        done = []
        for cam_name, vl_name, fname, smp in jobs:
            p = render_view(scene, cam_name, vl_name, fname, samples=smp)
            done.append(p)

        # Also test that rejiche_controls_panel registers cleanly & can toggle solar irradiance
        txt = bpy.data.texts.get("rejiche_controls_panel.py")
        panel_ok = False
        if txt is not None:
            ns = {}
            exec(txt.as_string(), ns)
            ns["register"]()
            s = scene.rejiche_sim
            # Quick sanity test of Night solar preset (sun_irradiance -> 0 W/m2)
            bpy.ops.rejiche.solar_preset(preset="NIGHT")
            render_view(scene, "Cam_Trash_Closeup", "03_Thermal_IR_Ironbow", "11_closeup_night_thermal.png", samples=20)
            bpy.ops.rejiche.solar_preset(preset="NOON")
            panel_ok = True

        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write("SUCCESS\nPanel Verified: " + str(panel_ok) + "\n" + "\n".join(done) + "\n")
    except Exception:
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.write("ERROR\n" + traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
