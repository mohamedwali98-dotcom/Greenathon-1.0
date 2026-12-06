"""Render the drone's nadir camera view over the Rejiche Beach Blender scene (camera frames only, no drone).

    D:/blender/blender.exe -b Cad/blender_rejiche_beach/rejiche_beach_sim.blend -P sim/blender_camera_frames.py -- [N] [GPU]

Flies a straight pass at 5 m above the sand over the densest litter strip (x -28 -> +2 m, y = 11.5 m, the
33-object strip found from rejiche_metadata.json). Writes sim/boards_4up/cam/cam_XX.png at 640x640 (the jury's input).
"""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(bpy.data.filepath).resolve().parents[2]
OUT = ROOT / "sim" / "boards_4up" / "cam"
argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
N = int(argv[0]) if argv else 20
USE_GPU = len(argv) > 1 and argv[1] == "GPU"
ALT_M, Y_M, X0, X1 = 5.0, 11.5, -28.0, 2.0

scene = bpy.context.scene
for layer in scene.view_layers:
    layer.use = layer.name == "01_RGB_Environment"
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU" if USE_GPU else "CPU"
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.view_settings.view_transform = "AgX"
scene.render.resolution_x = scene.render.resolution_y = 640
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

cam_data = bpy.data.cameras.new("DroneNadirCam")
cam_data.lens, cam_data.sensor_width = 24.0, 36.0          # ~83 deg FOV -> ~7.5 m footprint at 5 m
cam = bpy.data.objects.new("DroneNadirCam", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
depsgraph = bpy.context.evaluated_depsgraph_get()
OUT.mkdir(parents=True, exist_ok=True)

for i in range(N):
    x = X0 + (X1 - X0) * i / max(N - 1, 1)
    hit, loc, *_ = scene.ray_cast(depsgraph, Vector((x, Y_M, 60.0)), Vector((0, 0, -1)))
    ground = loc.z if hit else 0.6
    cam.location = (x, Y_M, ground + ALT_M)
    cam.rotation_euler = (0.0, 0.0, -math.pi / 2)              # looking straight down, image top = flight direction
    scene.render.filepath = str(OUT / f"cam_{i:02d}.png")
    bpy.ops.render.render(write_still=True)
    print(f"frame {i + 1}/{N}  x={x:.1f}  ground={ground:.2f}", flush=True)
