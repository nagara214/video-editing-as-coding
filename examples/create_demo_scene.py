"""Generate a lightweight procedural 3D Blender scene (`scene.blend`) for zero-GPU laptop testing.

Run via Blender:
    blender --background --python examples/create_demo_scene.py -- examples/demo_run/scene.blend
"""
import math
import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
out_blend = Path(args[0]) if args else Path("demo_scene.blend")
out_blend.parent.mkdir(parents=True, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = 8
scene.render.resolution_x = 640
scene.render.resolution_y = 360
scene.render.fps = 24
scene.frame_start = 1
scene.frame_end = 24

# Neutral light-grey matte clay material
mat = bpy.data.materials.new("WhiteModelClay")
if bpy.app.version < (5, 0, 0):
    mat.use_nodes = True
bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.node_tree else None
if bsdf:
    bsdf.inputs["Base Color"].default_value = (0.72, 0.72, 0.74, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85

# Ground plane
bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
ground = bpy.context.active_object
ground.name = "GroundPlane"
ground.data.materials.append(mat)

# Moving cube subject
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.5, 0.0, 0.5))
cube = bpy.context.active_object
cube.name = "SubjectCube"
cube.data.materials.append(mat)
cube.keyframe_insert(data_path="location", frame=1)
cube.location = (1.5, 0.0, 0.5)
cube.keyframe_insert(data_path="location", frame=24)

# Static reference sphere
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.5, location=(0.0, 1.8, 0.5))
sphere = bpy.context.active_object
sphere.name = "RefSphere"
sphere.data.materials.append(mat)

# Camera
cam_data = bpy.data.cameras.new("MainCamera")
cam_data.lens = 35.0
cam = bpy.data.objects.new("MainCamera", cam_data)
scene.collection.objects.link(cam)
cam.location = (0.0, -6.0, 2.6)
cam.rotation_euler = (math.radians(70.0), 0.0, 0.0)
scene.camera = cam

# Soft sun light
light_data = bpy.data.lights.new("KeySun", type="SUN")
light_data.energy = 3.0
light = bpy.data.objects.new("KeySun", light_data)
scene.collection.objects.link(light)
light.rotation_euler = (math.radians(45.0), math.radians(15.0), math.radians(30.0))

bpy.ops.wm.save_as_mainfile(filepath=str(out_blend.resolve()))
print(f"DEMO_SCENE_CREATED: {out_blend.resolve()}")
