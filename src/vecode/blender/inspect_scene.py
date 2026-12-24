"""Blender-side script: inspect objects, bboxes, camera samples, and keyframes -> scene_info.json.

Run inside Blender:
    blender --background scene.blend --python inspect_scene.py -- scene_info.json
"""
import json
import sys
import bpy
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
out_json = args[0] if args else "scene_info.json"

scene = bpy.context.scene
cam = scene.camera


def obj_bbox(obj):
    if obj.type != "MESH" or not obj.bound_box:
        return None
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    return {
        "min": [round(min(p[i] for p in pts), 3) for i in range(3)],
        "max": [round(max(p[i] for p in pts), 3) for i in range(3)],
        "center": [round(sum(p[i] for p in pts) / 8.0, 3) for i in range(3)],
        "size": [round(max(p[i] for p in pts) - min(p[i] for p in pts), 3) for i in range(3)],
    }


def keyframes_info(obj):
    ad = obj.animation_data
    if not ad or not ad.action:
        return {}
    out = {}
    fcurves = getattr(ad.action, "fcurves", None)
    if fcurves is None and hasattr(ad.action, "layers"):
        # Blender 4.4+/4.5 slotted actions
        fcurves = []
        for layer in ad.action.layers:
            for strip in layer.strips:
                for bag in getattr(strip, "channelbags", []):
                    fcurves.extend(bag.fcurves)
    for fc in (fcurves or []):
        dp = fc.data_path
        pts = [int(round(kp.co.x)) for kp in fc.keyframe_points]
        out.setdefault(dp, []).append({
            "idx": fc.array_index,
            "n_keys": len(pts),
            "min_f": min(pts) if pts else None,
            "max_f": max(pts) if pts else None,
        })
    return out


cam_samples = []
if cam:
    f0, f1 = scene.frame_start, scene.frame_end
    sample_fs = sorted(set([f0, (f0 + f1) // 2, f1]))
    for f in sample_fs:
        scene.frame_set(f)
        bpy.context.view_layer.update()
        cam_samples.append({
            "frame": f,
            "location": [round(v, 3) for v in cam.matrix_world.translation],
            "rotation_euler_deg": [round(v * 57.2958, 2) for v in cam.matrix_world.to_euler()],
            "lens_mm": round(float(cam.data.lens), 2),
        })
    scene.frame_set(f0)

objs = []
for obj in bpy.data.objects:
    objs.append({
        "name": obj.name,
        "type": obj.type,
        "collections": [c.name for c in obj.users_collection],
        "location": [round(v, 3) for v in obj.location],
        "rotation_euler_deg": [round(v * 57.2958, 2) for v in obj.rotation_euler],
        "scale": [round(v, 3) for v in obj.scale],
        "bbox": obj_bbox(obj),
        "has_animation": bool(obj.animation_data and obj.animation_data.action),
        "keyframes": keyframes_info(obj),
    })

info = {
    "frame_start": scene.frame_start,
    "frame_end": scene.frame_end,
    "fps": scene.render.fps / max(scene.render.fps_base, 1e-6),
    "resolution": [scene.render.resolution_x, scene.render.resolution_y],
    "active_camera": cam.name if cam else None,
    "camera_samples": cam_samples,
    "num_objects": len(objs),
    "objects": objs,
}
with open(out_json, "w") as f:
    json.dump(info, f, indent=2)
cam_name = info["active_camera"]
print(f"INSPECTED {len(objs)} objects, frames {scene.frame_start}..{scene.frame_end}, cam={cam_name} -> {out_json}")
