"""Standalone Blender 4.5 white-model (+ optional metric Z-depth) renderer.

Does NOT require MAVE installed. Automatically configures Cycles GPU (OptiX, CUDA, HIP,
or Apple Metal) when available and gracefully falls back to CPU/EEVEE on laptops.

Environment variables:
    WB_SIZE="W H"       Target output resolution (even dimensions).
    WB_SAMPLES="N"      Optional Cycles samples override (e.g. for fast CPU previews).
    WB_DEPTH_DIR="..."  If set, also exports normalized inverse-depth PNGs (near=white, far=black)
                        from Blender's exact 3D Z-buffer for depth-conditioned renderers (e.g. Wan-VACE).

Usage:
    blender --background scene.blend --python render_whitemodel_bl.py -- <out_dir>
"""
import os
import sys
from pathlib import Path

import bpy

args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
if not args:
    raise SystemExit("Usage: render_whitemodel_bl.py -- <out_dir>")

out_dir = Path(args[0])
frames_dir = out_dir / "frames"
frames_dir.mkdir(parents=True, exist_ok=True)

scene = bpy.context.scene


def _configure_cycles_device():
    if scene.render.engine != "CYCLES":
        return
    if os.environ.get("WB_FORCE_CPU", "0") == "1":
        scene.cycles.device = "CPU"
        return
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.refresh_devices()
        except (TypeError, ValueError, RuntimeError):
            continue
        matching = [d for d in prefs.devices if d.type == kind]
        if matching:
            for d in prefs.devices:
                d.use = d.type == kind
            scene.cycles.device = "GPU"
            print(f"[render_whitemodel_bl] Using Cycles GPU backend: {kind} ({len(matching)} device(s))")
            return
    scene.cycles.device = "CPU"
    print("[render_whitemodel_bl] No Cycles GPU found; rendering on CPU.")


_configure_cycles_device()

if os.environ.get("WB_SAMPLES") and scene.render.engine == "CYCLES":
    scene.cycles.samples = max(1, int(os.environ["WB_SAMPLES"]))

if os.environ.get("WB_SIZE"):
    rx, ry = (int(v) for v in os.environ["WB_SIZE"].split())
    scene.render.resolution_x = rx
    scene.render.resolution_y = ry
    scene.render.resolution_percentage = 100

scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(frames_dir / "frame_")

# Optional metric Z-depth compositor pass (near=bright, far=dark — matches Depth Anything / Wan-VACE convention)
depth_dir = os.environ.get("WB_DEPTH_DIR", "").strip()
if depth_dir:
    depth_path = Path(depth_dir)
    depth_path.mkdir(parents=True, exist_ok=True)
    bpy.context.view_layer.use_pass_z = True

    if hasattr(scene, "node_tree") and not hasattr(scene, "compositing_node_group"):
        # Blender 4.x LTS compositor API
        scene.use_nodes = True
        tree = scene.node_tree
        nodes = tree.nodes
        links = tree.links
        rl = next((n for n in nodes if n.type == "R_LAYERS"), None) or nodes.new("CompositorNodeRLayers")
        norm = nodes.new("CompositorNodeNormalize")
        invert = nodes.new("CompositorNodeInvert")
        file_out = nodes.new("CompositorNodeOutputFile")
        file_out.base_path = str(depth_path)
        file_out.format.file_format = "PNG"
        file_out.format.color_mode = "BW"
        file_out.file_slots[0].path = "depth_"
        links.new(rl.outputs["Depth"], norm.inputs["Value"])
        links.new(norm.outputs["Value"], invert.inputs["Color"])
        links.new(invert.outputs["Color"], file_out.inputs[0])
    else:
        # Blender 5.x compositor node group API
        tree = getattr(scene, "compositing_node_group", None)
        if tree is None:
            tree = bpy.data.node_groups.new("VecodeDepthCompositor", "CompositorNodeTree")
            scene.compositing_node_group = tree
        nodes = tree.nodes
        links = tree.links
        rl = next((n for n in nodes if n.type == "R_LAYERS"), None) or nodes.new("CompositorNodeRLayers")
        # Preserve main RGB output via Group Output socket
        if not any(it.in_out == "OUTPUT" for it in tree.interface.items_tree):
            tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        grp_out = next((n for n in nodes if n.type == "GROUP_OUTPUT"), None) or nodes.new("NodeGroupOutput")
        links.new(rl.outputs["Image"], grp_out.inputs[0])

        norm = nodes.new("CompositorNodeNormalize")
        invert = nodes.new("CompositorNodeInvert")
        file_out = nodes.new("CompositorNodeOutputFile")
        file_out.directory = str(depth_path)
        file_out.file_name = ""
        if hasattr(file_out.format, "media_type"):
            file_out.format.media_type = "IMAGE"
        file_out.format.file_format = "PNG"
        file_out.format.color_mode = "BW"
        if hasattr(file_out, "file_output_items"):
            if len(file_out.file_output_items) == 0:
                file_out.file_output_items.new("RGBA", name="depth_")
            else:
                file_out.file_output_items[0].name = "depth_"
        links.new(rl.outputs["Depth"], norm.inputs["Value"])
        links.new(norm.outputs["Value"], invert.inputs["Color"])
        links.new(invert.outputs["Color"], file_out.inputs[0])

    print(f"[render_whitemodel_bl] Enabled exact 3D Z-depth pass -> {depth_path}")

bpy.ops.render.render(animation=True)
print(f"[render_whitemodel_bl] Done rendering frames {scene.frame_start}..{scene.frame_end} -> {frames_dir}")
