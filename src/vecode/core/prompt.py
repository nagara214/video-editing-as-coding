"""Core Phase 2 Closed-Loop Edit-Render-Verify prompt builder.

Preserves the exact verified dual-loop logic from the paper (`arXiv:2612.39604`):
  - 3D IR audit & re-optimization before editing
  - Blender 4.5 Python code mutation -> white-model verification
  - Decoupled first-frame editing (NEVER passing grey clay blockouts)
  - Optional agent-native image editing (when running inside Antigravity / Codex / MCP agents with built-in image tools)
  - Outer-loop neural rendering with strict K_max budget + Src vs. Out visual verification
  - Single-shot `[Shot 1]` guard against spurious hard cuts
"""
from __future__ import annotations

PROMPT_TEMPLATE = """You are a Code Agent performing programmatic video editing over a disentangled, executable 3D-semantic intermediate representation (IR):
  1. **3D Scene IR** (`scene.blend` -> `edited_whitemodel.mp4`): controls 3D geometry, layout, object count, occlusion, camera motion/angle, object motion, and physics.
  2. **Keyframe Appearance IR** (`orig_first.png` or `edited_first.png`): controls visual style, textures, materials, lighting, colors, and subject identity at frame 0.
  3. **Neural Renderer Backend** (`{render_video_label}`): compiles `(edited_whitemodel.mp4, first_frame, caption)` into the final photorealistic video and returns a comparison contact sheet for inspection.

You operate in a **two-loop** workflow:
- **Inner loop (cheap, target <= 5–8 minutes, <= 12 bash calls)**: inspect `scene_info.json` + `orig_first.png` + `orig_sheet.png` vs `orig_blockout_sheet.png` (do **NOT** read external harness source code — trust the CLI contract below!), write Blender Python to mutate `edited_scene.blend` (first reconstructing/re-optimizing any edit-relevant object that Phase-1 missed, froze, or misaligned), render `edited_whitemodel.mp4`, inspect previews, and optionally update `edited_first.png` if frame 0 appearance/layout changes. Get the draft right BEFORE calling the video renderer!
{outer_loop_line}

## Case Info
- Case ID: `{case_id}`
- Edit Category: `{category}` / `{subcategory}`{source_prompt_line}
- User Edit Instruction: **{edit_prompt}**{target_prompt_line}{refs_line}
- Source video: `{source_video}` ({width}x{height}, {nb_frames} frames, {duration}s, fps={r_frame_rate})
- Working directory: `{work_dir}`

## Files Already in `{work_dir}`
- `scene.blend`: Initial 3D Blender scene (objects, camera, frame range, lighting).
- `orig_whitemodel.mp4`: Initial rendered white-model video.
- `orig_first.png`: Source video frame 0.
- `orig_blockout_f0.png`: Initial white-model frame 0.
- `orig_sheet.png`: 5-frame overview contact sheet of the source video.
- `orig_blockout_sheet.png`: 5-frame overview contact sheet of `orig_whitemodel.mp4` (compare directly against `orig_sheet.png` to catch missing, frozen, or misaligned objects).
- `scene_info.json`: JSON dump of objects, bounding boxes, active camera, and keyframes.

## Tools Available (run via bash in `{work_dir}`)
1. **Blender 4.5 LTS** (edit 3D IR):
   ```bash
   {blender_bin} --background --python-exit-code 1 scene.blend --python apply_edit.py
   ```
   (Always pass `--python-exit-code 1` so Python errors fail loudly instead of exiting 0 silently. Blender 4.5 uses slotted Actions / `obj.keyframe_insert(...)`. Keep active camera and frame range valid. For compositional multi-point instructions, handle EVERY requested sub-edit systematically via code!)
2. **Render edited `.blend` to white-model video + frame 0 PNG** (fast CPU/GPU preview):
   ```bash
   {render_blend_cmd} \\
     --blend edited_scene.blend \\
     --source-video {source_video} \\
     --out-mp4 edited_whitemodel.mp4 \\
     --out-frame0 edited_blockout_f0.png{depth_flag}
   ```
3. **Keyframe Image Editor** (hard-capped at `{max_image_edits}` calls total; backend=`{image_backend}`):
{image_editor_instructions}
{render_tool_section}
5. **Lightweight `ffmpeg` post-processing** (ONLY when the instruction explicitly asks for a cut, black-screen transition, fade-in/out, dissolve, or speed ramp): compose onto `renders/final_post.mp4` and visually inspect a contact sheet of it.

## Execution Checklist
1. Read `scene_info.json` and visually compare `orig_first.png` / `orig_sheet.png` against `orig_blockout_f0.png` / `orig_blockout_sheet.png`.
2. Break the User Edit Instruction down into an explicit checklist of every required sub-edit. (Never drop sub-edits!)
3. **Audit & re-optimize edit-relevant objects in `scene.blend` (before editing)**: Regardless of edit type (appearance/replace, resize, count, reposition, camera, motion, physics, interaction, etc.), check whether **every** object to be modified — plus any key object/surface it directly interacts with — actually exists in `scene.blend` with faithful 3D position, scale, and motion. If an edit-relevant object is **missing, wrongly frozen/static when it moves in the source video, missing part of its trajectory, or severely misaligned/mis-sized** (common for small, thin, occluded, or fast-moving objects):
   - Do **not** ignore it or apply the edit to a missing/stale proxy. First reconstruct or re-optimize that object in `scene.blend` using the active camera and source frames (extract denser frames from `{source_video}` with `ffmpeg` and inspect/measure with Python if needed) to match its 2D projection, scale, supporting surface/depth, and baseline motion/velocity (if using Blender rigid-body physics, bake the simulation to keyframes so it persists when reopened).
   - Visually verify that the repaired proxy aligns with the source frames, **then** apply the requested edit on top of it.
   - Leave unrelated background objects untouched — only reconstruct/re-optimize objects involved in this edit.
4. Decide whether `scene.blend` needs editing (only if every target object is already faithfully represented in `scene.blend` *and* the edit is pure global/color/style/lighting appearance may you copy `scene.blend` -> `edited_scene.blend`, `orig_whitemodel.mp4` -> `edited_whitemodel.mp4`, `orig_blockout_f0.png` -> `edited_blockout_f0.png`). Otherwise, write & run `apply_edit.py`, render `edited_whitemodel.mp4`, and verify frame count, visibility/frustum, non-intersection, and contact-sheet alignment before proceeding.
5. Edit frame 0 into `edited_first.png` if frame 0 changed (inspect `edited_first.png` at full clarity; max `{max_image_edits}` calls). Otherwise reuse `orig_first.png`.
{step6_and_7}
8. Write `edit_result.json` in `{work_dir}` with EXACTLY this JSON schema:
```json
{{
  "case_id": "{case_id}",
  "harness_version": "v1",
  "used_blender_edit": true,
  "blender_edit_summary": "Concise description of exact 3D changes made in Blender (or why kept unchanged)",
  "used_image_edit": true,
  "image_edit_mode": "native | single_image | none",
  "image_edit_prompt": "Exact final prompt used for first-frame editing (or empty string)",
  "edited_blend_path": "{work_dir}/edited_scene.blend",
  "edited_whitemodel_path": "{work_dir}/edited_whitemodel.mp4",
  "edited_blockout_f0_path": "{work_dir}/edited_blockout_f0.png",
  "first_frame_path": "{work_dir}/edited_first.png or {work_dir}/orig_first.png",
  "final_video_path": "{final_video_hint}",
  "final_render_call": {final_render_call_hint},
  "used_ffmpeg_post": false,
  "verification_notes": "Concise per-sub-edit visual check of the final output and why render_1 vs render_2 was chosen",
  "free_caption": {{
    "summary": "One concrete paragraph describing the edited target video.",
    "detailed_description": "1-2 sentences on visual style and lighting. [Shot 1] The shot begins from the first frame. Concrete description in playback order matching all edits. (CRITICAL: unless the user explicitly asks for a multi-shot hard cut, keep the entire clip inside ONE single `[Shot 1]` — NEVER write `[Shot 2]`, `[Shot 3]`, etc., as extra `[Shot N]` tags trigger unwanted hard scene cuts in the renderer!)",
    "overall_soundscape": "1-2 sentences of natural ambient/physical sound matching the scene.",
    "non_diegetic_music": "N/A"
  }}
}}
```
{final_check_line} Do not ask questions; finish completely.
"""


def build_image_editor_instructions(
    image_backend: str,
    edit_first_cmd: str,
    max_image_edits: int,
) -> str:
    common_rule = (
        "   Call whenever frame 0 should differ from `orig_first.png` (viewpoint change, layout/scale/add/remove/quantity "
        "at frame 0, or color/lighting/material/style edit).\n"
        "   **CRITICAL**: NEVER pass untextured grey clay `--blockout edited_blockout_f0.png` (it leaks literal grey clay boxes into pixels!). "
        "Always start from `orig_first.png` (plus any user `--refs`) with a vivid, complete English description of the ENTIRE edited target frame.\n"
        "   If the edit ONLY changes motion/events AFTER frame 0 (e.g., dolly out starting from the exact original frame 0, "
        "or stopping/moving a subject from its original frame 0 pose), reuse `orig_first.png` directly so frame 0 fidelity is 100%."
    )
    if image_backend == "native":
        return (
            f"{common_rule}\n"
            "   **Native Agent Image Tool Mode**: If your host agent environment already provides a built-in image editing/generation tool "
            "(e.g., Antigravity `image-generator`, Codex/ChatGPT image tool, or an installed image MCP), invoke it directly to produce "
            "`edited_first.png` (matched to `orig_first.png`'s aspect ratio/resolution) — no external image-editing API is required! "
            f"Only if you have no built-in image tool, fall back to `{edit_first_cmd}`."
        )
    if image_backend == "manual":
        return (
            f"{common_rule}\n"
            "   **Manual First-Frame Handoff Mode** (no image API / local checkpoint configured): "
            "If frame 0 does NOT change, reuse `orig_first.png`. If frame 0 DOES change, write the complete vivid editing prompt "
            "to `export_pack/first_frame_prompt.txt` (or call `vecode edit-frame --backend manual ...`) so the user can edit `orig_first.png` "
            "in any web image tool and save it as `edited_first.png`."
        )
    return (
        f"{common_rule}\n"
        "   ```bash\n"
        f"   {edit_first_cmd} \\\n"
        f"     --backend {image_backend} \\\n"
        "     --source orig_first.png \\\n"
        "     [--refs ref1.png ref2.png] \\\n"
        '     --prompt "<Detailed vivid full-frame target description referencing <Picture 1> (and <Picture 2>, <Picture 3>... if --refs are passed)>" \\\n'
        "     --out edited_first.png\n"
        "   ```\n"
        "   Optional `--refs` passes additional reference images (e.g., for specific characters, objects, or styles) as `<Picture 2>`, `<Picture 3>`, ..."
    )


def build_structure_until_guidance(renderer: str, default_structure_until: float) -> str:
    default_u_str = f"{default_structure_until:.2f}".rstrip("0").rstrip(".") or "0"
    if "." not in default_u_str:
        default_u_str += ".0"

    if renderer in ("solar", "solar-4step"):
        if default_structure_until <= 0.7:
            return (
                f"   **Choosing `--structure-until`** (continuous knob in `[0.0, 1.0]`, default `{default_u_str}`):\n"
                "   Sets the fraction of denoising steps guided by `edited_whitemodel.mp4` (lower `u` runs faster with more organic detail freedom; higher `u` enforces tighter 3D geometry and motion adherence):\n"
                f"   - `0.4`–`0.6` (default `{default_u_str}` — **preferred starting point for most edits**): locks global layout, camera move, and motion in the first half while leaving the second half for sharper textures, lighting, and natural non-rigid detail (~1.4x faster than `1.0`).\n"
                "   - `0.7`–`1.0`: tighter 3D adherence when the edit demands very strict camera trajectories, quantitative rigid-body physics, or exact multi-object placement/counting (you may pick this directly on call 1 when genuinely needed, or raise to it on call 2 if `render_1` drifted).\n"
                "   - `0.0`–`0.2` (**rare — use sparingly**): drops most/all 3D guidance and falls back to first-frame I2V, which can easily lose your 3D motion/edits. Reserve strictly for extreme non-rigid state changes that meshes cannot represent (e.g. melting, dissolving, turning into smoke/petals)."
            )
        return (
            f"   **Choosing `--structure-until`** (default `{default_u_str}` — use `{default_u_str}` for almost all cases!):\n"
            f"   - `{default_u_str}` (**DEFAULT**): strict 3D blockout obedience across all 30 steps. Best for camera motion, camera angle, add/remove/replace, counting, position/scaling, rigid motion, and standard style/color edits.\n"
            "   - `0.4`–`0.6`: relaxed 3D control (guides first half for layout/camera, releases second half for organic detail). Use when prominent fluid/fire/smoke/cloth/non-rigid motion would otherwise be overly stiffened, OR for static `camera_angle_editing` if the rough Blender proxy pitch does not perfectly match `edited_first.png`.\n"
            '   - `0.0`: pure first-frame-anchored I2V (drops 3D structure completely). Use ONLY for extreme non-rigid VFX/state-changes that rigid blockouts physically cannot represent (e.g. "melts into a puddle of water", "turns into smoke and blows away").'
        )

    return (
        f"   **Active Renderer (`{renderer}`)**: Uses native multimodal reference conditioning (`edited_whitemodel.mp4` + `edited_first.png` + optional `--refs`) for high photorealism and sharp textures. "
        "Keep `--structure-until 1.0` for all normal structure/motion/camera edits; pass `--structure-until 0.0` ONLY for extreme non-rigid state changes (melting/dissolving into smoke) where 3D structure should be omitted in favor of pure first-frame I2V."
    )


def build_edit_prompt(
    *,
    case_id: str,
    edit_prompt: str,
    source_video: str,
    video_info: dict,
    work_dir: str,
    blender_bin: str,
    render_blend_cmd: str,
    edit_first_cmd: str,
    render_video_cmd: str,
    renderer: str = "h3",
    image_backend: str = "native",
    max_renders: int = 2,
    max_image_edits: int = 3,
    default_structure_until: float = 0.5,
    render_steps: int = 30,
    category: str = "general",
    subcategory: str = "custom",
    source_prompt: str = "",
    target_prompt: str = "",
    hide_target_prompt: bool = False,
    refs: list[str] | None = None,
    inner_only: bool = False,
    needs_depth_pass: bool = False,
    keep_audio: bool = False,
    native_audio: bool = False,
) -> str:
    source_prompt_line = f"\n- Original Video Description: {source_prompt.strip()}" if (source_prompt.strip() and not hide_target_prompt) else ""
    target_prompt_line = f"\n- Target Video Description: {target_prompt.strip()}" if (target_prompt.strip() and not hide_target_prompt) else ""
    refs_line = f"\n- User Reference Images: {', '.join(refs)} (pass these via `--refs` to first-frame editing and video rendering)" if refs else ""

    default_u_str = f"{default_structure_until:.2f}".rstrip("0").rstrip(".") or "0"
    if "." not in default_u_str:
        default_u_str += ".0"
    if renderer not in ("solar", "solar-4step"):
        default_u_str = "1.0"

    image_editor_instructions = build_image_editor_instructions(
        image_backend=image_backend,
        edit_first_cmd=edit_first_cmd,
        max_image_edits=max_image_edits,
    )

    depth_flag = " \\\n     --out-depth-mp4 edited_depth.mp4" if needs_depth_pass else ""

    if inner_only or renderer == "export-pack":
        outer_loop_line = (
            "- **Outer loop in Web-UI Export Pack / Preview mode (`export-pack` / `--inner-only`)**: Do NOT call a cloud/local video renderer. "
            "Focus on perfecting `edited_scene.blend`, `edited_whitemodel.mp4`, `edited_first.png` (if frame 0 changes and an image tool is available), "
            "and `caption.json` so `export_pack/` (ready for Hailuo H3 / Seedance 2.5 / Kling 4 / HappyWan web UIs or `vecode render-last`) is complete."
        )
        render_tool_section = (
            "4. **Neural Video Renderer (`export-pack` mode)**: No automated video renderer is invoked in this run. "
            "Write `caption.json` with keys `summary`, `detailed_description`, `overall_soundscape`, `non_diegetic_music` and stop after verifying `edited_whitemodel.mp4`."
        )
        step6_and_7 = (
            "6. Write `caption.json` matching ALL requested edits vividly (matching `edited_first.png` and `edited_whitemodel.mp4`).\n"
            "7. Inspect a 5-frame contact sheet of `edited_whitemodel.mp4` and `edited_first.png` against your sub-edit checklist, then finalize `edit_result.json`."
        )
        final_video_hint = f"{work_dir}/edited_whitemodel.mp4"
        final_render_call_hint = "0"
        final_check_line = "Verify `edited_whitemodel.mp4`, `caption.json`, and `edit_result.json` exist and are non-empty before exiting."
    else:
        outer_loop_line = (
            f"- **Outer loop (expensive, STRICT budget `{max_renders}` calls)**: call `{render_video_cmd}`, carefully inspect the returned "
            "`renders/render_1_sheet.png` (top=source, bottom=rendered), and **stop immediately if the edit succeeded cleanly**. "
            "Only if there is a **clear failure** (missed edit, wrong count/angle/subject, severe blur/artifact, or blocked non-rigid VFX) "
            "and you still have render budget left, diagnose why, go back to the inner loop to revise `.blend` / first frame / caption / parameters, "
            "and call the video renderer one final time."
        )
        audio_flags = (
            (" \\\n     --keep-audio" if keep_audio else "")
            + (" \\\n     --native-audio" if native_audio else "")
        )
        u_guidance = build_structure_until_guidance(renderer, default_structure_until)
        render_tool_section = (
            f"4. **Neural Video Renderer Backend** (hard-capped at `{max_renders}` calls total; backend=`{renderer}`):\n"
            "   First write `caption.json` with keys `summary`, `detailed_description`, `overall_soundscape`, `non_diegetic_music` (and optional `free_caption` wrapper), then run:\n"
            "   ```bash\n"
            f"   {render_video_cmd} \\\n"
            f"     --backend {renderer} \\\n"
            f"     --work-dir {work_dir} \\\n"
            f"     --case-id {case_id} \\\n"
            f"     --source-video {source_video} \\\n"
            "     --structure edited_whitemodel.mp4 \\\n"
            "     --first edited_first.png \\\n"
            "     [--refs ref1.png ref2.png] \\\n"
            "     --caption-json caption.json \\\n"
            f"     --structure-until {default_u_str} \\\n"
            f"     --steps {render_steps} \\\n"
            "     --seed 0 \\\n"
            f"     --max-renders {max_renders}{audio_flags} \\\n"
            '     --reason "<short rationale for parameters / retry>"\n'
            "   ```\n"
            "   Optional `--refs` passes free subject/style reference images directly to the video renderer (labeled `<Picture 1>`, `<Picture 2>`, ... in `caption.json`).\n"
            f"{u_guidance}"
        )
        step6_and_7 = (
            "6. Write `caption.json` matching ALL requested edits vividly (matching `edited_first.png` and `edited_whitemodel.mp4`), then call the video renderer (call 1).\n"
            "7. Inspect `renders/render_1_sheet.png` against your sub-edit checklist!\n"
            "   - If the edit clearly succeeded -> DONE! Go straight to step 8 (do NOT waste render #2 on tiny nitpicks).\n"
            "   - If a required edit clearly failed or looks broken AND remaining_renders > 0 -> diagnose, return to inner loop (fix `.blend`, `edited_first.png`, `caption.json`, and/or `--structure-until`), and call the video renderer (call 2), then inspect `renders/render_2_sheet.png` and choose whichever render (`render_1.mp4` or `render_2.mp4`) is better!"
        )
        final_video_hint = f"{work_dir}/renders/render_1.mp4 (or render_2.mp4 or final_post.mp4)"
        final_render_call_hint = "1"
        final_check_line = "Verify `final_video_path` exists and is non-empty before exiting."

    return PROMPT_TEMPLATE.format(
        render_video_label=render_video_cmd,
        outer_loop_line=outer_loop_line,
        case_id=case_id,
        category=category,
        subcategory=subcategory,
        source_prompt_line=source_prompt_line,
        edit_prompt=edit_prompt,
        target_prompt_line=target_prompt_line,
        refs_line=refs_line,
        source_video=source_video,
        width=video_info["width"],
        height=video_info["height"],
        nb_frames=video_info["nb_frames"],
        duration=video_info["duration"],
        r_frame_rate=video_info["r_frame_rate"],
        work_dir=work_dir,
        blender_bin=blender_bin,
        render_blend_cmd=render_blend_cmd,
        depth_flag=depth_flag,
        max_image_edits=max_image_edits,
        image_backend=image_backend,
        image_editor_instructions=image_editor_instructions,
        render_tool_section=render_tool_section,
        step6_and_7=step6_and_7,
        final_video_hint=final_video_hint,
        final_render_call_hint=final_render_call_hint,
        final_check_line=final_check_line,
    )
