---
name: video-editing-as-coding
description: Edit videos programmatically via executable 3D Blender scene programs and decoupled first-frame editing (Video Editing is a Coding Problem, arXiv:2612.39604). Works with any multimodal coding agent (Antigravity, Claude Code, Codex, DSH, ZCode, Cursor, Gemini CLI, OpenCode, Qwen Code, Kimi).
---

# Video Editing as Coding — Universal Agent Skill

Perform high-precision video editing by manipulating an executable **3D-semantic intermediate representation (IR)** instead of opaque pixels:
1. **3D Scene IR** (`scene.blend` → `edited_whitemodel.mp4`): controls 3D geometry, layout, object count, occlusion, camera viewpoint/trajectory, object motion, and rigid-body physics.
2. **Keyframe Appearance IR** (`orig_first.png` or `edited_first.png`): controls visual style, textures, materials, lighting, colors, and subject identity at frame 0.
3. **Neural Video Renderer** (`vecode render-video` or MCP `render_video`): compiles `(edited_whitemodel.mp4, first_frame, caption)` into the final photorealistic video and returns a `Src vs. Out` visual verification contact sheet.

---

## Two-Loop Editing Protocol (Core Logic — Follow Strictly)

### Phase 1 — Obtain `scene.blend` (Reusable Once per Video)
- If the user already supplied `scene.blend` (or a prior run directory `--from-run`), reuse it directly.
- **With a strong frontier multimodal coding agent** (e.g., GPT-6.3 Astra, Claude Opus, Gemini Pro): **skip MAVE** — directly extract dense keyframes (`orig_first.png` + 8-frame sheet) and write a clean, task-focused Blender 4.5 Python script to construct an aligned untextured grey white-model `scene.blend` (faster, zero perception GPU setup, cleaner scene graph).
- **With a lighter coding agent** (e.g., DeepSeek-V4.1-Flash) or for large automated benchmarks when MAVE is installed (`vecode doctor` shows `mave [OK]`): lift the video with:
  ```bash
  vecode recon input.mp4 --out-dir runs/<case>/recon --backend mave
  ```

### Phase 2 — Closed-Loop Edit–Render–Verify

#### Inner Loop (Cheap — Perfect the 3D Scene & First Frame Before Rendering Video)
1. **Inspect the workspace**:
   - Run `vecode inspect scene.blend --out scene_info.json` (or MCP `inspect_scene`).
   - Visually compare `orig_first.png` / `orig_sheet.png` against `orig_blockout_f0.png` / `orig_blockout_sheet.png`.
2. **Decompose the instruction**:
   - Break the user's editing instruction into an explicit checklist of every required sub-edit. Never drop a sub-edit.
3. **Audit & Repair edit-relevant 3D objects BEFORE editing**:
   - Check whether **every** object mentioned in the edit — plus any supporting surface or object it interacts with — exists in `scene.blend` with faithful 3D position, scale, and motion.
   - If an edit-relevant object is missing, wrongly frozen, missing part of its trajectory, or misaligned, reconstruct/re-optimize it in Blender first (extracting denser frames from the source video if needed; bake rigid-body physics to keyframes) and visually verify alignment before applying the user's edit.
   - Leave unrelated background objects untouched.
4. **Edit `scene.blend` via Blender 4.5 Python**:
   - Only skip editing `.blend` if every target object is already faithful *and* the edit is pure global color/style/lighting appearance.
   - Otherwise write `apply_edit.py`, run `blender --background scene.blend --python apply_edit.py` saving `edited_scene.blend`, and render:
     ```bash
     vecode render-blend edited_scene.blend \
       --source-video source_720p.mp4 \
       --out-mp4 edited_whitemodel.mp4 \
       --out-frame0 edited_blockout_f0.png
     ```
     *(If using `--backend wan-vace-api`, also pass `--out-depth-mp4 edited_depth.mp4` to export Blender's exact 3D Z-depth pass!)*
   - Inspect a 5-frame contact sheet of `edited_whitemodel.mp4` to verify framing, occlusion, non-intersection, and trajectory.
5. **Update First Frame (`edited_first.png`) ONLY when frame 0 changes**:
   - If the edit ONLY changes motion/events *after* frame 0, reuse `orig_first.png` directly (100% frame-0 fidelity).
   - Otherwise, create `edited_first.png` matched to `orig_first.png`'s resolution:
     - **CRITICAL RULE**: NEVER pass untextured grey clay `edited_blockout_f0.png` to the image editor (grey clay boxes leak into pixels!). Always edit from `orig_first.png` (plus any user reference images `--refs`) with a vivid full-frame description.
     - **Use Native Agent Image Tool First**: If your host agent environment already has a built-in image generation/editing tool (e.g., **Antigravity `image-generator`**, **Codex/ChatGPT image tool**, or an installed image MCP), invoke it directly to create `edited_first.png` — **no separate image editing API key is needed**!
     - Otherwise, call the CLI tool (capped at 3 calls):
       ```bash
       vecode edit-frame --backend minimax-h3-image \
         --source orig_first.png [--refs ref1.png ...] \
         --prompt "<Full vivid English description of the edited frame 0>" \
         --out edited_first.png
       ```
       *(Available CLI backends — local: `minimax-h3-image`, `qwen-image-2.1`, `flux2`; cloud APIs: `openai-image-api`, `seedream-api`, `flux2-api`, `gemini-image-api`, `h3-image-api`, `qwen-image-2.0-api`, `custom-cmd`.)*
   - Inspect `edited_first.png` at full clarity before proceeding.

#### Outer Loop (Neural Video Rendering & Visual Verification — Strict Budget $K_{\max} = 2$)
6. **Write `caption.json`** with keys `summary`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`:
   - **CRITICAL `[Shot 1]` Guard**: Unless the user explicitly requests a multi-shot hard cut, keep the entire `detailed_description` inside **ONE single `[Shot 1]`** — never write `[Shot 2]`, `[Shot 3]`, etc., which trigger unwanted hard cuts in neural renderers.
7. **Invoke the Video Renderer** (default: native `h3`, or `h3-api` / `happywan-api` / `magi2-api` / `seedance-api` / `kling-api` / `wan-r2v-api` / `wan-vace-api` / `solar` / `runway-api` / `custom-cmd`):
   ```bash
   vecode render-video \
     --backend h3 \
     --work-dir . \
     --source-video source_720p.mp4 \
     --structure edited_whitemodel.mp4 \
     --first edited_first.png \
     [--refs ref1.png ...] \
     --caption-json caption.json \
     --steps 30 --max-renders 2 \
     --reason "<short rationale>"
   ```
   - Use `--backend solar` when tighter 3D geometric/camera control is needed (`--structure-until 0.5` default, `0.7–1.0` for strict trajectories/rigid physics, `0.0` strictly for extreme non-rigid melting/dissolving).
   - Add `--keep-audio` (preserve source audio) or `--native-audio` (joint audio-video on APIs that support it).
8. **Visually Verify `renders/render_1_sheet.png`** (top=SRC, bottom=OUT):
   - If every checklist item succeeded cleanly → **STOP immediately** (do not waste render #2 on tiny nitpicks).
   - Only if a required edit clearly failed or looks broken and budget remains → diagnose, fix `.blend` / `edited_first.png` / `caption.json` / `--structure-until`, call `render_video` one final time, compare `render_1_sheet.png` vs `render_2_sheet.png`, and select the better output.
9. **Finalize**:
   - Write `edit_result.json` and generate the interactive split-curtain viewer via `vecode report .`.
