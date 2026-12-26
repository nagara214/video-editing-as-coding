---
name: video-editing-as-coding
description: Edit videos programmatically via executable 3D Blender scene programs and decoupled first-frame editing (Video Editing is a Coding Problem, arXiv:2612.39604). Works with any multimodal coding agent (Antigravity, Claude Code, Codex, DSH, ZCode, Cursor, Gemini CLI, OpenCode, Qwen Code, Kimi).
---

# Video Editing as Coding — Universal Agent Skill

Edit videos by modifying an executable **3D-semantic intermediate representation (IR)** instead of opaque pixels:
1. **3D Scene IR** (`scene.blend` → `edited_whitemodel.mp4`): controls 3D geometry, layout, object count, occlusion, camera viewpoint/trajectory, object motion, and rigid-body physics.
2. **Keyframe Appearance IR** (`orig_first.png` or `edited_first.png`): controls visual style, textures, materials, lighting, colors, and subject identity at frame 0.
3. **Neural Video Renderer** (`vecode render-video` or MCP `render_video`): compiles `(edited_whitemodel.mp4, first_frame, caption)` into the final photorealistic video and returns a `Src vs. Out` visual verification contact sheet.

---

## Step 0 — Transparent Preflight Check (Always Run First!)

Before doing heavy work, run `vecode doctor --json` (or check available binaries/keys) and **explicitly tell the user** what setup was detected:
- **Blender + ffmpeg**: required locally. If missing, tell the user how to install them immediately.
- **3D Scene Lifting (Phase 1)**:
  - If the user passed a `.blend` or `--from-run`, reuse it.
  - If you are a strong frontier multimodal agent (e.g., GPT-6.3 Astra, Claude Opus, Gemini Pro), or if MAVE is not installed, tell the user explicitly you will build a clean task-focused coarse white-model `scene.blend` directly from extracted frames (mentioning that MAVE is optional for automated 3D tracking on complex scenes).
  - If the user explicitly asks for MAVE (`--recon-backend mave`) and MAVE is not installed, stop and report the missing MAVE installation instead of silently downgrading.
- **First-Frame Image Editor**:
  - If your host environment already has a built-in image editing/generation tool (e.g., **Antigravity `image-generator`**, **Codex image tool**, or an installed image MCP), use it directly (`native`) — no extra image API key needed.
  - Otherwise, check whether a local image checkpoint or cloud image API key (`MINIMAX_API_KEY`, `ARK_API_KEY`, `DASHSCOPE_API_KEY`, `OPENAI_API_KEY`, `BFL_API_KEY`, `GEMINI_API_KEY`) is present. If none is present and the edit changes frame 0, tell the user upfront that you will save `export_pack/first_frame_prompt.txt` so they can edit `orig_first.png` externally (or set 1 API key).
- **Video Renderer**:
  - If local `MiniMax-H3` (`MINIMAX_H3_DIR`) or `SolarRenderer` is available, or any cloud video API key (`MINIMAX_API_KEY`, `DASHSCOPE_API_KEY`, `ARK_API_KEY`, `KLING_API_KEY`, `MAGI_API_KEY`, `FAL_KEY`, `RUNWAY_API_KEY`) is configured, announce which renderer you will invoke.
  - If **neither** local GPU weights **nor** a video API key is configured, tell the user clearly upfront that you will complete the 3D scene program and export **`export_pack/`** (`edited_whitemodel.mp4` + `first_frame.png` + `prompt_ready.txt`) ready to drag into **Hailuo H3 / Jimeng (Seedance 2.5) / Kling 4 / HappyWan** web UIs (or render later via `vecode render-last`).

---

## Two-Loop Editing Protocol (Core Logic — Follow Strictly)

### Inner Loop (Cheap — Perfect the 3D Scene & First Frame Before Rendering Video)
1. **Inspect the workspace**:
   - Run `vecode inspect scene.blend --out scene_info.json` (or MCP `inspect_scene`).
   - Visually compare `orig_first.png` / `orig_sheet.png` against `orig_blockout_f0.png` / `orig_blockout_sheet.png`.
2. **Decompose the instruction**:
   - Break the user's editing instruction into an explicit checklist of every required sub-edit. Never drop a sub-edit.
3. **Audit & Repair edit-relevant 3D objects BEFORE editing**:
   - Check whether **every** object mentioned in the edit — plus any supporting surface or object it interacts with — exists in `scene.blend` with faithful 3D position, scale, and motion.
   - If an edit-relevant object is missing, wrongly frozen, missing part of its trajectory, or misaligned, reconstruct/re-optimize it in Blender first (extract denser frames if needed; bake rigid-body physics to keyframes) and visually verify alignment before applying the user's edit.
   - Leave unrelated background objects untouched.
4. **Edit `scene.blend` via Blender 4.5+ Python**:
   - Only skip editing `.blend` if every target object is already faithful *and* the edit is pure global color/style/lighting appearance.
   - Otherwise write a concise `apply_edit.py` (prefer compact tuple/dict tables + loops for multi-shot camera moves `SHOTS = [...]` or repeated props `PROPS = [...]` and a shared clay material helper instead of repetitive boilerplate), run Blender headless with `--python-exit-code 1` so Python errors never exit 0 silently:
     ```bash
     blender --background --python-exit-code 1 scene.blend --python apply_edit.py
     ```
     saving `edited_scene.blend`, and render:
     ```bash
     vecode render-blend edited_scene.blend \
       --source-video source_720p.mp4 \
       --out-mp4 edited_whitemodel.mp4 \
       --out-frame0 edited_blockout_f0.png
     ```
     *(If using `--backend wan-vace-api`, also pass `--out-depth-mp4 edited_depth.mp4` to export Blender's exact 3D Z-depth pass.)*
   - Visually inspect a 5-frame contact sheet of `edited_whitemodel.mp4` to verify framing, occlusion, non-intersection, and trajectory.
5. **Update First Frame (`edited_first.png`) ONLY when frame 0 changes**:
   - If the edit ONLY changes motion/events *after* frame 0, reuse `orig_first.png` directly (100% frame-0 fidelity).
   - **CRITICAL RULE**: NEVER pass untextured grey clay `edited_blockout_f0.png` to the image editor (grey clay boxes leak into pixels!). Always edit from `orig_first.png` (plus any user `--refs`) with a vivid full-frame description.
   - Prefer your host agent's native image tool if available; otherwise invoke `vecode edit-frame --backend <backend> ...` (capped at 3 calls), or `--backend manual` to save `export_pack/first_frame_prompt.txt`.
   - Inspect `edited_first.png` at full clarity before proceeding.

### Outer Loop (Neural Video Rendering & Visual Verification — Strict Budget $K_{\max} = 2$)
6. **Write `caption.json`** with keys `summary`, `detailed_description`, `overall_soundscape`, `non_diegetic_music`:
   - **CRITICAL `[Shot 1]` Guard**: Unless the user explicitly requests a multi-shot hard cut, keep the entire `detailed_description` inside **ONE single `[Shot 1]`** — never write `[Shot 2]`, `[Shot 3]`, etc.
7. **Render or Export**:
   - **If a video renderer is available** (`h3` default, `solar`, `h3-api`, `happywan-api`, `magi2-api`, `seedance-api`, `kling-api`, `wan-r2v-api`, `wan-vace-api`, `runway-api`, `custom-cmd`):
     ```bash
     vecode render-video \
       --backend <renderer> --work-dir . --source-video source_720p.mp4 \
       --structure edited_whitemodel.mp4 --first edited_first.png \
       [--refs ref1.png ...] --caption-json caption.json \
       --steps 30 --max-renders 2 --reason "<short rationale>"
     ```
   - **If no video renderer is configured**: run `vecode export-pack .` (or MCP `export_pack`) to generate `export_pack/` for web UI upload.
8. **Visually Verify `renders/render_1_sheet.png`** (top=SRC, bottom=OUT):
   - If every checklist item succeeded cleanly → **STOP immediately** (do not waste render #2 on tiny nitpicks).
   - Only if a required edit clearly failed or looks broken and budget remains → diagnose, revise `.blend` / `edited_first.png` / `caption.json` / `--structure-until`, call `render_video` one final time, compare `render_1_sheet.png` vs `render_2_sheet.png`, and select the better output.
9. **Finalize**:
   - Write `edit_result.json` and generate the interactive split-curtain viewer via `vecode report .`.
