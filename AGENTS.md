# AGENTS.md — Video Editing as Coding

This repository implements **Video Editing is a Coding Problem: Editing Videos via 3D Scene Programs** (`arXiv:2612.39604`).

## For Coding Agents Working in This Repo
- **Editing workflow**: Follow [`skills/video-editing-as-coding/SKILL.md`](skills/video-editing-as-coding/SKILL.md) strictly for the two-loop Edit–Render–Verify protocol.
- **Native image editing first**: If your host environment already includes an image generation/editing tool (e.g., Antigravity `image-generator`, Codex image tool, or an image MCP), use it directly to produce `edited_first.png` from `orig_first.png` (+ optional user `--refs`) — never pass untextured grey clay blockouts to image editors.
- **Single-shot `[Shot 1]` guard**: Never emit `[Shot 2]` / `[Shot 3]` tags inside `caption.json` unless the user explicitly asks for a hard scene cut.
- **Renderer default**: Native `MiniMax-H3 Ref2VA` (`--backend h3` local or `--backend h3-api` zero-GPU) is the recommended default; switch to `--backend solar` for finer-grained 3D structural control (`--structure-until u`) or paper benchmark reproduction, or choose any late-2026 cloud API (`happywan-api`, `magi2-api`, `seedance-api` 2.5, `kling-api` 4.0/4.5, `wan-r2v-api` 2.7, `wan-vace-api`, `runway-api`, `custom-cmd`).
- **Phase 1 selection**: Use direct agent white-model lifting (`--recon-backend agent-direct` or writing `scene.blend` directly in Skill mode) for zero-install quick trials or edits that do not require fine frame-by-frame reproduction of source motion/camera; use MAVE (`--recon-backend mave`) when fine alignment to frame-by-frame source motion or complex real-world camera trajectories is needed, or for batch benchmarks.
- **Blender safety**: Always pass `--python-exit-code 1` when invoking Blender headless (`blender --background --python-exit-code 1 ... --python apply_edit.py`) so Python errors fail loudly instead of exiting 0 silently.
- **Environment check**: Run `vecode doctor` first to verify Blender, ffmpeg, GPUs, agents, and configured backends.
- **MCP integration**: Run `vecode-mcp` (or `python3 scripts/plugin_mcp_launcher.py` with zero `pip install`) to expose `inspect_scene`, `render_whitemodel`, `edit_first_frame`, `render_video`, `export_pack`, and `build_report` over stdio MCP.
