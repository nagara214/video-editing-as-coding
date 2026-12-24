<p align="center">
  <img src="assets/logo.svg" width="56" alt="Video Editing as Coding logo"/>
</p>

<h1 align="center">Video Editing as Coding</h1>

<p align="center">
  <strong>Turn any coding agent into a 3D-aware video editor — edit videos by editing Blender scene code.</strong>
</p>

<p align="center">
  <a href="https://nagara214.github.io/video-editing-as-coding/">Project Page</a> ·
  <a href="https://arxiv.org/abs/2612.39604">Paper (arXiv:2612.39604)</a> ·
  <a href="https://huggingface.co/papers/2612.39604">Hugging Face</a> ·
  <a href="docs/backends.md">Backends</a> ·
  <strong>English</strong> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center">
  <img src="assets/teaser.jpg" width="100%" alt="Video Editing as Coding — edit videos via 3D Blender scene programs"/>
</p>

<p align="center">
  <em>Watch full demos &amp; drag interactive 3D white-model sliders on the <a href="https://nagara214.github.io/video-editing-as-coding/">Project Page</a>.</em>
</p>

**`vecode`** lifts a video into an executable **3D Blender scene program** (`scene.blend`) plus a decoupled **first-frame image**, letting general multimodal coding agents perform complex camera, physics, layout, and appearance edits by writing, executing, and visually debugging code — with **zero training**.

Use it **inside your coding agent** as a universal Skill / MCP (recommended for interactive editing), or **around a headless agent** via `vecode edit` / `vecode batch` for unattended and benchmark runs.

---

## What You Need to Provide

No hidden dependencies — here is exactly what is required vs. optional before you install:

- **Required locally**: **Blender 4.5+**, **ffmpeg**, and a **multimodal Coding Agent** (Antigravity, Codex, Claude Code, DSH / DeepSeek, ZCode, Cursor, Gemini CLI, OpenCode, Qwen Code, Kimi, or an OpenAI-compatible Vision API key).
- **Three pluggable stages** (pick what matches your setup; every choice is announced transparently before running — explicit flags are never silently downgraded):

| Stage | What You Provide | What Happens Without It |
|---|---|---|
| **1. 3D Scene Lifting**<br>*(video → `scene.blend`)* | • **Default (0 extra install)**: Your coding agent inspects source frames and writes Blender code to build a coarse white-model directly.<br>• **Optional — [MAVE](https://arxiv.org/abs/2611.22464)**: An open-source video-to-Blender 3D reconstruction pipeline (camera + human/object 3D tracking), useful for lighter agents (e.g. DeepSeek-V4.1-Flash), complex real-world footage, or benchmarks ([setup](docs/benchmarks.md)). | `auto` mode announces that MAVE is not installed and runs direct agent modeling. Passing `--recon-backend mave` explicitly errors with setup instructions. |
| **2. First-Frame Editing**<br>*(only when frame 0 changes)* | • **Agents with built-in image editing** (Antigravity, Codex, or an image MCP) → **nothing extra needed** (`native`).<br>• **Code-only agents** (DeepSeek / DSH, Claude Code, ZCode, etc.) → 1 cloud image API key *or* local open weights (`MiniMax-H3-Image`, `Qwen-Image-2.1`, `FLUX.2-dev`). | Motion/camera-only edits starting from frame 0 reuse `orig_first.png` automatically. If frame 0 changes with no image backend, `vecode` writes `export_pack/first_frame_prompt.txt` so you can edit `orig_first.png` in any web tool and drop it back as `edited_first.png`. |
| **3. Final Video Rendering**<br>*(white-model + first frame → MP4)* | • **Cloud API (zero local GPU)**: 1 video API key — **MiniMax H3**, **Alibaba HappyWan**, **ByteDance Seedance 2.5**, **Kling 4.0/4.5**, **Sand.ai MAGI-2**, **Wan 2.2 VACE** (uses exact Blender Z-depth), or **Runway Gen-4.5**.<br>• **Local GPU**: Local `MiniMax-H3 Ref2VA` *(recommended default)* or `SolarRenderer` *(stricter 3D control)*. | **Works even with 0 video API keys & 0 GPU**: `auto` switches to **`export-pack`** and writes `export_pack/` (`edited_whitemodel.mp4` + `first_frame.png` + `prompt_ready.txt`) ready to drag into **Hailuo H3 / Jimeng (Seedance 2.5) / Kling / HappyWan** web apps. |

> **1-Key Shortcut for Code-Only Agents (DeepSeek / Claude Code / ZCode)**: Setting just **one** platform key automatically powers *both* first-frame editing and video rendering in `--renderer auto --image-backend auto`:
> `MINIMAX_API_KEY` *(H3-Image + H3 Video)* · `ARK_API_KEY` *(Seedream 5.5 + Seedance 2.5)* · `DASHSCOPE_API_KEY` *(Qwen-Image-2.0-Pro + HappyWan)*.

---

## Quick Start

```bash
git clone https://github.com/nagara214/video-editing-as-coding.git
cd video-editing-as-coding
pip install -e ".[vision,api]"   # add `,local` for local PyTorch/diffusers GPU inference
vecode doctor                    # checks Blender, ffmpeg, GPUs, agents, local weights & API keys
```

### Option A — Inside Your Coding Agent *(Recommended for Interactive Editing)*

Install the universal Skill into your agent (or simply open this repo in your agent):
```bash
npx skills add nagara214/video-editing-as-coding
# Or symlink manually:
# ln -s "$PWD/skills/video-editing-as-coding" ~/.claude/skills/video-editing-as-coding
# ln -s "$PWD/skills/video-editing-as-coding" ~/.codex/skills/video-editing-as-coding
# ln -s "$PWD/skills/video-editing-as-coding" ~/.gemini/config/skills/video-editing-as-coding
```

*(Optional)* Expose the 6 core tools over zero-dependency stdio MCP (`vecode-mcp`) for Antigravity, Claude Desktop, Cursor, Claude Code, DSH, or ZCode:
```json
{ "mcpServers": { "video-editing-as-coding": { "command": "vecode-mcp" } } }
```

Then just chat naturally with your agent:
> *"Edit `demo.mp4`: replace the man with Steve, turn the scene into Minecraft style, and orbit the camera 260° overhead in reverse."*

### Option B — Headless CLI (`vecode edit`)

```bash
# Auto-detect setup (1-Key cloud automation, local H3, or zero-API export_pack/)
vecode edit input.mp4 "Orbit the camera 180 degrees around the subject" --agent dsh

# Explicit zero-GPU cloud stack with native audio + reference image
vecode edit input.mp4 "Replace the actor with the Spider-Man suit from the reference" \
  --agent zcode --renderer happywan-api --image-backend native --ref spidey.png --native-audio

# Cheap CPU inner-loop preview -> inspect report.html -> render final video later
vecode edit input.mp4 "Make the cup slide off the table" --blend scene.blend --inner-only --out-dir runs/cup
vecode render-last runs/cup --renderer h3-api --keep-audio

# Multi-turn edit continuing from a previous run's edited_scene.blend
vecode edit input.mp4 "Now push the camera in slowly during the second half" --from-run runs/cup
```

Every run automatically generates an interactive split-curtain **`report.html`** (`Source ↔ Recon 3D`, `Ours ↔ Edited 3D`, `apply_edit.py` code view, and telemetry).

---

## How It Works

<p align="center">
  <img src="assets/method.png" width="100%" alt="Two-loop Edit-Render-Verify architecture"/>
</p>

1. **3D Scene Lifting**: Lift the source video into a reusable Blender scene (`scene.blend`) via direct agent modeling or optional MAVE.
2. **Inner Loop (Code → White-Model → First Frame)**: Audit and repair missing/misaligned edit-relevant 3D proxies, apply edits in Blender Python, verify the rendered white-model preview, and update frame 0 only when its appearance or framing changes.
3. **Outer Loop (Render → Verify → Debug)**: Invoke a structure-conditioned video renderer (strict budget $K_{\max}=2$), inspect the `Src vs. Out` contact sheet, and refine once only if a clear error occurs.

---

## Practical Tips & Docs

- **Strong agent vs. MAVE**: With strong frontier agents (**GPT-6.3 Astra**, Claude Opus, Gemini Pro), skip MAVE (`--recon-backend agent-direct` or Skill mode) for faster, cleaner white-models. Use MAVE with lighter agents (**DeepSeek-V4.1-Flash**) or large benchmarks.
- **Choosing a video renderer**: Start with native **`MiniMax-H3 Ref2VA`** (`h3` local / `h3-api` cloud) for best overall photorealism; switch to **`SolarRenderer`** (`solar`, `--structure-until u`) when strict 3D geometry, camera trajectories, or rigid physics matter most; use **`happywan-api`**, **`seedance-api`**, **`kling-api`**, **`magi2-api`**, or **`wan-vace-api`** for zero-GPU / long-clip / native-audio workflows.
- **Save credits**: Use `--inner-only` to iterate on 3D motion and first frames on a laptop CPU, then run `vecode render-last <run_dir>`.
- **Full References**:
  - **[`docs/backends.md`](docs/backends.md)** — Complete tables, model IDs, and environment variables for all 13 video renderers, 13 image editors, and 10+ coding agents.
  - **[`docs/benchmarks.md`](docs/benchmarks.md)** — MAVE installation, multi-GPU cluster launchers, multi-turn rollback, and paper benchmark reproduction.

---

## Acknowledgements & Citation

Built on top of the open-source ecosystem including [Blender](https://www.blender.org/), [MAVE](https://arxiv.org/abs/2611.22464), [SolarRenderer](https://arxiv.org/abs/2610.28630), and [MiniMax-H3](https://www.minimax.io/). Released under the [Apache-2.0 License](LICENSE).

```bibtex
@misc{wei2026videoeditingcodingproblem,
  title         = {Video Editing is a Coding Problem: Editing Videos via 3D Scene Programs},
  author        = {Zhengxuan Wei and Hanzhuo Huang and Xinghui Li and Xu Guo and
                   Xunzhi Xiang and Zixuan Duan and Yucheng Wang and Qi Fan},
  year          = {2026},
  eprint        = {2612.39604},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.39604}
}
```
