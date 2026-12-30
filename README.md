<div align="center">
  <img src="assets/logo.svg" width="76" alt="Video Editing as Coding logo"/>
  <h1>Video Editing as Coding</h1>
  <p><strong>Turn any coding agent into a 3D-aware video editor — edit videos by editing Blender scene code.</strong></p>

  <p>
    <a href="https://nagara214.github.io/video-editing-as-coding/"><img src="https://img.shields.io/badge/Project_Page-Live_Demos-0ea5e9?style=flat-square&labelColor=0b1015&logo=googlechrome&logoColor=white" alt="Project Page"/></a>
    <a href="https://arxiv.org/abs/2612.39604"><img src="https://img.shields.io/badge/arXiv-2612.39604-b31b1b?style=flat-square&labelColor=0b1015&logo=arxiv&logoColor=white" alt="arXiv"/></a>
    <a href="https://huggingface.co/papers/2612.39604"><img src="https://img.shields.io/badge/Hugging_Face-Paper-f59e0b?style=flat-square&labelColor=0b1015&logo=huggingface&logoColor=white" alt="Hugging Face"/></a>
    <a href="skills/video-editing-as-coding/SKILL.md"><img src="https://img.shields.io/badge/Agent_Skill_%26_MCP-Ready-8b5cf6?style=flat-square&labelColor=0b1015&logo=anthropic&logoColor=white" alt="Agent Skill & MCP"/></a>
    <a href="docs/backends.md"><img src="https://img.shields.io/badge/Blender-4.5%2B-ea7600?style=flat-square&labelColor=0b1015&logo=blender&logoColor=white" alt="Blender 4.5+"/></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-10b981?style=flat-square&labelColor=0b1015" alt="License"/></a>
  </p>

  <p>
    🌐 <strong>English</strong> &nbsp;|&nbsp; <a href="README_zh.md">简体中文</a>
  </p>
</div>

https://github.com/user-attachments/assets/32be87e6-7b69-4432-9a3d-a8649077c32c

<p align="center"><sub>🎬 Watch more applications &amp; drag interactive 3D white-model sliders on the <a href="https://nagara214.github.io/video-editing-as-coding/">Project Page</a>.</sub></p>

**`vecode`** lifts a video into an executable **3D Blender scene program** (`scene.blend`) plus a decoupled **first-frame image**, letting general multimodal coding agents perform complex camera, physics, layout, and appearance edits by writing, executing, and visually debugging code.

> [!NOTE]
> **Two ways to use it**: run **`vecode` inside your coding agent** as a Skill / MCP *(recommended for interactive editing)*, or wrap a **headless agent inside `vecode`** (`vecode edit` / `vecode batch`) for unattended & benchmark runs.

---

## ❓ Why `vecode`?

> *"Modern video models like MiniMax H3, Seedance 2.5, Kling 4, and HappyWan are already strong — why go through 3D Blender code instead of prompting them directly?"*

Because **pixel-space video models have no 3D coordinate system, no physics engine, and no debugger** — they pack every edit into a single opaque forward pass. **`vecode` decouples *reasoning* from *rendering***: your coding agent handles planning, 3D geometry, camera trajectories, physics, and debugging in Blender Python, while the video model focuses purely on rendering photorealistic pixels.

| Capability | Direct Pixel Video Model | With **`vecode`** *(3D Scene Code + Same Renderer)* |
|---|---|---|
| 🎥 **3D Camera & Viewpoint** *(e.g. 260° overhead orbit)* | Often ignores camera moves or breaks scene geometry | Exact keyframed 3D camera rig in Blender, rendered frame-by-frame |
| 🧱 **Multi-Instruction Compositional Edits** | Drops sub-edits or leaks changes across unrelated regions | Decomposed into ordered, verifiable Python edits + decoupled frame 0 |
| 🎱 **Physics & Cause-and-Effect Reasoning** | Hallucinates trajectories, intersections, or gravity | Simulated & baked in Blender's 3D physics engine before rendering pixels |
| 🔁 **Verification, Debugging & Multi-Turn Edits** | One-shot lottery; chained edits accumulate pixel drift | Inspects `Src vs. Out` contact sheets, debugs code, and compiles multi-turn IR in **one** render pass |

On the **exact same `MiniMax-H3` video backbone**, pairing `vecode` with **`DeepSeek-V4.1-Flash`** raises CoVEBench **Instruction Following (IFS) from `78.7 → 95.7`**, **Unedited Preservation (UAS) from `62.0 → 83.9`**, and **Visual Quality (VQR) from `4.11 → 4.45`**. Switching to stronger coding agents (such as **`GPT-6.3 Astra`**) or newer video renderers pushes these gains even further.

---

## 🧩 What You Need to Provide

- **Required locally**: 🟠 **Blender 4.5+**, 🎞️ **ffmpeg**, and 🤖 **a multimodal Coding Agent** (Antigravity, Codex, Claude Code, DSH / DeepSeek, ZCode, Cursor, Gemini CLI, OpenCode, Qwen Code, Kimi, or an OpenAI-compatible Vision API key).
- **Three pluggable stages** (mix & match to your hardware and API keys; active backends are printed before execution, and explicit flags are never silently downgraded):

| Stage | What You Provide | Without It (Zero-Setup Behavior) |
|---|---|---|
| 🧊 **1. 3D Scene Lifting**<br><sub>video → `scene.blend`</sub> | • **Default (0 install, `agent-direct`)**: Your coding agent inspects source frames and writes Blender code to build a coarse white-model directly — lightweight, GPU-free, suited for quick trials or edits that do not require fine frame-by-frame reproduction of source motion/camera.<br>• **Optional — [MAVE](https://arxiv.org/abs/2611.22464)**: An open-source video-to-Blender 3D reconstruction pipeline (frame-by-frame camera pose, depth, and human/object 3D tracking), recommended when fine alignment to source motion or complex camera trajectories is needed, or for batch benchmarks ([setup](docs/benchmarks.md)). | `auto` announces MAVE is not installed and runs direct agent modeling. Passing `--recon-backend mave` explicitly errors with setup instructions. |
| 🎨 **2. First-Frame Editing**<br><sub>only when frame 0 changes</sub> | • **Agents with built-in image tools** (Antigravity, Codex, or an image MCP) → **nothing extra needed** (`native`).<br>• **Code-only agents** (DeepSeek / DSH, Claude Code, ZCode, etc.) → 1 cloud image API key *or* local open weights (`MiniMax-H3-Image`, `Qwen-Image-2.1`, `FLUX.2-dev`). | Motion/camera-only edits reuse `orig_first.png` directly. If frame 0 changes with no image backend, `vecode` saves `export_pack/first_frame_prompt.txt` so you can edit `orig_first.png` in any web tool and drop it back as `edited_first.png`. |
| 🎬 **3. Final Video Rendering**<br><sub>white-model + first frame → MP4</sub> | • **Cloud API (0 local GPU)**: 1 video API key — **MiniMax H3**, **Alibaba HappyWan**, **ByteDance Seedance 2.5**, **Kling 4.0/4.5**, **Sand.ai MAGI-2**, **Wan 2.2 VACE** (exact Blender Z-depth), or **Runway Gen-4.5**.<br>• **Local GPU**: Local `MiniMax-H3 Ref2VA` *(recommended default)* or `SolarRenderer` *(stricter 3D control)*. | **Works even with 0 video API keys & 0 GPU**: `auto` outputs **`export_pack/`** (`edited_whitemodel.mp4` + `first_frame.png` + `prompt_ready.txt`) ready to drag into **Hailuo H3 / Jimeng (Seedance 2.5) / Kling / HappyWan** web apps. |

> [!TIP]
> **⚡ 1-Key Shortcut for Code-Only Agents (DeepSeek / Claude Code / ZCode)**: Setting just **one** platform key automatically powers *both* first-frame editing and video rendering in `--renderer auto --image-backend auto`:
> - `MINIMAX_API_KEY` → **H3-Image + MiniMax H3 Video**
> - `ARK_API_KEY` → **Seedream 5.5 + Seedance 2.5**
> - `DASHSCOPE_API_KEY` → **Qwen-Image-2.0-Pro + HappyWan**

---

## 🚀 Quick Start

### 💬 Option A — Inside Your Coding Agent *(Recommended — 1-Line Plugin Install)*

Install the bundled **Skill + zero-dependency stdio MCP** (`inspect_scene`, `render_whitemodel`, `edit_first_frame`, `render_video`, `export_pack`, `build_report`) in one line:

```bash
# Claude Code
claude plugin marketplace add https://github.com/nagara214/video-editing-as-coding.git && claude plugin install vecode@vecode

# OpenAI Codex
codex plugin marketplace add https://github.com/nagara214/video-editing-as-coding.git && codex plugin add vecode@vecode

# Google Antigravity
agy plugin install https://github.com/nagara214/video-editing-as-coding.git

# Google Gemini CLI
gemini extensions install https://github.com/nagara214/video-editing-as-coding

# Universal Skill (DSH / DeepSeek, ZCode, OpenCode, Cursor, Qwen Code, Kimi, etc.)
npx skills add nagara214/video-editing-as-coding
```

> [!NOTE]
> Opening a cloned copy of this repo directly in **DSH (DeepSeek)**, **OpenCode**, **Cursor**, **ZCode**, **Codex**, or **Claude Code** also auto-discovers `.agents/skills/video-editing-as-coding` and `.mcp.json` with zero manual setup.

<details>
<summary>Manual Skill symlinks (DSH / OpenCode / ZCode / Cursor) &amp; standalone MCP config</summary>

```bash
# After `git clone --single-branch https://github.com/nagara214/video-editing-as-coding.git && cd video-editing-as-coding`
ln -s "$PWD/skills/video-editing-as-coding" ~/.dsh/skills/video-editing-as-coding            # DSH (DeepSeek)
ln -s "$PWD/skills/video-editing-as-coding" ~/.config/opencode/skills/video-editing-as-coding # OpenCode
ln -s "$PWD/skills/video-editing-as-coding" ~/.agents/skills/video-editing-as-coding          # ZCode / Cursor / Qwen / Kimi
ln -s "$PWD/skills/video-editing-as-coding" ~/.claude/skills/video-editing-as-coding          # Claude Code
ln -s "$PWD/skills/video-editing-as-coding" ~/.codex/skills/video-editing-as-coding           # Codex
ln -s "$PWD/skills/video-editing-as-coding" ~/.gemini/config/skills/video-editing-as-coding   # Antigravity
```

For any MCP client (Claude Desktop, Cursor, DSH, ZCode, OpenCode, Antigravity):
```json
{ "mcpServers": { "vecode": { "command": "python3", "args": ["/path/to/video-editing-as-coding/scripts/plugin_mcp_launcher.py"] } } }
```
*(Or `"command": "vecode-mcp"` after `pip install -e ".[vision,api]"`.)*

</details>

Then chat naturally with your agent:
> *"Edit `demo.mp4`: replace the man with Steve, turn the scene into Minecraft style, and orbit the camera 260° overhead in reverse."*

### 💻 Option B — Headless CLI (`vecode edit`)

```bash
git clone --single-branch https://github.com/nagara214/video-editing-as-coding.git
cd video-editing-as-coding
pip install -e ".[vision,api]"   # add `,local` for local PyTorch/diffusers GPU inference
vecode doctor                    # checks Blender, ffmpeg, GPUs, agents, weights & API keys

# 1. Auto-detect installed coding agent & backends (1-Key cloud, local H3, or zero-API export_pack/)
vecode edit input.mp4 "Orbit the camera 180 degrees around the subject"

# 2. Explicit agent + zero-GPU cloud stack + native audio + character reference
vecode edit input.mp4 "Replace the actor with the Spider-Man suit from the reference" \
  --agent dsh --renderer happywan-api --image-backend auto --ref spidey.png --native-audio

# 3. Cheap CPU inner-loop preview -> inspect report.html -> render final video later
vecode edit input.mp4 "Make the cup slide off the table" --blend scene.blend --inner-only --out-dir runs/cup
vecode render-last runs/cup --renderer h3-api --keep-audio

# 4. Multi-turn edit continuing from a previous run's edited_scene.blend
vecode edit input.mp4 "Now push the camera in slowly during the second half" --from-run runs/cup
```

Every run automatically outputs an interactive split-curtain **`report.html`** (`Source ↔ Recon 3D`, `Ours ↔ Edited 3D`, `apply_edit.py` code view, and telemetry).

---

## ⚙️ How It Works

<p align="center">
  <img src="assets/method.png" width="100%" alt="Two-loop Edit-Render-Verify architecture"/>
</p>

1. **🧊 3D Scene Lifting**: Lift the source video into a reusable Blender scene (`scene.blend`) via direct agent modeling or optional MAVE.
2. **🔁 Inner Loop (Code → White-Model → First Frame)**: Audit and repair missing/misaligned edit-relevant 3D proxies, apply edits in Blender Python, verify the white-model preview, and update frame 0 only when appearance or framing changes.
3. **🎬 Outer Loop (Render → Verify → Debug)**: Invoke a structure-conditioned video renderer (strict budget $K_{\max}=2$), inspect the `Src vs. Out` contact sheet, and refine once only if a clear error occurs.

---

## 💡 Practical Tips & Docs

- 🧠 **When to use MAVE**: For quick trials or edits that do not rely on exact frame-by-frame fidelity to the source video's motion and camera trajectory, the default zero-install `agent-direct` mode is lighter and faster; install **MAVE** when you need fine alignment to source motion or complex real-world camera trajectories, or when running batch benchmarks.
- 🎥 **Choosing a renderer**: Default to native **`MiniMax-H3 Ref2VA`** (`h3` local / `h3-api` cloud) for best overall photorealism; switch to **`SolarRenderer`** (`solar`, `--structure-until u`) when strict 3D geometry, camera trajectories, or rigid physics matter most; pick **`happywan-api`**, **`seedance-api`**, **`kling-api`**, **`magi2-api`**, or **`wan-vace-api`** for zero-GPU / long-clip / native-audio workflows.
- 💰 **Save credits**: Run `--inner-only` first to iterate on 3D motion & first frames on a laptop CPU, then run `vecode render-last <run_dir>`.
- 📖 **Full Documentation**:
  - 📦 **[`docs/backends.md`](docs/backends.md)** — Complete tables, model IDs & env vars for all 13 video renderers, 13 image editors, and 10+ coding agents.
  - 📊 **[`docs/benchmarks.md`](docs/benchmarks.md)** — MAVE installation, multi-GPU cluster launchers, multi-turn rollback & paper benchmark reproduction.

---

## 🙏 Acknowledgements & Citation

Built with [Blender](https://www.blender.org/), [MAVE](https://arxiv.org/abs/2611.22464), [SolarRenderer](https://arxiv.org/abs/2610.28630), and [MiniMax-H3](https://www.minimax.io/). Released under the [Apache-2.0 License](LICENSE).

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
