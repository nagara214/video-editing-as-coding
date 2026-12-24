# Video Editing as Coding (`vecode`)

<p align="center">
  <strong>Video Editing is a Coding Problem: Editing Videos via 3D Scene Programs</strong><br/>
  <a href="https://arxiv.org/abs/2612.39604">arXiv:2612.39604</a> ·
  <a href="https://nagara214.github.io/video-editing-as-coding/">Project Page</a> ·
  <a href="https://huggingface.co/papers/2612.39604">Hugging Face</a><br/>
  <strong>English</strong> | <a href="README_zh.md">简体中文</a>
</p>

**Video Editing as Coding** reformulates video editing from modifying entangled pixels to editing executable **3D scene programs** (`scene.blend`) paired with a decoupled **first-frame appearance IR**. A general multimodal coding agent edits the 3D scene in Blender 4.5+ Python, renders and verifies the white-model trajectory in an **inner loop**, updates frame 0 only when needed, and compiles the result via a pluggable neural video renderer with `Src vs. Out` visual verification in an **outer loop** — with **zero training**.

---

## Two Ways to Use It (Inside Your Agent vs. Headless Runner)

Both modes share the exact same two-loop protocol and 4 core tools — pick whichever fits your workflow:

| Mode | Relationship | Best For | How You Drive It |
|---|---|---|---|
| **1. Inside Your Agent** *(Recommended)* | **`vecode` runs inside your coding agent** as a Skill (`SKILL.md`) or MCP (`vecode-mcp`) | Daily video editing, creative iteration, Demos | Chat naturally in **Antigravity, Claude Code, Codex, DSH, ZCode, Cursor, OpenCode**, etc. Reuses your host agent's native image tool & lets you tweak 3D previews interactively. |
| **2. Headless CLI / Batch** | **Your coding agent runs inside `vecode`** (`vecode edit` / `vecode batch`) | Unattended runs, multi-GPU paper benchmarks, CI | One terminal command spawns `codex / claude / dsh / zcode / gemini / opencode / qwen-code / kimi / openai-api` headlessly and archives `final.mp4`, `telemetry_v1.json`, and `report.html`. |

---

## Key Highlights

- **Universal Multi-Agent Support**: Use directly inside **Antigravity, Claude Code, Codex, DSH (`@deepseek-ai/dsh`), ZCode (`zcode-cli`), Cursor, Gemini CLI, OpenCode, Qwen Code, Kimi**, or via our built-in zero-CLI **`openai-api`** loop and zero-dependency **`vecode-mcp`** stdio MCP server.
- **Native Agent Image Editing First**: If your host agent already has a built-in image editing/generation tool (e.g., Antigravity `image-generator`, Codex image tool, or an image MCP), `--image-backend native` uses it directly — **no extra image API key needed**. Local open-weight (**`MiniMax-H3-Image`**, **`Qwen-Image-2.1`**, **`FLUX.2-dev`**) and cloud image APIs (**GPT Image 2.6**, **Seedream 5.5**, **FLUX.2 Pro/Max**, **Nano Banana 3**, **MiniMax H3-Image**, **Qwen-Image-2.0-Pro**) are also supported.
- **Native `MiniMax-H3 Ref2VA` Default + Late-2026 Pluggable Video Backends**:
  - **Recommended Default (`h3`)**: Local native `MiniMax-H3 Ref2VA` (30 steps, multi-GPU TP 2/4/8 or 1-GPU streaming offload) for strongest visual quality and texture sharpness.
  - **Fine-Grained 3D Control / Paper Benchmark (`solar`)**: Undistilled 30-step `SolarRenderer` (`MiniMax-H3 Ref2VA` + Stage-2 `control_lora`, continuous `--structure-until u ∈ [0, 1]`, multi-GPU SP 2/4/8).
  - **Zero-GPU Cloud APIs (Late 2026)**: `h3-api` (**MiniMax Hailuo H3**), `happywan-api` (**Alibaba HappyWan**), `magi2-api` (**Sand.ai MAGI-2**), `seedance-api` (**Seedance 2.5**), `kling-api` (**Kling 4.0 / 4.5 Omni**), `wan-r2v-api` (Wan 2.7 R2V), `wan-vace-api` (Wan 2.2 VACE consuming exact Blender 3D Z-depth passes), `runway-api` (Gen-4.5 / Veo 3.1), and `custom-cmd`.
- **Practical Workflow Extras**:
  - `--inner-only` + `vecode render-last <run_dir>`: Iterate on 3D motion & first frame cheaply on CPU before spending GPU/API credits on video rendering.
  - `--blend scene.blend` & `--from-run <prev_dir>`: Reuse existing 3D scenes or chain multi-turn edits seamlessly.
  - `--keep-audio` / `--native-audio`: Preserve source audio or enable native joint audio-video synthesis.
  - Automatic interactive **`report.html`**: Split-curtain white-model sliders (`Source ↔ Recon 3D`, `Ours ↔ Edited 3D`), `apply_edit.py` code view, and telemetry.
  - **`vecode doctor`**: One-command environment and backend readiness check.

---

## Practical Recommendations (Choosing Your Setup)

Because every stage is decoupled behind clean interfaces, you can mix and match components based on your hardware and agent strength:

1. **Phase 1 — Do you need MAVE?**
   - **Strong frontier coding agent** (e.g., **GPT-6.3 Astra**, Claude Opus, Gemini Pro): **We recommend skipping MAVE** (`--recon-backend agent-direct` or letting the agent build `scene.blend` directly in Skill mode). Strong multimodal agents can inspect source frames and write a clean, task-focused coarse white-model `.blend` in minutes — with zero local perception GPU requirements and less proxy clutter.
   - **Lighter / cost-efficient coding agent** (e.g., **DeepSeek-V4.1-Flash**) or **large-scale automated benchmarks** (hundreds of diverse clips): Use **`--recon-backend mave`** so dedicated 3D perception models supply accurate camera trajectories and scene layouts upfront.
2. **Video Renderer Selection**
   - **Best overall visual quality (Recommended Default)**: Native **`MiniMax-H3 Ref2VA`** (`--renderer h3` locally, or `--renderer h3-api` without 80 GB GPUs).
   - **Strictest 3D geometry / camera / physics adherence (and paper benchmark reproduction)**: Switch to **`--renderer solar`** (`SolarRenderer`, `control_lora`, with continuous `--structure-until u`, starting at `0.5` and raising to `0.8–1.0` for rigid physics or exact camera trajectories).
   - **Zero-GPU frontier alternatives & longer / native-audio clips**: **`happywan-api`** (Alibaba HappyWan, up to 45s & 70 refs), **`seedance-api`** (Seedance 2.5, up to 30s), **`kling-api`** (Kling 4.0/4.5 Omni), **`magi2-api`** (Sand.ai MAGI-2, 480B MoE), or **`wan-vace-api`** (exact Blender Z-depth pass + first frame).
3. **First-Frame Image Editor Selection**
   - **Using Antigravity, Codex, or an MCP-enabled agent with built-in image editing?** Leave **`--image-backend native`** — your agent calls its own image tool directly with zero extra API keys.
   - **Headless / batch runs (local GPU)**: **`minimax-h3-image`** (highest local alignment with H3, 6-step distilled), **`qwen-image-2.1`** (lighter 7B, up to 10 refs), or **`flux2`** (`FLUX.2-dev`, strong multi-reference photorealism).
   - **Headless / batch runs (cloud API)**: **`openai-image-api`** (GPT Image 2.6), **`seedream-api`** (Seedream 5.5, fast synchronous multi-ref), **`flux2-api`** (FLUX.2 Pro/Max), **`gemini-image-api`** (Nano Banana 3), **`h3-image-api`**, or **`qwen-image-2.0-api`**.
4. **Save Compute & API Credits**
   - For complex 3D camera or physics edits, run **`--inner-only`** first (pure Blender + first frame, fast on a laptop CPU), open the generated **`report.html`** to verify the 3D white-model motion and first frame, and only then run **`vecode render-last <run_dir>`** to invoke the video renderer.

---

## Installation

```bash
git clone https://github.com/nagara214/video-editing-as-coding.git
cd video-editing-as-coding
pip install -e ".[vision,api]"   # add `,local` for local GPU PyTorch/diffusers inference
vecode doctor
```

Copy [`vecode.example.yaml`](vecode.example.yaml) to `vecode.yaml` (gitignored) or export environment variables to point to local checkpoints or cloud API keys. Blender 4.5+ is auto-detected from `BLENDER_BIN`, `tools/blender/blender`, `PATH`, or `/Applications/Blender.app` on macOS.

---

## Quickstart

### Mode 1 — Inside Your Agent: Install as a Universal Skill *(Recommended)*
Use `vecode` directly inside **Antigravity, Claude Code, Codex, DSH, ZCode, Cursor, Gemini CLI, or OpenCode**:

```bash
# Option A: install via the standard Agent Skills CLI
npx skills add nagara214/video-editing-as-coding

# Option B: symlink or copy skills/video-editing-as-coding into your agent's skills folder
ln -s "$PWD/skills/video-editing-as-coding" ~/.claude/skills/video-editing-as-coding        # Claude Code
ln -s "$PWD/skills/video-editing-as-coding" ~/.codex/skills/video-editing-as-coding         # Codex
ln -s "$PWD/skills/video-editing-as-coding" ~/.gemini/config/skills/video-editing-as-coding # Antigravity
```
*(Or simply open this repo in your agent — `AGENTS.md` and `CLAUDE.md` point directly to `SKILL.md`.)*

Then chat naturally with your agent:

> *"Edit `demo.mp4`: replace the man with Steve, turn the scene into Minecraft style, and orbit the camera 260° overhead in reverse."*

Your agent follows the exact two-loop protocol automatically — using its own native image tool for frame 0 if available, Blender for 3D scene edits, and `vecode render-video` (or `vecode-mcp`) for neural rendering.

### Mode 2 — Inside Your Agent: Stdio MCP Server (`vecode-mcp`, Zero Extra Dependencies)
Register `vecode-mcp` in any MCP client (Antigravity, Claude Desktop, Cursor, Claude Code, DSH, ZCode):

```json
{
  "mcpServers": {
    "video-editing-as-coding": {
      "command": "vecode-mcp"
    }
  }
}
```
Exposes 5 tools over stdio: `inspect_scene`, `render_whitemodel`, `edit_first_frame`, `render_video`, and `build_report`.

### Mode 3 — Wrapping an Agent: Headless CLI (`vecode edit` / `vecode batch`)

```bash
# 1. Local native MiniMax-H3 default (with Codex, DSH, ZCode, Claude, Gemini, etc.)
vecode edit input.mp4 "Orbit the camera 180 degrees around the subject" \
  --agent dsh \
  --renderer h3 \
  --image-backend minimax-h3-image

# 2. Zero-GPU cloud workflow (strong agent skips MAVE + HappyWan / Seedance 2.5 / MAGI-2 / H3 API)
vecode edit input.mp4 "Turn the scene into Studio Ghibli anime style and add falling cherry blossoms" \
  --recon-backend agent-direct \
  --agent zcode \
  --renderer happywan-api \
  --image-backend native \
  --native-audio

# 3. Cheap CPU preview first -> inspect report.html -> render final video when satisfied
vecode edit input.mp4 "Make the cup slide off the table" --blend scene.blend --inner-only --out-dir runs/cup
vecode render-last runs/cup --renderer h3-api --keep-audio

# 4. Multi-turn iterative editing (reuses edited_scene.blend from a prior run)
vecode edit input.mp4 "Now push the camera in slowly during the second half" --from-run runs/cup --renderer h3

# 5. Subject / style reference images (passed to both frame-0 edit and video renderer)
vecode edit input.mp4 "Replace the actor with the Spider-Man suit from the reference" \
  --ref spidey_suit.png --renderer h3
```

---

## Supported Backends

### Video Renderers (`--renderer`)
| Backend | Mode | Model / Conditioning | Notes |
|---|---|---|---|
| **`h3`** *(Default)* | Local GPU | Native `MiniMax-H3 Ref2VA` (30 steps) | Best overall visual quality; multi-GPU TP 2/4/8 (`--sp-size`) & 1-GPU streaming offload |
| **`solar`** | Local GPU | Undistilled 30-step `SolarRenderer` (`control_lora`) | Tighter 3D/camera control & paper benchmark reproduction (`--structure-until u`, SP 2/4/8) |
| **`solar-4step`** | Local GPU | 4-step distilled `SolarRenderer` | Fast preview on local GPU |
| **`h3-api`** | Cloud API | MiniMax Hailuo H3 / H3-Highspeed / fal.ai | Official `/v1/video_generation` or `minimax/h3/reference-to-video`; native audio |
| **`happywan-api`** | Cloud API | **Alibaba HappyWan** (`happywan` / `happywan-prime`) | Dec 2026 flagship; 2–45s single pass, up to 50 images + 10 videos, native audio |
| **`magi2-api`** | Cloud API | **Sand.ai MAGI-2** (`magi-2`, 480B MoE) | Up to 20 multimodal refs, 4–30s 1080p, native audio (`MAGI_API_KEY` or `FAL_KEY`) |
| **`seedance-api`** | Cloud API | **ByteDance Seedance 2.5** (`doubao-seedance-2-5-260628`) | Volcengine Ark / BytePlus R2V; up to 30 images + 10 videos, 4–30s, native audio |
| **`kling-api`** | Cloud API | **Kling 4.0 / 4.5 Omni** (`kling-video-v4`) | `@image_1` + `@video_1` multimodal reference; up to 30s, native audio |
| **`wan-r2v-api`** | Cloud API | Alibaba Wan 2.7 R2V (`wan2.7-r2v`) | DashScope `Video 1` + `Image 1` reference-to-video |
| **`wan-vace-api`** | Cloud API | Wan 2.2 VACE Depth (`fal-ai/wan-22-vace-fun-a14b/depth`) | Automatically exports exact Blender 3D Z-depth video + edited first frame |
| **`runway-api`** | Cloud API | Runway Gen-4.5 / Veo 3.1 | `referenceVideos` + `promptImage` |
| **`custom-cmd`** | Hook | Any CLI / ComfyUI / future model | `--render-cmd "my_script.py {structure} {depth} {first} {caption} {output}"` |

### First-Frame Image Editors (`--image-backend`)
| Backend | Mode | Description |
|---|---|---|
| **`native`** *(Skill Default)* | Host Agent | Uses your agent's built-in image tool directly (Antigravity, Codex, image MCP) — zero API setup |
| **`minimax-h3-image`** | Local Open | 33.1B 6-step distilled `MiniMax-H3-Image` (4-stage <72 GB VRAM; paper benchmark default) |
| **`qwen-image-2.1`** | Local Open | Latest **`Qwen/Qwen-Image-2.1`** / `Turbo` (`QwenImage21Pipeline`, 7B, up to 10 refs, 2K) |
| **`flux2`** | Local Open | Black Forest Labs **`black-forest-labs/FLUX.2-dev`** (32B, up to 10 refs, 4MP, CPU offload) |
| **`openai-image-api`** | Cloud API | OpenAI **GPT Image 2.6** (`gpt-image-2.6`, top-tier Image Editing Arena) |
| **`seedream-api`** | Cloud API | ByteDance **Seedream 5.5** (`doubao-seedream-5-5-261028`, Volcengine Ark, up to 10 refs) |
| **`flux2-api`** | Cloud API | Black Forest Labs **FLUX.2 Pro / Max** (`api.bfl.ai/v1/flux-2-pro`, up to 8 refs) |
| **`gemini-image-api`** | Cloud API | Google **Nano Banana 3 / Nano Banana Pro** (`google-genai`) |
| **`h3-image-api`** | Cloud API | MiniMax H3-Image `/v1/images/edits` (1–16 refs) |
| **`qwen-image-2.0-api`** | Cloud API | Alibaba DashScope `qwen-image-2.0-pro` (1–6 refs) |
| **`custom-cmd`** | Hook | `--image-cmd "my_edit.py {source} {prompt} {output}"` |

### Coding Agents (`--agent`)
`codex` · `claude` · `dsh` (DeepSeek Harness) · `zcode` (Z.ai GLM ZCode) · `gemini` · `opencode` · `qwen-code` · `kimi` · `openai-api` (built-in zero-CLI Vision + Tool-Calling loop) · `custom-cmd` — plus conversational Skill/MCP support for **Antigravity, Cursor, Windsurf, and Claude Desktop**.

---

## Reproducing Paper Benchmarks

1. **Phase 1 (MAVE 3D Lifting, 900s target / 1800s hard limit)**:
   ```bash
   bash scripts/run_mave_node_8gpu.sh my_job 0 1 videos_manifest.json out_root --wave-size 4
   ```
2. **Phase 2 (Closed-Loop Edit–Render–Verify, $K_{\max}=2$)**:
   ```bash
   bash scripts/run_phase2_v1_node.sh my_job 0 1 out_root/logs \
     --manifest tasks_manifest.json \
     --mave-root out_root/mave_out \
     --edit-root out_root/edited \
     --render-root out_root/rendered \
     --vid-720p-dir out_root/videos_720p \
     --renderer solar \
     --image-backend minimax-h3-image \
     --default-structure-until 0.5 \
     --max-renders 2 --max-image-edits 3
   ```
3. **Aggregate Telemetry**:
   ```bash
   vecode telemetry out_root/rendered --manifest tasks_manifest.json
   ```

---

## Citation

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
