# Supported Backends & Configuration Reference

<p>🌐 <strong>English</strong> &nbsp;|&nbsp; <a href="backends_zh.md">简体中文</a> &nbsp;|&nbsp; <a href="../README.md">← Back to README</a></p>

All backends share the exact same two-loop 3D editing protocol and can be selected via CLI flags, `vecode.yaml` (copy from [`vecode.example.yaml`](../vecode.example.yaml)), or environment variables.

Run `vecode doctor` at any time to verify which binaries, local checkpoints, agents, and API keys are ready on your machine.

---

## 1. Video Renderers (`--renderer`)

| Backend | Mode | Model / Provider | Required Env / Weights | Notes |
|---|---|---|---|---|
| **`auto`** *(CLI edit default)* | Auto | Auto-detects local `h3` → detected API key → `export-pack` | Any below (or none) | Prints explicit preflight plan before running; never silently downgrades an explicit flag |
| **`h3`** *(Recommended local default)* | Local GPU | Native `MiniMax-H3 Ref2VA` (30 steps) | `MINIMAX_H3_DIR` | Best overall visual quality; supports multi-GPU TP 2/4/8 (`--sp-size`) & 1-GPU streaming offload |
| **`solar`** | Local GPU | Undistilled 30-step `SolarRenderer` (`control_lora`) | `MINIMAX_H3_DIR`, `SOLAR_ROOT`, `SOLAR_CONTROL_LORA` | Tightest 3D geometry / camera / physics adherence; continuous `--structure-until u ∈ [0, 1]`, SP 2/4/8 |
| **`solar-4step`** | Local GPU | 4-step distilled `SolarRenderer` | Above + `SOLAR_DMD_LORA` | Fast local preview |
| **`h3-api`** | Cloud API | MiniMax Hailuo H3 / H3-Highspeed / fal.ai | `MINIMAX_API_KEY` or `FAL_KEY` | Official `/v2/video_generation` or `minimax/h3/reference-to-video`; native audio |
| **`happywan-api`** | Cloud API | **Alibaba HappyWan** (`happywan` / `happywan-prime`) | `DASHSCOPE_API_KEY` | Dec 2026 flagship; 2–45s single pass, up to 50 images + 10 videos, native audio |
| **`magi2-api`** | Cloud API | **Sand.ai MAGI-2** (`magi-2`, 480B MoE) | `MAGI_API_KEY` / `WAVESPEED_API_KEY` or `FAL_KEY` | Up to 20 multimodal refs, 4–30s 1080p, native audio |
| **`seedance-api`** | Cloud API | **ByteDance Seedance 2.5** (`doubao-seedance-2-5-260628`) | `ARK_API_KEY` (or `SEEDANCE_API_KEY`) | Volcengine Ark / BytePlus R2V; up to 30 images + 10 videos, 4–30s, native audio |
| **`kling-api`** | Cloud API | **Kling 4.0 / 4.5 Omni** (`kling-video-v4`) | `KLING_API_KEY` | `@image_1` + `@video_1` multimodal reference; up to 30s, native audio |
| **`wan-r2v-api`** | Cloud API | Alibaba Wan 2.7 R2V (`wan2.7-r2v`) | `DASHSCOPE_API_KEY` | DashScope `Video 1` + `Image 1` reference-to-video |
| **`wan-vace-api`** | Cloud API | Wan 2.2 VACE Depth (`fal-ai/wan-22-vace-fun-a14b/depth`) | `FAL_KEY` | Automatically exports exact Blender 3D Z-depth video + edited first frame |
| **`runway-api`** | Cloud API | Runway Gen-4.5 / Veo 3.1 | `RUNWAY_API_KEY` | `referenceVideos` + `promptImage` |
| **`export-pack`** | Zero-API | Web-UI Handoff Bundle (`export_pack/`) | None | Outputs `edited_whitemodel.mp4` + `first_frame.png` + `prompt_ready.txt` for Hailuo / Jimeng / Kling / HappyWan web apps |
| **`custom-cmd`** | Hook | Any CLI / ComfyUI / future model | `--render-cmd` or `VECODE_RENDER_CMD` | Supports `{source}`, `{structure}`, `{depth}`, `{first}`, `{refs}`, `{caption}`, `{u}`, `{steps}`, `{seed}`, `{output}` |

**Audio options**: Pass `--keep-audio` to mux source audio onto silent renders, or `--native-audio` on cloud APIs that support joint audio-video generation.

---

## 2. First-Frame Image Editors (`--image-backend`)

Only invoked when the edit changes frame 0 appearance, layout, or camera angle. Motion/physics edits starting from the original frame 0 reuse `orig_first.png` directly.

| Backend | Mode | Model / Provider | Required Env / Weights | Notes |
|---|---|---|---|---|
| **`native`** *(Skill default)* | Host Agent | Built-in agent image tool (Antigravity, Codex, image MCP) | None | Zero extra setup when your coding agent already has native image editing |
| **`auto`** *(CLI edit default)* | Auto | Local H3-Image → 1-Key platform pair → any detected key → `manual` | Any below (or none) | Automatically pairs with your video API key (MiniMax / Ark / DashScope) |
| **`manual`** | Zero-API | Writes `export_pack/first_frame_prompt.txt` | None | Edit `orig_first.png` in any web tool and save as `edited_first.png` |
| **`minimax-h3-image`** | Local Open | 33.1B 6-step distilled `MiniMax-H3-Image` | `MINIMAX_H3_IMAGE_DIR` | 4-stage sequential GPU inference (<72 GB VRAM); paper default |
| **`qwen-image-2.1`** | Local Open | `Qwen/Qwen-Image-2.1` / `Turbo` (`QwenImage21Pipeline`) | Hugging Face / local GPU | 7B backbone, up to 10 refs, native 2K, 40 steps |
| **`flux2`** | Local Open | `black-forest-labs/FLUX.2-dev` (`Flux2Pipeline`) | Hugging Face / local GPU | 32B MM-DiT, up to 10 refs, 4MP, CPU offload enabled |
| **`openai-image-api`** | Cloud API | OpenAI **GPT Image 2.6** (`gpt-image-2.6`) | `OPENAI_API_KEY` | Top-tier prompt adherence & multi-image editing |
| **`seedream-api`** | Cloud API | ByteDance **Seedream 5.5** (`doubao-seedream-5-5-261028`) | `ARK_API_KEY` (or `SEEDREAM_API_KEY`) | Volcengine Ark synchronous multi-ref (up to 10 images); pairs 1-Key with `seedance-api` |
| **`flux2-api`** | Cloud API | Black Forest Labs **FLUX.2 Pro / Max** (`flux-2-pro`) | `BFL_API_KEY` | Official BFL REST API (`input_image`..`input_image_8`) |
| **`gemini-image-api`** | Cloud API | Google **Nano Banana 3 / Pro** | `GEMINI_API_KEY` | Via `google-genai` SDK |
| **`h3-image-api`** | Cloud API | MiniMax H3-Image (`/v1/images/edits`) | `MINIMAX_API_KEY` | 1–16 refs; pairs 1-Key with `h3-api` |
| **`qwen-image-2.0-api`** | Cloud API | Alibaba DashScope `qwen-image-2.0-pro` | `DASHSCOPE_API_KEY` | 1–6 refs; pairs 1-Key with `happywan-api` / `wan-r2v-api` |
| **`custom-cmd`** | Hook | Any custom script / ComfyUI | `--image-cmd` or `VECODE_IMAGE_CMD` | Supports `{source}`, `{refs}`, `{prompt}`, `{output}` |

---

## 3. Coding Agents (`--agent`)

- **Interactive Skill / MCP mode** (works natively inside your host agent): **Antigravity**, **Claude Code**, **Codex**, **DSH**, **ZCode**, **Cursor**, **Windsurf**, **Gemini CLI**, **OpenCode**, **Qwen Code**, **Kimi**, **Claude Desktop**.
- **Headless CLI drivers (`vecode edit --agent <name>`)**:

| Driver | Underlying Command | Override Binary Env |
|---|---|---|
| `codex` | `codex exec -m <model> --ephemeral --dangerously-bypass-approvals-and-sandbox -C <dir> -` | `CODEX_BIN` |
| `claude` | `claude -p --dangerously-skip-permissions [--model <model>]` | `CLAUDE_BIN` |
| `dsh` | `dsh --profile headless` (falls back to `npx -y @deepseek-ai/dsh --profile headless`) | `DSH_BIN` |
| `zcode` | `zcode --prompt <text> --cwd <dir> --mode yolo` | `ZCODE_BIN` |
| `gemini` | `gemini -p <text> --approval-mode yolo [-m <model>]` | `GEMINI_BIN` |
| `opencode` | `opencode run [-m <model>] <text>` | `OPENCODE_BIN` |
| `qwen-code` | `qwen -p <text> --yolo [-m <model>]` | `QWEN_CODE_BIN` |
| `kimi` | `kimi -p --file <prompt_file>` | `KIMI_BIN` |
| `openai-api` | Built-in zero-CLI multimodal Vision + Tool-Calling loop (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`) | — |
| `custom-cmd` | User shell template via `--agent-cmd` / `VECODE_AGENT_CMD` (`{prompt_file}`, `{work_dir}`, `{model}`) | — |

---

## 4. Media Upload for Cloud APIs

Cloud video/image APIs accept either HTTPS URLs or data URIs. Configure via `api.media_upload` in `vecode.yaml` (or `VECODE_MEDIA_UPLOAD`):
- `auto` *(default)*: uses `fal_client.upload_file` if `FAL_KEY` is set, or `VECODE_MEDIA_UPLOAD_CMD` if configured, otherwise RFC 2397 base64 data URI.
- `custom-upload-cmd`: e.g. `VECODE_MEDIA_UPLOAD_CMD="ossutil cp {path} oss://my-bucket/tmp/{name} && echo https://cdn.example.com/tmp/{name}"`.
