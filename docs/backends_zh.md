# 支持的后端与配置参考

<p>🌐 <a href="backends.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="../README_zh.md">← 返回首页</a></p>

所有后端共享完全相同的双层闭环 3D 编辑协议，可通过命令行参数、`vecode.yaml`（可从 [`vecode.example.yaml`](../vecode.example.yaml) 复制）或环境变量灵活切换。

随时运行 `vecode doctor`，即可检测本机已就绪的二进制工具、本地权重、Coding Agent 与云端 API Key。

---

## 1. 视频渲染器（`--renderer`）

| 后端 | 模式 | 模型 / 平台 | 所需环境变量 / 权重 | 说明 |
|---|---|---|---|---|
| **`auto`** *(CLI 默认)* | 自动探测 | 自动按顺序检测本地 `h3` → 已配置的 API Key → `export-pack` | 下列任意一种（或零配置） | 启动前明确打印实际执行方案；显式指定的参数绝不静默降级 |
| **`h3`** *(本地推荐默认)* | 本地 GPU | 原生 `MiniMax-H3 Ref2VA`（30 steps） | `MINIMAX_H3_DIR` | 综合画质最佳；支持多卡 TP 2/4/8（`--sp-size`）与单卡流式 offload |
| **`solar`** | 本地 GPU | 未蒸馏 30-step `SolarRenderer`（`control_lora`） | `MINIMAX_H3_DIR`, `SOLAR_ROOT`, `SOLAR_CONTROL_LORA` | 3D 几何 / 精确运镜 / 刚体物理控制最严；支持连续 `--structure-until u ∈ [0, 1]` 与 SP 2/4/8 |
| **`solar-4step`** | 本地 GPU | 4-step 蒸馏 `SolarRenderer` | 同上 + `SOLAR_DMD_LORA` | 本地快速预览 |
| **`h3-api`** | 云端 API | MiniMax 海螺 H3 / H3-Highspeed / fal.ai | `MINIMAX_API_KEY` 或 `FAL_KEY` | 官方 `/v1/video_generation` 或 `minimax/h3/reference-to-video`；支持原生音频 |
| **`happywan-api`** | 云端 API | **阿里 HappyWan**（`happywan` / `happywan-prime`） | `DASHSCOPE_API_KEY` | 2026 年 12 月旗舰；单次 2–45s，支持最多 50 图 + 10 视频参考与原生音频 |
| **`magi2-api`** | 云端 API | **Sand.ai MAGI-2**（`magi-2`，480B MoE） | `MAGI_API_KEY` / `WAVESPEED_API_KEY` 或 `FAL_KEY` | 支持最多 20 路多模态参考，4–30s 1080p，原生音频 |
| **`seedance-api`** | 云端 API | **字节 Seedance 2.5**（`doubao-seedance-2-5-260628`） | `ARK_API_KEY`（或 `SEEDANCE_API_KEY`） | 火山方舟 / BytePlus R2V；支持最多 30 图 + 10 视频，4–30s，原生音频 |
| **`kling-api`** | 云端 API | **可灵 Kling 4.0 / 4.5 Omni**（`kling-video-v4`） | `KLING_API_KEY` | `@image_1` + `@video_1` 多模态参考；最长 30s，原生音频 |
| **`wan-r2v-api`** | 云端 API | 阿里 Wan 2.7 R2V（`wan2.7-r2v`） | `DASHSCOPE_API_KEY` | 阿里百炼 `Video 1` + `Image 1` 参考生视频 |
| **`wan-vace-api`** | 云端 API | Wan 2.2 VACE Depth（`fal-ai/wan-22-vace-fun-a14b/depth`） | `FAL_KEY` | 自动导出精确 Blender 3D Z-Depth 视频 + 编辑后首帧 |
| **`runway-api`** | 云端 API | Runway Gen-4.5 / Veo 3.1 | `RUNWAY_API_KEY` | `referenceVideos` + `promptImage` |
| **`export-pack`** | 零 API | 网页版交接包（`export_pack/`） | 无 | 输出 `edited_whitemodel.mp4` + `first_frame.png` + `prompt_ready.txt`，直接拖进海螺 / 即梦 / 可灵 / HappyWan 网页版出片 |
| **`custom-cmd`** | 自定义钩子 | 任意 CLI / ComfyUI / 未来新模型 | `--render-cmd` 或 `VECODE_RENDER_CMD` | 支持占位符 `{source}`, `{structure}`, `{depth}`, `{first}`, `{refs}`, `{caption}`, `{u}`, `{steps}`, `{seed}`, `{output}` |

**音频参数**：传入 `--keep-audio` 可将源视频音轨自动封装回无声渲染成片；传入 `--native-audio` 可在支持的云端视频 API 上启用原生音画同步生成。

---

## 2. 首帧图像编辑器（`--image-backend`）

仅在编辑需要改变第 0 帧外观、场景布局或相机初始构图时调用；纯运镜或从原始首帧出发的物理/动作编辑会直接复用 `orig_first.png`。

| 后端 | 模式 | 模型 / 平台 | 所需环境变量 / 权重 | 说明 |
|---|---|---|---|---|
| **`native`** *(Skill 默认)* | 宿主 Agent | Agent 自带生图/改图工具（Antigravity、Codex、生图 MCP） | 无 | 当你的 Coding Agent 本身具备原生改图能力时零额外配置 |
| **`auto`** *(CLI 默认)* | 自动探测 | 本地 H3-Image → 同平台单 Key 自动配对 → 其他可用 Key → `manual` | 下列任意一种（或无） | 自动与你配置的视频 API Key 配对（MiniMax / 火山方舟 / 阿里百炼） |
| **`manual`** | 零 API | 生成 `export_pack/first_frame_prompt.txt` | 无 | 在任意网页工具改完 `orig_first.png` 后存为 `edited_first.png` 即可继续 |
| **`minimax-h3-image`** | 本地开源 | 33.1B 6-step 蒸馏 `MiniMax-H3-Image` | `MINIMAX_H3_IMAGE_DIR` | 4 阶段顺序推理（显存 <72 GB）；论文默认首帧编辑模型 |
| **`qwen-image-2.1`** | 本地开源 | `Qwen/Qwen-Image-2.1` / `Turbo`（`QwenImage21Pipeline`） | Hugging Face / 本地 GPU | 7B 底座，支持最多 10 张参考图，原生 2K，40 steps |
| **`flux2`** | 本地开源 | `black-forest-labs/FLUX.2-dev`（`Flux2Pipeline`） | Hugging Face / 本地 GPU | 32B MM-DiT，支持最多 10 张参考图，4MP，内置 CPU offload |
| **`openai-image-api`** | 云端 API | OpenAI **GPT Image 2.6**（`gpt-image-2.6`） | `OPENAI_API_KEY` | 顶级指令遵循与多图融合编辑 |
| **`seedream-api`** | 云端 API | 字节 **Seedream 5.5**（`doubao-seedream-5-5-261028`） | `ARK_API_KEY`（或 `SEEDREAM_API_KEY`） | 火山方舟同步多图参考（最多 10 张）；与 `seedance-api` 共享单 Key |
| **`flux2-api`** | 云端 API | Black Forest Labs **FLUX.2 Pro / Max**（`flux-2-pro`） | `BFL_API_KEY` | BFL 官方 REST API（`input_image`..`input_image_8`） |
| **`gemini-image-api`** | 云端 API | Google **Nano Banana 3 / Pro** | `GEMINI_API_KEY` | 通过 `google-genai` SDK 调用 |
| **`h3-image-api`** | 云端 API | MiniMax H3-Image（`/v1/images/edits`） | `MINIMAX_API_KEY` | 1–16 张参考图；与 `h3-api` 共享单 Key |
| **`qwen-image-2.0-api`** | 云端 API | 阿里百炼 `qwen-image-2.0-pro` | `DASHSCOPE_API_KEY` | 1–6 张参考图；与 `happywan-api` / `wan-r2v-api` 共享单 Key |
| **`custom-cmd`** | 自定义钩子 | 任意自定义脚本 / ComfyUI | `--image-cmd` 或 `VECODE_IMAGE_CMD` | 支持占位符 `{source}`, `{refs}`, `{prompt}`, `{output}` |

---

## 3. Coding Agent（`--agent`）

- **交互式 Skill / MCP 模式**（在你的宿主 Agent 内直接对话使用）：**Antigravity**、**Claude Code**、**Codex**、**DSH**、**ZCode**、**Cursor**、**Windsurf**、**Gemini CLI**、**OpenCode**、**Qwen Code**、**Kimi**、**Claude Desktop**。
- **无头 CLI 驱动（`vecode edit --agent <name>`）**：

| 驱动名 | 底层执行命令 | 自定义可执行文件环境变量 |
|---|---|---|
| `codex` | `codex exec -m <model> --ephemeral --dangerously-bypass-approvals-and-sandbox -C <dir> -` | `CODEX_BIN` |
| `claude` | `claude -p --dangerously-skip-permissions [--model <model>]` | `CLAUDE_BIN` |
| `dsh` | `dsh --profile headless`（未全局安装时自动回退到 `npx -y @deepseek-ai/dsh --profile headless`） | `DSH_BIN` |
| `zcode` | `zcode --prompt <text> --cwd <dir> --mode yolo` | `ZCODE_BIN` |
| `gemini` | `gemini -p <text> --approval-mode yolo [-m <model>]` | `GEMINI_BIN` |
| `opencode` | `opencode run [-m <model>] <text>` | `OPENCODE_BIN` |
| `qwen-code` | `qwen -p <text> --yolo [-m <model>]` | `QWEN_CODE_BIN` |
| `kimi` | `kimi -p --file <prompt_file>` | `KIMI_BIN` |
| `openai-api` | 内置零 CLI 多模态视觉 + 工具调用闭环（`OPENAI_API_KEY`、`OPENAI_BASE_URL`、`OPENAI_MODEL`） | — |
| `custom-cmd` | 通过 `--agent-cmd` / `VECODE_AGENT_CMD` 自定义命令模板（支持 `{prompt_file}`, `{work_dir}`, `{model}`） | — |

---

## 4. 云端 API 的媒体文件上传配置

云端视频与图像 API 通常接受公网 HTTPS URL 或 data URI。可在 `vecode.yaml` 的 `api.media_upload`（或环境变量 `VECODE_MEDIA_UPLOAD`）中配置：
- `auto` *(默认)*：若设置了 `FAL_KEY` 则自动通过 `fal_client.upload_file` 上传；否则若配置了 `VECODE_MEDIA_UPLOAD_CMD` 则调用自定义上传命令；否则自动编码为 RFC 2397 base64 data URI。
- `custom-upload-cmd`：例如 `VECODE_MEDIA_UPLOAD_CMD="ossutil cp {path} oss://my-bucket/tmp/{name} && echo https://cdn.example.com/tmp/{name}"`。
