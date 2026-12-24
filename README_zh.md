# Video Editing as Coding (`vecode`)

<p align="center">
  <strong>Video Editing is a Coding Problem: Editing Videos via 3D Scene Programs</strong><br/>
  <a href="https://arxiv.org/abs/2612.39604">arXiv:2612.39604</a> ·
  <a href="https://nagara214.github.io/video-editing-as-coding/">项目主页</a> ·
  <a href="https://huggingface.co/papers/2612.39604">Hugging Face</a><br/>
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

**Video Editing as Coding** 将视频编辑从“直接修改纠缠像素”重新定义为“**编辑可执行的 3D 场景程序（`scene.blend`）+ 解耦的首帧外观表示**”。通用多模态 Coding Agent 在**内循环**中编写 Blender 4.5+ Python 代码修改 3D 几何、运镜与物理运动并渲染白模校验，仅在首帧需要改变时更新首帧图像；随后在**外循环**中调用可插拔神经视频渲染器出片，并通过 `Src vs. Out` 视觉对比图进行自主验证与纠错——全程**零训练**。

---

## 两种使用方式（装进你的 Agent vs. 命令行调度 Agent）

两种模式共享同一套双层闭环协议和 4 个核心工具，按使用场景任选其一：

| 使用模式 | 包含关系 | 适用场景 | 使用方式 |
|---|---|---|---|
| **1. 在你的 Agent 里面用** *(推荐)* | **`vecode` 作为 Skill / MCP 运行在你的 Agent 内部** | 日常剪视频、做 Demo、多轮交互微调 | 装进 **Antigravity、Claude Code、Codex、DSH、ZCode、Cursor、OpenCode** 等直接对话。可直接复用宿主 Agent 自带生图能力，白模随时对话调整。 |
| **2. 命令行 / 批跑模式** | **Coding Agent 运行在 `vecode` 外壳内部**（`vecode edit` / `vecode batch`） | 无人值守批跑、论文 Benchmark 复现、CI | 一条终端命令自动拉起无头 `codex / claude / dsh / zcode / gemini / opencode / qwen-code / kimi / openai-api`，跑完自动归档 `final.mp4`、`telemetry_v1.json` 和 `report.html`。 |

---

## 核心特性

- **主流 Coding Agent 全兼容**：原生支持作为 Skill / MCP 装进 **Antigravity、Claude Code、Codex、DSH（`@deepseek-ai/dsh`）、ZCode（`zcode-cli`）、Cursor、Gemini CLI、OpenCode、Qwen Code、Kimi**，同时内置零外部 CLI 依赖的 **`openai-api`** 多模态工具调用循环与零第三方依赖的 **`vecode-mcp`** stdio MCP 服务。
- **优先使用宿主 Agent 原生生图，免配额外图像 API**：如果你用的 Agent 自带生图/改图能力（如 Antigravity `image-generator`、Codex 生图工具或已挂载的图像 MCP），默认 `--image-backend native` 直接调用即可，**无需额外图像 API Key**。无头批跑时也支持本地开源模型（**`MiniMax-H3-Image`**、最新 **`Qwen-Image-2.1`**、**`FLUX.2-dev`**）与主流闭源 API（**GPT Image 2.6**、**Seedream 5.5**、**FLUX.2 Pro/Max**、**Nano Banana 3**、**MiniMax H3-Image**、**Qwen-Image-2.0-Pro**）。
- **原生 `MiniMax-H3 Ref2VA` 默认渲染器 + 2026 前沿可插拔视频后端**：
  - **推荐默认（`h3`）**：本地原生 `MiniMax-H3 Ref2VA`（30 steps，支持 2/4/8 卡 TP 并行及单卡流式 offload），综合画质、纹理清晰度与真实感最佳。
  - **更精细 3D 控形 / 论文复现（`solar`）**：30 步未蒸馏 `SolarRenderer`（`MiniMax-H3 Ref2VA` + Stage-2 `control_lora`，支持连续 `--structure-until u ∈ [0, 1]` 与多卡 SP 2/4/8）。
  - **零 GPU 云端视频 API**：`h3-api`（**MiniMax Hailuo H3**）、`happywan-api`（**阿里 HappyWan**）、`magi2-api`（**Sand.ai MAGI-2**）、`seedance-api`（**字节 Seedance 2.5**）、`kling-api`（**可灵 Kling 4.0 / 4.5 Omni**）、`wan-r2v-api`（Wan 2.7 R2V）、`wan-vace-api`（Wan 2.2 VACE，自动消费 Blender 精确 3D Z-Depth 通道）、`runway-api`（Gen-4.5 / Veo 3.1）以及万能钩子 `custom-cmd`。
- **实用工程体验增强**：
  - `--inner-only` + `vecode render-last <run_dir>`：先在笔记本 CPU 上低成本把 3D 白模运动和首帧调满意，再花钱/花卡出最终视频。
  - `--blend scene.blend` 与 `--from-run <上次目录>`：复用已有 3D 场景或无缝进行多轮连续编辑。
  - `--keep-audio` / `--native-audio`：支持回混源视频原声或开启云端模型原生音画同出。
  - 自动生成单文件交互式对比页 **`report.html`**：内置竖线拉杆白模对比器（`原视频 ↔ 重建白模`、`编辑结果 ↔ 编辑白模`）、`apply_edit.py` 代码视图与运行统计。
  - **`vecode doctor`**：一键检查 Blender、ffmpeg、GPU、Agent CLI、本地权重与云端 API Key 是否就绪。

---

## 实用选型建议

所有阶段都通过标准接口解耦，可以根据你的硬件条件和 Agent 能力自由组合：

1. **阶段一（3D 场景重建）—— 什么时候用 MAVE？**
   - **使用强前沿多模态 Agent**（如 **GPT-6.3 Astra**、Claude Opus、Gemini Pro）：**建议直接跳过 MAVE**（用 `--recon-backend agent-direct` 或在 Skill 对话中让 Agent 直接建白模）。强 Agent 抽帧观察后几分钟就能写出干净、聚焦编辑目标的粗白模 `.blend`，既省去本地感知模型 GPU 环境，场景也更清爽。
   - **使用轻量 / 高性价比 Agent**（如 **DeepSeek-V4.1-Flash**）或**大规模自动化 Benchmark**（数百条多样视频）：建议使用 **`--recon-backend mave`**，由专用 3D 感知管线先提供稳定的相机轨迹与场景布局。
2. **视频渲染器怎么选？**
   - **日常综合画质最佳（推荐默认）**：原生 **`MiniMax-H3 Ref2VA`**（本地 `--renderer h3`，无 80GB 显卡选 `--renderer h3-api`）。
   - **对 3D 几何 / 运镜 / 刚体物理要求极严（及复现论文指标）**：切换 **`--renderer solar`**（`SolarRenderer` + `control_lora`，可通过 `--structure-until u` 精细调节控制强度，常规从 `0.5` 起步，强刚体/精确轨迹可提至 `0.8–1.0`）。
   - **零本地 GPU / 更长时长 / 原生音画同出**：按手头 API 选 **`happywan-api`**（阿里 HappyWan，最长 45s、支持 70 路参考）、**`seedance-api`**（Seedance 2.5，最长 30s）、**`kling-api`**（Kling 4.0/4.5 Omni）、**`magi2-api`**（Sand.ai MAGI-2 480B MoE）或 **`wan-vace-api`**（直接吃 Blender 精确 Z-Depth 通道）。
3. **首帧图像编辑器怎么选？**
   - **正在用 Antigravity / Codex 或已挂生图 MCP 的 Agent**：保持 **`--image-backend native`**，零配置直接调用宿主原生生图能力。
   - **无头批跑（本地 GPU）**：**`minimax-h3-image`**（与 H3 同源、6 步蒸馏画质最佳）、**`qwen-image-2.1`**（更轻量的 7B、最多 10 参考图）或 **`flux2`**（`FLUX.2-dev`）。
   - **无头批跑（云端 API）**：**`openai-image-api`**（GPT Image 2.6）、**`seedream-api`**（Seedream 5.5，同步直出速度快）、**`flux2-api`**（FLUX.2 Pro/Max）、**`gemini-image-api`**（Nano Banana 3）、**`h3-image-api`** 或 **`qwen-image-2.0-api`**。
4. **省钱省卡工作流**
   - 复杂运镜或物理编辑建议先加 **`--inner-only`** 跑完内循环，打开生成的 **`report.html`** 拉杆确认白模轨迹和首帧无误后，再运行 **`vecode render-last <run_dir>`** 触发最终渲染。

---

## 安装

```bash
git clone https://github.com/nagara214/video-editing-as-coding.git
cd video-editing-as-coding
pip install -e ".[vision,api]"   # 如需本地 GPU 推理请追加 `,local`
vecode doctor
```

将 [`vecode.example.yaml`](vecode.example.yaml) 复制为 `vecode.yaml`（已加入 `.gitignore`）或通过环境变量配置本地权重路径 / 云端 API Key。Blender 4.5+ 会按 `BLENDER_BIN` → `tools/blender/blender` → `PATH` → macOS `/Applications/Blender.app` 自动探测。

---

## 快速上手

### 方式一：装进你的 Agent —— 作为通用 Skill 使用 *(推荐)*
直接装进 **Antigravity、Claude Code、Codex、DSH、ZCode、Cursor、Gemini CLI 或 OpenCode**：

```bash
# 方式 A：通过标准 Agent Skills CLI 一键安装
npx skills add nagara214/video-editing-as-coding

# 方式 B：软链或复制 skills/video-editing-as-coding 到对应 Agent 的 skills 目录
ln -s "$PWD/skills/video-editing-as-coding" ~/.claude/skills/video-editing-as-coding        # Claude Code
ln -s "$PWD/skills/video-editing-as-coding" ~/.codex/skills/video-editing-as-coding         # Codex
ln -s "$PWD/skills/video-editing-as-coding" ~/.gemini/config/skills/video-editing-as-coding # Antigravity
```
*（或者直接在你的 Agent 中打开本仓库——`AGENTS.md` 与 `CLAUDE.md` 会自动引导加载 `SKILL.md`。）*

随后直接用自然语言跟 Agent 对话即可：

> *"帮我编辑 `demo.mp4`：把里面的男人换成 Minecraft 的史蒂夫，整体改成我的世界像素风，并且镜头从头顶反向环绕 260°。"*

Agent 会自动执行完整的两层闭环——有原生生图工具就直接用来改首帧，用 Blender 写 3D 场景代码，最后调用 `vecode render-video`（或 `vecode-mcp`）出片并看对比图验收。

### 方式二：装进你的 Agent —— Stdio MCP 服务（`vecode-mcp`，零第三方依赖）
在任意支持 MCP 的客户端（Antigravity、Claude Desktop、Cursor、Claude Code、DSH、ZCode）中注册：

```json
{
  "mcpServers": {
    "video-editing-as-coding": {
      "command": "vecode-mcp"
    }
  }
}
```
自动暴露 5 个工具：`inspect_scene`、`render_whitemodel`、`edit_first_frame`、`render_video`、`build_report`。

### 方式三：外层调度 Agent —— 命令行一键跑（`vecode edit` / `vecode batch`）

```bash
# 1. 本地默认原生 MiniMax-H3（可自由切换 codex / dsh / zcode / claude / gemini / opencode 等）
vecode edit input.mp4 "Orbit the camera 180 degrees around the subject" \
  --agent dsh \
  --renderer h3 \
  --image-backend minimax-h3-image

# 2. 零 GPU 云端全链路（强 Agent 跳过 MAVE + HappyWan / Seedance 2.5 / MAGI-2 / H3 API）
vecode edit input.mp4 "Turn the scene into Studio Ghibli anime style and add falling cherry blossoms" \
  --recon-backend agent-direct \
  --agent zcode \
  --renderer happywan-api \
  --image-backend native \
  --native-audio

# 3. 省钱预览：先跑内循环 -> 打开 report.html 确认白模和首帧 -> 再补渲染最终视频
vecode edit input.mp4 "Make the cup slide off the table" --blend scene.blend --inner-only --out-dir runs/cup
vecode render-last runs/cup --renderer h3-api --keep-audio

# 4. 多轮连续编辑（直接继承上次运行的 edited_scene.blend）
vecode edit input.mp4 "Now push the camera in slowly during the second half" --from-run runs/cup --renderer h3

# 5. 传入角色/风格参考图（自动同时透传给首帧编辑与视频渲染）
vecode edit input.mp4 "Replace the actor with the Spider-Man suit from the reference" \
  --ref spidey_suit.png --renderer h3
```

---

## 支持的后端列表

### 视频渲染器（`--renderer`）
| 后端 | 运行方式 | 底层模型 / 条件 | 说明 |
|---|---|---|---|
| **`h3`** *(默认)* | 本地 GPU | 原生 `MiniMax-H3 Ref2VA`（30 steps） | 综合画质与纹理最佳；支持多卡 TP 2/4/8（`--sp-size`）与单卡流式 offload |
| **`solar`** | 本地 GPU | 30 步未蒸馏 `SolarRenderer`（`control_lora`） | 3D 结构/运镜控形更严格，用于论文指标复现（`--structure-until u`，SP 2/4/8） |
| **`solar-4step`** | 本地 GPU | 4 步蒸馏 `SolarRenderer` | 本地快速预览 |
| **`h3-api`** | 云端 API | MiniMax Hailuo H3 / H3-Highspeed / fal.ai | 官方 `/v1/video_generation` 或 `minimax/h3/reference-to-video`，原生音效 |
| **`happywan-api`** | 云端 API | **阿里 HappyWan**（`happywan` / `happywan-prime`） | 2026 年 12 月旗舰；单次 2–45s，支持 50 图 + 10 视频参考，原生音效 |
| **`magi2-api`** | 云端 API | **Sand.ai MAGI-2**（`magi-2`，480B MoE） | 最多 20 路多模态参考，4–30s 1080p，原生音效（`MAGI_API_KEY` 或 `FAL_KEY`） |
| **`seedance-api`** | 云端 API | **字节 Seedance 2.5**（`doubao-seedance-2-5-260628`） | 火山方舟 / BytePlus R2V；最多 30 图 + 10 视频，4–30s，原生音效 |
| **`kling-api`** | 云端 API | **可灵 Kling 4.0 / 4.5 Omni**（`kling-video-v4`） | `@image_1` + `@video_1` 多模态参考，最长 30s，原生音效 |
| **`wan-r2v-api`** | 云端 API | 阿里 Wan 2.7 R2V（`wan2.7-r2v`） | DashScope `Video 1` + `Image 1` 参考生视频 |
| **`wan-vace-api`** | 云端 API | Wan 2.2 VACE Depth（`fal-ai/wan-22-vace-fun-a14b/depth`） | 自动利用 Blender 导出的精确 3D Z-Depth 通道 + 编辑首帧 |
| **`runway-api`** | 云端 API | Runway Gen-4.5 / Veo 3.1 | `referenceVideos` + `promptImage` |
| **`custom-cmd`** | 自定义钩子 | 任意 CLI / ComfyUI / 未来新模型 | `--render-cmd "my_script.py {structure} {depth} {first} {caption} {output}"` |

### 首帧图像编辑器（`--image-backend`）
| 后端 | 运行方式 | 说明 |
|---|---|---|
| **`native`** *(Skill 默认)* | 宿主 Agent | 直接调用宿主自带生图/编辑工具（Antigravity、Codex、图像 MCP），无需任何图像 API |
| **`minimax-h3-image`** | 本地开源 | 33.1B 6 步蒸馏 `MiniMax-H3-Image`（4 阶段拆分 <72GB 显存，论文默认） |
| **`qwen-image-2.1`** | 本地开源 | 最新 **`Qwen/Qwen-Image-2.1`** / `Turbo`（`QwenImage21Pipeline`，7B，最多 10 参考图，2K） |
| **`flux2`** | 本地开源 | Black Forest Labs **`black-forest-labs/FLUX.2-dev`**（32B，最多 10 参考图，4MP，支持 CPU offload） |
| **`openai-image-api`** | 云端 API | OpenAI **GPT Image 2.6**（`gpt-image-2.6`） |
| **`seedream-api`** | 云端 API | 字节 **Seedream 5.5**（`doubao-seedream-5-5-261028`，火山方舟，最多 10 参考图） |
| **`flux2-api`** | 云端 API | Black Forest Labs **FLUX.2 Pro / Max**（`api.bfl.ai/v1/flux-2-pro`，最多 8 参考图） |
| **`gemini-image-api`** | 云端 API | Google **Nano Banana 3 / Nano Banana Pro**（`google-genai`） |
| **`h3-image-api`** | 云端 API | MiniMax H3-Image `/v1/images/edits`（1–16 参考图） |
| **`qwen-image-2.0-api`** | 云端 API | 阿里百炼 `qwen-image-2.0-pro`（1–6 参考图） |
| **`custom-cmd`** | 自定义钩子 | `--image-cmd "my_edit.py {source} {prompt} {output}"` |

### 支持的 Coding Agent（`--agent`）
`codex` · `claude` · `dsh`（DeepSeek Harness）· `zcode`（智谱 ZCode）· `gemini` · `opencode` · `qwen-code` · `kimi` · `openai-api`（内置零 CLI 多模态工具调用循环）· `custom-cmd`——以及通过 Skill / MCP 对话接入 **Antigravity、Cursor、Windsurf、Claude Desktop**。

---

## 复现论文 Benchmark

1. **阶段一（MAVE 3D 重建，默认预算 900s 目标 / 1800s 硬上限）**：
   ```bash
   bash scripts/run_mave_node_8gpu.sh my_job 0 1 videos_manifest.json out_root --wave-size 4
   ```
2. **阶段二（双层闭环编辑–渲染–验证，$K_{\max}=2$）**：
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
3. **汇总运行统计**：
   ```bash
   vecode telemetry out_root/rendered --manifest tasks_manifest.json
   ```

---

## 引用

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
