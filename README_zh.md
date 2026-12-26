<div align="center">
  <img src="assets/logo.svg" width="76" alt="Video Editing as Coding logo"/>
  <h1>Video Editing as Coding</h1>
  <p><strong>让任意 Coding Agent 学会通过编写 3D Blender 场景代码来编辑视频。</strong></p>

  <p>
    <a href="https://nagara214.github.io/video-editing-as-coding/"><img src="https://img.shields.io/badge/Project_Page-Live_Demos-0ea5e9?style=flat-square&labelColor=0b1015&logo=googlechrome&logoColor=white" alt="项目主页"/></a>
    <a href="https://arxiv.org/abs/2612.39604"><img src="https://img.shields.io/badge/arXiv-2612.39604-b31b1b?style=flat-square&labelColor=0b1015&logo=arxiv&logoColor=white" alt="arXiv"/></a>
    <a href="https://huggingface.co/papers/2612.39604"><img src="https://img.shields.io/badge/Hugging_Face-Paper-f59e0b?style=flat-square&labelColor=0b1015&logo=huggingface&logoColor=white" alt="Hugging Face"/></a>
    <a href="skills/video-editing-as-coding/SKILL.md"><img src="https://img.shields.io/badge/Agent_Skill_%26_MCP-Ready-8b5cf6?style=flat-square&labelColor=0b1015&logo=anthropic&logoColor=white" alt="Agent Skill & MCP"/></a>
    <a href="docs/backends_zh.md"><img src="https://img.shields.io/badge/Blender-4.5%2B-ea7600?style=flat-square&labelColor=0b1015&logo=blender&logoColor=white" alt="Blender 4.5+"/></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-10b981?style=flat-square&labelColor=0b1015" alt="License"/></a>
  </p>

  <p>
    🌐 <a href="README.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong>
  </p>
</div>

https://github.com/user-attachments/assets/32be87e6-7b69-4432-9a3d-a8649077c32c

<p align="center"><sub>🎬 前往 <a href="https://nagara214.github.io/video-editing-as-coding/">项目主页</a> 观看更多应用案例并拖动体验交互式 3D 白模对比滑块。</sub></p>

**`vecode`** 将视频提升为可执行的 **3D Blender 场景程序**（`scene.blend`）与解耦的 **首帧外观图像**，让通用多模态 Coding Agent 通过写代码、运行渲染和视觉回检完成复杂运镜、物理动态、物体增删与风格编辑。

> [!NOTE]
> **两种用法**：把 **`vecode` 装进你的 Coding Agent** 当作通用 Skill / MCP 直接对话用 *（日常交互推荐）*；或通过 **`vecode edit` / `vecode batch`** 在外层调度无头 Agent 批量运行与复现论文。

---

## ❓ 为什么需要 `vecode`？

> *“现在 MiniMax H3、Seedance 2.5、可灵 4、HappyWan 这些视频模型已经很强了，为什么不直接发 Prompt 让它们改视频，还要绕一道 3D Blender 代码？”*

因为**像素空间视频模型没有 3D 坐标系、没有物理引擎，也没法写代码 Debug**——所有复杂要求都被硬塞进一次黑盒前向传播。**`vecode` 把「规划推理」和「像素渲染」彻底解耦**：Coding Agent 在 Blender Python 里负责拆解指令、精确控相机、解算物理和 Debug，视频模型只专注做好它最擅长的事——把白模与首帧渲染成高质感画面。

| 能力维度 | 直接调用视频编辑/生成模型 | 加上 **`vecode`** *（3D 场景代码 + 同一个渲染模型）* |
|---|---|---|
| 🎥 **3D 运镜与大幅视角变换** *(如头顶 260° 环绕)* | 经常纹丝不动、跳切或几何崩坏 | 在 Blender 中精确写死 3D 相机轨迹，逐帧白模锁定空间结构 |
| 🧱 **多指令组合编辑** *(换人 + 增删物体 + 改风格 + 运镜)* | 容易漏改子指令，或把不该动的背景一起改花 | 拆解为有序可验证的 Python 代码步骤 + 首帧外观解耦编辑 |
| 🎱 **刚体物理与因果推理** *(碰撞、掉落、遮挡)* | 轨迹、穿模与重力规律全靠“猜” | 在 Blender 3D 物理引擎中真实解算并烘焙关键帧后再出像素 |
| 🔁 **视觉回检、纠错与多轮连续编辑** | 单次抽卡；多轮连续编辑越剪越糊、难以回退 | 看 `Src vs. Out` 对比图自主 Debug 代码；多轮改 `.blend` 只渲染**一次**、零漂移回退 |

在**完全相同的 `MiniMax-H3` 视频底座**上，仅配合 **`DeepSeek-V4.1-Flash`**，把编辑推理转移到 3D 场景代码就能把 CoVEBench **指令遵循率（IFS）从 `78.7 → 95.7`**、**未编辑区域保持（UAS）从 `62.0 → 83.9`**、**视觉质量（VQR）从 `4.11 → 4.45`**；换成更强的 Coding Agent（如 **`GPT-6.3 Astra`**）或更强的视频渲染器，效果还会有更大提升。

---

## 🧩 使用前你需要提供什么

- **本地必需**：🟠 **Blender 4.5+**、🎞️ **ffmpeg**，以及 🤖 **一个多模态 Coding Agent**（Antigravity、Codex、Claude Code、DSH / DeepSeek、ZCode、Cursor、Gemini CLI、OpenCode、Qwen Code、Kimi，或任意 OpenAI 兼容视觉模型 API Key）。
- **三个可插拔模块**（按你手头的条件选配；启动前会打印实际使用的后端，显式指定的参数不会静默降级）：

| 模块 | 你需要提供什么？ | 不提供 / 零配置时会怎样？ |
|---|---|---|
| 🧊 **1. 3D 场景构建**<br><sub>视频 → `scene.blend`</sub> | • **默认（零额外安装）**：直接由你的 Coding Agent 看源视频抽帧，写 Blender 代码构建粗白模。<br>• **可选安装 [MAVE](https://arxiv.org/abs/2611.22464)**：开源的「视频 → Blender 3D 白模」自动重建管线（带相机与人体/物体 3D 追踪）。适合 **3D 建模能力较弱的 Agent**、复杂真实运镜或批量跑 Benchmark；如果使用的是 **`GPT-6.3 Astra`** 这类强多模态建模 Agent，通常**不需要安装 MAVE**（[安装说明](docs/benchmarks_zh.md)）。 | `auto` 模式会明确提示未检测到 MAVE 并使用 Agent 直接建白模；若显式传入 `--recon-backend mave` 则直接报错并给出安装指引。 |
| 🎨 **2. 首帧图像编辑**<br><sub>仅当首帧需要改动时才用到</sub> | • **自带生图/改图的 Agent**（Antigravity、Codex 或已挂生图 MCP）→ **不用额外提供任何东西**（`native`）。<br>• **纯代码/视觉 Agent**（DeepSeek / DSH、Claude Code、ZCode 等）→ 提供 1 个云端图像 API Key *或* 本地开源权重（`MiniMax-H3-Image`、`Qwen-Image-2.1`、`FLUX.2-dev`）。 | 纯运镜/动作类编辑自动复用 `orig_first.png`。若需改首帧且未配任何图像后端，会生成 `export_pack/first_frame_prompt.txt`，你可在任意网页工具改完 `orig_first.png` 存为 `edited_first.png` 继续。 |
| 🎬 **3. 最终视频渲染**<br><sub>白模视频 + 首帧 → 成片</sub> | • **云端 API（零本地 GPU）**：提供 1 个视频 API Key —— **MiniMax H3**、**阿里 HappyWan**、**字节 Seedance 2.5**、**可灵 Kling 4.0/4.5**、**Sand.ai MAGI-2**、**Wan 2.2 VACE**（自动消费 Blender 精确 Z-Depth）或 **Runway Gen-4.5**。<br>• **本地 GPU**：本地 `MiniMax-H3 Ref2VA` *(推荐默认)* 或 `SolarRenderer` *(更强 3D 控形)*。 | **0 视频 API、0 显卡也能跑**：`auto` 自动输出 **`export_pack/`**（`edited_whitemodel.mp4` + `first_frame.png` + `prompt_ready.txt`），拖进 **海螺 H3 / 即梦（Seedance 2.5）/ 可灵 / HappyWan 网页版** 即可出片。 |

> [!TIP]
> **⚡ 纯代码 Agent（DeepSeek / Claude Code / ZCode）的一键省事方案**：在 `auto` 模式下，只需配 **1 个同平台 Key** 即可同时包揽「首帧编辑 + 视频渲染」全自动闭环：
> - `MINIMAX_API_KEY` → **H3-Image + MiniMax H3 Video**
> - `ARK_API_KEY`（火山方舟）→ **Seedream 5.5 + Seedance 2.5**
> - `DASHSCOPE_API_KEY`（阿里百炼）→ **Qwen-Image-2.0-Pro + HappyWan**

---

## 🚀 快速上手

### 💬 方式 A：装进你的 Coding Agent *(日常交互推荐 — 一行命令装齐 Skill + MCP)*

一行原生命令即可打包安装 **Skill + 零第三方依赖 stdio MCP**（含 `inspect_scene`、`render_whitemodel`、`edit_first_frame`、`render_video`、`export_pack`、`build_report`）：

```bash
# Claude Code
claude plugin marketplace add https://github.com/nagara214/video-editing-as-coding.git && claude plugin install vecode@vecode

# OpenAI Codex
codex plugin marketplace add https://github.com/nagara214/video-editing-as-coding.git && codex plugin add vecode@vecode

# Google Antigravity
agy plugin install https://github.com/nagara214/video-editing-as-coding.git

# Google Gemini CLI
gemini extensions install https://github.com/nagara214/video-editing-as-coding

# 通用 Skill 一键安装（DSH / DeepSeek、ZCode、OpenCode、Cursor、Qwen Code、Kimi 等）
npx skills add nagara214/video-editing-as-coding
```

> [!NOTE]
> 直接用 **DSH（DeepSeek）**、**OpenCode**、**Cursor**、**ZCode**、**Codex** 或 **Claude Code** 打开克隆后的本仓库目录，也会自动识别 `.agents/skills/video-editing-as-coding` 与 `.mcp.json`，免手动配置。

<details>
<summary>手动软链 Skill（DSH / OpenCode / ZCode / Cursor 等）与独立 MCP 配置</summary>

```bash
# 先执行：git clone --single-branch https://github.com/nagara214/video-editing-as-coding.git && cd video-editing-as-coding
ln -s "$PWD/skills/video-editing-as-coding" ~/.dsh/skills/video-editing-as-coding              # DSH (DeepSeek)
ln -s "$PWD/skills/video-editing-as-coding" ~/.config/opencode/skills/video-editing-as-coding # OpenCode
ln -s "$PWD/skills/video-editing-as-coding" ~/.agents/skills/video-editing-as-coding          # ZCode / Cursor / Qwen / Kimi
ln -s "$PWD/skills/video-editing-as-coding" ~/.claude/skills/video-editing-as-coding          # Claude Code
ln -s "$PWD/skills/video-editing-as-coding" ~/.codex/skills/video-editing-as-coding           # Codex
ln -s "$PWD/skills/video-editing-as-coding" ~/.gemini/config/skills/video-editing-as-coding   # Antigravity
```

任意 MCP 客户端（Claude Desktop、Cursor、DSH、ZCode、OpenCode、Antigravity 等）：
```json
{ "mcpServers": { "vecode": { "command": "python3", "args": ["/path/to/video-editing-as-coding/scripts/plugin_mcp_launcher.py"] } } }
```
*（若已运行 `pip install -e ".[vision,api]"`，也可直接填 `"command": "vecode-mcp"`。）*

</details>

随后直接对话下指令即可：
> *"帮我编辑 `demo.mp4`：把里面的男人换成 Minecraft 史蒂夫，整体改成像素风，镜头从头顶反向环绕 260°。"*

### 💻 方式 B：命令行无头运行（`vecode edit`）

```bash
git clone --single-branch https://github.com/nagara214/video-editing-as-coding.git
cd video-editing-as-coding
pip install -e ".[vision,api]"   # 如需本地 GPU PyTorch/diffusers 推理请追加 `,local`
vecode doctor                    # 一键检测 Blender、ffmpeg、GPU、Agent、本地权重与 API Key

# 1. 自动探测本机已装的 Coding Agent 与后端（支持单 Key 全自动、本地 H3 或零 API 导出 export_pack/）
vecode edit input.mp4 "Orbit the camera 180 degrees around the subject"

# 2. 显式指定 Agent + 零 GPU 云端栈 + 参考图 + 原生音效
vecode edit input.mp4 "Replace the actor with the Spider-Man suit from the reference" \
  --agent dsh --renderer happywan-api --image-backend auto --ref spidey.png --native-audio

# 3. 省钱预览：先在 CPU 跑内循环 -> 打开 report.html 确认白模和首帧 -> 再一键补渲染
vecode edit input.mp4 "Make the cup slide off the table" --blend scene.blend --inner-only --out-dir runs/cup
vecode render-last runs/cup --renderer h3-api --keep-audio

# 4. 多轮连续编辑（直接继承上次运行的 edited_scene.blend）
vecode edit input.mp4 "Now push the camera in slowly during the second half" --from-run runs/cup
```

每次运行都会自动生成单文件交互式对比页 **`report.html`**（`原视频 ↔ 重建白模`、`成片 ↔ 编辑白模` 竖线拉杆 + `apply_edit.py` 代码视图 + 统计信息）。

---

## ⚙️ 工作原理

<p align="center">
  <img src="assets/method.png" width="100%" alt="双层闭环编辑-渲染-验证框架"/>
</p>

1. **🧊 3D 场景提升**：将源视频转为可复用的 Blender 场景（`scene.blend`），支持 Agent 直接建白模或可选 MAVE 自动重建。
2. **🔁 内循环（写代码 → 白模校验 → 首帧编辑）**：先审计并补齐与编辑相关的缺失/错位 3D 物体，再写 Blender Python 执行编辑并验收白模预览，仅在首帧画面或构图改变时更新首帧图像。
3. **🎬 外循环（神经渲染 → 视觉验证 → 纠错）**：调用结构条件视频渲染器（严格预算 $K_{\max}=2$），查看 `Src vs. Out` 对比图，仅在出现明显缺陷时回内循环修正一次。

---

## 💡 选型建议与进阶文档

- 🧠 **什么时候需要 MAVE**：使用 **`GPT-6.3 Astra`**、Claude Opus、Gemini Pro 这类 3D 空间建模能力强的 Agent 时，通常**不需要 MAVE**，直接让 Agent 写 Blender 代码建白模更快更干净；使用 3D 建模能力较弱的 Agent 或批量跑 Benchmark 时再装 MAVE。
- 🎥 **视频渲染器选择**：综合画质默认推荐原生 **`MiniMax-H3 Ref2VA`**（本地 `h3` / 云端 `h3-api`）；对 3D 几何、精确运镜或刚体物理要求极严时切 **`SolarRenderer`**（`solar`，支持 `--structure-until u`）；零本地 GPU / 长视频 / 原生音效可选 **`happywan-api`**、**`seedance-api`**、**`kling-api`**、**`magi2-api`** 或 **`wan-vace-api`**。
- 💰 **省卡省钱技巧**：复杂编辑先加 `--inner-only` 在笔记本 CPU 调好 3D 运动和首帧，满意后再 `vecode render-last <run_dir>`。
- 📖 **完整参考文档**：
  - 📦 **[`docs/backends_zh.md`](docs/backends_zh.md)**（[English](docs/backends.md)）— 全部 13 个视频渲染器、13 个图像编辑器和 10+ 种 Coding Agent 的模型 ID 与环境变量清单。
  - 📊 **[`docs/benchmarks_zh.md`](docs/benchmarks_zh.md)**（[English](docs/benchmarks.md)）— MAVE 安装指引、多机 8 卡启动脚本、多轮回滚与论文 4 个 Benchmark 复现文档。

---

## 🙏 致谢与引用

本项目基于 [Blender](https://www.blender.org/)、[MAVE](https://arxiv.org/abs/2611.22464)、[SolarRenderer](https://arxiv.org/abs/2610.28630) 与 [MiniMax-H3](https://www.minimax.io/) 等优秀开源生态构建，以 [Apache-2.0 协议](LICENSE) 开源。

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
