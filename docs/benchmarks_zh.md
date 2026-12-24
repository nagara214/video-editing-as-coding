# MAVE 安装指引与论文 Benchmark 复现指南

<p>🌐 <a href="benchmarks.md">English</a> &nbsp;|&nbsp; <strong>简体中文</strong> &nbsp;|&nbsp; <a href="../README_zh.md">← 返回首页</a></p>

本文档介绍如何安装 **MAVE** 用于阶段一（Phase 1）自动 3D 场景重建，以及如何复现论文 *Video Editing is a Coding Problem: Editing Videos via 3D Scene Programs*（[arXiv:2612.39604](https://arxiv.org/abs/2612.39604)）中的全部 Benchmark 与多轮编辑实验。

---

## 1. MAVE 是什么？什么时候需要安装？

[MAVE](https://arxiv.org/abs/2611.22464) 是一个开源的「视频 → Blender 3D 白模」自动重建管线，结合了 3D 感知模型（相机位姿追踪、深度估计、人体/物体 3D 追踪）与 Agent 自动 Blender 场景组装。

- **通常不需要安装 MAVE**：如果你使用的是 3D 空间建模能力较强的多模态 Agent（如 **`GPT-6.3 Astra`**、Claude Opus、Gemini Pro），直接由 Agent 观察源视频抽帧并编写 Blender 代码建粗白模（`--recon-backend agent-direct` 或 Skill 模式）速度更快、无需额外感知 GPU，且场景结构更干净聚焦。
- **建议安装 MAVE**：当你使用的是 **3D 建模能力较弱的 Agent**（如 **`DeepSeek-V4.1-Flash`**）、需要处理复杂真实长运镜素材，或批量复现论文的 4 个 Benchmark 时，建议安装 MAVE。

### 安装步骤
1. 将 MAVE 官方仓库克隆至 `third_party/MAVE`（或通过环境变量指定 `MAVE_ROOT=/path/to/MAVE/code/pipeline`）。
2. 按 MAVE 仓库说明创建对应 conda / venv 环境并下载 3D 感知模型权重。
3. 在 `vecode.yaml` 或环境变量中配置路径：
   ```bash
   export MAVE_ROOT=/path/to/MAVE/code/pipeline
   export MAVE_PYTHON=/path/to/envs/mave/bin/python
   vecode doctor   # 正常情况下应输出: [OK] mave
   ```

---

## 2. 阶段一（Phase 1）— 批量 3D 场景重建（MAVE）

默认单条视频的重建时间预算为 `900s` 目标 / `1800s` 硬上限（同一源视频仅需重建并缓存一次，后续多条编辑指令可直接复用同一个 `scene.blend`）。

**单条视频：**
```bash
vecode recon input.mp4 --out-dir runs/my_vid/recon --backend mave --gpu 0
```

**多机 / 单机 8 卡集群批量重建：**
```bash
bash scripts/run_mave_node_8gpu.sh \
  my_job 0 1 \
  videos_manifest.json out_root \
  --wave-size 4 --mave-target 900 --mave-limit 1800
```

`videos_manifest.json` 格式示例：
```json
[
  { "item_id": "clip_001", "source_video_orig": "/path/to/clip_001.mp4", "duration": 5.0 }
]
```

---

## 3. 阶段二（Phase 2）— 双层闭环 Benchmark 批量运行（$K_{\max} = 2$）

论文在 **IVEBench-Short**（394 条）、**CoVEBench**（237 条）、**ThinkV2V-Bench**（307 条）与 **PCVE-RigidBench**（129 条）4 个基准上，统一采用 `DeepSeek-V4.1-Flash` + `MiniMax-H3-Image` + 未蒸馏 30-step `SolarRenderer`（`--renderer solar`，`--default-structure-until 0.5`）完成评测。

**单卡运行：**
```bash
vecode batch \
  --manifest tasks_manifest.json \
  --mave-root out_root/mave_out \
  --edit-root out_root/edited \
  --render-root out_root/rendered \
  --vid-720p-dir out_root/videos_720p \
  --agent codex \
  --model deepseek-v4.1-flash-1214 \
  --renderer solar \
  --image-backend minimax-h3-image \
  --default-structure-until 0.5 \
  --max-renders 2 --max-image-edits 3 \
  --hide-target-prompt \
  --gpu 0
```

**8 卡节点启动脚本（每卡独立隔离 `CODEX_HOME` + 退出时完整回收子进程树）：**
```bash
bash scripts/run_phase2_v1_node.sh \
  my_job 0 1 out_root/logs \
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

---

## 4. 多轮有状态连续编辑与局部回滚

对比单次惰性 IR 编译渲染（`lazy_ir`）与逐轮像素级联编辑（`cascaded`）：
```bash
python scripts/run_multiturn_runner.py \
  --suite suite_24.json \
  --mave-root out_root/mave_out \
  --out-root out_root/multiturn \
  --mode lazy_ir
```

---

## 5. 汇总运行统计与遥测数据

```bash
vecode telemetry out_root/rendered --manifest tasks_manifest.json
```
自动统计平均/中位耗时、首帧图像编辑次数、渲染重试率、Render #1 与 Render #2 选中比例，以及按编辑类别划分的 `--structure-until` 路由分布。
