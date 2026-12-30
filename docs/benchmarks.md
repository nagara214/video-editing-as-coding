# MAVE Setup & Paper Benchmark Reproduction

<p>🌐 <strong>English</strong> &nbsp;|&nbsp; <a href="benchmarks_zh.md">简体中文</a> &nbsp;|&nbsp; <a href="../README.md">← Back to README</a></p>

This guide covers installing **MAVE** for automated Phase 1 3D scene lifting and reproducing the benchmark experiments from *Video Editing is a Coding Problem: Editing Videos via 3D Scene Programs* ([arXiv:2612.39604](https://arxiv.org/abs/2612.39604)).

---

## 1. What is MAVE & When Should You Install It?

[MAVE](https://arxiv.org/abs/2611.22464) is an open-source video-to-3D-white-model reconstruction pipeline combining metric 3D perception (camera tracking, depth, human/object pose) with agentic Blender scene assembly.

- **Default `agent-direct` (no MAVE required)**: Your coding agent inspects extracted frames and builds a coarse Blender white-model directly (`--recon-backend agent-direct` or Skill mode) — lightweight with zero perception GPUs, suited for quick trials or edits that do not require fine frame-by-frame reproduction of source motion or camera trajectories.
- **Install MAVE**: Recommended when the edit requires fine alignment to frame-by-frame source motion (e.g., articulated human motion) or complex real-world camera trajectories, or when reproducing the paper's 4 benchmarks.

### Installing MAVE
1. Clone the official MAVE repository into `third_party/MAVE` (or set `MAVE_ROOT=/path/to/MAVE/code/pipeline`).
2. Follow MAVE's setup instructions to create its conda/venv environment and download its perception checkpoints.
3. Point `vecode.yaml` (or env vars) to it:
   ```bash
   export MAVE_ROOT=/path/to/MAVE/code/pipeline
   export MAVE_PYTHON=/path/to/envs/mave/bin/python
   vecode doctor   # should report: [OK] mave
   ```

---

## 2. Phase 1 — Batch 3D Scene Lifting (MAVE)

Default reconstruction budget is `900s` target / `1800s` hard limit per clip (cached once per source video and reused across multiple editing instructions).

**Single video:**
```bash
vecode recon input.mp4 --out-dir runs/my_vid/recon --backend mave --gpu 0
```

**Multi-node / 8-GPU cluster manifest:**
```bash
bash scripts/run_mave_node_8gpu.sh \
  my_job 0 1 \
  videos_manifest.json out_root \
  --wave-size 4 --mave-target 900 --mave-limit 1800
```

Expected `videos_manifest.json` format:
```json
[
  { "item_id": "clip_001", "source_video_orig": "/path/to/clip_001.mp4", "duration": 5.0 }
]
```

---

## 3. Phase 2 — Closed-Loop Benchmark Runs ($K_{\max} = 2$)

The paper evaluates on **IVEBench-Short** (394 clips), **CoVEBench** (237 clips), **ThinkV2V-Bench** (307 clips), and **PCVE-RigidBench** (129 clips) using DeepSeek-V4.1-Flash + MiniMax-H3-Image + undistilled 30-step SolarRenderer (`--renderer solar`, `--default-structure-until 0.5`).

**Single GPU:**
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

**8-GPU Node Launcher (isolated per-GPU `CODEX_HOME` + clean process-tree teardown):**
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

## 4. Multi-Turn Stateful Editing & Partial Rollback

Compare single-pass lazy IR compilation (`lazy_ir`) against sequential pixel-to-pixel cascading (`cascaded`):
```bash
python scripts/run_multiturn_runner.py \
  --suite suite_24.json \
  --mave-root out_root/mave_out \
  --out-root out_root/multiturn \
  --mode lazy_ir
```

---

## 5. Aggregating Telemetry

```bash
vecode telemetry out_root/rendered --manifest tasks_manifest.json
```
Reports average/median runtime, image-edit counts, render retry rate, Render #1 vs #2 selection rate, and per-category `--structure-until` routing statistics.
