"""Zero-MAVE / zero-GPU direct agent coarse 3D scene lifting (`--recon-backend agent-direct`).

Extracts a dense keyframe sheet from the source video and asks the selected multimodal coding agent
to build an aligned coarse untextured grey white-model `scene.blend` + `whitemodel.mp4` in Blender 4.5.
Useful on laptops or zero-GPU setups when full MAVE perception checkpoints are not installed.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from vecode.agents.drivers import run_agent_session
from vecode.config import VecodeConfig, load_config
from vecode.media import ensure_720p, extract_first_frame, make_single_sheet, probe_video

AGENT_RECON_PROMPT = """You are a 3D Scene Lifting Agent creating a clean, editable untextured grey 3D white-model scene (`scene.blend`) in Blender 4.5 from a source video.

## Inputs in `{work_dir}`
- Source video: `{source_video}` ({width}x{height}, {nb_frames} frames, {duration}s, fps={fps:.2f})
- `recon_first.png`: Source video frame 0.
- `recon_sheet.png`: 8-frame overview contact sheet across the clip.

## Goal
1. Inspect `recon_first.png` and `recon_sheet.png` carefully.
2. Write `build_scene.py` and run `{blender_bin} --background --python-exit-code 1 --python build_scene.py` to construct a clean, coarse-to-medium untextured neutral-grey white-model scene matching:
   - Exact frame range (`1..{nb_frames}`), FPS (`{fps:.2f}`), and resolution (`{width}x{height}`).
   - Active camera pose, focal length, and camera trajectory across the video.
   - Ground/supporting surfaces and every prominent subject/object with approximate 3D scale, proportions, and keyframed motion.
   - Neutral matte light-grey clay material (Cycles or EEVEE) with clean soft studio/sun lighting so silhouettes and depth are unmistakable.
   - Save the scene to `{work_dir}/scene.blend`.
3. Render the white-model video with:
   ```bash
   {render_blend_cmd} --blend {work_dir}/scene.blend --source-video {source_video} --out-mp4 {work_dir}/whitemodel.mp4 --out-frame0 {work_dir}/whitemodel_f0.png
   ```
4. Compare `whitemodel_f0.png` and a 5-frame sheet of `whitemodel.mp4` against `recon_first.png` and `recon_sheet.png`. Refine camera/layout/motion if misaligned, then stop once `{work_dir}/scene.blend` and `{work_dir}/whitemodel.mp4` are verified.
Do not ask questions; finish completely.
"""


def reconstruct_direct_with_agent(
    *,
    source_video: Path,
    out_dir: Path,
    agent: str = "codex",
    model: str = "",
    reasoning_effort: str = "high",
    timeout: int = 1800,
    custom_agent_cmd: str = "",
    force: bool = False,
    cfg: VecodeConfig | None = None,
) -> Path:
    cfg = cfg or load_config()
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and (out_dir / "scene.blend").is_file() and (out_dir / "whitemodel.mp4").is_file():
        return out_dir
    if force:
        for stale in (out_dir / "scene.blend", out_dir / "whitemodel.mp4", out_dir / "whitemodel_f0.png"):
            stale.unlink(missing_ok=True)

    v720 = out_dir / "source_720p.mp4"
    ensure_720p(source_video, v720, force=force, cfg=cfg)
    extract_first_frame(v720, out_dir / "recon_first.png", cfg=cfg)
    make_single_sheet(v720, out_dir / "recon_sheet.png", n_cols=8, tile_w=384, overwrite=force, cfg=cfg)
    info = probe_video(v720, cfg)

    render_blend_cmd = f"{sys.executable} -m vecode.blender.render_blend"
    prompt = AGENT_RECON_PROMPT.format(
        work_dir=str(out_dir),
        source_video=str(v720),
        width=info["width"],
        height=info["height"],
        nb_frames=info["nb_frames"],
        duration=info["duration"],
        fps=info["fps"],
        blender_bin=cfg.resolve_blender(),
        render_blend_cmd=render_blend_cmd,
    )
    prompt_file = out_dir / "agent_recon_prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")

    env = dict(os.environ)
    if cfg.config_file:
        env["VECODE_CONFIG"] = str(cfg.config_file)

    rc, timed_out, elapsed = run_agent_session(
        agent=agent,
        prompt_file=prompt_file,
        work_dir=out_dir,
        log_path=out_dir / "agent_recon.log",
        env=env,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
        custom_cmd=custom_agent_cmd,
        case_id=out_dir.name,
    )
    blend_p = out_dir / "scene.blend"
    wm_p = out_dir / "whitemodel.mp4"
    if rc != 0 or timed_out or not (blend_p.is_file() and blend_p.stat().st_size > 0 and wm_p.is_file() and wm_p.stat().st_size > 10_000):
        raise RuntimeError(
            f"agent-direct reconstruction failed (rc={rc}, timed_out={timed_out}, {elapsed}s); "
            f"see {out_dir / 'agent_recon.log'}"
        )
    return out_dir
