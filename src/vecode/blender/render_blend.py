"""Render a Blender white-model scene (.blend) to MP4 + frame0 PNG (+ optional 3D depth MP4)."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from vecode.config import VecodeConfig, load_config
from vecode.media import probe_video

BLENDER_SCRIPT = Path(__file__).resolve().parent / "render_whitemodel_bl.py"


def inspect_blend(
    blend_path: str | Path,
    out_json: str | Path,
    cfg: VecodeConfig | None = None,
) -> Path:
    cfg = cfg or load_config()
    blender_bin = cfg.resolve_blender()
    script = Path(__file__).resolve().parent / "inspect_scene.py"
    out_p = Path(out_json).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    log_path = out_p.with_suffix(".inspect.log")
    with open(log_path, "w", encoding="utf-8") as lf:
        subprocess.run(
            [blender_bin, "--background", "--python-exit-code", "1", str(Path(blend_path).resolve()), "--python", str(script), "--", str(out_p)],
            stdout=lf,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return out_p


def render_blend_to_mp4(
    blend_path: str | Path,
    out_mp4: str | Path,
    out_frame0: str | Path,
    source_video: str | Path | None = None,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
    out_depth_mp4: str | Path | None = None,
    gpu: str = "",
    samples: int | None = None,
    prefer_mave_script: bool = False,
    cfg: VecodeConfig | None = None,
) -> dict[str, str]:
    cfg = cfg or load_config()
    blender_bin = cfg.resolve_blender()
    ffmpeg_bin = cfg.resolve_ffmpeg()

    if source_video and Path(source_video).is_file():
        info = probe_video(source_video, cfg)
        w = width or info["width"]
        h = height or info["height"]
        out_fps = fps or info["fps"] or 24.0
    else:
        w = width or 1280
        h = height or 720
        out_fps = fps or 24.0
    w -= w % 2
    h -= h % 2

    out_mp4_p = Path(out_mp4).resolve()
    out_f0_p = Path(out_frame0).resolve()
    out_mp4_p.parent.mkdir(parents=True, exist_ok=True)
    out_f0_p.parent.mkdir(parents=True, exist_ok=True)
    out_depth_p = Path(out_depth_mp4).resolve() if out_depth_mp4 else None
    if out_depth_p:
        out_depth_p.parent.mkdir(parents=True, exist_ok=True)

    # Optionally use MAVE's _final_bl.py when explicitly requested & available and depth pass isn't needed
    bl_script = BLENDER_SCRIPT
    if prefer_mave_script and out_depth_p is None:
        mave_pipe = cfg.resolve_mave_pipeline()
        if mave_pipe and (mave_pipe / "agent" / "tools" / "_final_bl.py").is_file():
            bl_script = mave_pipe / "agent" / "tools" / "_final_bl.py"

    with tempfile.TemporaryDirectory(prefix="vecode_render_") as tmp:
        tmp_p = Path(tmp)
        env = dict(os.environ)
        if gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env["WHITEBOX_GPU"] = str(gpu)
        env["WHITEBOX_BLENDER_REAL"] = blender_bin
        env["WB_SIZE"] = f"{w} {h}"
        env["WB_ORBIT"] = "0"
        if samples is not None:
            env["WB_SAMPLES"] = str(samples)
        depth_dir = tmp_p / "depth"
        if out_depth_p is not None:
            env["WB_DEPTH_DIR"] = str(depth_dir)

        log_path = out_mp4_p.with_suffix(".blender.log")
        cmd = [
            blender_bin, "--background", "--python-exit-code", "1", str(Path(blend_path).resolve()),
            "--python", str(bl_script), "--", str(tmp_p),
        ]
        with open(log_path, "w", encoding="utf-8") as lf:
            subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=True)

        frames = sorted((tmp_p / "frames").glob("frame_*.png"))
        if not frames:
            raise RuntimeError(f"No rendered frames in {tmp_p}/frames; see {log_path}")
        shutil.copy2(frames[0], out_f0_p)
        first_num = int(frames[0].stem.split("_")[-1])
        subprocess.run([
            ffmpeg_bin, "-loglevel", "error", "-y",
            "-framerate", f"{out_fps:.6f}",
            "-start_number", str(first_num),
            "-i", str(tmp_p / "frames" / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart",
            str(out_mp4_p),
        ], check=True)

        result = {"mp4": str(out_mp4_p), "frame0": str(out_f0_p), "frames": str(len(frames))}

        if out_depth_p is not None:
            dframes = sorted(depth_dir.glob("depth_*.png"))
            if not dframes:
                raise RuntimeError(f"No depth frames rendered in {depth_dir}; see {log_path}")
            d_first = int(dframes[0].stem.split("_")[-1])
            subprocess.run([
                ffmpeg_bin, "-loglevel", "error", "-y",
                "-framerate", f"{out_fps:.6f}",
                "-start_number", str(d_first),
                "-i", str(depth_dir / "depth_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16",
                "-movflags", "+faststart",
                str(out_depth_p),
            ], check=True)
            result["depth_mp4"] = str(out_depth_p)

        print(
            f"RENDERED_BLEND_OK: {out_mp4_p} ({len(frames)} frames, {w}x{h} @ {out_fps:.2f}fps), frame0={out_f0_p}"
            + (f", depth={out_depth_p}" if out_depth_p else ""),
            flush=True,
        )
        return result


def main() -> None:
    ap = argparse.ArgumentParser(description="Render a .blend white-model scene to MP4 + frame0 PNG (+ optional depth MP4).")
    ap.add_argument("--blend", required=True)
    ap.add_argument("--source-video", default="")
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--out-frame0", required=True)
    ap.add_argument("--out-depth-mp4", default="", help="Optional exact 3D Z-depth video export (for Wan-VACE)")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=0, help="Optional Cycles sample count override")
    ap.add_argument("--gpu", default="", help="Optional CUDA GPU index override (empty preserves inherited CUDA_VISIBLE_DEVICES)")
    args = ap.parse_args()

    render_blend_to_mp4(
        blend_path=args.blend,
        out_mp4=args.out_mp4,
        out_frame0=args.out_frame0,
        source_video=args.source_video or None,
        width=args.width or None,
        height=args.height or None,
        fps=args.fps or None,
        out_depth_mp4=args.out_depth_mp4 or None,
        gpu=args.gpu,
        samples=args.samples or None,
    )


if __name__ == "__main__":
    main()
