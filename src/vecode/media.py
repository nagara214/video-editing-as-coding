"""Video/image inspection, contact-sheet construction, and audio muxing utilities."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PIL import Image

from vecode.config import VecodeConfig, load_config


def probe_video(path: str | Path, cfg: VecodeConfig | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    ffprobe = cfg.resolve_ffprobe()
    out = subprocess.check_output([
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-of", "json", str(path),
    ]).decode("utf-8")
    streams = json.loads(out).get("streams") or []
    if not streams:
        raise RuntimeError(f"No video stream found in {path}")
    s = streams[0]
    rfr = s.get("r_frame_rate") or "24/1"
    if "/" in rfr:
        num, den = rfr.split("/", 1)
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(rfr)
    nf = int(s.get("nb_frames") or 0)
    dur = float(s.get("duration") or 0.0)
    if dur <= 0:
        d2 = subprocess.check_output([
            ffprobe, "-v", "error", "-show_entries", "format=duration",
            "-of", "csv=p=0", str(path),
        ]).decode("utf-8").strip()
        dur = float(d2 or 0.0)
    if dur <= 0 and nf > 0:
        dur = nf / max(fps, 1.0)
    if nf <= 0 and dur > 0:
        nf = int(round(dur * fps))

    # Detect whether an audio stream exists
    aud_out = subprocess.check_output([
        ffprobe, "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path),
    ]).decode("utf-8").strip()

    return {
        "width": int(s["width"]),
        "height": int(s["height"]),
        "fps": fps,
        "nb_frames": nf,
        "duration": round(dur, 4),
        "r_frame_rate": rfr,
        "has_audio": bool(aud_out),
    }


def ensure_720p(src: Path, dst_mp4: Path, force: bool = False, cfg: VecodeConfig | None = None) -> Path:
    cfg = cfg or load_config()
    ffmpeg = cfg.resolve_ffmpeg()
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    if force or not dst_mp4.is_file() or dst_mp4.stat().st_size < 1024:
        tmp = dst_mp4.with_name(f".{dst_mp4.stem}.{os.getpid()}.tmp.mp4")
        subprocess.run([
            ffmpeg, "-loglevel", "error", "-y", "-i", str(src),
            "-vf", "scale='if(gte(iw,ih),min(1280,iw),-2)':'if(gte(iw,ih),-2,min(1280,ih))':flags=lanczos",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-an", str(tmp),
        ], check=True)
        os.replace(tmp, dst_mp4)
    return dst_mp4


def extract_first_frame(src_mp4: Path, out_png: Path, cfg: VecodeConfig | None = None) -> Path:
    cfg = cfg or load_config()
    ffmpeg = cfg.resolve_ffmpeg()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_name(f".{out_png.stem}.{os.getpid()}.tmp.png")
    subprocess.run([
        ffmpeg, "-loglevel", "error", "-y", "-i", str(src_mp4),
        "-frames:v", "1", str(tmp),
    ], check=True)
    os.replace(tmp, out_png)
    return out_png


def _sample_frames_pil(mp4: Path, n_cols: int, cfg: VecodeConfig | None = None) -> list[tuple[Any, float]]:
    """Sample `n_cols` evenly spaced frames as (PIL.Image, timestamp_sec). Uses OpenCV if installed, else ffmpeg."""
    from PIL import Image

    try:
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(str(mp4))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            frs = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frs.append(f)
            cap.release()
            total = len(frs)
            idxs = np.linspace(0, max(total - 1, 0), n_cols).round().astype(int)
            return [
                (Image.fromarray(cv2.cvtColor(frs[int(i)], cv2.COLOR_BGR2RGB)), float(i) / fps)
                for i in idxs
            ] if frs else []
        idxs = np.linspace(0, max(total - 1, 0), n_cols).round().astype(int)
        out: list[tuple[Image.Image, float]] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if not ok and out:
                out.append((out[-1][0].copy(), float(idx) / fps))
            elif ok and f is not None:
                out.append((Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)), float(idx) / fps))
        cap.release()
        if out:
            return out
    except ImportError:
        pass

    # Pure ffmpeg + Pillow fallback (works without OpenCV)
    cfg = cfg or load_config()
    info = probe_video(mp4, cfg)
    dur = max(info["duration"], 0.1)
    ffmpeg = cfg.resolve_ffmpeg()
    out = []
    with tempfile.TemporaryDirectory(prefix="vecode_sheet_") as tmp:
        for i in range(n_cols):
            ts = 0.0 if n_cols == 1 else (dur * 0.98) * (i / (n_cols - 1))
            dst = Path(tmp) / f"f_{i:02d}.png"
            subprocess.run([
                ffmpeg, "-loglevel", "error", "-y", "-ss", f"{ts:.4f}",
                "-i", str(mp4), "-frames:v", "1", str(dst),
            ], check=True)
            if dst.is_file():
                out.append((Image.open(dst).convert("RGB"), ts))
    return out


def _annotate_tile(im: Any, tile_w: int, tile_h: int, label: str) -> Any:
    from PIL import Image, ImageDraw

    resized = im.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(resized)
    box_w = max(118, 9 * len(label) + 18)
    draw.rectangle((4, 4, min(box_w, tile_w - 4), 28), fill=(0, 0, 0))
    draw.text((10, 10), label, fill=(255, 255, 255))
    return resized


def make_single_sheet(
    mp4: Path,
    out_png: Path,
    n_cols: int = 5,
    tile_w: int = 448,
    overwrite: bool = False,
    cfg: VecodeConfig | None = None,
) -> Path:
    if out_png.is_file() and not overwrite:
        return out_png
    picked = _sample_frames_pil(mp4, n_cols=n_cols, cfg=cfg)
    if not picked:
        raise RuntimeError(f"Failed to sample frames from {mp4}")
    from PIL import Image

    w0, h0 = picked[0][0].size
    tile_h = max(128, int(round(tile_w * h0 / max(w0, 1))))
    canvas = Image.new("RGB", (tile_w * len(picked), tile_h))
    for i, (im, ts) in enumerate(picked):
        tile = _annotate_tile(im, tile_w, tile_h, f"t={ts:.2f}s")
        canvas.paste(tile, (i * tile_w, 0))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def make_compare_sheet(
    src_mp4: Path,
    tgt_mp4: Path,
    out_png: Path,
    n_cols: int = 5,
    tile_w: int = 512,
    cfg: VecodeConfig | None = None,
) -> Path:
    """Build a crisp 2-row comparison sheet (top=SRC, bottom=OUT) with timestamps."""
    s_frs = _sample_frames_pil(src_mp4, n_cols=n_cols, cfg=cfg)
    t_frs = _sample_frames_pil(tgt_mp4, n_cols=n_cols, cfg=cfg)
    if not s_frs or not t_frs:
        raise RuntimeError(f"Failed to sample frames for comparison sheet ({src_mp4}, {tgt_mp4})")
    from PIL import Image

    w0, h0 = t_frs[0][0].size
    tile_h = max(128, int(round(tile_w * h0 / max(w0, 1))))
    cols = min(len(s_frs), len(t_frs))
    canvas = Image.new("RGB", (tile_w * cols, tile_h * 2))
    for i in range(cols):
        canvas.paste(_annotate_tile(s_frs[i][0], tile_w, tile_h, f"SRC t={s_frs[i][1]:.2f}s"), (i * tile_w, 0))
        canvas.paste(_annotate_tile(t_frs[i][0], tile_w, tile_h, f"OUT t={t_frs[i][1]:.2f}s"), (i * tile_w, tile_h))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def mux_source_audio(
    rendered_mp4: Path,
    source_mp4: Path,
    out_mp4: Path | None = None,
    cfg: VecodeConfig | None = None,
) -> bool:
    """Copy audio stream from `source_mp4` onto `rendered_mp4` (in-place if `out_mp4` is None). Returns True if muxed."""
    cfg = cfg or load_config()
    info = probe_video(source_mp4, cfg)
    if not info.get("has_audio"):
        return False
    ffmpeg = cfg.resolve_ffmpeg()
    target = out_mp4 or rendered_mp4
    tmp = target.with_name(f".{target.stem}.mux.{os.getpid()}.mp4")
    subprocess.run([
        ffmpeg, "-loglevel", "error", "-y",
        "-i", str(rendered_mp4),
        "-i", str(source_mp4),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "aac", "-shortest",
        "-movflags", "+faststart",
        str(tmp),
    ], check=True)
    os.replace(tmp, target)
    return True


def match_video_to_source(
    raw_mp4: Path,
    orig_dur: float,
    source_mp4: Path,
    out_mp4: Path,
    preserve_audio: bool = False,
    cfg: VecodeConfig | None = None,
) -> Path:
    """Scale and resample a generated video to exact source resolution, FPS, and duration."""
    cfg = cfg or load_config()
    info = probe_video(source_mp4, cfg)
    w = info["width"] - (info["width"] % 2)
    h = info["height"] - (info["height"] % 2)
    vf_parts = [f"scale={w}:{h}:flags=lanczos", f"fps={info['fps']:.6f}"]
    try:
        raw_dur = float(probe_video(raw_mp4, cfg).get("duration") or 0.0)
        if 0 < raw_dur < orig_dur - 0.15:
            pad_sec = orig_dur - raw_dur + 0.25
            vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_sec:.3f}")
    except Exception:
        pass
    ffmpeg = cfg.resolve_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_mp4.with_name(f".{out_mp4.stem}.{os.getpid()}.tmp.mp4")
    cmd = [
        ffmpeg, "-loglevel", "error", "-y", "-i", str(raw_mp4),
        "-t", f"{orig_dur:.4f}",
        "-vf", ",".join(vf_parts),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart",
    ]
    if preserve_audio:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    else:
        cmd += ["-an"]
    cmd.append(str(tmp))
    subprocess.run(cmd, check=True)
    os.replace(tmp, out_mp4)
    return out_mp4
