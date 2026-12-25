"""Zero-GPU cloud video renderer backends (late-2026 frontier multimodal Ref2V / structure APIs).

Supported backends:
  - `h3-api`:       MiniMax Hailuo H3 / H3-Highspeed / H3-Max (Official `/v2/video_generation` or fal.ai `minimax/h3/reference-to-video`)
  - `happywan-api`: Alibaba HappyWan (`happywan` / `happywan-prime`, Dec 2026 flagship, 2–45s, up to 50 imgs + 10 vids, native audio)
  - `magi2-api`:    Sand.ai MAGI-2 (`magi-2`, 480B MoE flagship, 4–30s, up to 20 multimodal refs, native audio)
  - `seedance-api`: ByteDance Seedance 2.5 (`doubao-seedance-2-5-260628`, Volcengine Ark / BytePlus R2V)
  - `kling-api`:    Kling 4.0 / 4.5 Omni (`kling-video-v4`, multi-modal `refer_image` + `refer_video`)
  - `wan-r2v-api`:  Alibaba Wan 2.7 R2V (`wan2.7-r2v`, DashScope multi-modal reference-to-video)
  - `wan-vace-api`: Wan 2.2 VACE Depth (`fal-ai/wan-22-vace-fun-a14b/depth`, uses exact Blender 3D Z-depth pass + first frame)
  - `runway-api`:   Runway Gen-4.5 / Veo 3.1 (`referenceVideos` + `promptText`)
  - `custom-cmd`:   Universal shell hook (`--render-cmd` / `VECODE_RENDER_CMD`) for any future/private video model
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import shlex
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from vecode.config import VecodeConfig, load_config
from vecode.media import match_video_to_source, probe_video
from vecode.renderers.local_h3 import build_h3_ref2va_prompt


def _aspect_ratio_str(w: int, h: int) -> str:
    r = w / max(h, 1)
    candidates = [
        ("21:9", 21 / 9), ("16:9", 16 / 9), ("4:3", 4 / 3),
        ("1:1", 1.0), ("3:4", 3 / 4), ("9:16", 9 / 16),
    ]
    return min(candidates, key=lambda kv: abs(kv[1] - r))[0]


def _clamp_duration(dur: float, lo: int = 4, hi: int = 15) -> int:
    return max(lo, min(hi, int(round(dur))))


def upload_media_asset(path: Path, cfg: VecodeConfig, prefer_fal: bool = False) -> str:
    """Resolve a local image/video path into an HTTPS URL (or data URI) for cloud APIs."""
    mode = cfg.get("api", "media_upload", "auto")
    upload_cmd = cfg.get("api", "media_upload_cmd", "").strip()

    if mode == "custom-upload-cmd" or (mode == "auto" and upload_cmd):
        cmd = upload_cmd.format(path=shlex.quote(str(path)), name=shlex.quote(path.name))
        out = subprocess.check_output(cmd, shell=True, text=True).strip().splitlines()[-1].strip()
        if not out.startswith(("http://", "https://")):
            raise RuntimeError(f"media_upload_cmd did not return a URL: {out}")
        return out

    if mode == "fal" or (mode == "auto" and (prefer_fal or os.environ.get("FAL_KEY"))):
        try:
            import fal_client  # type: ignore

            return str(fal_client.upload_file(str(path)))
        except ImportError:
            if prefer_fal or mode == "fal":
                raise RuntimeError("fal-client is required for fal media upload. Install via `pip install fal-client`.")

    # Fallback: RFC 2397 base64 data URI (accepted by MiniMax, Ark, DashScope, and many gateways)
    mime = mimetypes.guess_type(str(path))[0] or ("video/mp4" if path.suffix.lower() == ".mp4" else "image/png")
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _download_file(url: str, dst: Path, headers: dict[str, str] | None = None) -> Path:
    import requests

    dst.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=headers or {}, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dst


def _poll_json(
    url: str,
    headers: dict[str, str],
    status_getter,
    url_getter,
    timeout_sec: int = 900,
    interval_sec: int = 8,
    label: str = "api",
) -> str:
    import requests

    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        resp = requests.get(url, headers=headers, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        status = str(status_getter(data) or "").lower()
        if status in ("succeeded", "completed", "success", "done"):
            video_url = url_getter(data)
            if not video_url:
                raise RuntimeError(f"[{label}] Task succeeded without video URL: {json.dumps(data)[:600]}")
            return str(video_url)
        if status in ("failed", "fail", "error", "cancelled", "canceled", "rejected"):
            raise RuntimeError(f"[{label}] Task failed ({status}): {json.dumps(data)[:800]}")
        time.sleep(interval_sec)
    raise TimeoutError(f"[{label}] Timed out polling {url} after {timeout_sec}s")


def _extract_caption_text(free_caption: dict[str, Any]) -> str:
    parts = [free_caption.get("summary", "").strip(), free_caption.get("detailed_description", "").strip()]
    snd = (free_caption.get("overall_soundscape") or "").strip()
    if snd and snd.upper() != "N/A":
        parts.append(f"Soundscape: {snd}")
    return "\n\n".join(p for p in parts if p)


# ---------------------------------------------------------------------------
# Payload Builders (pure functions — directly unit-testable without network!)
# ---------------------------------------------------------------------------

def build_minimax_h3_api_payload(
    *,
    free_caption: dict[str, Any],
    struct_url: str | None,
    first_url: str | None,
    ref_urls: list[str],
    duration: int,
    ratio: str,
    model: str = "MiniMax-H3",
    resolution: str = "768p",
    use_fal: bool = False,
) -> dict[str, Any]:
    prompt_txt = build_h3_ref2va_prompt(
        free_caption,
        has_first=bool(first_url),
        has_source_ref=False,
        num_extra_refs=len(ref_urls),
        has_structure=bool(struct_url),
    )
    imgs = ([first_url] if first_url else []) + list(ref_urls)
    if use_fal:
        payload: dict[str, Any] = {
            "prompt": prompt_txt,
            "prompt_expansion_mode": "disabled",
            "resolution": resolution.upper(),
            "duration": duration,
        }
        if imgs:
            payload["reference_image_urls"] = [{"url": u} for u in imgs]
        if struct_url:
            payload["reference_video_urls"] = [{"url": struct_url}]
        return payload

    # Official MiniMax H3 V2 Video Generation API (`/v2/video_generation`)
    payload = {
        "model": model,
        "prompt": prompt_txt,
        "aspect_ratio": ratio,
        "resolution": resolution.lower(),
        "duration": max(4, min(15, duration)),
    }
    if imgs:
        payload["reference_images"] = imgs[:9]
    if struct_url:
        payload["reference_videos"] = [struct_url]
    return payload


def build_seedance_25_payload(
    *,
    free_caption: dict[str, Any],
    struct_url: str | None,
    first_url: str | None,
    ref_urls: list[str],
    duration: int,
    ratio: str,
    model: str = "doubao-seedance-2-5-260628",
    native_audio: bool = False,
) -> dict[str, Any]:
    """ByteDance Seedance 2.5 Ref2V payload (Volcengine Ark / BytePlus)."""
    caption = _extract_caption_text(free_caption)
    directives = []
    content: list[dict[str, Any]] = []
    img_idx = 1
    if first_url:
        directives.append(f"Start cleanly from reference_image_{img_idx} as the first frame, preserving its exact photorealistic style, subjects, textures, colors, and lighting.")
        content.append({"type": "image_url", "image_url": {"url": first_url}, "tag": f"reference_image_{img_idx}"})
        img_idx += 1
    for ru in ref_urls:
        directives.append(f"Keep subject/style identity consistent with reference_image_{img_idx}.")
        content.append({"type": "image_url", "image_url": {"url": ru}, "tag": f"reference_image_{img_idx}"})
        img_idx += 1
    if struct_url:
        directives.append(
            "Strictly follow the frame-by-frame camera trajectory, 3D scene layout, and object motion of reference_video_1 "
            "(an untextured grey 3D white-model blockout); do NOT render grey clay shading."
        )
        content.append({"type": "video_url", "video_url": {"url": struct_url}, "tag": "reference_video_1"})

    full_prompt = " ".join(directives) + "\n\n" + caption
    content.insert(0, {"type": "text", "text": full_prompt})
    return {
        "model": model,
        "duration": max(4, min(30, duration)),
        "ratio": ratio,
        "generate_audio": native_audio,
        "content": content,
    }


def build_kling_4_omni_payload(
    *,
    free_caption: dict[str, Any],
    struct_url: str | None,
    first_url: str | None,
    ref_urls: list[str],
    duration: int,
    ratio: str,
    model: str = "kling-video-v4",
    native_audio: bool = False,
) -> dict[str, Any]:
    """Kling 4.0 / 4.5 Omni Reference payload (`refer_image` + `refer_video` with @id tags)."""
    caption = _extract_caption_text(free_caption)
    contents: list[dict[str, Any]] = []
    directives: list[str] = []
    img_idx = 1
    if first_url:
        contents.append({"id": f"image_{img_idx}", "type": "refer_image", "url": first_url})
        directives.append(f"Start cleanly from @image_{img_idx} as the first frame and preserve its exact subjects, textures, colors, and lighting.")
        img_idx += 1
    for ru in ref_urls:
        contents.append({"id": f"image_{img_idx}", "type": "refer_image", "url": ru})
        directives.append(f"Preserve referenced subject/style details from @image_{img_idx}.")
        img_idx += 1
    if struct_url:
        contents.append({"id": "video_1", "type": "refer_video", "url": struct_url})
        directives.append(
            "Strictly follow the camera motion, 3D geometry, layout, and object trajectories of @video_1 "
            "(an untextured grey 3D blockout video) without rendering grey clay textures."
        )
    return {
        "model": model,
        "contents": contents,
        "prompt": " ".join(directives) + "\n\n" + caption,
        "duration": max(3, min(30, duration)),
        "aspect_ratio": ratio,
        "generate_audio": native_audio,
    }


def build_happywan_payload(
    *,
    free_caption: dict[str, Any],
    struct_url: str | None,
    first_url: str | None,
    ref_urls: list[str],
    duration: int,
    ratio: str,
    model: str = "happywan",
    resolution: str = "1080P",
    native_audio: bool = False,
) -> dict[str, Any]:
    """Alibaba HappyWan (`happywan` / `happywan-prime`, Dec 2026 flagship, up to 50 imgs + 10 vids, 2–45s)."""
    caption = _extract_caption_text(free_caption)
    medias: list[dict[str, str]] = []
    directives: list[str] = []
    img_idx = 1
    if first_url:
        medias.append({"type": "image", "role": "first_frame", "url": first_url})
        directives.append(
            f"Start cleanly from Image {img_idx} as the opening frame, preserving its exact photorealistic visual style, "
            "subjects, materials, colors, and lighting."
        )
        img_idx += 1
    for ru in ref_urls[:49]:
        medias.append({"type": "image", "role": "reference", "url": ru})
        directives.append(f"Keep referenced subject/style appearance consistent with Image {img_idx}.")
        img_idx += 1
    if struct_url:
        medias.append({"type": "video", "role": "reference", "url": struct_url})
        directives.append(
            "Strictly follow the frame-by-frame camera trajectory, 3D geometry, scene layout, and object motion of "
            "Video 1 (an untextured grey 3D white-model preview); render photorealistic textures instead of grey clay."
        )
    return {
        "model": model,
        "input": {
            "prompt": " ".join(directives) + "\n\n" + caption,
            "first_frame_url": first_url,
            "reference_medias": medias,
        },
        "parameters": {
            "resolution": resolution,
            "duration": max(2, min(45, duration)),
            "aspect_ratio": ratio,
            "audio": native_audio,
        },
    }


def build_magi2_payload(
    *,
    free_caption: dict[str, Any],
    struct_url: str | None,
    first_url: str | None,
    ref_urls: list[str],
    duration: int,
    ratio: str,
    model: str = "magi-2",
    seed: int = 0,
    native_audio: bool = False,
) -> dict[str, Any]:
    """Sand.ai MAGI-2 (480B MoE flagship, up to 20 multimodal refs, 4–30s, native audio)."""
    caption = _extract_caption_text(free_caption)
    references: list[dict[str, Any]] = []
    directives: list[str] = []
    if first_url:
        references.append({"type": "image", "url": first_url, "weight": 1.0, "role": "first_frame"})
        directives.append(
            "Start from the first_frame reference image, maintaining its subjects, textures, colors, and lighting."
        )
    for ru in ref_urls[:18]:
        references.append({"type": "image", "url": ru, "weight": 0.85, "role": "reference_image"})
        directives.append("Maintain subject/style consistency with the auxiliary reference images.")
    if struct_url:
        references.append({"type": "video", "url": struct_url, "weight": 1.0, "role": "reference_video"})
        directives.append(
            "Strictly follow the camera trajectory, 3D scene layout, and object motion of the reference_video "
            "(an untextured grey 3D white-model blockout); do NOT render untextured grey clay."
        )
    return {
        "model": model,
        "prompt": " ".join(directives) + "\n\n" + caption,
        "duration": max(4, min(30, duration)),
        "aspect_ratio": ratio,
        "generate_audio": native_audio,
        "references": references,
        "seed": seed,
    }


def build_wan_27_r2v_payload(
    *,
    free_caption: dict[str, Any],
    struct_url: str | None,
    first_url: str | None,
    ref_urls: list[str],
    duration: int,
    ratio: str,
    model: str = "wan2.7-r2v",
    resolution: str = "1080P",
    native_audio: bool = False,
) -> dict[str, Any]:
    """Alibaba DashScope Wan 2.7 Reference-to-Video (`wan2.7-r2v`) payload."""
    caption = _extract_caption_text(free_caption)
    medias: list[dict[str, str]] = []
    directives: list[str] = []
    img_idx = 1
    if first_url:
        medias.append({"type": "image", "url": first_url})
        directives.append(f"Begin cleanly from Image {img_idx} as the opening frame, matching its exact visual style, subjects, textures, and lighting.")
        img_idx += 1
    for ru in ref_urls[:3]:
        medias.append({"type": "image", "url": ru})
        directives.append(f"Keep referenced appearance consistent with Image {img_idx}.")
        img_idx += 1
    if struct_url:
        medias.append({"type": "video", "url": struct_url})
        directives.append(
            "Strictly follow the camera movement, 3D scene layout, and object motion of Video 1 "
            "(a grey 3D white-model preview) while rendering photorealistic textures instead of grey clay."
        )
    return {
        "model": model,
        "input": {
            "prompt": " ".join(directives) + "\n\n" + caption,
            "reference_medias": medias,
        },
        "parameters": {
            "resolution": resolution,
            "duration": max(2, min(15, duration)),
            "aspect_ratio": ratio,
            "audio": native_audio,
        },
    }


def build_wan_vace_depth_payload(
    *,
    free_caption: dict[str, Any],
    depth_url: str,
    first_url: str | None,
    num_frames: int,
    seed: int = 0,
) -> dict[str, Any]:
    """fal.ai Wan 2.2 VACE Depth payload (consumes exact Blender 3D Z-depth video + edited first frame)."""
    payload: dict[str, Any] = {
        "prompt": _extract_caption_text(free_caption),
        "video_url": depth_url,
        "num_frames": max(17, min(241, num_frames)),
        "transparency_mode": "content_aware",
        "seed": seed,
    }
    if first_url:
        payload["first_frame_url"] = first_url
    return payload


def build_runway_payload(
    *,
    free_caption: dict[str, Any],
    struct_url: str | None,
    first_url: str | None,
    duration: int,
    ratio: str,
    model: str = "gen4.5",
) -> dict[str, Any]:
    """Runway Gen-4.5 / Veo 3.1 API payload."""
    caption = _extract_caption_text(free_caption)
    lead = "Follow the camera trajectory and 3D object motion of @Video1 (grey 3D blockout; do not render grey clay). " if struct_url else ""
    payload: dict[str, Any] = {
        "model": model,
        "promptText": lead + caption,
        "duration": max(4, min(10, duration)),
        "ratio": ratio,
    }
    if first_url:
        payload["promptImage"] = first_url
    if struct_url:
        payload["referenceVideos"] = [struct_url]
    return payload


# ---------------------------------------------------------------------------
# Execution Helpers
# ---------------------------------------------------------------------------

def render_via_api(
    *,
    backend: str,
    source_video: Path,
    structure_video: Path,
    first_frame: Path,
    free_caption: dict[str, Any],
    out_mp4: Path,
    refs: list[Path] | None = None,
    depth_video: Path | None = None,
    structure_until: float = 1.0,
    steps: int = 30,
    seed: int = 0,
    native_audio: bool = False,
    custom_cmd: str = "",
    cfg: VecodeConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    info = probe_video(source_video, cfg)
    dur_sec = info["duration"]
    ratio = _aspect_ratio_str(info["width"], info["height"])
    use_structure = structure_until > 0.001
    refs = refs or []

    if backend == "custom-cmd":
        tmpl = custom_cmd or os.environ.get("VECODE_RENDER_CMD", "")
        if not tmpl:
            raise ValueError("`custom-cmd` renderer requires `--render-cmd` or `VECODE_RENDER_CMD`.")
        with tempfile.TemporaryDirectory(prefix="vecode_custom_render_") as tmp:
            cap_p = Path(tmp) / "caption.json"
            cap_p.write_text(json.dumps(free_caption, indent=2, ensure_ascii=False), encoding="utf-8")
            cmd = tmpl.format(
                source=shlex.quote(str(source_video)),
                structure=shlex.quote(str(structure_video)),
                depth=shlex.quote(str(depth_video or "")),
                first=shlex.quote(str(first_frame)),
                refs=" ".join(shlex.quote(str(r)) for r in refs),
                caption=shlex.quote(str(cap_p)),
                u=f"{structure_until:.4f}",
                steps=str(steps),
                seed=str(seed),
                output=shlex.quote(str(out_mp4)),
            )
            subprocess.run(cmd, shell=True, check=True)
        return {"provider": "custom-cmd", "native_audio": native_audio}

    with tempfile.TemporaryDirectory(prefix=f"vecode_{backend}_") as tmp:
        import requests

        raw_mp4 = Path(tmp) / "raw_api_out.mp4"

        if backend == "h3-api":
            provider = cfg.get("api", "minimax_provider", "auto")
            use_fal = provider == "fal" or (provider == "auto" and not os.environ.get("MINIMAX_API_KEY") and bool(os.environ.get("FAL_KEY")))
            struct_url = upload_media_asset(structure_video, cfg, prefer_fal=use_fal) if use_structure else None
            first_url = upload_media_asset(first_frame, cfg, prefer_fal=use_fal) if first_frame.is_file() else None
            ref_urls = [upload_media_asset(r, cfg, prefer_fal=use_fal) for r in refs]
            dur = _clamp_duration(dur_sec, 4, 15)

            if use_fal:
                import fal_client  # type: ignore

                endpoint = cfg.get("api", "minimax_video_model", "minimax/h3/reference-to-video")
                if "/" not in endpoint:
                    endpoint = "minimax/h3/reference-to-video"
                payload = build_minimax_h3_api_payload(
                    free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                    ref_urls=ref_urls, duration=dur, ratio=ratio, use_fal=True,
                )
                result = fal_client.subscribe(endpoint, arguments=payload)
                vid_url = (result.get("video") or {}).get("url") or result.get("video_url")
                if not vid_url:
                    raise RuntimeError(f"[h3-api:fal] Missing video URL in response: {result}")
                _download_file(vid_url, raw_mp4)
                meta = {"provider": "fal", "model": endpoint, "native_audio": bool(native_audio)}
            else:
                api_key = os.environ.get("MINIMAX_API_KEY")
                if not api_key:
                    raise RuntimeError("`h3-api` requires `MINIMAX_API_KEY` (or `FAL_KEY` for fal.ai).")
                base = cfg.get("api", "minimax_base_url", "https://api.minimax.io/v2").rstrip("/")
                if base.endswith("/v1") and "minimax" in base.lower():
                    base = base[:-3] + "/v2"
                model = cfg.get("api", "minimax_video_model", "MiniMax-H3")
                payload = build_minimax_h3_api_payload(
                    free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                    ref_urls=ref_urls, duration=dur, ratio=ratio, model=model, use_fal=False,
                )
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                r = requests.post(f"{base}/video_generation", headers=headers, json=payload, timeout=120)
                r.raise_for_status()
                body = r.json()
                task_id = body.get("task_id") or (body.get("task") or {}).get("id")
                if not task_id:
                    raise RuntimeError(f"[h3-api] Missing task_id: {r.text[:600]}")
                vid_url = _poll_json(
                    f"{base}/query/video_generation/{task_id}",
                    headers=headers,
                    status_getter=lambda d: (d.get("task") or {}).get("status") or d.get("status"),
                    url_getter=lambda d: (
                        ((d.get("task") or {}).get("content") or {}).get("url")
                        or (d.get("content") or {}).get("url")
                        or (d.get("file") or {}).get("download_url")
                        or d.get("video_url")
                    ),
                    label="h3-api",
                )
                _download_file(vid_url, raw_mp4)
                meta = {"provider": "minimax-official", "model": model, "task_id": task_id, "native_audio": bool(native_audio)}

        elif backend == "seedance-api":
            api_key = os.environ.get("ARK_API_KEY") or os.environ.get("SEEDANCE_API_KEY")
            if not api_key:
                raise RuntimeError("`seedance-api` requires `ARK_API_KEY` or `SEEDANCE_API_KEY`.")
            base = cfg.get("api", "seedance_base_url", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
            model = cfg.get("api", "seedance_model", "doubao-seedance-2-5-260628")
            struct_url = upload_media_asset(structure_video, cfg) if use_structure else None
            first_url = upload_media_asset(first_frame, cfg) if first_frame.is_file() else None
            ref_urls = [upload_media_asset(r, cfg) for r in refs]
            payload = build_seedance_25_payload(
                free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                ref_urls=ref_urls, duration=_clamp_duration(dur_sec, 4, 30), ratio=ratio,
                model=model, native_audio=native_audio,
            )
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            r = requests.post(f"{base}/contents/generations/tasks", headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            task_id = r.json().get("id") or r.json().get("task_id")
            if not task_id:
                raise RuntimeError(f"[seedance-api] Missing task id: {r.text[:600]}")
            vid_url = _poll_json(
                f"{base}/contents/generations/tasks/{task_id}",
                headers=headers,
                status_getter=lambda d: d.get("status"),
                url_getter=lambda d: (d.get("content") or {}).get("video_url") or d.get("video_url"),
                label="seedance-api",
            )
            _download_file(vid_url, raw_mp4)
            meta = {"provider": "volcengine-ark", "model": model, "task_id": task_id, "native_audio": native_audio}

        elif backend == "kling-api":
            api_key = os.environ.get("KLING_API_KEY")
            if not api_key:
                raise RuntimeError("`kling-api` requires `KLING_API_KEY` (Kling 4.0 / 4.5 Omni API).")
            base = cfg.get("api", "kling_base_url", "https://api.klingai.com/v1").rstrip("/")
            model = cfg.get("api", "kling_model", "kling-video-v4")
            struct_url = upload_media_asset(structure_video, cfg) if use_structure else None
            first_url = upload_media_asset(first_frame, cfg) if first_frame.is_file() else None
            ref_urls = [upload_media_asset(r, cfg) for r in refs]
            payload = build_kling_4_omni_payload(
                free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                ref_urls=ref_urls, duration=_clamp_duration(dur_sec, 3, 30), ratio=ratio,
                model=model, native_audio=native_audio,
            )
            headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            r = requests.post(f"{base}/videos/omni-video", headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            body = r.json()
            task_id = (body.get("data") or {}).get("task_id") or body.get("task_id")
            if not task_id:
                raise RuntimeError(f"[kling-api] Missing task_id: {r.text[:600]}")
            vid_url = _poll_json(
                f"{base}/videos/omni-video/{task_id}",
                headers=headers,
                status_getter=lambda d: (d.get("data") or {}).get("task_status") or d.get("status"),
                url_getter=lambda d: ((((d.get("data") or {}).get("task_result") or {}).get("videos") or [{}])[0]).get("url"),
                label="kling-api",
            )
            _download_file(vid_url, raw_mp4)
            meta = {"provider": "kling", "model": model, "task_id": task_id, "native_audio": native_audio}

        elif backend == "happywan-api":
            api_key = os.environ.get("DASHSCOPE_API_KEY")
            if not api_key:
                raise RuntimeError("`happywan-api` requires `DASHSCOPE_API_KEY` (Alibaba Cloud Model Studio — HappyWan).")
            base = cfg.get("api", "dashscope_base_url", "https://dashscope.aliyuncs.com/api/v1").rstrip("/")
            model = cfg.get("api", "happywan_model", "happywan")
            struct_url = upload_media_asset(structure_video, cfg) if use_structure else None
            first_url = upload_media_asset(first_frame, cfg) if first_frame.is_file() else None
            ref_urls = [upload_media_asset(r, cfg) for r in refs]
            payload = build_happywan_payload(
                free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                ref_urls=ref_urls, duration=_clamp_duration(dur_sec, 2, 45), ratio=ratio,
                model=model, native_audio=native_audio,
            )
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "X-DashScope-Async": "enable",
            }
            r = requests.post(f"{base}/services/aigc/video-generation/video-synthesis", headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            task_id = (r.json().get("output") or {}).get("task_id")
            if not task_id:
                raise RuntimeError(f"[happywan-api] Missing task_id: {r.text[:600]}")
            vid_url = _poll_json(
                f"{base}/tasks/{task_id}",
                headers={"Authorization": f"Bearer {api_key}"},
                status_getter=lambda d: (d.get("output") or {}).get("task_status"),
                url_getter=lambda d: (d.get("output") or {}).get("video_url"),
                label="happywan-api",
            )
            _download_file(vid_url, raw_mp4)
            meta = {"provider": "dashscope", "model": model, "task_id": task_id, "native_audio": native_audio}

        elif backend == "magi2-api":
            provider = cfg.get("api", "magi2_provider", "auto")
            has_direct_magi = bool(os.environ.get("MAGI_API_KEY") or os.environ.get("WAVESPEED_API_KEY"))
            use_fal = provider == "fal" or (provider == "auto" and not has_direct_magi and bool(os.environ.get("FAL_KEY")))
            struct_url = upload_media_asset(structure_video, cfg, prefer_fal=use_fal) if use_structure else None
            first_url = upload_media_asset(first_frame, cfg, prefer_fal=use_fal) if first_frame.is_file() else None
            ref_urls = [upload_media_asset(r, cfg, prefer_fal=use_fal) for r in refs]
            payload = build_magi2_payload(
                free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                ref_urls=ref_urls, duration=_clamp_duration(dur_sec, 4, 30), ratio=ratio,
                model=cfg.get("api", "magi2_model", "magi-2"), seed=seed, native_audio=native_audio,
            )
            if use_fal:
                import fal_client  # type: ignore

                endpoint = cfg.get("api", "magi2_fal_endpoint", "sand-ai/magi-2")
                result = fal_client.subscribe(endpoint, arguments=payload)
                vid_url = (result.get("video") or {}).get("url") or result.get("video_url")
                if not vid_url:
                    raise RuntimeError(f"[magi2-api:fal] Missing video URL: {result}")
                _download_file(vid_url, raw_mp4)
                meta = {"provider": "fal", "model": endpoint, "native_audio": native_audio}
            else:
                api_key = os.environ.get("MAGI_API_KEY") or os.environ.get("WAVESPEED_API_KEY")
                if not api_key:
                    raise RuntimeError("`magi2-api` requires `MAGI_API_KEY` / `WAVESPEED_API_KEY` or `FAL_KEY`.")
                base = cfg.get("api", "magi2_base_url", "https://api.wavespeed.ai/api/v3").rstrip("/")
                headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                r = requests.post(f"{base}/sand-ai/magi-2", headers=headers, json=payload, timeout=120)
                r.raise_for_status()
                body = r.json()
                task_id = (body.get("data") or {}).get("id") or body.get("id") or body.get("task_id")
                poll_url = (body.get("data") or {}).get("urls", {}).get("get") or f"{base}/predictions/{task_id}/result"
                vid_url = _poll_json(
                    poll_url,
                    headers=headers,
                    status_getter=lambda d: (d.get("data") or {}).get("status") or d.get("status"),
                    url_getter=lambda d: (((d.get("data") or {}).get("outputs") or [None])[0]) or d.get("video_url"),
                    label="magi2-api",
                )
                _download_file(vid_url, raw_mp4)
                meta = {"provider": "magi2-api", "model": payload["model"], "task_id": task_id, "native_audio": native_audio}

        elif backend == "wan-r2v-api":
            api_key = os.environ.get("DASHSCOPE_API_KEY")
            if not api_key:
                raise RuntimeError("`wan-r2v-api` requires `DASHSCOPE_API_KEY` (Alibaba Cloud Model Studio).")
            base = cfg.get("api", "dashscope_base_url", "https://dashscope.aliyuncs.com/api/v1").rstrip("/")
            model = cfg.get("api", "wan_r2v_model", "wan2.7-r2v")
            struct_url = upload_media_asset(structure_video, cfg) if use_structure else None
            first_url = upload_media_asset(first_frame, cfg) if first_frame.is_file() else None
            ref_urls = [upload_media_asset(r, cfg) for r in refs]
            payload = build_wan_27_r2v_payload(
                free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                ref_urls=ref_urls, duration=_clamp_duration(dur_sec, 2, 15), ratio=ratio,
                model=model, native_audio=native_audio,
            )
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "X-DashScope-Async": "enable",
            }
            r = requests.post(f"{base}/services/aigc/video-generation/video-synthesis", headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            task_id = (r.json().get("output") or {}).get("task_id")
            if not task_id:
                raise RuntimeError(f"[wan-r2v-api] Missing task_id: {r.text[:600]}")
            vid_url = _poll_json(
                f"{base}/tasks/{task_id}",
                headers={"Authorization": f"Bearer {api_key}"},
                status_getter=lambda d: (d.get("output") or {}).get("task_status"),
                url_getter=lambda d: (d.get("output") or {}).get("video_url"),
                label="wan-r2v-api",
            )
            _download_file(vid_url, raw_mp4)
            meta = {"provider": "dashscope", "model": model, "task_id": task_id, "native_audio": native_audio}

        elif backend == "wan-vace-api":
            if not os.environ.get("FAL_KEY"):
                raise RuntimeError("`wan-vace-api` requires `FAL_KEY` (`pip install fal-client`).")
            import fal_client  # type: ignore

            cond_video = depth_video if (depth_video and depth_video.is_file()) else structure_video
            depth_url = upload_media_asset(cond_video, cfg, prefer_fal=True)
            first_url = upload_media_asset(first_frame, cfg, prefer_fal=True) if first_frame.is_file() else None
            endpoint = cfg.get("api", "wan_vace_fal_endpoint", "fal-ai/wan-22-vace-fun-a14b/depth")
            payload = build_wan_vace_depth_payload(
                free_caption=free_caption,
                depth_url=depth_url,
                first_url=first_url,
                num_frames=max(17, min(241, int(round(dur_sec * 16)))),
                seed=seed,
            )
            result = fal_client.subscribe(endpoint, arguments=payload)
            vid_url = (result.get("video") or {}).get("url") or result.get("video_url")
            if not vid_url:
                raise RuntimeError(f"[wan-vace-api] Missing video URL: {result}")
            _download_file(vid_url, raw_mp4)
            meta = {"provider": "fal", "model": endpoint, "used_depth_pass": bool(depth_video and depth_video.is_file()), "native_audio": False}

        elif backend == "runway-api":
            api_key = os.environ.get("RUNWAY_API_KEY")
            if not api_key:
                raise RuntimeError("`runway-api` requires `RUNWAY_API_KEY`.")
            base = cfg.get("api", "runway_base_url", "https://api.dev.runwayml.com/v1").rstrip("/")
            model = cfg.get("api", "runway_model", "gen4.5")
            struct_url = upload_media_asset(structure_video, cfg) if use_structure else None
            first_url = upload_media_asset(first_frame, cfg) if first_frame.is_file() else None
            payload = build_runway_payload(
                free_caption=free_caption, struct_url=struct_url, first_url=first_url,
                duration=_clamp_duration(dur_sec, 4, 10), ratio=ratio, model=model,
            )
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "X-Runway-Version": "2024-11-06",
            }
            r = requests.post(f"{base}/video_to_video", headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            task_id = r.json().get("id")
            if not task_id:
                raise RuntimeError(f"[runway-api] Missing task id: {r.text[:600]}")
            vid_url = _poll_json(
                f"{base}/tasks/{task_id}",
                headers=headers,
                status_getter=lambda d: d.get("status"),
                url_getter=lambda d: (d.get("output") or [None])[0],
                label="runway-api",
            )
            _download_file(vid_url, raw_mp4)
            meta = {"provider": "runway", "model": model, "task_id": task_id, "native_audio": native_audio}
        else:
            raise ValueError(f"Unknown API renderer backend: {backend}")

        match_video_to_source(raw_mp4, dur_sec, source_video, out_mp4, preserve_audio=native_audio, cfg=cfg)
        return meta
