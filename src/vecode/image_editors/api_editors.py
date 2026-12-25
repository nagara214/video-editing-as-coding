"""Optional cloud API first-frame image editors (for headless/CLI-only agents without a native image tool).

NOTE: If your coding agent already has a built-in image editing/generation tool (e.g., Antigravity
`image-generator`, Codex/ChatGPT image tool, or an image MCP), use `--image-backend native` instead —
no external image API key is needed!

Supported optional API backends (late-2026 top image editing models):
  - `openai-image-api`:   OpenAI GPT Image 2.6 (`gpt-image-2.6`, `images.edit`)
  - `seedream-api`:       ByteDance Seedream 5.5 (`doubao-seedream-5-5-261028`, Volcengine Ark, up to 10 refs)
  - `flux2-api`:          Black Forest Labs FLUX.2 Pro / Max (`api.bfl.ai/v1/flux-2-pro`, up to 8 refs)
  - `gemini-image-api`:   Google Nano Banana 3 / Nano Banana Pro (`google-genai`)
  - `h3-image-api`:       MiniMax H3-Image API (`/v1/images/edits`, 1–16 multi-reference images)
  - `qwen-image-2.0-api`: Alibaba DashScope `qwen-image-2.0-pro` (1–6 multi-reference images)
  - `custom-cmd`:         Universal shell hook (`--image-cmd` / `VECODE_IMAGE_CMD`)
"""
from __future__ import annotations

import base64
import io
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from vecode.config import VecodeConfig, load_config
from vecode.image_editors.local_h3_image import normalize_h3_image_prompt
from vecode.renderers.api_renderers import upload_media_asset


def _save_resized(img: Any, out_path: Path, orig_size: tuple[int, int]) -> Path:
    from PIL import Image

    if img.size != orig_size:
        img = img.resize(orig_size, Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    return out_path


def _decode_image_response(data: dict[str, Any]) -> Any:
    import requests
    from PIL import Image

    # Handle common OpenAI / MiniMax / DashScope image response schemas
    items = data.get("data") or (data.get("output") or {}).get("results") or []
    if items and isinstance(items, list):
        item = items[0]
        if item.get("b64_json"):
            return Image.open(io.BytesIO(base64.b64decode(item["b64_json"]))).convert("RGB")
        if item.get("url"):
            r = requests.get(item["url"], timeout=120)
            r.raise_for_status()
            return Image.open(io.BytesIO(r.content)).convert("RGB")
    choices = (data.get("output") or {}).get("choices") or []
    if choices:
        for block in (choices[0].get("message") or {}).get("content") or []:
            if isinstance(block, dict) and block.get("image"):
                r = requests.get(block["image"], timeout=120)
                r.raise_for_status()
                return Image.open(io.BytesIO(r.content)).convert("RGB")
    raise RuntimeError(f"Unrecognized image API response format: {str(data)[:600]}")


def build_minimax_h3_image_api_payload(
    *,
    prompt: str,
    image_urls: list[str],
    width: int,
    height: int,
    model: str = "minimax-h3-image",
) -> dict[str, Any]:
    return {
        "model": model,
        "prompt": normalize_h3_image_prompt(prompt, has_blockout=False),
        "image_urls": image_urls,
        "size": f"{width}x{height}",
        "response_format": "b64_json",
    }


def build_qwen_image_20_api_payload(
    *,
    prompt: str,
    image_urls: list[str],
    model: str = "qwen-image-2.0-pro",
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"image": u} for u in image_urls[:6]]
    content.append({"text": prompt})
    return {
        "model": model,
        "input": {"messages": [{"role": "user", "content": content}]},
        "parameters": {"n": 1, "watermark": False},
    }


def build_seedream_55_api_payload(
    *,
    prompt: str,
    image_urls: list[str],
    model: str = "doubao-seedream-5-5-261028",
    size: str = "2K",
) -> dict[str, Any]:
    """ByteDance Seedream 5.5 via Volcengine Ark `/api/v3/images/generations` (`image` accepts 1–10 URLs/data-URIs)."""
    return {
        "model": model,
        "prompt": prompt,
        "image": image_urls[:10] if len(image_urls) > 1 else image_urls[0],
        "size": size,
        "watermark": False,
        "response_format": "url",
    }


def build_flux2_bfl_api_payload(
    *,
    prompt: str,
    image_urls: list[str],
    width: int,
    height: int,
    seed: int = 0,
) -> dict[str, Any]:
    """Black Forest Labs FLUX.2 Pro/Max API (`input_image` .. `input_image_8`)."""
    payload: dict[str, Any] = {
        "prompt": prompt,
        "width": max(256, min(2048, (width // 16) * 16)),
        "height": max(256, min(2048, (height // 16) * 16)),
        "seed": seed,
        "output_format": "png",
    }
    for i, u in enumerate(image_urls[:8]):
        key = "input_image" if i == 0 else f"input_image_{i + 1}"
        payload[key] = u
    return payload


def run_api_image_editor(
    *,
    backend: str,
    source_path: Path,
    prompt: str,
    out_path: Path,
    refs: list[Path] | None = None,
    custom_cmd: str = "",
    cfg: VecodeConfig | None = None,
) -> Path:
    cfg = cfg or load_config()
    import requests
    from PIL import Image

    t0 = time.perf_counter()
    src_img = Image.open(source_path).convert("RGB")
    orig_w, orig_h = src_img.size
    all_imgs = [source_path] + [r for r in (refs or []) if r.is_file()]

    if backend == "custom-cmd":
        tmpl = custom_cmd or os.environ.get("VECODE_IMAGE_CMD", "")
        if not tmpl:
            raise ValueError("`custom-cmd` image backend requires `--image-cmd` or `VECODE_IMAGE_CMD`.")
        cmd = tmpl.format(
            source=shlex.quote(str(source_path)),
            refs=" ".join(shlex.quote(str(r)) for r in (refs or [])),
            prompt=shlex.quote(prompt),
            output=shlex.quote(str(out_path)),
        )
        subprocess.run(cmd, shell=True, check=True)
        return out_path

    if backend == "h3-image-api":
        api_key = os.environ.get("MINIMAX_API_KEY")
        if not api_key:
            raise RuntimeError("`h3-image-api` requires `MINIMAX_API_KEY`.")
        base = cfg.get("api", "minimax_base_url", "https://api.minimax.io/v1").rstrip("/")
        if base.endswith("/v2") and "minimax" in base.lower():
            base = base[:-3] + "/v1"
        model = cfg.get("api", "minimax_image_model", "minimax-h3-image")
        urls = [upload_media_asset(p, cfg) for p in all_imgs]
        payload = build_minimax_h3_image_api_payload(
            prompt=prompt, image_urls=urls, width=orig_w, height=orig_h, model=model
        )
        r = requests.post(
            f"{base}/images/edits",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=180,
        )
        r.raise_for_status()
        out_img = _decode_image_response(r.json())

    elif backend == "seedream-api":
        api_key = os.environ.get("ARK_API_KEY") or os.environ.get("SEEDREAM_API_KEY")
        if not api_key:
            raise RuntimeError("`seedream-api` requires `ARK_API_KEY` or `SEEDREAM_API_KEY` (Volcengine Ark — Seedream 5.5).")
        base = cfg.get("api", "seedance_base_url", "https://ark.cn-beijing.volces.com/api/v3").rstrip("/")
        model = cfg.get("api", "seedream_model", "doubao-seedream-5-5-261028")
        urls = [upload_media_asset(p, cfg) for p in all_imgs[:10]]
        payload = build_seedream_55_api_payload(prompt=prompt, image_urls=urls, model=model)
        r = requests.post(
            f"{base}/images/generations",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=180,
        )
        r.raise_for_status()
        out_img = _decode_image_response(r.json())

    elif backend == "flux2-api":
        api_key = os.environ.get("BFL_API_KEY")
        if not api_key:
            raise RuntimeError("`flux2-api` requires `BFL_API_KEY` (Black Forest Labs FLUX.2 Pro/Max API).")
        base = cfg.get("api", "bfl_base_url", "https://api.bfl.ai/v1").rstrip("/")
        model = cfg.get("api", "flux2_api_model", "flux-2-pro")
        urls = [upload_media_asset(p, cfg) for p in all_imgs[:8]]
        payload = build_flux2_bfl_api_payload(prompt=prompt, image_urls=urls, width=orig_w, height=orig_h)
        headers = {"x-key": api_key, "Content-Type": "application/json"}
        r = requests.post(f"{base}/{model}", headers=headers, json=payload, timeout=120)
        r.raise_for_status()
        body = r.json()
        poll_url = body.get("polling_url") or f"{base}/get_result?id={body.get('id')}"
        t_poll = time.monotonic()
        sample_url = ""
        while time.monotonic() - t_poll < 300:
            pr = requests.get(poll_url, headers={"x-key": api_key}, timeout=60)
            pr.raise_for_status()
            pdata = pr.json()
            st = str(pdata.get("status") or "").lower()
            if st == "ready":
                sample_url = (pdata.get("result") or {}).get("sample") or ""
                break
            if st in ("error", "failed", "request moderated", "content moderated"):
                raise RuntimeError(f"[flux2-api] Generation failed ({st}): {pdata}")
            time.sleep(2)
        if not sample_url:
            raise TimeoutError(f"[flux2-api] Timed out waiting for {poll_url}")
        ir = requests.get(sample_url, timeout=120)
        ir.raise_for_status()
        out_img = Image.open(io.BytesIO(ir.content)).convert("RGB")

    elif backend == "qwen-image-2.0-api":
        api_key = os.environ.get("DASHSCOPE_API_KEY")
        if not api_key:
            raise RuntimeError("`qwen-image-2.0-api` requires `DASHSCOPE_API_KEY`.")
        base = cfg.get("api", "dashscope_base_url", "https://dashscope.aliyuncs.com/api/v1").rstrip("/")
        model = cfg.get("api", "qwen_image_api_model", "qwen-image-2.0-pro")
        urls = [upload_media_asset(p, cfg) for p in all_imgs[:6]]
        payload = build_qwen_image_20_api_payload(prompt=prompt, image_urls=urls, model=model)
        r = requests.post(
            f"{base}/services/aigc/multimodal-generation/generation",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=180,
        )
        r.raise_for_status()
        out_img = _decode_image_response(r.json())

    elif backend == "gemini-image-api":
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("`gemini-image-api` requires `GEMINI_API_KEY` (and `pip install google-genai`).")
        from google import genai  # type: ignore

        client = genai.Client(api_key=api_key)
        model = cfg.get("api", "gemini_image_model", "gemini-3-pro-image-preview")
        contents: list[Any] = [Image.open(p).convert("RGB") for p in all_imgs]
        contents.append(prompt)
        resp = client.models.generate_content(model=model, contents=contents)
        out_img = None
        for part in getattr(resp, "parts", None) or (resp.candidates[0].content.parts if resp.candidates else []):
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                out_img = Image.open(io.BytesIO(inline.data)).convert("RGB")
                break
        if out_img is None:
            raise RuntimeError(f"[gemini-image-api] No image returned by {model}.")

    elif backend == "openai-image-api":
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("`openai-image-api` requires `OPENAI_API_KEY` (and `pip install openai`).")
        from openai import OpenAI  # type: ignore

        client = OpenAI(api_key=api_key, base_url=os.environ.get("OPENAI_BASE_URL") or None)
        model = cfg.get("api", "openai_image_model", "gpt-image-2.6")
        handles = [open(p, "rb") for p in all_imgs]
        try:
            res = client.images.edit(
                model=model,
                image=handles if len(handles) > 1 else handles[0],
                prompt=prompt,
            )
        finally:
            for h in handles:
                h.close()
        item = res.data[0]
        if getattr(item, "b64_json", None):
            out_img = Image.open(io.BytesIO(base64.b64decode(item.b64_json))).convert("RGB")
        elif getattr(item, "url", None):
            r = requests.get(item.url, timeout=120)
            r.raise_for_status()
            out_img = Image.open(io.BytesIO(r.content)).convert("RGB")
        else:
            raise RuntimeError("[openai-image-api] Empty response data.")
    else:
        raise ValueError(f"Unknown API image editor backend: {backend}")

    _save_resized(out_img, out_path, (orig_w, orig_h))
    print(
        f"EDITED_FIRST_FRAME_OK: {out_path} (backend={backend}, {orig_w}x{orig_h}, "
        f"refs={len(all_imgs)}, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_path
