"""Local open-weight Black Forest Labs FLUX.2 first-frame editor (`black-forest-labs/FLUX.2-dev`).

Uses `diffusers.Flux2Pipeline` (32B MM-DiT + Mistral 3 encoder, native multi-reference editing
supporting up to 10 reference images and 4MP resolution, with `enable_model_cpu_offload()`).
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from vecode.config import VecodeConfig, load_config


def normalize_flux2_prompt(prompt: str) -> str:
    """Translate `<Picture k>` tokens into clear reference descriptions for FLUX.2."""
    p = prompt.strip()
    p = re.sub(r"<Picture\s*([1-9])>", r"image \1", p)
    return p


def run_flux2_local(
    source_path: str,
    prompt: str,
    out_path: str,
    blockout_path: str = "",
    refs: list[str] | None = None,
    model_id: str | None = None,
    steps: int = 40,
    guidance_scale: float = 3.5,
    seed: int = 0,
    device: str = "cuda:0",
    cfg: VecodeConfig | None = None,
) -> Path:
    cfg = cfg or load_config()
    diffusers_src = cfg.get("paths", "diffusers_src", "")
    if diffusers_src and Path(diffusers_src).expanduser().is_dir():
        p_src = str(Path(diffusers_src).expanduser().resolve())
        if p_src not in sys.path:
            sys.path.insert(0, p_src)
    import torch
    from PIL import Image
    from diffusers import Flux2Pipeline  # type: ignore

    repo_or_dir = model_id or cfg.get("models", "flux2_model", "black-forest-labs/FLUX.2-dev")
    t0 = time.perf_counter()

    src_img = Image.open(source_path).convert("RGB")
    orig_w, orig_h = src_img.size
    max_side = 2048
    scale = min(1.0, max_side / max(orig_w, orig_h))
    gen_w = max(64, int(round(orig_w * scale / 16)) * 16)
    gen_h = max(64, int(round(orig_h * scale / 16)) * 16)

    images = [src_img]
    if blockout_path and Path(blockout_path).is_file():
        images.append(Image.open(blockout_path).convert("RGB"))
    for rp in (refs or []):
        if rp and Path(rp).is_file() and len(images) < 10:
            images.append(Image.open(rp).convert("RGB"))

    pipe = Flux2Pipeline.from_pretrained(repo_or_dir, torch_dtype=torch.bfloat16)
    if hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    flux_prompt = normalize_flux2_prompt(prompt)

    with torch.inference_mode():
        out = pipe(
            prompt=flux_prompt,
            image=images if len(images) > 1 else images[0],
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            height=gen_h,
            width=gen_w,
            generator=gen,
        ).images[0]

    if out.size != (orig_w, orig_h):
        out = out.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_p)
    print(
        f"EDITED_FIRST_FRAME_OK: {out_p} (backend=flux2, model={repo_or_dir}, "
        f"{orig_w}x{orig_h}, refs={len(images)}, steps={steps}, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_p
