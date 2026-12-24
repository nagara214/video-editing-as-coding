"""Latest local Qwen-Image-2.1 first-frame editor (`Qwen/Qwen-Image-2.1` or `Qwen/Qwen-Image-2.1-Turbo`).

Uses `diffusers.QwenImage21Pipeline` (7B visual backbone + Qwen3-VL encoder, single-stream
block-causal multi-image conditioning supporting up to 10 reference images and native 2K output,
40 steps default without extra CFG overhead).
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from vecode.config import VecodeConfig, load_config


def normalize_qwen21_prompt(prompt: str) -> str:
    """Translate `<Picture k>` tokens into natural ordinal references ('the first image', etc.) for Qwen-Image-2.1."""
    ordinals = {
        "1": "the first image",
        "2": "the second image",
        "3": "the third image",
        "4": "the fourth image",
        "5": "the fifth image",
        "6": "the sixth image",
        "7": "the seventh image",
        "8": "the eighth image",
        "9": "the ninth image",
    }
    p = prompt.strip()
    p = re.sub(r"<Picture\s*([1-9])>", lambda m: ordinals[m.group(1)], p)
    return p


def run_qwen_image_21(
    source_path: str,
    prompt: str,
    out_path: str,
    blockout_path: str = "",
    refs: list[str] | None = None,
    model_id: str | None = None,
    steps: int = 40,
    true_cfg_scale: float = 1.0,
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
    from diffusers import QwenImage21Pipeline  # type: ignore

    repo_or_dir = model_id or cfg.get("models", "qwen_image_model", "Qwen/Qwen-Image-2.1")
    t0 = time.perf_counter()

    src_img = Image.open(source_path).convert("RGB")
    orig_w, orig_h = src_img.size
    # Round generation dims to multiples of 16, keeping aspect ratio cleanly within 2K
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

    pipe = QwenImage21Pipeline.from_pretrained(repo_or_dir, torch_dtype=torch.bfloat16)
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    qwen_prompt = normalize_qwen21_prompt(prompt)
    gen = torch.Generator(device=device if str(device).startswith("cuda") else "cpu").manual_seed(seed)

    kwargs = {
        "prompt": qwen_prompt,
        "image": images if len(images) > 1 else images[0],
        "num_inference_steps": steps,
        "height": gen_h,
        "width": gen_w,
        "generator": gen,
    }
    if true_cfg_scale > 1.0:
        kwargs["true_cfg_scale"] = true_cfg_scale
        kwargs["negative_prompt"] = " "

    with torch.inference_mode():
        out = pipe(**kwargs).images[0]

    if out.size != (orig_w, orig_h):
        out = out.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_p)
    print(
        f"EDITED_FIRST_FRAME_OK: {out_p} (backend=qwen-image-2.1, model={repo_or_dir}, "
        f"{orig_w}x{orig_h}, refs={len(images)}, steps={steps}, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_p
