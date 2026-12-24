"""Local MiniMax-H3-Image first-frame editor (33.1B, 6-step distilled, native <Picture 1..N> refs).

Splits inference cleanly into 4 sequential GPU stages on a single 80GB GPU (<72GB peak VRAM):
  1. before_encode + text_encoder (Qwen3-VL, bf16) -> CPU -> free GPU
  2. vae_encoder (Image VAE, fp32) -> CPU -> free GPU
  3. denoise (MiniMaxH3ImageTransformer2DModel, bf16, 6 steps, flash attn) -> CPU -> free GPU
  4. decode (Image VAE, fp32) -> PIL -> exact source resolution PNG
"""
from __future__ import annotations

import gc
import re
import sys
import time
from pathlib import Path
from typing import Any

from vecode.config import VecodeConfig, load_config


def free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _move_tree(obj: Any, device: str) -> Any:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device)
    if isinstance(obj, list):
        return [_move_tree(x, device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: _move_tree(v, device) for k, v in obj.items()}
    return obj


def normalize_h3_image_prompt(prompt: str, has_blockout: bool) -> str:
    """Normalize prompt references so MiniMax-H3-Image always sees <Picture 1> / <Picture 2>."""
    p = prompt.strip()
    p = re.sub(r"\bImage\s*([1-9])\b", r"<Picture \1>", p)
    if "<Picture 1>" not in p:
        if has_blockout:
            p = (
                "<Picture 1> is the original scene reference image. "
                "<Picture 2> is an untextured grey 3D blockout defining the exact target camera angle, "
                "composition, and object layout. " + p
            )
        else:
            p = "Based on <Picture 1>, " + p
    return p


def run_minimax_h3_image(
    source_path: str,
    blockout_path: str,
    prompt: str,
    out_path: str,
    refs: list[str] | None = None,
    seed: int = 0,
    min_area: int = 4194304,
    device: str = "cuda:0",
    model_dir: str | None = None,
    cfg: VecodeConfig | None = None,
) -> Path:
    cfg = cfg or load_config()
    diffusers_src = cfg.get("paths", "diffusers_src", "")
    if diffusers_src and Path(diffusers_src).expanduser().is_dir():
        p_src = str(Path(diffusers_src).expanduser().resolve())
        if p_src not in sys.path:
            sys.path.insert(0, p_src)

    ckpt = model_dir or cfg.get("models", "minimax_h3_image_dir", "")
    if not ckpt or not Path(ckpt).expanduser().is_dir():
        raise FileNotFoundError(
            "Local MiniMax-H3-Image checkpoint not configured. Set `MINIMAX_H3_IMAGE_DIR` / "
            "`models.minimax_h3_image_dir`, use `--backend qwen-image-2.1`, `--backend h3-image-api`, "
            "or `--backend native` when running inside an agent with built-in image editing."
        )

    import torch
    from PIL import Image
    from diffusers import ComponentsManager, ModularPipeline
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    t0 = time.perf_counter()
    src_img = Image.open(source_path).convert("RGB")
    orig_w, orig_h = src_img.size
    images = [src_img]
    has_blockout = bool(blockout_path and Path(blockout_path).is_file())
    if has_blockout:
        images.append(Image.open(blockout_path).convert("RGB"))
    for rp in (refs or []):
        if rp and Path(rp).is_file():
            images.append(Image.open(rp).convert("RGB"))

    h3_prompt = normalize_h3_image_prompt(prompt, has_blockout=has_blockout)
    root = str(Path(ckpt).expanduser().resolve())
    blocks = ModularPipeline.from_pretrained(root, local_files_only=True).blocks
    sub = blocks.get_workflow("image_conditioned").sub_blocks

    # Stage 1: before_encode + text_encoder (Qwen3-VL, bf16)
    t1 = time.perf_counter()
    m1 = ComponentsManager()
    p1 = SequentialPipelineBlocks.from_blocks_dict({
        "before_encode": sub["before_encode"],
        "text_encoder": sub["text_encoder"],
    }).init_pipeline(root, components_manager=m1)
    p1.load_components(dtype={"text_encoder": torch.bfloat16})
    for name in p1.pretrained_component_names:
        comp = getattr(p1, name, None)
        if isinstance(comp, torch.nn.Module):
            comp.to(device)
    with torch.inference_mode():
        st1 = p1(image=images, prompt=h3_prompt)
    prompt_embeds_cpu = _move_tree(st1.get("prompt_embeds"), "cpu")
    text_token_tags_cpu = _move_tree(st1.get("text_token_tags"), "cpu")
    reference_images = st1.get("reference_images")
    del st1, p1, m1
    free_cuda()
    print(f"[h3_image] Stage 1 text_encoder done in {time.perf_counter() - t1:.1f}s", flush=True)

    # Stage 2: vae_encoder (Image VAE, fp32)
    t2 = time.perf_counter()
    m2 = ComponentsManager()
    p2 = SequentialPipelineBlocks.from_blocks_dict({"vae_encoder": sub["vae_encoder"]}).init_pipeline(root, components_manager=m2)
    p2.load_components(dtype={"vae": torch.float32})
    for name in p2.pretrained_component_names:
        comp = getattr(p2, name, None)
        if isinstance(comp, torch.nn.Module):
            comp.to(device)
    gen_enc = torch.Generator(device="cpu").manual_seed(seed)
    with torch.inference_mode():
        st2 = p2(reference_images=reference_images, generator=gen_enc)
    reference_latents_cpu = _move_tree(st2.get("reference_latents"), "cpu")
    del st2, p2, m2
    free_cuda()
    print(f"[h3_image] Stage 2 vae_encoder done in {time.perf_counter() - t2:.1f}s", flush=True)

    # Stage 3: denoise (6-step distilled MiniMaxH3ImageTransformer2DModel, bf16 + flash)
    t3 = time.perf_counter()
    m3 = ComponentsManager()
    den_keys = [k for k in sub.keys() if k.startswith("denoise")]
    p3 = SequentialPipelineBlocks.from_blocks_dict({k.replace(".", "_"): sub[k] for k in den_keys}).init_pipeline(root, components_manager=m3)
    p3.load_components(dtype={"transformer": torch.bfloat16})
    for name in p3.pretrained_component_names:
        comp = getattr(p3, name, None)
        if isinstance(comp, torch.nn.Module):
            comp.to(device)
            if name == "transformer" and hasattr(comp, "set_attention_backend"):
                try:
                    comp.set_attention_backend("flash")
                except Exception:
                    pass
    gen_den = torch.Generator(device="cpu").manual_seed(seed)
    with torch.inference_mode():
        st3 = p3(
            prompt_embeds=prompt_embeds_cpu.to(device),
            text_token_tags=text_token_tags_cpu,
            reference_latents=_move_tree(reference_latents_cpu, device),
            height=orig_h,
            width=orig_w,
            min_generation_area=min_area,
            generator=gen_den,
        )
    latents_cpu = _move_tree(st3.get("latents"), "cpu")
    out_h = st3.get("output_height") or orig_h
    out_w = st3.get("output_width") or orig_w
    del st3, p3, m3
    free_cuda()
    print(f"[h3_image] Stage 3 denoise done in {time.perf_counter() - t3:.1f}s", flush=True)

    # Stage 4: decode (Image VAE, fp32)
    t4 = time.perf_counter()
    m4 = ComponentsManager()
    p4 = SequentialPipelineBlocks.from_blocks_dict({"decode": sub["decode"]}).init_pipeline(root, components_manager=m4)
    p4.load_components(dtype={"vae": torch.float32})
    for name in p4.pretrained_component_names:
        comp = getattr(p4, name, None)
        if isinstance(comp, torch.nn.Module):
            comp.to(device)
    with torch.inference_mode():
        st4 = p4(latents=latents_cpu.to(device), output_height=out_h, output_width=out_w, output_type="pil")
    out = st4.get("images")[0]
    del st4, p4, m4
    free_cuda()

    if out.size != (orig_w, orig_h):
        out = out.resize((orig_w, orig_h), Image.Resampling.LANCZOS)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_p)
    print(
        f"EDITED_FIRST_FRAME_OK: {out_p} (backend=minimax-h3-image, {orig_w}x{orig_h}, refs={len(images)}, "
        f"steps=6, {time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return out_p
