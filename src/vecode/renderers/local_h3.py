"""Native official MiniMax-H3 Ref2VA local renderer (Recommended Default, no SolarRenderer LoRA).

Supports both:
  1. Multi-GPU Tensor Parallelism (recommended, e.g. 2/4/8 GPUs via `torchrun --nproc_per_node=8`):
     Uses diffusers' native `TensorParallelConfig(tp_degree=world_size)` on `transformer_ref`
     (~14.8 GB VRAM/GPU on 8x80GB GPUs, ~7 min for default 30 steps).
  2. Single-GPU fallback (1x 80GB GPU):
     Uses per-layer Qwen3-VL streaming offload in Stage A and per-block transformer streaming
     offload in Stage B to avoid OOM on 124+ frame Ref2VA sequences.

Stage A runs on rank 0 only (caching encoded conditioning tensors to `.h3_encoded.pt` for reuse
across seeds), followed by Stage B (denoising + rank-0 VAE video decode).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    from PIL import Image

from vecode.config import VecodeConfig, load_config
from vecode.media import probe_video

FPS = 24.0


def build_h3_ref2va_prompt(
    free_caption: dict[str, Any],
    has_first: bool,
    has_source_ref: bool = False,
    num_extra_refs: int = 0,
    has_structure: bool = True,
) -> str:
    """Official 6-section H3-Context-IR prompt for MiniMax-H3 Ref2VA (shared by local H3 and H3 API)."""
    summary = free_caption["summary"].strip()
    detail = free_caption["detailed_description"].strip()
    sound = (free_caption.get("overall_soundscape") or "Natural ambient sound matching the scene.").strip()
    music = (free_caption.get("non_diegetic_music") or "N/A").strip()

    defs: list[str] = []
    ret: list[str] = []
    task_tags: list[str] = []
    lead_parts: list[str] = []

    if has_structure:
        defs.append(
            "<Video 1> is an untextured grey 3D white-model blockout video rendered from the exact target camera, "
            "providing the frame-by-frame camera trajectory, 3D scene layout, object shapes, and motion for [Shot 1]."
        )
        ret.append(
            "<Video 1> (frame-by-frame camera motion, 3D geometry, layout, and motion): attribute_transfer - strictly "
            "follow the camera trajectory, spatial layout, and object motion of <Video 1> throughout [Shot 1]; "
            "do not render the untextured grey clay appearance of <Video 1>."
        )
        task_tags.append("reference generation")

    pic_idx = 1
    if has_first:
        defs.append(
            f"<Picture {pic_idx}> is the first frame of [Shot 1], defining the exact photorealistic visual style, "
            "subjects, textures, colors, and lighting of the target video."
        )
        ret.append(
            f"<Picture {pic_idx}> ([Shot 1] first frame): fully_preserved - the target video starts cleanly from "
            f"<Picture {pic_idx}> and maintains its subjects, materials, colors, and lighting throughout the shot."
        )
        task_tags.insert(0, "keyframe completion")
        lead_parts.append(f"begins from <Picture {pic_idx}>")
        pic_idx += 1

    if has_structure:
        lead_parts.append("follows the frame-by-frame camera motion, 3D layout, and object motion of <Video 1>")

    for _ in range(num_extra_refs):
        defs.append(
            f"<Picture {pic_idx}> is an auxiliary subject/style reference image providing consistent visual "
            "appearance details for edited subjects or objects."
        )
        ret.append(
            f"<Picture {pic_idx}> (auxiliary visual reference): partially_preserved - keep the referenced subject "
            "appearance consistent across all viewpoints."
        )
        pic_idx += 1

    if has_source_ref:
        v_idx = 2 if has_structure else 1
        defs.append(
            f"<Video {v_idx}> is the original reference video providing additional appearance, texture, and lighting "
            "details for subjects and background regions not altered by the edit."
        )
        ret.append(
            f"<Video {v_idx}> (appearance reference): partially_preserved - reuse authentic subject and environment "
            f"textures and lighting from <Video {v_idx}> while strictly obeying the edited camera and geometry."
        )

    lead = " and ".join(lead_parts) if lead_parts else "renders the edited target scene"
    return (
        "subject_definitions:\n" + "\n".join(defs) + "\n\n"
        f"summary:\n[{' + '.join(task_tags or ['keyframe completion'])}] The target video {lead}. {summary}\n\n"
        "retention_analysis:\n" + "\n".join(ret) + "\n\n"
        f"detailed_description:\n{detail}\n\n"
        f"overall_soundscape:\n{sound}\n\n"
        f"non_diegetic_music:\n{music}\n"
    )


def read_video_24fps(src_mp4: str, min_frames: int = 124, cfg: VecodeConfig | None = None) -> tuple[Any, float, int]:
    """Decode video resampled to 24fps, padded to exact 17*n + 5 grid >= 124 (MiniMax-H3 requirement)."""
    import cv2
    import numpy as np

    cfg = cfg or load_config()
    ffmpeg = cfg.resolve_ffmpeg()
    info = probe_video(src_mp4, cfg)
    dur = info["duration"]
    keep_24 = max(16, int(round(dur * FPS)))
    target_n = max(min_frames, keep_24)
    n_blocks = max(7, -(-(target_n - 5) // 17))
    h3_frames = 17 * n_blocks + 5
    pad_sec = max(0.0, (h3_frames + 4 - keep_24) / FPS)

    with tempfile.TemporaryDirectory(prefix="h3_ref_prep_") as tmp:
        tmp_mp4 = str(Path(tmp) / "ref24.mp4")
        vf = "fps=24" + (f",tpad=stop_mode=clone:stop_duration={pad_sec:.3f}" if pad_sec > 0 else "")
        subprocess.run([
            ffmpeg, "-loglevel", "error", "-y", "-i", src_mp4,
            "-vf", vf, "-frames:v", str(h3_frames),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-an", tmp_mp4,
        ], check=True)
        cap = cv2.VideoCapture(tmp_mp4)
        frs = []
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        cap.release()
    if not frs:
        raise RuntimeError(f"Failed to read frames from {src_mp4}")
    while len(frs) < h3_frames:
        frs.append(frs[-1].copy())
    return np.stack(frs[:h3_frames], axis=0), dur, h3_frames


def write_pil_frames_matched(
    pil_frames: list[Image.Image],
    orig_dur: float,
    ref_src_mp4: str,
    out_mp4: str,
    cfg: VecodeConfig | None = None,
) -> None:
    cfg = cfg or load_config()
    ffmpeg = cfg.resolve_ffmpeg()
    info = probe_video(ref_src_mp4, cfg)
    w, h = info["width"] - info["width"] % 2, info["height"] - info["height"] % 2
    keep_24 = max(1, min(len(pil_frames), int(round(orig_dur * FPS))))
    with tempfile.TemporaryDirectory(prefix="h3_out_") as tmp:
        tmp_p = Path(tmp)
        for i, im in enumerate(pil_frames[:keep_24]):
            im.save(tmp_p / f"f_{i:04d}.png")
        Path(out_mp4).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            ffmpeg, "-loglevel", "error", "-y",
            "-framerate", f"{FPS:.6f}", "-i", str(tmp_p / "f_%04d.png"),
            "-t", f"{orig_dur:.4f}",
            "-vf", f"scale={w}:{h}:flags=lanczos,fps={info['fps']:.6f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", "-an", out_mp4,
        ], check=True)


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


def free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _enable_qwen3vl_streaming_offload(text_encoder: Any, device: str) -> None:
    """Stream each Qwen3-VL transformer layer through GPU one at a time (~12 GB peak VRAM vs ~79 GB)."""
    import torch

    if text_encoder is None or not (hasattr(text_encoder, "model") and hasattr(text_encoder.model, "language_model")):
        return
    from accelerate.hooks import remove_hook_from_module

    remove_hook_from_module(text_encoder, recurse=False)
    lm = text_encoder.model.language_model
    if len(getattr(lm, "layers", ())) > 51:
        del lm.layers[51:]
    if hasattr(text_encoder, "lm_head"):
        text_encoder.lm_head = torch.nn.Identity()
    text_encoder.to("cpu")
    if hasattr(text_encoder.model, "visual"):
        text_encoder.model.visual.to(device)
    for sub_name in ("embed_tokens", "norm", "rotary_emb"):
        if hasattr(lm, sub_name):
            getattr(lm, sub_name).to(device)
    dev = torch.device(device)

    def _pre(mod, inp, _d=dev):
        mod.to(_d)

    def _post(mod, inp, out):
        mod.to("cpu")

    for ly in lm.layers:
        ly.register_forward_pre_hook(_pre)
        ly.register_forward_hook(_post)
    print(f"[h3_encode] Enabled per-layer Qwen3-VL streaming offload on {device}", flush=True)


def _enable_transformer_block_streaming(transformer: Any, device: str) -> None:
    """Single-GPU fallback: stream each MiniMax-H3 denoiser block through GPU."""
    import torch

    dev = torch.device(device)
    transformer.to("cpu")
    for name, child in transformer.named_children():
        if name != "transformer_blocks":
            child.to(dev)

    def _pre(mod, inp, _d=dev):
        mod.to(_d)

    def _post(mod, inp, out):
        mod.to("cpu")

    for blk in transformer.transformer_blocks:
        blk.register_forward_pre_hook(_pre)
        blk.register_forward_hook(_post)
    print(f"[h3_denoise] Enabled single-GPU per-block transformer streaming offload on {device}", flush=True)


def _encode_missing_on_rank0(
    todo: list[dict],
    root_str: str,
    sub: dict,
    device: str,
    include_source_video_ref: bool,
    cfg: VecodeConfig,
) -> None:
    import torch
    from PIL import Image
    from diffusers import ComponentsManager
    from diffusers.modular_pipelines import SequentialPipelineBlocks
    from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference, MiniMaxH3VideoReference

    need = []
    seen_cache = set()
    for j in todo:
        cache_pt = Path(j.get("cache_pt") or Path(j["out_h3"]).with_suffix(".h3_encoded.pt"))
        j["_cache_pt"] = str(cache_pt)
        if str(cache_pt) not in seen_cache and not cache_pt.is_file():
            seen_cache.add(str(cache_pt))
            need.append((j, cache_pt))
    if not need:
        print("[h3_encode] All encoded condition caches already exist; skipping Stage A.", flush=True)
        return

    t0 = time.perf_counter()
    enc_mgr = ComponentsManager()
    enc_mgr.enable_auto_cpu_offload(device=device)
    enc_pipe = SequentialPipelineBlocks.from_blocks_dict({
        k: sub[k] for k in ("before_encode", "text_encoder", "vae_encoder")
    }).init_pipeline(root_str, components_manager=enc_mgr)
    enc_pipe.load_components(dtype=torch.bfloat16)
    _enable_qwen3vl_streaming_offload(getattr(enc_pipe, "text_encoder", None), device)

    for j, cache_pt in need:
        cid = j["id"]
        t_c = time.perf_counter()
        use_structure = bool(j.get("use_structure", True)) and bool(j.get("structure") and Path(j["structure"]).is_file())
        refs = []
        if use_structure:
            wm_frames, orig_dur, h3_frames = read_video_24fps(j["structure"], min_frames=124, cfg=cfg)
            refs.append(MiniMaxH3VideoReference(frames=wm_frames, fps=FPS))
            h_out, w_out = (768, 1344) if wm_frames.shape[2] >= wm_frames.shape[1] else (1344, 768)
        else:
            info = probe_video(j["source_video"], cfg)
            orig_dur = info["duration"]
            keep_24 = max(16, int(round(orig_dur * FPS)))
            n_blocks = max(7, -(-(max(124, keep_24) - 5) // 17))
            h3_frames = 17 * n_blocks + 5
            h_out, w_out = (768, 1344) if info["width"] >= info["height"] else (1344, 768)

        first_path = j.get("first") or ""
        has_first = bool(first_path and Path(first_path).is_file())
        if has_first:
            refs.append(MiniMaxH3ImageReference(image=Image.open(first_path).convert("RGB")))
        extra_refs = [rp for rp in (j.get("extra_refs") or []) if rp and Path(rp).is_file()]
        for rp in extra_refs:
            refs.append(MiniMaxH3ImageReference(image=Image.open(rp).convert("RGB")))
        use_src_ref = bool(j.get("include_source_ref", include_source_video_ref))
        if use_src_ref and j.get("source_video") and Path(j["source_video"]).is_file():
            src_frames, _, _ = read_video_24fps(j["source_video"], min_frames=124, cfg=cfg)
            refs.append(MiniMaxH3VideoReference(frames=src_frames, fps=FPS))

        if j.get("prompt_file") and Path(j["prompt_file"]).is_file():
            prompt_txt = Path(j["prompt_file"]).read_text(encoding="utf-8").strip()
        else:
            prompt_txt = build_h3_ref2va_prompt(
                j["free_caption"],
                has_first=has_first,
                has_source_ref=use_src_ref,
                num_extra_refs=len(extra_refs),
                has_structure=use_structure,
            )
        out_p = Path(j["out_h3"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.with_suffix(".prompt.txt").write_text(prompt_txt, encoding="utf-8")

        with torch.no_grad():
            st = enc_pipe(
                prompt=prompt_txt,
                references=refs,
                height=h_out,
                width=w_out,
                num_frames=h3_frames,
            )

        cpu_payload = {
            k: _move_tree(st.get(k), "cpu")
            for k in (
                "prompt_embeds", "text_token_tags", "normalized_references",
                "condition_latents", "audio_condition_latents",
                "height", "width", "num_frames",
            )
        }
        cache_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"orig_dur": orig_dur, "payload": cpu_payload}, cache_pt)
        print(
            f"[h3_encode] {cid} ({h3_frames}f, {w_out}x{h_out}, refs={len(refs)}) "
            f"in {time.perf_counter() - t_c:.1f}s -> {cache_pt}",
            flush=True,
        )

    del enc_pipe, enc_mgr
    free_cuda()
    print(f"[h3_encode] Encoded {len(need)} clip(s) in {time.perf_counter() - t0:.1f}s; freed encoder.", flush=True)


def render_batch(
    jobs: list[dict],
    device: str = "cuda:0",
    steps: int = 30,
    seed: int = 0,
    include_source_video_ref: bool = False,
    h3_dir: str | None = None,
    cfg: VecodeConfig | None = None,
) -> None:
    """jobs: [{id, source_video, structure, first, free_caption|prompt_file, out_h3, ...}]"""
    import torch
    import torch.distributed as dist

    cfg = cfg or load_config()
    diffusers_src = cfg.get("paths", "diffusers_src", "")
    if diffusers_src and Path(diffusers_src).expanduser().is_dir():
        p_src = str(Path(diffusers_src).expanduser().resolve())
        if p_src not in sys.path:
            sys.path.insert(0, p_src)
    h3_path = h3_dir or cfg.get("models", "minimax_h3_dir")
    if not h3_path or not Path(h3_path).expanduser().is_dir():
        raise FileNotFoundError(
            "Local MiniMax-H3 checkpoint directory not configured. "
            "Set `MINIMAX_H3_DIR` / `models.minimax_h3_dir`, or switch to `--backend h3-api` for zero-GPU rendering."
        )
    root_str = str(Path(h3_path).expanduser().resolve())

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_tp = world_size > 1
    rank = 0
    local_rank = 0

    if use_tp:
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"

    todo = [j for j in jobs if not Path(j["out_h3"]).exists()]
    if not todo:
        if rank == 0:
            print("[render_h3] All jobs already rendered.", flush=True)
        if use_tp and dist.is_initialized():
            dist.destroy_process_group()
        return

    for j in todo:
        j["_cache_pt"] = str(Path(j.get("cache_pt") or Path(j["out_h3"]).with_suffix(".h3_encoded.pt")))

    from diffusers import ModularPipeline
    from diffusers.models import MiniMaxH3Transformer3DModel, TensorParallelConfig
    from diffusers.modular_pipelines import SequentialPipelineBlocks

    blocks = ModularPipeline.from_pretrained(root_str).blocks
    sub = blocks.get_workflow("ref2va").sub_blocks

    # ----- Stage A: Encode conditions on rank 0 with per-layer Qwen3-VL streaming offload -----
    if rank == 0:
        _encode_missing_on_rank0(todo, root_str, sub, device, include_source_video_ref, cfg)
    if use_tp:
        dist.barrier()

    # ----- Stage B: Load Denoise (TP across 2/4/8 GPUs, or per-block streaming on 1 GPU) -----
    t1 = time.perf_counter()
    if use_tp:
        tp_cfg = TensorParallelConfig(tp_degree=world_size)
        transformer = MiniMaxH3Transformer3DModel.from_pretrained(
            root_str,
            subfolder="transformer_ref",
            torch_dtype=torch.bfloat16,
            parallel_config=tp_cfg,
        ).to(device)
    else:
        transformer = MiniMaxH3Transformer3DModel.from_pretrained(
            root_str,
            subfolder="transformer_ref",
            torch_dtype=torch.bfloat16,
        )
        _enable_transformer_block_streaming(transformer, device)
    transformer.eval()

    den_keys = [
        k for k in sub.keys()
        if k not in ("before_encode", "text_encoder", "vae_encoder", "decode.audio", "decode.video")
    ]
    den_pipe = SequentialPipelineBlocks.from_blocks_dict({
        k.replace(".", "_"): sub[k] for k in den_keys
    }).init_pipeline(root_str)
    den_pipe.load_components(names=["scheduler", "audio_scheduler"], dtype=torch.bfloat16)
    den_pipe.update_components(transformer_ref=transformer)
    if use_tp:
        dist.barrier()

    dec_pipe = None
    if rank == 0:
        dec_pipe = SequentialPipelineBlocks.from_blocks_dict({
            "decode_video": sub["decode.video"]
        }).init_pipeline(root_str)
        dec_pipe.load_components(names=["vae"], dtype=torch.bfloat16)
        dec_pipe.vae.to(device)
        mem_gb = torch.cuda.memory_allocated(local_rank if use_tp else torch.device(device)) / 1e9
        mode_str = f"TP{world_size}" if use_tp else "1-GPU block-streaming"
        print(
            f"[h3_denoise] Loaded MiniMax-H3 Ref2VA ({mode_str}) + rank0 VAE "
            f"in {time.perf_counter() - t1:.1f}s (rank0 VRAM={mem_gb:.1f}GB)",
            flush=True,
        )

    for j in todo:
        cid = j["id"]
        t_s = time.perf_counter()
        saved = torch.load(j["_cache_pt"], map_location="cpu", weights_only=False)
        orig_dur = saved["orig_dur"]
        payload = saved["payload"]
        gpu_kwargs = {
            k: (v if k == "text_token_tags" else _move_tree(v, device))
            for k, v in payload.items()
        }
        job_steps = int(j.get("steps", steps))
        job_seed = int(j.get("seed", seed))
        gen = torch.Generator(device="cpu").manual_seed(job_seed)
        with torch.no_grad():
            res = den_pipe(**gpu_kwargs, num_inference_steps=job_steps, generator=gen)
        if use_tp:
            dist.barrier()
        if rank == 0:
            t_dec = time.perf_counter()
            with torch.no_grad():
                dec_out = dec_pipe(
                    latents=res.get("latents"),
                    height=payload["height"],
                    width=payload["width"],
                    num_frames=payload["num_frames"],
                    output_type="pil",
                )
            videos = dec_out.get("videos")
            pil_frames = videos[0] if isinstance(videos, list) and isinstance(videos[0], list) else videos
            write_pil_frames_matched(pil_frames, orig_dur, j["source_video"], j["out_h3"], cfg=cfg)
            print(
                f"[h3_denoise] {cid} (steps={job_steps}, seed={job_seed}, "
                f"denoise={t_dec - t_s:.1f}s, decode={time.perf_counter() - t_dec:.1f}s) -> {j['out_h3']}",
                flush=True,
            )
        del gpu_kwargs, res
        free_cuda()
        if use_tp:
            dist.barrier()

    del den_pipe, transformer
    if dec_pipe is not None:
        del dec_pipe
    free_cuda()
    if use_tp and dist.is_initialized():
        dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description="Native local MiniMax-H3 Ref2VA renderer (default 30 steps, TP 2/4/8 or 1-GPU streaming).")
    ap.add_argument("--manifest", default="", help="JSON list of render jobs")
    ap.add_argument("--id", default="case")
    ap.add_argument("--source-video", default="")
    ap.add_argument("--structure", default="")
    ap.add_argument("--first", default="")
    ap.add_argument("--refs", nargs="*", default=[], help="Optional extra reference image(s) (<Picture 2..N>)")
    ap.add_argument("--free-caption-json", default="")
    ap.add_argument("--prompt-file", default="")
    ap.add_argument("--out-h3", default="")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-structure", action="store_true", help="Drop white-model structure video (pure first-frame I2V)")
    ap.add_argument("--include-source-ref", action="store_true", help="Also pass original video as <Video 2>")
    ap.add_argument("--h3-dir", default="")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    else:
        free_cap = json.loads(Path(args.free_caption_json).read_text(encoding="utf-8")) if args.free_caption_json else {}
        if isinstance(free_cap, dict) and "free_caption" in free_cap:
            free_cap = free_cap["free_caption"]
        jobs = [{
            "id": args.id,
            "source_video": args.source_video,
            "structure": args.structure,
            "use_structure": not args.no_structure,
            "first": args.first,
            "extra_refs": args.refs,
            "free_caption": free_cap,
            "prompt_file": args.prompt_file,
            "out_h3": args.out_h3,
            "steps": args.steps,
            "seed": args.seed,
            "include_source_ref": args.include_source_ref,
        }]
    render_batch(
        jobs,
        device=args.device,
        steps=args.steps,
        seed=args.seed,
        include_source_video_ref=args.include_source_ref,
        h3_dir=args.h3_dir or None,
    )


if __name__ == "__main__":
    main()
