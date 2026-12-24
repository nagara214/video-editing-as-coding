"""Fast 4-step distilled SolarRenderer backend (control_lora + 4-step DMD LoRA)."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import traceback
from pathlib import Path

from vecode.config import VecodeConfig, load_config
from vecode.media import match_video_to_source
from vecode.renderers.local_solar import (
    ALPHA,
    FRAMES,
    RANK,
    _ensure_solar_paths,
    free_cuda,
    prepare_padded_structure_24fps,
)


def load_4step_renderer(h3: str, control: str, fewstep: str, silence_path: Path, device: str, frames: int):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    from solarwm.backends.minimax_h3.artifacts import extend_silence, load_silence_latents
    from solarwm.backends.minimax_h3.lora import merge_lora_delta
    from solarwm.backends.minimax_h3.observations import observation_profile_from_train_config
    from solarwm.backends.minimax_h3.optional import load_conditioners, load_transformer
    from solarwm.backends.minimax_h3.stage0p5 import H3Stage0p5Core

    torch.cuda.set_device(torch.device(device))
    model_cfg = {
        "checkpoint_path": str(Path(h3).resolve()),
        "transformer_subfolder": "transformer_ref",
        "torch_dtype": "bfloat16",
        "attention_backend": "flash",
        "adapter": {"rank": RANK, "alpha": ALPHA, "dropout": 0.0},
    }
    modules = load_transformer(model_cfg, device=torch.device(device))
    stacked: dict = {}
    for path in (fewstep, control):
        with safe_open(path, framework="pt") as handle:
            meta = handle.metadata() or {}
        alpha = float(meta.get("alpha", ALPHA))
        pairs = load_file(path)
        rank = int(next(v for k, v in pairs.items() if k.endswith("lora_A.weight")).shape[0])
        for key, value in pairs.items():
            val = value.float() if key.endswith("lora_A.weight") else value.float() * (alpha / rank)
            if key in stacked:
                stacked[key] = torch.cat((stacked[key], val), dim=0 if key.endswith("lora_A.weight") else 1)
            else:
                stacked[key] = val
        del pairs
    merged = merge_lora_delta(modules.transformer, stacked, alpha=None, rank=None, scale=1.0)
    del stacked
    free_cuda()
    print(f"[sr_4step] Merged fewstep+control LoRAs into {merged} weights", flush=True)

    conditioners = load_conditioners(
        model_cfg, device=torch.device("cpu"), qwen=False, video_vae=True, audio_vae=False, schedulers=False
    )
    silence, _ = load_silence_latents(str(silence_path), pixel_frames=FRAMES)
    if frames > FRAMES:
        silence = extend_silence(
            load_silence_latents(str(silence_path), pixel_frames=170)[0],
            H3Stage0p5Core.audio_latents(5 * ((frames - 5) // 17) + 2),
        )
    core = H3Stage0p5Core(
        modules.transformer, silence, torch.device(device),
        geometry=None, observations=observation_profile_from_train_config({}), flow_map=False,
    )
    return core, conditioners, torch.device(device)


def render_4step_jobs(
    jobs: list[dict],
    forwards: int = 4,
    seed: int = 0,
    device: str = "cuda:0",
    out_name: str = "sr_distill_4.mp4",
    cfg: VecodeConfig | None = None,
) -> None:
    import torch

    cfg = cfg or load_config()
    _, h3_root, ctrl_lora, silence_path = _ensure_solar_paths(cfg)
    fewstep_str = cfg.get("models", "solar_dmd_lora")
    if not fewstep_str or not Path(fewstep_str).expanduser().is_file():
        raise FileNotFoundError("4-step distilled LoRA not configured. Set `SOLAR_DMD_LORA` / `models.solar_dmd_lora`.")
    fewstep_lora = Path(fewstep_str).expanduser().resolve()

    import conditions as sr_cond
    import render as sr_render
    from solarwm.backends.minimax_h3.inference import _mp4_bytes, decode_h3_latents
    from solarwm.backends.minimax_h3.omni_data import H3OmniStream

    pending = []
    for j in jobs:
        out_dir = Path(j["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_mp4 = Path(j.get("out_mp4") or (out_dir / out_name))
        if out_mp4.is_file() and out_mp4.stat().st_size > 10_000:
            continue
        pending.append((j, out_dir, str(out_mp4)))
    if not pending:
        return

    with tempfile.TemporaryDirectory(prefix="sr4_") as work:
        prepared, need_enc = [], []
        max_f = FRAMES
        for j, out_dir, out_mp4 in pending:
            cid = j["id"]
            has_first = bool(j.get("first") and Path(j["first"]).is_file())
            prompt_txt = sr_cond.assemble(j["free_caption"], inputs="full" if has_first else "structure", condition="scene_graybox")
            struct_24 = f"{work}/{cid}_s24.mp4"
            orig_dur, keep_24, h3_f = prepare_padded_structure_24fps(j["structure"], struct_24, min_frames=124, cfg=cfg)
            max_f = max(max_f, h3_f)
            member = str(out_dir / f"{cid}_sr_member.safetensors")
            it = {
                "job": j, "out_mp4": out_mp4, "out_dir": out_dir, "has_first": has_first,
                "prompt_txt": prompt_txt, "struct_24": struct_24, "orig_dur": orig_dur,
                "keep_24": keep_24, "h3_f": h3_f, "member": member,
            }
            prepared.append(it)
            if not Path(member).is_file():
                need_enc.append(it)

        if need_enc:
            os.environ["OMNI_CPU_OFFLOAD"] = "1"
            enc = sr_render.load_encoder(str(h3_root), device)
            for it in need_enc:
                cid = it["job"]["id"]
                s = sr_render.sample_of(cid, it["prompt_txt"], it["struct_24"], it["job"]["first"] if it["has_first"] else None)
                sr_render.encode_sample(enc, s, it["member"], frames=it["h3_f"])
            del enc
            free_cuda()

        t0 = time.perf_counter()
        core, conds, dev = load_4step_renderer(str(h3_root), str(ctrl_lora), str(fewstep_lora), silence_path, device, max_f)
        print(f"[sr_4step] Loaded in {time.perf_counter() - t0:.1f}s for {len(prepared)} clips", flush=True)
        stream = object.__new__(H3OmniStream)
        stream.root, stream.current_plan_fingerprint, stream.aligned_control = "/", "render", False

        to_dec = []
        for it in prepared:
            cid = it["job"]["id"]
            if not Path(it["member"]).is_file():
                continue
            lat_pt = f"{work}/{cid}_lat4.pt"
            try:
                batch = stream.read({"id": cid, "member": it["member"]})
                with torch.no_grad():
                    lat = core.generate(batch, noise_seed=seed, num_inference_steps=forwards + 1, renoise=True)
                torch.save(lat.detach().cpu(), lat_pt)
                to_dec.append((it, lat_pt))
                del lat, batch
                free_cuda()
            except Exception as e:
                print(f"[sr_4step][ERROR] {cid}: {e}", flush=True)
                traceback.print_exc()
                free_cuda()

        del core
        free_cuda()
        conds.video_vae.to(dev)
        for it, lat_pt in to_dec:
            cid = it["job"]["id"]
            try:
                lat_cpu = torch.load(lat_pt, map_location="cpu", weights_only=False)
                dec = decode_h3_latents(conds.video_vae, lat_cpu.to(dev), device=dev)
                raw = Path(f"{work}/{cid}_raw.mp4")
                raw.write_bytes(_mp4_bytes(dec[:, :, : it["keep_24"]]))
                match_video_to_source(raw, it["orig_dur"], Path(it["job"]["source_video"]), Path(it["out_mp4"]), cfg=cfg)
                del dec, lat_cpu
                free_cuda()
            except Exception as e:
                print(f"[sr_4step][ERROR] decode {cid}: {e}", flush=True)
                traceback.print_exc()
                free_cuda()


def main() -> None:
    ap = argparse.ArgumentParser(description="4-step distilled SolarRenderer backend.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--forwards", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-name", default="sr_distill_4.mp4")
    args = ap.parse_args()
    jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    render_4step_jobs(jobs, forwards=args.forwards, seed=args.seed, device=args.device, out_name=args.out_name)


if __name__ == "__main__":
    main()
