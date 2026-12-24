"""Undistilled 30-step SolarRenderer (MiniMax-H3 Ref2VA + Stage-2 control_lora, NO 4-step DMD LoRA).

Use when finer-grained 3D structural, geometric, or camera-trajectory control (or exact paper
benchmark reproduction with continuous `--structure-until u in [0.0, 1.0]`) is required.
Preserves all verified VRAM & multi-GPU optimizations:
  - Per-layer Qwen3-VL streaming offload & >50 layer / lm_head trimming
  - Isolated Stage-A encoding subprocess
  - Multi-GPU Sequence Parallelism (SP 2/4/8) with 2-wave loading + per-host RAM lock
  - Stage-C bound-method closure release before VAE decode
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from vecode.config import VecodeConfig, load_config
from vecode.media import match_video_to_source, probe_video

FPS = 24.0
FRAMES = 158
RANK = ALPHA = 384


def _ensure_solar_paths(cfg: VecodeConfig, sr_root_override: str = "") -> tuple[Path, Path, Path, Path]:
    sr_root_str = sr_root_override or cfg.get("models", "solar_root")
    h3_root_str = cfg.get("models", "minimax_h3_dir")
    ctrl_str = cfg.get("models", "solar_control_lora")
    if not sr_root_str or not Path(sr_root_str).expanduser().is_dir():
        raise FileNotFoundError("SolarRenderer checkout not configured. Set `SOLAR_ROOT` / `models.solar_root`.")
    if not h3_root_str or not Path(h3_root_str).expanduser().is_dir():
        raise FileNotFoundError("MiniMax-H3 checkpoint not configured. Set `MINIMAX_H3_DIR` / `models.minimax_h3_dir`.")
    if not ctrl_str or not Path(ctrl_str).expanduser().is_file():
        raise FileNotFoundError("SolarRenderer control LoRA not configured. Set `SOLAR_CONTROL_LORA` / `models.solar_control_lora`.")

    sr_root = Path(sr_root_str).expanduser().resolve()
    for p in (sr_root / "src", sr_root / "tools", sr_root / "scripts", sr_root / "skills" / "solarrenderer-caption"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    silence = sr_root / "assets" / "h3_silence_153_158_170.safetensors"
    return sr_root, Path(h3_root_str).expanduser().resolve(), Path(ctrl_str).expanduser().resolve(), silence


def prepare_padded_structure_24fps(
    src_mp4: str,
    dst_mp4: str,
    min_frames: int = 124,
    cfg: VecodeConfig | None = None,
) -> tuple[float, int, int]:
    """Resample structure video to 24fps and pad to exact 17*n + 5 grid >= 124."""
    cfg = cfg or load_config()
    ffmpeg = cfg.resolve_ffmpeg()
    info = probe_video(src_mp4, cfg)
    dur = info["duration"]
    keep_24 = max(16, int(round(dur * FPS)))
    target_n = max(min_frames, keep_24)
    n_blocks = max(7, -(-(target_n - 5) // 17))
    h3_frames = 17 * n_blocks + 5
    pad_sec = max(0.0, (h3_frames + 4 - keep_24) / FPS)
    vf = "fps=24" + (f",tpad=stop_mode=clone:stop_duration={pad_sec:.3f}" if pad_sec > 0 else "")
    subprocess.run([
        ffmpeg, "-loglevel", "error", "-y", "-i", src_mp4,
        "-vf", vf, "-frames:v", str(h3_frames),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-an", dst_mp4,
    ], check=True)
    return dur, keep_24, h3_frames


def free_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _model_load_lock(label: str):
    """Serialize heavy CPU->GPU checkpoint reads across multi-GPU workers on the same host."""
    @contextlib.contextmanager
    def _cm():
        lock_path = os.environ.get("SR_MODEL_LOAD_LOCK", "/tmp/sr_model_load.lock")
        t_w = time.perf_counter()
        with open(lock_path, "a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            waited = time.perf_counter() - t_w
            if waited >= 2.0:
                print(f"[sr_undistilled] Acquired {label} load lock after {waited:.1f}s", flush=True)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)
    return _cm()


def load_control_only_renderer(
    h3: str,
    control: str,
    silence_path: Path,
    device: str,
    frames: int,
    use_group_offload: bool = False,
    load_vae: bool = True,
):
    """Load MiniMax-H3 Ref2VA transformer with ONLY solarrenderer_control_lora merged in."""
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

    with safe_open(control, framework="pt") as handle:
        meta = handle.metadata() or {}
    pairs = load_file(control)
    alpha = float(meta.get("alpha", ALPHA))
    rank = int(next(v for k, v in pairs.items() if k.endswith("lora_A.weight")).shape[0])
    stacked = {}
    for key, value in pairs.items():
        val = value.float() if key.endswith("lora_A.weight") else value.float() * (alpha / rank)
        stacked[key] = val
    merged = merge_lora_delta(modules.transformer, stacked, alpha=None, rank=None, scale=1.0)
    del pairs, stacked
    free_cuda()
    print(f"[sr_undistilled] Merged ONLY control_lora (rank={rank}, alpha={alpha}) into {merged} weights", flush=True)

    conditioners = load_conditioners(
        model_cfg, device=torch.device("cpu"), qwen=False, video_vae=load_vae, audio_vae=False, schedulers=False
    ) if load_vae else None
    silence, _ = load_silence_latents(str(silence_path), pixel_frames=FRAMES)
    if frames > FRAMES:
        silence = extend_silence(
            load_silence_latents(str(silence_path), pixel_frames=170)[0],
            H3Stage0p5Core.audio_latents(5 * ((frames - 5) // 17) + 2),
        )
    core = H3Stage0p5Core(
        modules.transformer,
        silence,
        torch.device(device),
        geometry=None,
        observations=observation_profile_from_train_config({}),
        flow_map=False,
    )
    if use_group_offload and os.environ.get("SR_DISABLE_GROUP_OFFLOAD", "0") != "1":
        from diffusers.hooks import apply_group_offloading

        modules.transformer.to("cpu")
        free_cuda()
        apply_group_offloading(
            modules.transformer,
            onload_device=torch.device(device),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=8,
            use_stream=False,
        )
        free_cuda()
        print(f"[sr_undistilled] Enabled block-level group_offloading for frames={frames}", flush=True)
    return core, conditioners, torch.device(device)


def render_batch(
    jobs: list[dict],
    steps: int = 30,
    untils: list[float] | None = None,
    condition: str = "scene_graybox",
    seed: int = 0,
    device: str = "cuda:0",
    h3: str = "",
    control: str = "",
    solar_root: str = "",
    sp_size: int = 1,
    encode_only: bool = False,
    cfg: VecodeConfig | None = None,
) -> None:
    """jobs: [{id, source_video, structure, first, free_caption, out_dir}]"""
    import datetime
    import torch
    import torch.distributed as dist

    cfg = cfg or load_config()
    _, h3_default, ctrl_default, silence_path = _ensure_solar_paths(cfg, sr_root_override=solar_root)
    h3_path = h3 or str(h3_default)
    ctrl_path = control or str(ctrl_default)
    untils = untils or [1.0]

    import conditions as sr_cond
    import render as sr_render
    from solarwm.backends.minimax_h3.distributed import init_sequence_parallel
    from solarwm.backends.minimax_h3.inference import _mp4_bytes, decode_h3_latents
    from solarwm.backends.minimax_h3.omni_data import H3OmniStream

    sp_size = max(1, int(sp_size))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_dist = sp_size > 1 and world_size >= sp_size
    if use_dist:
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(
                backend="nccl",
                timeout=datetime.timedelta(minutes=60),
                device_id=torch.device(f"cuda:{local_rank}"),
            )
        init_sequence_parallel(sp_size)
        device = f"cuda:{local_rank}"
    is_main = rank == 0

    def _barrier():
        if use_dist and dist.is_initialized():
            dist.barrier(device_ids=[local_rank])

    pending_jobs = []
    for j in jobs:
        out_dir = Path(j["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        missing_untils = []
        for u in untils:
            tag = f"sr_ctrl_{steps}" if u >= 0.999 else f"sr_ctrl_{steps}_rel{int(round(u * 100)):02d}"
            out_mp4 = out_dir / f"{tag}.mp4"
            if not out_mp4.is_file():
                missing_untils.append((u, tag, str(out_mp4)))
        if missing_untils:
            pending_jobs.append((j, out_dir, missing_untils))
        else:
            print(f"[sr_undistilled] skip done: {j['id']}", flush=True)

    if not pending_jobs:
        print("[sr_undistilled] All jobs already rendered.", flush=True)
        return

    work_path = (Path(pending_jobs[0][1]) / "_sp_work") if use_dist else Path(tempfile.mkdtemp(prefix="sr_undist_batch_"))
    if is_main:
        work_path.mkdir(parents=True, exist_ok=True)
    _barrier()
    work = str(work_path)
    try:
        prepared = []
        need_encode = []
        max_h3_frames = FRAMES
        for j, out_dir, missing_untils in pending_jobs:
            cid = j["id"]
            try:
                has_first = bool(j.get("first") and Path(j["first"]).is_file())
                refs = [str(Path(r).resolve()) for r in (j.get("refs") or []) if r and Path(r).is_file()]
                prompt_txt = sr_cond.assemble(
                    j["free_caption"],
                    inputs="full" if has_first else "structure",
                    condition=condition,
                    refs=refs or None,
                )
                struct_24 = f"{work}/{cid}_structure_24fps.mp4"
                meta_f = Path(f"{work}/{cid}_prep.json")
                if is_main:
                    (out_dir / f"{cid}_sr_prompt.txt").write_text(prompt_txt, encoding="utf-8")
                    orig_dur, keep_24, h3_frames = prepare_padded_structure_24fps(j["structure"], struct_24, min_frames=124, cfg=cfg)
                    meta_f.write_text(json.dumps({"orig_dur": orig_dur, "keep_24": keep_24, "h3_frames": h3_frames}))
                _barrier()
                prep_m = json.loads(meta_f.read_text(encoding="utf-8"))
                orig_dur, keep_24, h3_frames = prep_m["orig_dur"], prep_m["keep_24"], prep_m["h3_frames"]
                max_h3_frames = max(max_h3_frames, h3_frames)
                member = str(out_dir / f"{cid}_sr_member.safetensors")
                item = {
                    "job": j, "out_dir": out_dir, "missing_untils": missing_untils,
                    "has_first": has_first, "refs": refs, "prompt_txt": prompt_txt,
                    "struct_24": struct_24, "orig_dur": orig_dur, "keep_24": keep_24,
                    "h3_frames": h3_frames, "member": member,
                }
                prepared.append(item)
                if not Path(member).is_file():
                    need_encode.append(item)
            except Exception as e:
                if is_main:
                    print(f"[sr_undistilled][ERROR] prep failed for {cid}: {e}", flush=True)
                    traceback.print_exc()

        # ----- Stage A: Load Qwen3-VL encoder ONCE on rank 0 -----
        if need_encode and is_main:
            os.environ["OMNI_CPU_OFFLOAD"] = "1"
            if max_h3_frames > 300:
                os.environ.setdefault("OMNI_MAX_SECONDS", str(int(max_h3_frames / FPS) + 10))
            t0 = time.perf_counter()
            with _model_load_lock("encoder"):
                encoder = sr_render.load_encoder(h3_path, device)
            _te = getattr(encoder[1][0], "text_encoder", None)
            if _te is not None and hasattr(_te, "model") and hasattr(_te.model, "language_model"):
                _lm = _te.model.language_model
                if len(getattr(_lm, "layers", ())) > 51:
                    del _lm.layers[51:]
                if hasattr(_te, "lm_head"):
                    _te.lm_head = torch.nn.Identity()
                max_n_refs = max((len(it.get("refs") or []) for it in need_encode), default=0)
                if max_h3_frames >= 180 or max_n_refs >= 2:
                    from accelerate.hooks import remove_hook_from_module

                    remove_hook_from_module(_te, recurse=False)
                    _te.to("cpu")
                    if hasattr(_te.model, "visual"):
                        _te.model.visual.to(device)
                    for _sub in ("embed_tokens", "norm", "rotary_emb"):
                        if hasattr(_lm, _sub):
                            getattr(_lm, _sub).to(device)
                    _dev = torch.device(device)

                    def _pre_onload(m, inp, _d=_dev):
                        m.to(_d)

                    def _post_offload(m, inp, out):
                        m.to("cpu")

                    for _layer in _lm.layers:
                        _layer.register_forward_pre_hook(_pre_onload)
                        _layer.register_forward_hook(_post_offload)
                    print(f"[sr_undistilled] Enabled per-layer Qwen3-VL streaming offload for {max_h3_frames}f (max_refs={max_n_refs})", flush=True)
                del _lm
                free_cuda()
            del _te
            for item in need_encode:
                cid = item["job"]["id"]
                t_c = time.perf_counter()
                try:
                    sample = sr_render.sample_of(
                        cid, item["prompt_txt"], item["struct_24"],
                        item["job"]["first"] if item["has_first"] else None,
                    )
                    for rp in item["refs"]:
                        sample["observations"].append({"media": rp, "frames": None})
                    sr_render.encode_sample(encoder, sample, item["member"], frames=item["h3_frames"])
                    print(f"[sr_undistilled] Encoded {cid} ({item['h3_frames']}f, refs={len(item['refs'])}) in {time.perf_counter() - t_c:.1f}s -> {item['member']}", flush=True)
                except Exception as e:
                    print(f"[sr_undistilled][ERROR] encode failed for {cid}: {e}", flush=True)
                    traceback.print_exc()
            del encoder
            free_cuda()
            print(f"[sr_undistilled] Stage A done ({len(need_encode)} encoded) in {time.perf_counter() - t0:.1f}s; freed encoder.", flush=True)
        _barrier()
        if encode_only:
            return

        ready_to_sample = [it for it in prepared if Path(it["member"]).is_file()]
        if not ready_to_sample:
            print("[sr_undistilled] No encoded members ready to sample.", flush=True)
            return

        # ----- Stage B: Load transformer + control_lora ONCE -----
        t1 = time.perf_counter()
        actual_max_frames = max((int(it["h3_frames"]) for it in ready_to_sample), default=124)
        has_any_refs = any(bool(it.get("refs")) for it in ready_to_sample)
        use_go = ((actual_max_frames >= 150) or (has_any_refs and actual_max_frames >= 120)) and (sp_size < 2)
        if use_dist:
            for wave in (0, 1):
                if rank % 2 == wave:
                    core, conditioners, dev_obj = load_control_only_renderer(
                        h3_path, ctrl_path, silence_path, device, frames=max_h3_frames, use_group_offload=use_go, load_vae=is_main
                    )
                    gc.collect()
                _barrier()
        else:
            with _model_load_lock("renderer"):
                core, conditioners, dev_obj = load_control_only_renderer(
                    h3_path, ctrl_path, silence_path, device, frames=max_h3_frames, use_group_offload=use_go, load_vae=is_main
                )
                gc.collect()
        if is_main:
            print(f"[sr_undistilled] Loaded control-only renderer (sp_size={sp_size}, group_offload={use_go}) in {time.perf_counter() - t1:.1f}s", flush=True)

        orig_forward = core._forward
        step_state = {"cid": "", "i": 0, "total": steps}

        def timed_forward(*f_args, **f_kwargs):
            step_state["i"] += 1
            t_step = time.perf_counter()
            out = orig_forward(*f_args, **f_kwargs)
            dt = time.perf_counter() - t_step
            if is_main and step_state["i"] in (1, 5, 10, 15, 20, 25, step_state["total"]):
                print(f"[sr_undistilled]   [{step_state['cid']}] step {step_state['i']}/{step_state['total']} ({dt:.1f}s)", flush=True)
            return out

        core._forward = timed_forward

        stream = object.__new__(H3OmniStream)
        stream.root, stream.current_plan_fingerprint, stream.aligned_control = "/", "render", False

        to_decode = []
        for item in ready_to_sample:
            cid = item["job"]["id"]
            try:
                batch = stream.read({"id": cid, "member": item["member"]})
                for u, tag, out_mp4 in item["missing_untils"]:
                    lat_pt = item["out_dir"] / f"{cid}_{tag}_latents.pt"
                    if lat_pt.is_file():
                        to_decode.append((item, u, tag, out_mp4, 0.0, str(lat_pt)))
                        continue
                    step_state["cid"] = cid
                    step_state["i"] = 0
                    t_s = time.perf_counter()
                    with torch.no_grad():
                        latents = core.generate(
                            batch, noise_seed=seed, num_inference_steps=steps + 1, renoise=False, structure_until=u,
                        )
                    took = time.perf_counter() - t_s
                    if is_main:
                        torch.save(latents.detach().cpu(), lat_pt)
                        print(f"[sr_undistilled] Sampled {cid}/{tag} (steps={steps}, until={u}, sp={sp_size}) in {took:.1f}s", flush=True)
                        to_decode.append((item, u, tag, out_mp4, took, str(lat_pt)))
                    del latents
                    free_cuda()
                del batch
                free_cuda()
            except Exception as e:
                print(f"[sr_undistilled][ERROR] sampling failed for {cid}: {e}", flush=True)
                traceback.print_exc()
                free_cuda()

        # ----- Stage C: Free transformer (break bound-method closure cycle first!), decode on rank 0 -----
        _barrier()
        core._forward = orig_forward
        del orig_forward, timed_forward, core
        free_cuda()
        if is_main and conditioners is not None:
            conditioners.video_vae.to(dev_obj)
        for item, u, tag, out_mp4, took, lat_pt in to_decode:
            cid = item["job"]["id"]
            try:
                lat_cpu = torch.load(lat_pt, map_location="cpu", weights_only=False)
                decoded = decode_h3_latents(conditioners.video_vae, lat_cpu.to(dev_obj), device=dev_obj)
                raw_mp4 = Path(f"{work}/{cid}_{tag}_24fps.mp4")
                raw_mp4.write_bytes(_mp4_bytes(decoded[:, :, : item["keep_24"]]))
                match_video_to_source(raw_mp4, item["orig_dur"], Path(item["job"]["source_video"]), Path(out_mp4), cfg=cfg)
                print(f"[sr_undistilled] Decoded {cid}/{tag} -> {out_mp4}", flush=True)
                sum_p = item["out_dir"] / "sr_undistilled_summary.json"
                meta = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {}
                meta[tag] = {"out_mp4": out_mp4, "steps": steps, "structure_until": u, "sample_sec": round(took, 2)}
                sum_p.write_text(json.dumps(meta, indent=2))
                Path(lat_pt).unlink(missing_ok=True)
                del decoded, lat_cpu
                free_cuda()
            except Exception as e:
                print(f"[sr_undistilled][ERROR] decode failed for {cid}/{tag}: {e}", flush=True)
                traceback.print_exc()
                free_cuda()

        del conditioners
        free_cuda()
        _barrier()
        if use_dist and dist.is_initialized():
            dist.destroy_process_group()
    finally:
        if is_main:
            shutil.rmtree(work, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Undistilled 30-step SolarRenderer backend.")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--id", default="")
    ap.add_argument("--source-video", default="")
    ap.add_argument("--structure", default="")
    ap.add_argument("--first", default="")
    ap.add_argument("--refs", nargs="*", default=[])
    ap.add_argument("--sp-size", type=int, default=1)
    ap.add_argument("--encode-only", action="store_true")
    ap.add_argument("--free-caption-json", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--structure-untils", default="1.0")
    ap.add_argument("--condition", default="scene_graybox")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--h3", default="")
    ap.add_argument("--control", default="")
    ap.add_argument("--solar-root", default="")
    args = ap.parse_args()

    untils = [float(x.strip()) for x in args.structure_untils.split(",") if x.strip()]
    if args.manifest:
        jobs = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    else:
        free_cap = json.loads(Path(args.free_caption_json).read_text(encoding="utf-8"))
        if isinstance(free_cap, dict) and "free_caption" in free_cap:
            free_cap = free_cap["free_caption"]
        jobs = [{
            "id": args.id, "source_video": args.source_video, "structure": args.structure,
            "first": args.first, "refs": args.refs, "free_caption": free_cap, "out_dir": args.out_dir,
        }]
    render_batch(
        jobs, steps=args.steps, untils=untils, condition=args.condition,
        seed=args.seed, device=args.device, h3=args.h3, control=args.control,
        solar_root=args.solar_root, sp_size=args.sp_size, encode_only=args.encode_only,
    )


if __name__ == "__main__":
    main()
