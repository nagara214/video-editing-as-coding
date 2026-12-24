"""Unified callable video-rendering backend tool for the Phase 2 Code Agent.

Default backend: `h3` (native local MiniMax-H3 Ref2VA, 30 steps, TP 2/4/8 or 1-GPU streaming).
Also supports:
  - Local: `solar` (undistilled 30-step SolarRenderer with continuous `--structure-until u`), `solar-4step`
  - Cloud APIs (late 2026): `h3-api`, `seedance-api` (Seedance 2.5), `kling-api` (Kling 4.0/4.5 Omni),
    `wan-r2v-api` (Wan 2.7 R2V), `wan-vace-api` (Wan 2.2 VACE Depth), `runway-api` (Gen-4.5 / Veo 3.1), `custom-cmd`

Enforces strict per-case render budget (default K_max=2), archives every attempt (`render_1.mp4`,
`render_2.mp4`, ...), optionally preserves/enables audio (`--keep-audio` / `--native-audio`), logs
telemetry, and produces the `Src vs. Out` comparison contact sheet for visual verification.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from vecode.config import VecodeConfig, load_config
from vecode.media import make_compare_sheet, mux_source_audio, probe_video
from vecode.renderers.api_renderers import render_via_api

VIDEO_BACKENDS = (
    "h3",
    "solar",
    "solar-4step",
    "h3-api",
    "happywan-api",
    "magi2-api",
    "seedance-api",
    "kling-api",
    "wan-r2v-api",
    "wan-vace-api",
    "runway-api",
    "export-pack",
    "custom-cmd",
)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_local_h3(
    *,
    case_id: str,
    call_idx: int,
    src_mp4: Path,
    struct_mp4: Path,
    first_png: Path,
    ref_paths: list[str],
    cap_tmp: Path,
    out_mp4: Path,
    u: float,
    steps: int,
    seed: int,
    sp_size: int,
    device: str,
    include_source_ref: bool,
    render_log: Path,
    cfg: VecodeConfig,
    gpu: str | None = None,
) -> None:
    py_bin = Path(cfg.resolve_python("sr"))
    env = dict(os.environ)
    if gpu is not None and gpu != "":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(k, None)

    script_args = [
        "--id", f"{case_id}_r{call_idx}",
        "--source-video", str(src_mp4),
        "--structure", str(struct_mp4),
        "--first", str(first_png),
        "--free-caption-json", str(cap_tmp),
        "--out-h3", str(out_mp4),
        "--steps", str(steps),
        "--seed", str(seed),
        "--device", device,
    ]
    if u <= 0.001:
        script_args.append("--no-structure")
    if include_source_ref:
        script_args.append("--include-source-ref")
    if ref_paths:
        script_args += ["--refs"] + ref_paths

    if sp_size > 1:
        torchrun_bin = py_bin.parent / "torchrun"
        torchrun = str(torchrun_bin) if torchrun_bin.is_file() else (shutil.which("torchrun") or "torchrun")
        cmd = [
            torchrun, "--standalone",
            "--nproc_per_node", str(sp_size),
            "--master_port", str(_free_port()),
            "-m", "vecode.renderers.local_h3",
        ] + script_args
    else:
        cmd = [str(py_bin), "-u", "-m", "vecode.renderers.local_h3"] + script_args

    with open(render_log, "w", encoding="utf-8") as lf:
        proc = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
    if proc.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 10_000:
        tail = render_log.read_text(errors="replace")[-1200:]
        raise RuntimeError(f"local_h3 failed (rc={proc.returncode}):\n{tail}")


def _run_local_solar(
    *,
    case_id: str,
    call_idx: int,
    src_mp4: Path,
    struct_mp4: Path,
    first_png: Path,
    ref_paths: list[str],
    cap_tmp: Path,
    tmp_out: Path,
    out_mp4: Path,
    u: float,
    steps: int,
    seed: int,
    sp_size: int,
    device: str,
    render_log: Path,
    cfg: VecodeConfig,
    gpu: str | None = None,
) -> None:
    py_bin = Path(cfg.resolve_python("sr"))
    env = dict(os.environ)
    if gpu is not None and gpu != "":
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(k, None)

    effective_struct = struct_mp4 if struct_mp4.is_file() else src_mp4
    common_args = [
        "--id", f"{case_id}_r{call_idx}",
        "--source-video", str(src_mp4),
        "--structure", str(effective_struct),
        "--first", str(first_png),
        "--free-caption-json", str(cap_tmp),
        "--out-dir", str(tmp_out),
        "--steps", str(steps),
        "--structure-untils", f"{u:.4f}",
        "--seed", str(seed),
        "--device", device,
    ]
    if ref_paths:
        common_args += ["--refs"] + ref_paths

    enc_cmd = [str(py_bin), "-u", "-m", "vecode.renderers.local_solar", "--sp-size", "1", "--encode-only"] + common_args
    if sp_size > 1:
        torchrun_bin = py_bin.parent / "torchrun"
        torchrun = str(torchrun_bin) if torchrun_bin.is_file() else (shutil.which("torchrun") or "torchrun")
        cmd = [
            torchrun, "--standalone",
            "--nproc_per_node", str(sp_size),
            "--master_port", str(_free_port()),
            "-m", "vecode.renderers.local_solar", "--sp-size", str(sp_size),
        ] + common_args
    else:
        cmd = [str(py_bin), "-u", "-m", "vecode.renderers.local_solar", "--sp-size", "1"] + common_args

    with open(render_log, "w", encoding="utf-8") as lf:
        p_enc = subprocess.run(enc_cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
        proc = p_enc if p_enc.returncode != 0 else subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)

    tag = f"sr_ctrl_{steps}" if u >= 0.999 else f"sr_ctrl_{steps}_rel{int(round(u * 100)):02d}"
    prod_mp4 = tmp_out / f"{tag}.mp4"
    if proc.returncode != 0 or not prod_mp4.is_file() or prod_mp4.stat().st_size < 10_000:
        tail = render_log.read_text(errors="replace")[-1200:]
        raise RuntimeError(f"local_solar failed (rc={proc.returncode}):\n{tail}")
    shutil.move(str(prod_mp4), str(out_mp4))


def invoke_render_video(
    *,
    work_dir: Path,
    case_id: str,
    source_video: Path,
    structure: Path,
    first_frame: Path,
    caption_json: Path,
    backend: str = "h3",
    refs: list[Path] | None = None,
    depth_video: Path | None = None,
    structure_until: float = 1.0,
    steps: int = 30,
    seed: int = 0,
    max_renders: int = 2,
    sp_size: int = 1,
    device: str = "cuda:0",
    gpu: str | None = None,
    reason: str = "",
    include_source_ref: bool = False,
    keep_audio: bool = False,
    native_audio: bool = False,
    custom_cmd: str = "",
    cfg: VecodeConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or load_config()
    if backend == "auto":
        from vecode.preflight import resolve_runtime_plan

        backend = resolve_runtime_plan(renderer="auto", has_existing_blend=True, cfg=cfg).renderer
    work_dir = work_dir.resolve()
    renders_dir = work_dir / "renders"
    renders_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / ".render_video_calls.json"
    calls = json.loads(log_path.read_text(encoding="utf-8")) if log_path.is_file() else []

    if len(calls) >= max_renders:
        return {
            "ok": False,
            "budget_exhausted": True,
            "error": f"render budget exhausted ({len(calls)}/{max_renders} calls used)",
            "hint": "Do NOT call render_video again. Choose your best existing render in renders/ and finalize edit_result.json.",
            "existing_renders": [{"call": c["call"], "mp4": c["mp4_path"], "sheet": c["sheet_path"]} for c in calls],
        }

    u = max(0.0, min(1.0, float(structure_until)))
    cap_raw = json.loads(caption_json.read_text(encoding="utf-8"))
    free_cap = cap_raw["free_caption"] if isinstance(cap_raw, dict) and "free_caption" in cap_raw else cap_raw
    if not isinstance(free_cap, dict) or "summary" not in free_cap or "detailed_description" not in free_cap:
        return {"ok": False, "error": "caption-json must contain summary and detailed_description"}

    refs = refs or []
    for rp in refs:
        if not rp.is_file():
            return {"ok": False, "error": f"Missing ref image: {rp}"}
    if not source_video.is_file() or not first_frame.is_file() or (u > 0.001 and not structure.is_file()):
        return {
            "ok": False,
            "error": f"Missing input file: src={source_video.is_file()} struct={structure.is_file()} first={first_frame.is_file()}",
        }

    # Auto-locate edited_depth.mp4 if wan-vace-api is selected
    if backend == "wan-vace-api" and depth_video is None and (work_dir / "edited_depth.mp4").is_file():
        depth_video = work_dir / "edited_depth.mp4"

    if backend == "export-pack":
        from vecode.export_pack import build_export_pack

        res = build_export_pack(work_dir)
        res["backend"] = "export-pack"
        res["next_step"] = (
            f"Exported Web-UI handoff pack to {res['export_pack_dir']}. "
            "Upload edited_whitemodel.mp4 + first_frame.png + prompt_ready.txt to Hailuo H3 / Seedance 2.5 / Kling 4 / HappyWan, "
            "or set a video API key and run `vecode render-last`."
        )
        return res

    call_idx = len(calls) + 1
    out_mp4 = renders_dir / f"render_{call_idx}.mp4"
    out_sheet = renders_dir / f"render_{call_idx}_sheet.png"
    out_meta = renders_dir / f"render_{call_idx}_meta.json"
    render_log = renders_dir / f"render_{call_idx}.log"

    tmp_out = Path(tempfile.mkdtemp(prefix=f"r{call_idx}_", dir=str(renders_dir)))
    cap_tmp = tmp_out / "caption.json"
    cap_tmp.write_text(json.dumps(free_cap, indent=2, ensure_ascii=False), encoding="utf-8")

    t0 = time.perf_counter()
    extra_meta: dict[str, Any] = {}
    try:
        if backend == "h3":
            _run_local_h3(
                case_id=case_id, call_idx=call_idx, src_mp4=source_video, struct_mp4=structure,
                first_png=first_frame, ref_paths=[str(r) for r in refs], cap_tmp=cap_tmp,
                out_mp4=out_mp4, u=u, steps=steps, seed=seed, sp_size=sp_size, device=device,
                include_source_ref=include_source_ref, render_log=render_log, cfg=cfg, gpu=gpu,
            )
            backend_tag = "h3_ref2va" if u > 0.001 else "h3_i2v"
        elif backend == "solar":
            _run_local_solar(
                case_id=case_id, call_idx=call_idx, src_mp4=source_video, struct_mp4=structure,
                first_png=first_frame, ref_paths=[str(r) for r in refs], cap_tmp=cap_tmp,
                tmp_out=tmp_out, out_mp4=out_mp4, u=u, steps=steps, seed=seed, sp_size=sp_size,
                device=device, render_log=render_log, cfg=cfg, gpu=gpu,
            )
            backend_tag = "sr_ctrl" if u > 0.001 else "h3_i2v_rel00"
        elif backend == "solar-4step":
            job = {
                "id": f"{case_id}_r{call_idx}", "source_video": str(source_video),
                "structure": str(structure if structure.is_file() else source_video),
                "first": str(first_frame),
                "free_caption": free_cap, "out_dir": str(tmp_out), "out_mp4": str(out_mp4),
            }
            sr_py = cfg.resolve_python("sr")
            if Path(sr_py).resolve() != Path(sys.executable).resolve() or gpu:
                m_path = tmp_out / "job_4step.json"
                m_path.write_text(json.dumps([job], indent=2, ensure_ascii=False), encoding="utf-8")
                env4 = dict(os.environ)
                if gpu:
                    env4["CUDA_VISIBLE_DEVICES"] = str(gpu)
                env4["PYTHONNOUSERSITE"] = "1"
                env4["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
                with open(render_log, "w", encoding="utf-8") as lf:
                    p4 = subprocess.run(
                        [sr_py, "-u", "-m", "vecode.renderers.local_solar_4step",
                         "--manifest", str(m_path), "--seed", str(seed), "--device", device],
                        env=env4, stdout=lf, stderr=subprocess.STDOUT, check=False,
                    )
                if p4.returncode != 0 or not out_mp4.is_file() or out_mp4.stat().st_size < 10_000:
                    tail = render_log.read_text(errors="replace")[-1200:]
                    raise RuntimeError(f"local_solar_4step failed (rc={p4.returncode}):\n{tail}")
            else:
                from vecode.renderers.local_solar_4step import render_4step_jobs

                render_4step_jobs([job], seed=seed, device=device, cfg=cfg)
            backend_tag = "sr_distill_4"
        else:
            extra_meta = render_via_api(
                backend=backend, source_video=source_video, structure_video=structure,
                first_frame=first_frame, free_caption=free_cap, out_mp4=out_mp4,
                refs=refs, depth_video=depth_video, structure_until=u, steps=steps, seed=seed,
                native_audio=native_audio, custom_cmd=custom_cmd, cfg=cfg,
            )
            backend_tag = backend
    except Exception as e:
        return {"ok": False, "error": str(e), "elapsed_sec": round(time.perf_counter() - t0, 2)}
    finally:
        shutil.rmtree(tmp_out, ignore_errors=True)

    # Optional: mux original audio back onto silent video renders
    # (fall back to run_meta.json's unstripped source_video when source_720p.mp4 has no audio track)
    muxed_audio = False
    if keep_audio and not extra_meta.get("native_audio", False):
        try:
            audio_src = source_video
            if not probe_video(audio_src, cfg).get("has_audio"):
                meta_p = work_dir / "run_meta.json"
                if meta_p.is_file():
                    orig_raw = (json.loads(meta_p.read_text(encoding="utf-8")) or {}).get("source_video")
                    if orig_raw and Path(orig_raw).is_file():
                        audio_src = Path(orig_raw)
            muxed_audio = mux_source_audio(out_mp4, audio_src, cfg=cfg)
        except Exception as e:
            extra_meta["keep_audio_warn"] = str(e)

    elapsed = round(time.perf_counter() - t0, 2)
    sheet_ok = True
    try:
        make_compare_sheet(source_video, out_mp4, out_sheet, n_cols=5, tile_w=512, cfg=cfg)
    except Exception as e:
        sheet_ok = False
        extra_meta["sheet_warn"] = str(e)

    info = probe_video(out_mp4, cfg)
    rec: dict[str, Any] = {
        "call": call_idx,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": backend_tag,
        "renderer": backend,
        "structure_until": u,
        "steps": steps,
        "seed": seed,
        "structure_path": str(structure),
        "first_path": str(first_frame),
        "refs": [str(r) for r in refs],
        "sp_size": sp_size,
        "keep_audio": muxed_audio,
        "native_audio": bool(extra_meta.get("native_audio", False)),
        "reason": reason,
        "elapsed_sec": elapsed,
        "mp4_path": str(out_mp4),
        "sheet_path": str(out_sheet) if sheet_ok else "",
        "log_path": str(render_log),
        "video_info": info,
        "provider_meta": extra_meta,
    }
    calls.append(rec)
    log_path.write_text(json.dumps(calls, indent=2, ensure_ascii=False), encoding="utf-8")
    out_meta.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    remaining = max_renders - len(calls)
    resp = dict(rec)
    resp["ok"] = True
    resp["remaining_renders"] = remaining
    resp["next_step"] = (
        f"Inspect {out_sheet} carefully! If the edit succeeded cleanly, STOP and finalize edit_result.json pointing final_video_path to {out_mp4}. "
        + (
            f"Only if there is a clear failure (missed edit, wrong angle/count/object, severe blur, or blocked non-rigid VFX), "
            f"revise your 3D scene / first frame / parameters and call render_video once more ({remaining} left)."
            if remaining > 0
            else "No renders remaining; choose the best render and finalize edit_result.json."
        )
    )
    return resp


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Callable neural video renderer tool with budget cap and Src vs Out verification sheet.")
    ap.add_argument("--backend", default=cfg.get("defaults", "renderer", "h3"), choices=("auto",) + VIDEO_BACKENDS)
    ap.add_argument("--work-dir", default=".")
    ap.add_argument("--case-id", default="case")
    ap.add_argument("--source-video", required=True)
    ap.add_argument("--structure", default="edited_whitemodel.mp4")
    ap.add_argument("--depth", default="", help="Optional Blender 3D Z-depth video (for wan-vace-api)")
    ap.add_argument("--first", default="")
    ap.add_argument("--refs", nargs="*", default=[])
    ap.add_argument("--sp-size", type=int, default=int(cfg.get("defaults", "sp_size", 1)))
    ap.add_argument("--caption-json", required=True)
    ap.add_argument("--structure-until", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=int(cfg.get("defaults", "render_steps", 30)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-renders", type=int, default=int(cfg.get("defaults", "max_renders", 2)))
    ap.add_argument("--reason", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--include-source-ref", action="store_true")
    ap.add_argument("--keep-audio", action="store_true", default=bool(cfg.get("defaults", "keep_audio", False)))
    ap.add_argument("--native-audio", action="store_true", default=bool(cfg.get("defaults", "native_audio", False)))
    ap.add_argument("--render-cmd", default="", help="Shell template for --backend custom-cmd")
    args = ap.parse_args(argv)

    work_dir = Path(args.work_dir).resolve()

    def _res(p: str) -> Path:
        return Path(p) if Path(p).is_absolute() else (work_dir / p).resolve()

    first_p = _res(args.first) if args.first else (
        work_dir / "edited_first.png" if (work_dir / "edited_first.png").is_file() else work_dir / "orig_first.png"
    )
    resp = invoke_render_video(
        work_dir=work_dir,
        case_id=args.case_id,
        source_video=Path(args.source_video).resolve(),
        structure=_res(args.structure),
        first_frame=first_p,
        caption_json=_res(args.caption_json),
        backend=args.backend,
        refs=[_res(r) for r in (args.refs or [])],
        depth_video=_res(args.depth) if args.depth else None,
        structure_until=args.structure_until,
        steps=args.steps,
        seed=args.seed,
        max_renders=args.max_renders,
        sp_size=args.sp_size,
        device=args.device,
        reason=args.reason,
        include_source_ref=args.include_source_ref,
        keep_audio=args.keep_audio,
        native_audio=args.native_audio,
        custom_cmd=args.render_cmd,
        cfg=cfg,
    )
    print(json.dumps(resp, indent=2, ensure_ascii=False), flush=True)
    if not resp.get("ok"):
        sys.exit(2 if resp.get("budget_exhausted") else 1)


if __name__ == "__main__":
    main()
