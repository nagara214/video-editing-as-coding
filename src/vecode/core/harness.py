"""Core Phase 2 Closed-Loop Edit-Render-Verify Harness (single-video, multi-turn, inner-only, and batch)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from vecode.agents.drivers import run_agent_session
from vecode.blender.render_blend import inspect_blend, render_blend_to_mp4
from vecode.config import VecodeConfig, load_config
from vecode.core.prompt import build_edit_prompt
from vecode.media import ensure_720p, extract_first_frame, make_single_sheet, probe_video
from vecode.renderers import invoke_render_video


def run_edit_case(
    *,
    case: dict[str, Any],
    scene_blend: Path,
    orig_whitemodel: Path | None,
    work_dir: Path,
    render_case_dir: Path,
    source_video: Path,
    agent: str = "codex",
    model: str = "",
    reasoning_effort: str = "high",
    renderer: str = "h3",
    image_backend: str = "native",
    max_renders: int = 2,
    max_image_edits: int = 3,
    default_structure_until: float = 0.5,
    render_steps: int = 30,
    sp_size: int = 1,
    gpu: str = "0",
    refs: list[Path] | None = None,
    hide_target_prompt: bool = False,
    timeout: int = 8400,
    force: bool = False,
    inner_only: bool = False,
    keep_audio: bool = False,
    native_audio: bool = False,
    custom_agent_cmd: str = "",
    custom_render_cmd: str = "",
    custom_image_cmd: str = "",
    build_html_report: bool = True,
    cfg: VecodeConfig | None = None,
) -> Path:
    """Run the exact verified Phase 2 dual-loop workflow on one case."""
    cfg = cfg or load_config()
    cid = case["case_id"]
    work_dir = work_dir.resolve()
    render_case_dir = render_case_dir.resolve()
    is_export_only = inner_only or (renderer == "export-pack")
    final_out = render_case_dir / ("edited_whitemodel.mp4" if is_export_only else "final.mp4")

    if final_out.is_file() and final_out.stat().st_size > 10_000 and not force:
        print(f"[v1] skip done: {cid} -> {final_out}", flush=True)
        return final_out

    work_dir.mkdir(parents=True, exist_ok=True)
    render_case_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "renders").mkdir(exist_ok=True)

    # Normalize source video & copy/render base IR files into workspace BEFORE cleaning
    # stale `edited_*` outputs (so `--from-run <dir> --out-dir <dir> --force` stays safe).
    vid_720p = ensure_720p(source_video, work_dir / "source_720p.mp4", force=force, cfg=cfg)
    dst_blend = work_dir / "scene.blend"
    if (not dst_blend.is_file() or force) and scene_blend.resolve() != dst_blend.resolve():
        shutil.copy2(scene_blend, dst_blend)

    dst_orig_wm = work_dir / "orig_whitemodel.mp4"
    if orig_whitemodel and orig_whitemodel.is_file():
        if (not dst_orig_wm.is_file() or force) and orig_whitemodel.resolve() != dst_orig_wm.resolve():
            shutil.copy2(orig_whitemodel, dst_orig_wm)
    elif not dst_orig_wm.is_file() or force:
        render_blend_to_mp4(
            blend_path=dst_blend,
            source_video=vid_720p,
            out_mp4=dst_orig_wm,
            out_frame0=work_dir / "orig_blockout_f0.png",
            gpu=gpu,
            cfg=cfg,
        )

    if force:
        for stale in (
            work_dir / "edited_whitemodel.mp4",
            work_dir / "edited_scene.blend",
            work_dir / "edited_first.png",
            work_dir / "edited_blockout_f0.png",
            work_dir / "edited_depth.mp4",
            work_dir / "caption.json",
            work_dir / "edit_result.json",
            work_dir / ".render_video_calls.json",
            work_dir / ".edit_first_frame_calls.count",
            work_dir / "renders" / "final_post.mp4",
        ):
            stale.unlink(missing_ok=True)
        for old_render in (work_dir / "renders").glob("render_*"):
            if old_render.is_file():
                old_render.unlink(missing_ok=True)

    if not (work_dir / "orig_first.png").is_file() or force:
        extract_first_frame(vid_720p, work_dir / "orig_first.png", cfg=cfg)
    if not (work_dir / "orig_blockout_f0.png").is_file() or force:
        extract_first_frame(work_dir / "orig_whitemodel.mp4", work_dir / "orig_blockout_f0.png", cfg=cfg)
    make_single_sheet(vid_720p, work_dir / "orig_sheet.png", overwrite=force, cfg=cfg)
    make_single_sheet(work_dir / "orig_whitemodel.mp4", work_dir / "orig_blockout_sheet.png", overwrite=force, cfg=cfg)

    info = probe_video(vid_720p, cfg)
    if not (work_dir / "scene_info.json").is_file() or force:
        inspect_blend(work_dir / "scene.blend", work_dir / "scene_info.json", cfg=cfg)

    # Stage user reference images inside work_dir/refs/ so all tools can access them via relative paths
    staged_refs: list[str] = []
    if refs:
        refs_dir = work_dir / "refs"
        refs_dir.mkdir(exist_ok=True)
        for idx, rp in enumerate(refs, start=1):
            if rp.is_file():
                dst = refs_dir / f"ref_{idx}_{rp.name}"
                shutil.copy2(rp, dst)
                staged_refs.append(str(dst.relative_to(work_dir)))

    py_cmd = sys.executable
    local_img_backends = ("minimax-h3-image", "minimax_h3_image", "qwen-image-2.1", "qwen", "flux2")
    img_py = cfg.resolve_python("sr") if image_backend in local_img_backends else py_cmd
    render_blend_cmd = f"{py_cmd} -m vecode.blender.render_blend"
    edit_first_cmd = f"{img_py} -m vecode.image_editors"
    render_video_cmd = f"{py_cmd} -m vecode.renderers"

    prompt = build_edit_prompt(
        case_id=cid,
        edit_prompt=case["edit_prompt"],
        source_video=str(vid_720p),
        video_info=info,
        work_dir=str(work_dir),
        blender_bin=cfg.resolve_blender(),
        render_blend_cmd=render_blend_cmd,
        edit_first_cmd=edit_first_cmd,
        render_video_cmd=render_video_cmd,
        renderer=renderer,
        image_backend=image_backend,
        max_renders=max_renders,
        max_image_edits=max_image_edits,
        default_structure_until=default_structure_until,
        render_steps=render_steps,
        category=case.get("category", "general"),
        subcategory=case.get("subcategory", "custom"),
        source_prompt=case.get("source_prompt", ""),
        target_prompt=case.get("target_prompt", ""),
        hide_target_prompt=hide_target_prompt,
        refs=staged_refs,
        inner_only=inner_only,
        needs_depth_pass=(renderer == "wan-vace-api"),
        keep_audio=keep_audio,
        native_audio=native_audio,
    )
    prompt_file = work_dir / "edit_agent_v1_prompt.txt"
    prompt_file.write_text(prompt, encoding="utf-8")

    # Save run metadata so `vecode render-last <work_dir>` and `vecode edit --from-run <work_dir>` work effortlessly
    run_meta = {
        "case_id": cid,
        "edit_prompt": case["edit_prompt"],
        "source_video": str(source_video.resolve()),
        "source_video_720p": str(vid_720p),
        "agent": agent,
        "model": model,
        "renderer": renderer,
        "image_backend": image_backend,
        "refs": staged_refs,
        "render_steps": render_steps,
        "default_structure_until": default_structure_until,
        "keep_audio": keep_audio,
        "native_audio": native_audio,
        "inner_only": inner_only,
    }
    (work_dir / "run_meta.json").write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["WHITEBOX_GPU"] = "0"
    env["EDIT_FIRST_MAX_CALLS"] = str(max_image_edits)
    env["RENDER_VIDEO_MAX_CALLS"] = str(max_renders)
    env["RENDER_VIDEO_SP_SIZE"] = str(max(1, int(sp_size)))
    env["VECODE_RENDERER"] = renderer
    env["VECODE_IMAGE_BACKEND"] = image_backend
    env["VECODE_KEEP_AUDIO"] = "1" if keep_audio else "0"
    env["VECODE_NATIVE_AUDIO"] = "1" if native_audio else "0"
    if cfg.config_file:
        env["VECODE_CONFIG"] = str(cfg.config_file)
    if custom_render_cmd:
        env["VECODE_RENDER_CMD"] = custom_render_cmd
    if custom_image_cmd:
        env["VECODE_IMAGE_CMD"] = custom_image_cmd
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(k, None)

    log_path = work_dir / "edit_agent_v1.log"
    rc, timed_out, elapsed = run_agent_session(
        agent=agent,
        prompt_file=prompt_file,
        work_dir=work_dir,
        log_path=log_path,
        env=env,
        model=model,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
        custom_cmd=custom_agent_cmd,
        case_id=cid,
    )

    res_json = work_dir / "edit_result.json"
    ed_data: dict[str, Any] = {}
    if res_json.is_file():
        try:
            ed_data = json.loads(res_json.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[WARN][v1] {cid} bad edit_result.json: {e}", flush=True)

    calls_file = work_dir / ".render_video_calls.json"
    calls = json.loads(calls_file.read_text(encoding="utf-8")) if calls_file.is_file() else []

    if is_export_only:
        wm_out = work_dir / "edited_whitemodel.mp4"
        if rc != 0 or timed_out:
            raise RuntimeError(
                f"[v1][{renderer}] {cid} agent failed (rc={rc}, timed_out={timed_out}); see {log_path}"
            )
        if not wm_out.is_file() or wm_out.stat().st_size <= 10_000:
            raise RuntimeError(
                f"[v1][{renderer}] {cid} did not produce a valid non-empty edited_whitemodel.mp4; see {log_path}"
            )
        if wm_out.resolve() != final_out.resolve():
            shutil.copy2(wm_out, final_out)
        chosen = wm_out
        used_fallback_render = False
        from vecode.export_pack import build_export_pack

        build_export_pack(work_dir)
    else:
        chosen: Path | None = None
        fv = ed_data.get("final_video_path")
        if fv:
            p = Path(fv) if Path(fv).is_absolute() else (work_dir / fv)
            if p.is_file() and p.stat().st_size > 10_000:
                chosen = p
        if chosen is None:
            fp = work_dir / "renders" / "final_post.mp4"
            if fp.is_file() and fp.stat().st_size > 10_000:
                chosen = fp
        if chosen is None and calls:
            for c in reversed(calls):
                p = Path(c["mp4_path"])
                if p.is_file() and p.stat().st_size > 10_000:
                    chosen = p
                    break

        used_fallback_render = False
        wm_cand = work_dir / "edited_whitemodel.mp4"
        if (
            chosen is None
            and (rc == 0 or timed_out)
            and wm_cand.is_file()
            and wm_cand.stat().st_size > 10_000
            and ((work_dir / "caption.json").is_file() or "free_caption" in ed_data)
        ):
            cap_p = work_dir / "caption.json"
            if not cap_p.is_file():
                cap_p.write_text(json.dumps(ed_data["free_caption"], indent=2, ensure_ascii=False), encoding="utf-8")
            first_p = work_dir / "edited_first.png" if (work_dir / "edited_first.png").is_file() else work_dir / "orig_first.png"
            print(f"[WARN][v1] {cid} invoking fallback single render ({renderer})", flush=True)
            resp = invoke_render_video(
                work_dir=work_dir,
                case_id=cid,
                source_video=vid_720p,
                structure=work_dir / "edited_whitemodel.mp4",
                first_frame=first_p,
                caption_json=cap_p,
                backend=renderer,
                refs=[(work_dir / r) for r in staged_refs],
                structure_until=default_structure_until if renderer in ("solar", "solar-4step") else 1.0,
                steps=render_steps,
                max_renders=max(1, max_renders),
                sp_size=sp_size,
                device="cuda:0",
                gpu=str(gpu),
                reason="fallback_after_agent_exit",
                keep_audio=keep_audio,
                native_audio=native_audio,
                custom_cmd=custom_render_cmd,
                cfg=cfg,
            )
            calls = json.loads(calls_file.read_text(encoding="utf-8")) if calls_file.is_file() else []
            if resp.get("ok") and calls:
                chosen = Path(calls[-1]["mp4_path"])
                used_fallback_render = True

        if chosen is None:
            raise RuntimeError(f"[v1] {cid} produced no final video (rc={rc}, timed_out={timed_out}); see {log_path}")

        if chosen.resolve() != final_out.resolve():
            shutil.copy2(chosen, final_out)
        for c in calls:
            src_r = Path(c["mp4_path"])
            if src_r.is_file():
                dst_r = render_case_dir / f"render_{c['call']}.mp4"
                if not dst_r.is_file() or force:
                    shutil.copy2(src_r, dst_r)

    img_ctr = work_dir / ".edit_first_frame_calls.count"
    n_img = int(img_ctr.read_text(encoding="utf-8").strip()) if img_ctr.is_file() else (1 if (work_dir / "edited_first.png").is_file() else 0)
    telemetry = {
        "case_id": cid,
        "harness_version": "v1",
        "agent": agent,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "renderer": renderer,
        "image_backend": image_backend,
        "default_structure_until": default_structure_until,
        "inner_only": inner_only,
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_sec": elapsed,
        "num_image_edits": n_img,
        "num_renders": len(calls),
        "retried_after_render": len(calls) >= 2,
        "structure_untils": [c["structure_until"] for c in calls],
        "backends": [c["backend"] for c in calls],
        "reasons": [c["reason"] for c in calls],
        "final_source": chosen.name,
        "final_render_call": ed_data.get("final_render_call"),
        "used_ffmpeg_post": bool(ed_data.get("used_ffmpeg_post", False)) or ("final_post" in chosen.name),
        "used_fallback_render": used_fallback_render,
        "final_video_path": str(final_out),
    }
    (work_dir / "telemetry_v1.json").write_text(json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8")
    (render_case_dir / "telemetry_v1.json").write_text(json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8")

    if build_html_report:
        try:
            from vecode.report import generate_report

            generate_report(work_dir, out_html=work_dir / "report.html")
        except Exception as e:
            print(f"[WARN] Failed to generate report.html: {e}", flush=True)

    print(
        f"[OK][v1] {cid} done in {elapsed}s | agent={agent} renderer={renderer} "
        f"renders={len(calls)} img_edits={n_img} -> {final_out}",
        flush=True,
    )
    return final_out


def render_last_run(
    run_dir: Path,
    *,
    renderer: str | None = None,
    structure_until: float | None = None,
    steps: int | None = None,
    seed: int = 0,
    sp_size: int = 1,
    keep_audio: bool | None = None,
    native_audio: bool | None = None,
    custom_render_cmd: str = "",
    cfg: VecodeConfig | None = None,
) -> dict[str, Any]:
    """Trigger neural video rendering on an existing `--inner-only` (or completed) run directory."""
    cfg = cfg or load_config()
    run_dir = run_dir.resolve()
    meta_p = run_dir / "run_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}

    src_mp4 = Path(meta.get("source_video_720p") or (run_dir / "source_720p.mp4"))
    struct_mp4 = run_dir / "edited_whitemodel.mp4"
    first_png = run_dir / "edited_first.png" if (run_dir / "edited_first.png").is_file() else (run_dir / "orig_first.png")
    cap_p = run_dir / "caption.json"
    if not cap_p.is_file() and (run_dir / "edit_result.json").is_file():
        ed = json.loads((run_dir / "edit_result.json").read_text(encoding="utf-8"))
        if "free_caption" in ed:
            cap_p.write_text(json.dumps(ed["free_caption"], indent=2, ensure_ascii=False), encoding="utf-8")

    if renderer and renderer != "auto":
        backend = renderer
    else:
        meta_renderer = meta.get("renderer") or ""
        if not meta_renderer or meta_renderer in ("auto", "export-pack"):
            from vecode.preflight import resolve_runtime_plan

            backend = resolve_runtime_plan(renderer="auto", has_existing_blend=True, cfg=cfg).renderer
        else:
            backend = meta_renderer
    u = structure_until if structure_until is not None else (
        float(meta.get("default_structure_until", 0.5)) if backend in ("solar", "solar-4step") else 1.0
    )
    # If wan-vace-api is requested and depth pass hasn't been exported yet, export it from edited_scene.blend!
    depth_p = run_dir / "edited_depth.mp4"
    if backend == "wan-vace-api" and not depth_p.is_file() and (run_dir / "edited_scene.blend").is_file():
        render_blend_to_mp4(
            blend_path=run_dir / "edited_scene.blend",
            source_video=src_mp4,
            out_mp4=struct_mp4,
            out_frame0=run_dir / "edited_blockout_f0.png",
            out_depth_mp4=depth_p,
            cfg=cfg,
        )

    calls_file = run_dir / ".render_video_calls.json"
    existing = len(json.loads(calls_file.read_text(encoding="utf-8"))) if calls_file.is_file() else 0

    resp = invoke_render_video(
        work_dir=run_dir,
        case_id=meta.get("case_id", run_dir.name),
        source_video=src_mp4,
        structure=struct_mp4,
        first_frame=first_png,
        caption_json=cap_p,
        backend=backend,
        refs=[(run_dir / r) for r in (meta.get("refs") or []) if (run_dir / r).is_file()],
        depth_video=depth_p if depth_p.is_file() else None,
        structure_until=u,
        steps=steps or int(meta.get("render_steps", cfg.get("defaults", "render_steps", 30))),
        seed=seed,
        max_renders=existing + 1,
        sp_size=sp_size,
        reason="manual_render_last",
        keep_audio=keep_audio if keep_audio is not None else bool(meta.get("keep_audio", False)),
        native_audio=native_audio if native_audio is not None else bool(meta.get("native_audio", False)),
        custom_cmd=custom_render_cmd,
        cfg=cfg,
    )
    if resp.get("ok"):
        mp4_p = resp.get("mp4_path")
        if mp4_p and Path(mp4_p).is_file():
            shutil.copy2(mp4_p, run_dir / "final.mp4")
        try:
            from vecode.report import generate_report

            generate_report(run_dir, out_html=run_dir / "report.html")
        except Exception:
            pass
    return resp
