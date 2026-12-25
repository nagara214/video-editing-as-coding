"""Unified `vecode` CLI entry point for Video Editing as Coding."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from vecode import __version__
from vecode.agents.drivers import AGENT_DRIVERS
from vecode.blender.render_blend import inspect_blend, render_blend_to_mp4
from vecode.config import load_config
from vecode.core.harness import render_last_run, run_edit_case
from vecode.core.telemetry import print_telemetry_summary
from vecode.doctor import print_doctor
from vecode.export_pack import build_export_pack
from vecode.image_editors import IMAGE_BACKENDS
from vecode.image_editors import main as edit_frame_main
from vecode.preflight import format_preflight_plan, resolve_agent_backend, resolve_runtime_plan
from vecode.recon.agent_direct import reconstruct_direct_with_agent
from vecode.recon.mave_runner import reconstruct_single_with_mave
from vecode.renderers import VIDEO_BACKENDS
from vecode.renderers import main as render_video_main
from vecode.report import generate_report


def _cmd_edit(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    src_video = Path(args.video).resolve()
    if not src_video.is_file():
        print(f"[ERROR] Source video not found: {src_video}", file=sys.stderr)
        return 1

    ts = time.strftime("%Y%m%d_%H%M%S")
    case_id = args.case_id or f"{src_video.stem}_{ts}"
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (Path.cwd() / "runs" / case_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Explicit transparent preflight plan (never silently downgrades explicit flags!)
    try:
        plan = resolve_runtime_plan(
            recon_backend=args.recon_backend,
            renderer=args.renderer,
            image_backend=args.image_backend,
            agent=args.agent,
            custom_agent_cmd=args.agent_cmd,
            has_existing_blend=bool(args.blend or args.from_run),
            inner_only=args.inner_only,
            cfg=cfg,
        )
    except RuntimeError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return 1
    print(format_preflight_plan(plan), flush=True)

    # Resolve Phase 1 3D scene (.blend + orig_whitemodel.mp4)
    orig_wm: Path | None = None
    if args.from_run:
        prev = Path(args.from_run).resolve()
        scene_blend = prev / "edited_scene.blend"
        if not scene_blend.is_file():
            scene_blend = prev / "scene.blend"
        if not scene_blend.is_file():
            print(f"[ERROR] No edited_scene.blend / scene.blend in --from-run {prev}", file=sys.stderr)
            return 1
        cand_wm = prev / "edited_whitemodel.mp4"
        if cand_wm.is_file():
            orig_wm = cand_wm
    elif args.blend:
        scene_blend = Path(args.blend).resolve()
        if not scene_blend.is_file():
            print(f"[ERROR] Blend file not found: {scene_blend}", file=sys.stderr)
            return 1
        sibling_wm = scene_blend.parent / "whitemodel.mp4"
        if sibling_wm.is_file():
            orig_wm = sibling_wm
    else:
        recon_dir = out_dir / "recon"
        if plan.recon_backend == "mave":
            rdir = reconstruct_single_with_mave(
                source_video=src_video,
                out_dir=recon_dir,
                case_id=src_video.stem,
                gpu=args.gpu,
                harness="codex" if plan.agent == "codex" else plan.agent,
                model=args.model or "deepseek-v4.1-flash-1214",
                mave_target=float(cfg.get("defaults", "mave_target_sec", 900.0)),
                mave_limit=float(cfg.get("defaults", "mave_limit_sec", 1800.0)),
                force=args.force,
                cfg=cfg,
            )
        else:
            rdir = reconstruct_direct_with_agent(
                source_video=src_video,
                out_dir=recon_dir,
                agent=plan.agent,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                custom_agent_cmd=args.agent_cmd,
                force=args.force,
                cfg=cfg,
            )
        scene_blend = rdir / "scene.blend"
        orig_wm = rdir / "whitemodel.mp4"

    final_out = run_edit_case(
        case={"case_id": case_id, "edit_prompt": args.instruction, "category": "custom", "subcategory": "cli"},
        scene_blend=scene_blend,
        orig_whitemodel=orig_wm,
        work_dir=out_dir,
        render_case_dir=out_dir,
        source_video=src_video,
        agent=plan.agent,
        model=args.model,
        reasoning_effort=args.reasoning_effort,
        renderer=plan.renderer,
        image_backend=plan.image_backend,
        max_renders=args.max_renders,
        max_image_edits=args.max_image_edits,
        default_structure_until=args.structure_until,
        render_steps=args.steps,
        sp_size=args.sp_size,
        gpu=args.gpu,
        refs=[Path(r).resolve() for r in (args.ref or [])],
        timeout=args.timeout,
        force=args.force,
        inner_only=args.inner_only,
        keep_audio=args.keep_audio,
        native_audio=args.native_audio,
        custom_agent_cmd=args.agent_cmd,
        custom_render_cmd=args.render_cmd,
        custom_image_cmd=args.image_cmd,
        cfg=cfg,
    )
    print(f"\nOutput: {final_out}")
    if (out_dir / "report.html").is_file():
        print(f"Report: {out_dir / 'report.html'}")
    if (out_dir / "export_pack").is_dir():
        print(f"Export: {out_dir / 'export_pack'} (ready for Hailuo H3 / Seedance 2.5 / Kling 4 / HappyWan web UIs)")
    if args.inner_only or plan.renderer == "export-pack":
        print(f"Next:   Set a video API key (or local H3) and run `vecode render-last {out_dir}`")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    items = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.cases:
        want = set(args.cases)
        items = [x for x in items if x["case_id"] in want]
    items = [x for i, x in enumerate(items) if i % args.world_size == args.rank]

    mave_root = Path(args.mave_root)
    edit_root = Path(args.edit_root)
    render_root = Path(args.render_root)
    vid_dir = Path(args.vid_720p_dir)
    ok, fail, skip = 0, 0, 0
    for x in items:
        cid = x["case_id"]
        vid_id = x.get("vid_id") or cid
        mave_dir = mave_root / vid_id
        if not ((mave_dir / "scene.blend").is_file() and (mave_dir / "whitemodel.mp4").is_file()):
            print(f"[SKIP] {cid}: missing Phase 1 scene in {mave_dir}", flush=True)
            skip += 1
            continue
        src = Path(x["source_video_720p"]) if x.get("source_video_720p") and Path(x["source_video_720p"]).is_file() else (vid_dir / f"{vid_id}.mp4")
        if not src.is_file() and x.get("source_video_orig"):
            src = Path(x["source_video_orig"])
        try:
            run_edit_case(
                case=x,
                scene_blend=mave_dir / "scene.blend",
                orig_whitemodel=mave_dir / "whitemodel.mp4",
                work_dir=edit_root / cid,
                render_case_dir=render_root / cid,
                source_video=src,
                agent=args.agent,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                renderer=args.renderer,
                image_backend=args.image_backend,
                max_renders=args.max_renders,
                max_image_edits=args.max_image_edits,
                default_structure_until=args.default_structure_until,
                render_steps=args.steps,
                sp_size=args.sp_size,
                gpu=args.gpu,
                hide_target_prompt=args.hide_target_prompt,
                timeout=args.timeout,
                force=args.force,
                keep_audio=args.keep_audio,
                native_audio=args.native_audio,
                cfg=cfg,
            )
            ok += 1
        except Exception as e:
            print(f"[ERROR] {cid}: {e}", flush=True)
            fail += 1
    print(f"=== [batch] DONE ok={ok} fail={fail} skip={skip} ===", flush=True)
    if fail > 0 or (len(items) > 0 and ok == 0 and skip == len(items)):
        return 1
    return 0


def _extract_config_arg(raw: list[str]) -> str:
    """Extract top-level `--config` option appearing before the subcommand."""
    i = 0
    while i < len(raw):
        tok = raw[i]
        if tok == "--config" and i + 1 < len(raw):
            return raw[i + 1]
        if tok.startswith("--config="):
            return tok.split("=", 1)[1]
        if not tok.startswith("-"):
            break
        i += 1
    return ""


def build_parser(config_path: str | None = None) -> argparse.ArgumentParser:
    cfg = load_config(config_path or None)
    p = argparse.ArgumentParser(
        prog="vecode",
        description="Video Editing is a Coding Problem — CLI, Agent Harness & Multi-Backend Toolkit.",
    )
    p.add_argument("--version", action="version", version=f"vecode {__version__}")
    p.add_argument("--config", default="", help="Optional path to vecode.yaml")
    sub = p.add_subparsers(dest="command", required=True)

    # 1. edit (single video)
    ed = sub.add_parser("edit", help="Edit a single video via the closed-loop 3D scene coding workflow.")
    ed.add_argument("video", help="Path to source video (.mp4/.mov)")
    ed.add_argument("instruction", help="Natural-language editing instruction")
    ed.add_argument("--out-dir", default="", help="Output workspace directory (default: ./runs/<case_id>)")
    ed.add_argument("--case-id", default="")
    ed.add_argument("--blend", default="", help="Skip Phase 1 by supplying an existing scene.blend")
    ed.add_argument("--from-run", default="", help="Multi-turn edit: continue directly from a previous run's edited_scene.blend")
    ed.add_argument(
        "--recon-backend",
        default=cfg.get("defaults", "recon_backend") if cfg.has_override("defaults", "recon_backend") else "auto",
        choices=("auto", "mave", "agent-direct"),
    )
    ed.add_argument("--agent", default=cfg.get("defaults", "agent", "auto"), choices=("auto",) + AGENT_DRIVERS)
    ed.add_argument("--model", default=cfg.get("defaults", "agent_model", ""), help="Optional model override (empty uses the selected agent's own default model)")
    ed.add_argument("--reasoning-effort", default=cfg.get("defaults", "reasoning_effort", "high"))
    ed.add_argument(
        "--renderer",
        default=cfg.get("defaults", "renderer") if cfg.has_override("defaults", "renderer") else "auto",
        choices=("auto",) + VIDEO_BACKENDS,
    )
    ed.add_argument(
        "--image-backend",
        default=cfg.get("defaults", "image_backend") if cfg.has_override("defaults", "image_backend") else "auto",
        choices=("auto",) + IMAGE_BACKENDS,
    )
    ed.add_argument("--ref", action="append", default=[], help="Optional reference image(s) (repeatable)")
    ed.add_argument("--inner-only", action="store_true", help="Run cheap 3D + first-frame inner loop only (skip video rendering)")
    ed.add_argument("--max-renders", type=int, default=int(cfg.get("defaults", "max_renders", 2)))
    ed.add_argument("--max-image-edits", type=int, default=int(cfg.get("defaults", "max_image_edits", 3)))
    ed.add_argument("--structure-until", type=float, default=float(cfg.get("defaults", "default_structure_until", 0.5)))
    ed.add_argument("--steps", type=int, default=int(cfg.get("defaults", "render_steps", 30)))
    ed.add_argument("--sp-size", type=int, default=int(cfg.get("defaults", "sp_size", 1)))
    ed.add_argument("--gpu", default="0")
    ed.add_argument("--keep-audio", action="store_true", default=bool(cfg.get("defaults", "keep_audio", False)))
    ed.add_argument("--native-audio", action="store_true", default=bool(cfg.get("defaults", "native_audio", False)))
    ed.add_argument("--agent-cmd", default="", help="Shell template for --agent custom-cmd")
    ed.add_argument("--render-cmd", default="", help="Shell template for --renderer custom-cmd")
    ed.add_argument("--image-cmd", default="", help="Shell template for --image-backend custom-cmd")
    ed.add_argument("--timeout", type=int, default=8400)
    ed.add_argument("--force", action="store_true")

    # 2. recon
    rc = sub.add_parser("recon", help="Phase 1: lift a source video into an editable 3D scene.blend.")
    rc.add_argument("video")
    rc.add_argument("--out-dir", required=True)
    rc.add_argument("--backend", default=cfg.get("defaults", "recon_backend", "mave"), choices=("auto", "mave", "agent-direct"))
    rc.add_argument("--agent", default=cfg.get("defaults", "agent", "auto"), choices=("auto",) + AGENT_DRIVERS)
    rc.add_argument("--model", default=cfg.get("defaults", "agent_model", ""))
    rc.add_argument("--gpu", default="0")
    rc.add_argument("--force", action="store_true")

    # 3. inspect
    ins = sub.add_parser("inspect", help="Inspect a .blend file -> scene_info.json.")
    ins.add_argument("blend")
    ins.add_argument("--out", default="scene_info.json")

    # 4. render-blend
    rb = sub.add_parser("render-blend", help="Render a .blend file to white-model MP4 + frame0 PNG (+ optional depth MP4).")
    rb.add_argument("blend")
    rb.add_argument("--source-video", default="")
    rb.add_argument("--out-mp4", default="edited_whitemodel.mp4")
    rb.add_argument("--out-frame0", default="edited_blockout_f0.png")
    rb.add_argument("--out-depth-mp4", default="")
    rb.add_argument("--samples", type=int, default=0)
    rb.add_argument("--gpu", default="")

    # 5. render-last
    rl = sub.add_parser("render-last", help="Trigger neural video rendering on an existing --inner-only or previous run directory.")
    rl.add_argument("run_dir")
    rl.add_argument("--renderer", default="", choices=("", "auto") + VIDEO_BACKENDS)
    rl.add_argument("--structure-until", type=float, default=None)
    rl.add_argument("--steps", type=int, default=0)
    rl.add_argument("--seed", type=int, default=0)
    rl.add_argument("--sp-size", type=int, default=1)
    rl.add_argument("--keep-audio", action="store_true")
    rl.add_argument("--native-audio", action="store_true")
    rl.add_argument("--render-cmd", default="")

    # 6. report & export-pack
    rp = sub.add_parser("report", help="Generate interactive split-curtain report.html for a run directory.")
    rp.add_argument("run_dir")
    rp.add_argument("--out", default="")

    ep = sub.add_parser("export-pack", help="Build a Web-UI handoff pack (edited_whitemodel.mp4 + first_frame.png + prompt_ready.txt).")
    ep.add_argument("run_dir")

    # 7. batch (benchmark reproduction)
    bt = sub.add_parser("batch", help="Run Phase 2 across a JSON manifest (paper benchmark reproduction / multi-GPU sharding).")
    bt.add_argument("--manifest", required=True)
    bt.add_argument("--cases", nargs="*", default=[])
    bt.add_argument("--rank", type=int, default=0)
    bt.add_argument("--world-size", type=int, default=1)
    bt.add_argument("--mave-root", required=True)
    bt.add_argument("--edit-root", required=True)
    bt.add_argument("--render-root", required=True)
    bt.add_argument("--vid-720p-dir", required=True)
    bt_renderer = cfg.get("defaults", "renderer", "h3")
    if bt_renderer == "auto":
        bt_renderer = "h3"
    bt_image = cfg.get("defaults", "image_backend") if cfg.has_override("defaults", "image_backend") else "minimax-h3-image"
    if bt_image == "auto":
        bt_image = "minimax-h3-image"
    bt.add_argument("--agent", default="codex" if cfg.get("defaults", "agent", "auto") == "auto" else cfg.get("defaults", "agent", "codex"), choices=AGENT_DRIVERS)
    bt.add_argument("--model", default=cfg.get("defaults", "agent_model", "") or "deepseek-v4.1-flash-1214")
    bt.add_argument("--reasoning-effort", default=cfg.get("defaults", "reasoning_effort", "high"))
    bt.add_argument("--renderer", default=bt_renderer, choices=VIDEO_BACKENDS)
    bt.add_argument("--image-backend", default=bt_image, choices=IMAGE_BACKENDS)
    bt.add_argument("--max-renders", type=int, default=int(cfg.get("defaults", "max_renders", 2)))
    bt.add_argument("--max-image-edits", type=int, default=int(cfg.get("defaults", "max_image_edits", 3)))
    bt.add_argument("--default-structure-until", type=float, default=float(cfg.get("defaults", "default_structure_until", 0.5)))
    bt.add_argument("--steps", type=int, default=int(cfg.get("defaults", "render_steps", 30)))
    bt.add_argument("--sp-size", type=int, default=int(cfg.get("defaults", "sp_size", 1)))
    bt.add_argument("--gpu", default="0")
    bt.add_argument("--hide-target-prompt", action="store_true")
    bt.add_argument("--keep-audio", action="store_true", default=bool(cfg.get("defaults", "keep_audio", False)))
    bt.add_argument("--native-audio", action="store_true", default=bool(cfg.get("defaults", "native_audio", False)))
    bt.add_argument("--timeout", type=int, default=8400)
    bt.add_argument("--force", action="store_true")

    # 8. telemetry
    tl = sub.add_parser("telemetry", help="Aggregate telemetry_v1.json files across a rendered directory.")
    tl.add_argument("render_root")
    tl.add_argument("--manifest", default="")

    # 9. doctor
    doc = sub.add_parser("doctor", help="Check Blender, ffmpeg, GPUs, agents, local weights, and cloud API readiness.")
    doc.add_argument("--json", action="store_true")

    # 10. mcp
    sub.add_parser("mcp", help="Start the stdio MCP server (alias for `vecode-mcp`).")

    # Pass-through subcommands for direct tool invocation
    sub.add_parser("edit-frame", add_help=False, help="Directly invoke first-frame image editor CLI.")
    sub.add_parser("render-video", add_help=False, help="Directly invoke neural video renderer CLI.")

    return p


def main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    cfg_override = ""
    rest = raw
    if len(raw) >= 2 and raw[0] == "--config":
        cfg_override, rest = raw[1], raw[2:]
    elif raw and raw[0].startswith("--config="):
        cfg_override, rest = raw[0].split("=", 1)[1], raw[1:]
    if rest and rest[0] in ("edit-frame", "render-video"):
        if cfg_override:
            os.environ["VECODE_CONFIG"] = cfg_override
        if rest[0] == "edit-frame":
            edit_frame_main(rest[1:])
        else:
            render_video_main(rest[1:])
        return

    cfg_arg = _extract_config_arg(raw)
    parser = build_parser(cfg_arg or None)
    args = parser.parse_args(raw)
    cfg = load_config(args.config or cfg_arg or None)
    if cfg.config_file:
        os.environ["VECODE_CONFIG"] = str(cfg.config_file)

    if args.command == "edit":
        sys.exit(_cmd_edit(args))
    if args.command == "recon":
        resolved_agent, _ = resolve_agent_backend(args.agent)
        recon_backend = args.backend
        if recon_backend == "auto":
            recon_backend = resolve_runtime_plan(recon_backend="auto", cfg=cfg).recon_backend
        if recon_backend == "mave":
            out = reconstruct_single_with_mave(
                source_video=Path(args.video).resolve(),
                out_dir=Path(args.out_dir).resolve(),
                gpu=args.gpu,
                harness=resolved_agent,
                model=args.model or "deepseek-v4.1-flash-1214",
                force=args.force,
                cfg=cfg,
            )
        else:
            out = reconstruct_direct_with_agent(
                source_video=Path(args.video).resolve(),
                out_dir=Path(args.out_dir).resolve(),
                agent=resolved_agent,
                model=args.model,
                force=args.force,
                cfg=cfg,
            )
        print(f"RECON_OK: {out}")
        return
    if args.command == "inspect":
        out = inspect_blend(args.blend, args.out, cfg=cfg)
        print(f"INSPECT_OK: {out}")
        return
    if args.command == "render-blend":
        render_blend_to_mp4(
            blend_path=args.blend,
            source_video=args.source_video or None,
            out_mp4=args.out_mp4,
            out_frame0=args.out_frame0,
            out_depth_mp4=args.out_depth_mp4 or None,
            samples=args.samples or None,
            gpu=args.gpu,
            cfg=cfg,
        )
        return
    if args.command == "render-last":
        resp = render_last_run(
            Path(args.run_dir),
            renderer=args.renderer or None,
            structure_until=args.structure_until,
            steps=args.steps or None,
            seed=args.seed,
            sp_size=args.sp_size,
            keep_audio=True if args.keep_audio else None,
            native_audio=True if args.native_audio else None,
            custom_render_cmd=args.render_cmd,
            cfg=cfg,
        )
        print(json.dumps(resp, indent=2, ensure_ascii=False))
        sys.exit(0 if resp.get("ok") else 1)
    if args.command == "report":
        out = generate_report(args.run_dir, out_html=args.out or None)
        print(f"REPORT_OK: {out}")
        return
    if args.command == "export-pack":
        res = build_export_pack(args.run_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    if args.command == "batch":
        sys.exit(_cmd_batch(args))
    if args.command == "telemetry":
        print_telemetry_summary(args.render_root, args.manifest or None)
        return
    if args.command == "doctor":
        sys.exit(print_doctor(as_json=args.json, cfg=cfg))
    if args.command == "mcp":
        from vecode.mcp_server import main as mcp_main

        mcp_main()


if __name__ == "__main__":
    main()
