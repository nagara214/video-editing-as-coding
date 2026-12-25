"""Zero-dependency stdio MCP Server (`vecode-mcp`) exposing the 6 core Video Editing as Coding tools.

Works out of the box with any MCP-compatible client (Antigravity, Claude Desktop, Claude Code,
Cursor, Codex, DSH, ZCode, OpenCode) without extra dependencies:
  - `inspect_scene`:      Dump `.blend` objects, bboxes, camera samples, and keyframes to `scene_info.json`
  - `render_whitemodel`:  Headless Blender 4.5+ render `.blend` -> `edited_whitemodel.mp4` + frame0 (+ optional depth)
  - `edit_first_frame`:   Edit frame 0 via local MiniMax-H3-Image / Qwen-Image-2.1 / FLUX.2 or cloud APIs
  - `render_video`:       Invoke neural renderer (default `h3`, or `solar`, `h3-api`, `happywan-api`, `magi2-api`, `seedance-api`, `kling-api`, `wan-r2v-api`, `wan-vace-api`, `runway-api`, `export-pack`, `custom-cmd`) with budget cap + `Src vs. Out` sheet
  - `export_pack`:        Build a zero-API Web-UI handoff bundle (`export_pack/`)
  - `build_report`:       Generate interactive split-curtain `report.html` for a workspace
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from typing import Any

from vecode import __version__
from vecode.blender.render_blend import inspect_blend, render_blend_to_mp4
from vecode.config import load_config
from vecode.export_pack import build_export_pack
from vecode.image_editors import IMAGE_BACKENDS, edit_first_frame
from vecode.renderers import VIDEO_BACKENDS, invoke_render_video
from vecode.report import generate_report

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "inspect_scene",
        "description": "Inspect a Blender .blend scene and dump objects, bounding boxes, active camera samples, and keyframes to scene_info.json.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "blend_path": {"type": "string", "description": "Path to .blend file."},
                "out_json": {"type": "string", "description": "Output scene_info.json path."},
            },
            "required": ["blend_path", "out_json"],
        },
    },
    {
        "name": "render_whitemodel",
        "description": "Render an edited Blender .blend scene headlessly to edited_whitemodel.mp4 + frame0 PNG (plus optional 3D Z-depth MP4 for Wan-VACE).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "blend_path": {"type": "string"},
                "source_video": {"type": "string"},
                "out_mp4": {"type": "string"},
                "out_frame0": {"type": "string"},
                "out_depth_mp4": {"type": "string", "description": "Optional exact 3D depth video path."},
                "samples": {"type": "integer", "description": "Optional Cycles samples override."},
            },
            "required": ["blend_path", "out_mp4", "out_frame0"],
        },
    },
    {
        "name": "edit_first_frame",
        "description": "Edit frame 0 appearance/layout using a configured local or cloud image editor (skip this tool if your host agent already has a native image generation/editing tool!).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_path": {"type": "string"},
                "prompt": {"type": "string"},
                "out_path": {"type": "string"},
                "backend": {"type": "string", "enum": ["auto"] + list(IMAGE_BACKENDS), "default": "minimax-h3-image"},
                "refs": {"type": "array", "items": {"type": "string"}},
                "seed": {"type": "integer", "default": 0},
            },
            "required": ["source_path", "prompt", "out_path"],
        },
    },
    {
        "name": "render_video",
        "description": "Render final photorealistic video from (edited_whitemodel.mp4, first_frame, caption.json) with budget enforcement and Src vs. Out visual verification sheet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "work_dir": {"type": "string"},
                "case_id": {"type": "string", "default": "case"},
                "source_video": {"type": "string"},
                "structure": {"type": "string", "default": "edited_whitemodel.mp4"},
                "first_frame": {"type": "string", "default": ""},
                "caption_json": {"type": "string"},
                "backend": {"type": "string", "enum": ["auto"] + list(VIDEO_BACKENDS), "default": "h3"},
                "depth_video": {"type": "string", "default": ""},
                "refs": {"type": "array", "items": {"type": "string"}},
                "structure_until": {"type": "number", "default": 1.0},
                "steps": {"type": "integer", "default": 30},
                "max_renders": {"type": "integer", "default": 2},
                "keep_audio": {"type": "boolean", "default": False},
                "native_audio": {"type": "boolean", "default": False},
                "reason": {"type": "string", "default": ""},
            },
            "required": ["work_dir", "source_video", "caption_json"],
        },
    },
    {
        "name": "build_report",
        "description": "Generate a self-contained interactive HTML split-curtain comparison report (report.html) for a run directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string"},
                "out_html": {"type": "string"},
            },
            "required": ["run_dir"],
        },
    },
    {
        "name": "export_pack",
        "description": "Export a zero-API Web-UI handoff bundle (edited_whitemodel.mp4 + first_frame.png + prompt_ready.txt) for Hailuo H3, Seedance 2.5, Kling 4, or HappyWan.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "run_dir": {"type": "string"},
            },
            "required": ["run_dir"],
        },
    },
]


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    cfg = load_config()
    if name == "inspect_scene":
        out_p = inspect_blend(args["blend_path"], args["out_json"], cfg=cfg)
        return {"ok": True, "scene_info_path": str(out_p)}

    if name == "render_whitemodel":
        res = render_blend_to_mp4(
            blend_path=args["blend_path"],
            out_mp4=args["out_mp4"],
            out_frame0=args["out_frame0"],
            source_video=args.get("source_video") or None,
            out_depth_mp4=args.get("out_depth_mp4") or None,
            samples=args.get("samples") or None,
            cfg=cfg,
        )
        return {"ok": True, **res}

    if name == "edit_first_frame":
        out_p = edit_first_frame(
            source=Path(args["source_path"]).resolve(),
            prompt=args["prompt"],
            out=Path(args["out_path"]).resolve(),
            backend=args.get("backend") or cfg.get("defaults", "image_backend", "minimax-h3-image"),
            refs=[Path(r).resolve() for r in (args.get("refs") or [])],
            seed=int(args.get("seed", 0)),
            cfg=cfg,
        )
        return {"ok": True, "out_path": str(out_p)}

    if name == "render_video":
        wdir = Path(args["work_dir"]).resolve()

        def _r(p: str) -> Path:
            return Path(p) if Path(p).is_absolute() else (wdir / p).resolve()

        first_raw = args.get("first_frame") or ""
        first_p = _r(first_raw) if first_raw else (
            wdir / "edited_first.png" if (wdir / "edited_first.png").is_file() else wdir / "orig_first.png"
        )
        return invoke_render_video(
            work_dir=wdir,
            case_id=args.get("case_id", "case"),
            source_video=Path(args["source_video"]).resolve(),
            structure=_r(args.get("structure", "edited_whitemodel.mp4")),
            first_frame=first_p,
            caption_json=_r(args["caption_json"]),
            backend=args.get("backend") or cfg.get("defaults", "renderer", "h3"),
            refs=[_r(r) for r in (args.get("refs") or [])],
            depth_video=_r(args["depth_video"]) if args.get("depth_video") else None,
            structure_until=float(args.get("structure_until", 1.0)),
            steps=int(args.get("steps", 30)),
            max_renders=int(args.get("max_renders", 2)),
            keep_audio=bool(args.get("keep_audio", False)),
            native_audio=bool(args.get("native_audio", False)),
            reason=str(args.get("reason", "")),
            cfg=cfg,
        )

    if name == "build_report":
        out_p = generate_report(args["run_dir"], out_html=args.get("out_html") or None)
        return {"ok": True, "report_html": str(out_p)}

    if name == "export_pack":
        return build_export_pack(args["run_dir"])

    raise ValueError(f"Unknown tool: {name}")


def handle_rpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "vecode-mcp", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        tname = params.get("name", "")
        targs = params.get("arguments") or {}
        try:
            with contextlib.redirect_stdout(sys.stderr):
                res = dispatch_tool(tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2, ensure_ascii=False)}],
                    "isError": not bool(res.get("ok", True)),
                },
            }
        except Exception as e:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(e)})}],
                    "isError": True,
                },
            }
    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def main() -> None:
    """Run newline-delimited JSON-RPC 2.0 MCP server over stdio."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
