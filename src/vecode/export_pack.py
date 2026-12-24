"""Build a zero-API Web-UI handoff bundle (`export_pack/`) from a completed inner-loop run.

Lets users without local 80GB GPUs or paid developer video API keys drag `edited_whitemodel.mp4`,
`first_frame.png`, and ready-to-paste `prompt_ready.txt` straight into Hailuo H3, Jimeng (Seedance 2.5),
Kling 4.0, or HappyWan web apps — or finish automatically later via `vecode render-last <run_dir>`.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from vecode.renderers.local_h3 import build_h3_ref2va_prompt


def build_export_pack(work_dir: str | Path) -> dict[str, Any]:
    wdir = Path(work_dir).resolve()
    pack_dir = wdir / "export_pack"
    pack_dir.mkdir(parents=True, exist_ok=True)

    wm_src = wdir / "edited_whitemodel.mp4"
    if not wm_src.is_file():
        wm_src = wdir / "orig_whitemodel.mp4"
    if wm_src.is_file():
        shutil.copy2(wm_src, pack_dir / "edited_whitemodel.mp4")

    f0_src = wdir / "edited_first.png" if (wdir / "edited_first.png").is_file() else (wdir / "orig_first.png")
    if f0_src.is_file():
        shutil.copy2(f0_src, pack_dir / "first_frame.png")

    depth_src = wdir / "edited_depth.mp4"
    if depth_src.is_file():
        shutil.copy2(depth_src, pack_dir / "edited_depth.mp4")

    cap_data: dict[str, Any] = {}
    if (wdir / "caption.json").is_file():
        raw = json.loads((wdir / "caption.json").read_text(encoding="utf-8"))
        cap_data = raw["free_caption"] if isinstance(raw, dict) and "free_caption" in raw else raw
    elif (wdir / "edit_result.json").is_file():
        ed = json.loads((wdir / "edit_result.json").read_text(encoding="utf-8"))
        cap_data = ed.get("free_caption") or {}

    summary = (cap_data.get("summary") or "Render the edited target video following the 3D white-model motion and first frame.").strip()
    detail = (cap_data.get("detailed_description") or summary).strip()
    sound = (cap_data.get("overall_soundscape") or "Natural ambient sound matching the scene.").strip()
    free_cap = {
        "summary": summary,
        "detailed_description": detail,
        "overall_soundscape": sound,
        "non_diegetic_music": cap_data.get("non_diegetic_music") or "N/A",
    }

    h3_prompt = build_h3_ref2va_prompt(free_cap, has_first=f0_src.is_file(), has_structure=wm_src.is_file())
    web_prompt = (
        "Start cleanly from the uploaded first frame image, preserving its exact photorealistic style, "
        "subjects, textures, colors, and lighting. Strictly follow the camera trajectory, 3D layout, and "
        "object motion of the uploaded grey 3D white-model reference video (do NOT render untextured grey clay).\n\n"
        f"{summary}\n\n{detail}\n\nSoundscape: {sound}\n"
    )

    prompt_txt = (
        "====================================================================\n"
        "OPTION 1 — Copy-Paste Prompt for Seedance 2.5 (即梦) / Kling 4 (可灵) / HappyWan (通义万相)\n"
        "Upload: (1) first_frame.png as First Frame / Image 1, (2) edited_whitemodel.mp4 as Reference Video\n"
        "====================================================================\n\n"
        f"{web_prompt}\n"
        "====================================================================\n"
        "OPTION 2 — Official 6-Section Prompt for MiniMax Hailuo H3 (Ref2VA)\n"
        "Upload: <Video 1> = edited_whitemodel.mp4, <Picture 1> = first_frame.png\n"
        "====================================================================\n\n"
        f"{h3_prompt}\n"
    )
    (pack_dir / "prompt_ready.txt").write_text(prompt_txt, encoding="utf-8")

    readme_txt = (
        "Video Editing as Coding — Web-UI Export Pack\n"
        "============================================\n\n"
        "Files in this folder:\n"
        "  1. edited_whitemodel.mp4  — Edited 3D scene camera & motion reference video\n"
        "  2. first_frame.png        — Target opening frame appearance reference\n"
        "  3. prompt_ready.txt       — Copy-paste prompts for Hailuo H3, Seedance 2.5, Kling 4, HappyWan\n\n"
        "How to render your final video:\n"
        "  • Option A (Web UI, 0 developer API keys):\n"
        "      Upload `first_frame.png` + `edited_whitemodel.mp4` into Hailuo H3 / 即梦 (Seedance 2.5) /\n"
        "      可灵 (Kling 4.0) / 通义万相 (HappyWan) Reference-to-Video mode and paste `prompt_ready.txt`.\n"
        "  • Option B (Automated CLI once you set 1 API key):\n"
        f"      vecode render-last {wdir} --renderer h3-api   # (or happywan-api / seedance-api / kling-api / h3)\n"
    )
    (pack_dir / "README.txt").write_text(readme_txt, encoding="utf-8")

    return {
        "ok": True,
        "export_pack_dir": str(pack_dir),
        "whitemodel": str(pack_dir / "edited_whitemodel.mp4") if (pack_dir / "edited_whitemodel.mp4").is_file() else "",
        "first_frame": str(pack_dir / "first_frame.png") if (pack_dir / "first_frame.png").is_file() else "",
        "prompt_ready": str(pack_dir / "prompt_ready.txt"),
    }
