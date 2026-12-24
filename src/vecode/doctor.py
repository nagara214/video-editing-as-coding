"""Environment & backend readiness checker (`vecode doctor`)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from vecode.config import VecodeConfig, load_config


def _check_bin_version(binary: str, flag: str = "--version") -> tuple[bool, str]:
    resolved = binary if Path(binary).is_file() else shutil.which(binary)
    if not resolved:
        return False, f"not found ({binary})"
    try:
        out = subprocess.check_output([resolved, flag], stderr=subprocess.STDOUT, text=True, timeout=10)
        first_line = (out.strip().splitlines() or ["ok"])[0]
        return True, f"{resolved} ({first_line})"
    except Exception as e:
        return True, f"{resolved} (version check failed: {e})"


def _check_gpu() -> dict[str, Any]:
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                text=True,
                timeout=8,
            ).strip()
            gpus = [line.strip() for line in out.splitlines() if line.strip()]
            return {"available": bool(gpus), "type": "CUDA", "devices": gpus}
        except Exception:
            pass
    if sys.platform == "darwin":
        return {"available": True, "type": "Apple Metal (Blender GPU supported; use cloud APIs for neural video rendering)", "devices": []}
    return {"available": False, "type": "CPU only", "devices": []}


def run_doctor(cfg: VecodeConfig | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    blender_ok, blender_msg = _check_bin_version(cfg.resolve_blender(), "--version")
    ffmpeg_ok, ffmpeg_msg = _check_bin_version(cfg.resolve_ffmpeg(), "-version")
    ffprobe_ok, ffprobe_msg = _check_bin_version(cfg.resolve_ffprobe(), "-version")

    # Coding agent CLIs
    agent_checks: dict[str, bool] = {}
    for name, bin_name in (
        ("codex", "codex"),
        ("claude", "claude"),
        ("dsh", "dsh"),
        ("zcode", "zcode"),
        ("gemini", "gemini"),
        ("opencode", "opencode"),
        ("qwen-code", "qwen"),
        ("kimi", "kimi"),
    ):
        agent_checks[name] = bool(shutil.which(bin_name))
    agent_checks["dsh (via npx)"] = bool(shutil.which("npx"))
    agent_checks["openai-api"] = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY"))

    # Local checkpoints & MAVE
    mave_pipe = cfg.resolve_mave_pipeline()
    h3_dir = cfg.get("models", "minimax_h3_dir", "")
    h3_img_dir = cfg.get("models", "minimax_h3_image_dir", "")
    solar_root = cfg.get("models", "solar_root", "")
    solar_lora = cfg.get("models", "solar_control_lora", "")

    local_ready = {
        "mave": bool(mave_pipe),
        "h3 (local MiniMax-H3 Ref2VA)": bool(h3_dir and Path(h3_dir).expanduser().is_dir()),
        "solar (local SolarRenderer)": bool(
            solar_root and Path(solar_root).expanduser().is_dir()
            and solar_lora and Path(solar_lora).expanduser().is_file()
        ),
        "minimax-h3-image (local)": bool(h3_img_dir and Path(h3_img_dir).expanduser().is_dir()),
    }

    # Cloud API keys
    api_ready = {
        "h3-api / h3-image-api (MINIMAX_API_KEY or FAL_KEY)": bool(os.environ.get("MINIMAX_API_KEY") or os.environ.get("FAL_KEY")),
        "happywan-api / wan-r2v-api / qwen-image-2.0-api (DASHSCOPE_API_KEY)": bool(os.environ.get("DASHSCOPE_API_KEY")),
        "magi2-api (MAGI_API_KEY / WAVESPEED_API_KEY / FAL_KEY)": bool(os.environ.get("MAGI_API_KEY") or os.environ.get("WAVESPEED_API_KEY") or os.environ.get("FAL_KEY")),
        "seedance-api 2.5 / seedream-api 5.5 (ARK_API_KEY)": bool(os.environ.get("ARK_API_KEY") or os.environ.get("SEEDANCE_API_KEY")),
        "kling-api 4.0/4.5 (KLING_API_KEY)": bool(os.environ.get("KLING_API_KEY")),
        "flux2-api (BFL_API_KEY)": bool(os.environ.get("BFL_API_KEY")),
        "wan-vace-api (FAL_KEY)": bool(os.environ.get("FAL_KEY")),
        "runway-api (RUNWAY_API_KEY)": bool(os.environ.get("RUNWAY_API_KEY")),
        "gemini-image-api / Nano Banana 3 (GEMINI_API_KEY)": bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")),
        "openai-image-api / GPT Image 2.6 (OPENAI_API_KEY)": bool(os.environ.get("OPENAI_API_KEY")),
    }

    # Optional python packages
    py_pkgs: dict[str, bool] = {}
    for mod in ("PIL", "numpy", "yaml", "requests", "cv2", "openai", "fal_client", "torch", "diffusers"):
        try:
            __import__(mod)
            py_pkgs[mod] = True
        except ImportError:
            py_pkgs[mod] = False

    return {
        "python": sys.version.split()[0],
        "config_file": str(cfg.config_file) if cfg.config_file else None,
        "core_tools": {
            "blender": {"ok": blender_ok, "detail": blender_msg},
            "ffmpeg": {"ok": ffmpeg_ok, "detail": ffmpeg_msg},
            "ffprobe": {"ok": ffprobe_ok, "detail": ffprobe_msg},
        },
        "gpu": _check_gpu(),
        "python_packages": py_pkgs,
        "agents": agent_checks,
        "local_backends": local_ready,
        "cloud_api_backends": api_ready,
    }


def print_doctor(as_json: bool = False, cfg: VecodeConfig | None = None) -> int:
    report = run_doctor(cfg)
    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["core_tools"]["blender"]["ok"] else 1

    def mark(ok: bool) -> str:
        return "[OK]" if ok else "[--]"

    print("=== Video Editing as Coding (`vecode doctor`) ===")
    print(f"Python: {report['python']} | Config: {report['config_file'] or '(defaults + env)'}")
    print(f"GPU:    {report['gpu']['type']}" + (f" ({len(report['gpu']['devices'])}x {report['gpu']['devices'][0]})" if report["gpu"]["devices"] else ""))

    print("\nCore Binaries:")
    for k, v in report["core_tools"].items():
        print(f"  {mark(v['ok'])} {k:10s} {v['detail']}")

    print("\nCoding Agents (plus Universal SKILL.md / MCP for Antigravity, Cursor, Claude Desktop, etc.):")
    for k, ok in report["agents"].items():
        print(f"  {mark(ok)} {k}")

    print("\nLocal GPU Backends:")
    for k, ok in report["local_backends"].items():
        print(f"  {mark(ok)} {k}")

    print("\nCloud API Backends (zero-GPU):")
    for k, ok in report["cloud_api_backends"].items():
        print(f"  {mark(ok)} {k}")

    if not report["core_tools"]["blender"]["ok"]:
        print("\nHint: Install Blender 4.5 LTS and set `BLENDER_BIN` (or place at tools/blender/blender).")
    if not report["core_tools"]["ffmpeg"]["ok"]:
        print("Hint: Install ffmpeg (`brew install ffmpeg` on macOS or `apt install ffmpeg` on Linux).")
    return 0
