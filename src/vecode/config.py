"""Configuration resolution for `vecode` with zero hardcoded cluster paths.

Priority (highest to lowest):
  1. Explicit CLI arguments
  2. Environment variables (`VECODE_*`, `BLENDER_BIN`, `MINIMAX_H3_DIR`, etc.)
  3. Local config file (`VECODE_CONFIG`, `./vecode.yaml`, or `~/.config/vecode/config.yaml`)
  4. Sensible auto-detection (PATH binaries, repo-local `tools/`, macOS `/Applications/Blender.app`)
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None


def find_repo_root() -> Path:
    """Locate repository root when running from a source checkout, else cwd."""
    env_root = os.environ.get("VECODE_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    here = Path(__file__).resolve()
    for parent in (here.parent.parent.parent, Path.cwd()):
        if (parent / "pyproject.toml").is_file() and (parent / "src" / "vecode").is_dir():
            return parent
    return Path.cwd()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


DEFAULT_CONFIG: dict[str, Any] = {
    "paths": {
        "blender_bin": "",
        "ffmpeg_bin": "ffmpeg",
        "ffprobe_bin": "ffprobe",
        "mave_root": "",
        "mave_python": "",
        "sr_python": "",
        "diffusers_src": "",
    },
    "models": {
        "minimax_h3_dir": "",
        "minimax_h3_image_dir": "",
        "solar_root": "",
        "solar_control_lora": "",
        "solar_dmd_lora": "",
        "qwen_image_model": "Qwen/Qwen-Image-2.1",
        "flux2_model": "black-forest-labs/FLUX.2-dev",
    },
    "defaults": {
        "agent": "auto",
        "agent_model": "",
        "reasoning_effort": "high",
        "renderer": "h3",
        "render_steps": 30,
        "max_renders": 2,
        "default_structure_until": 0.5,
        "sp_size": 1,
        "image_backend": "native",
        "max_image_edits": 3,
        "recon_backend": "mave",
        "mave_target_sec": 900.0,
        "mave_limit_sec": 1800.0,
        "keep_audio": False,
        "native_audio": False,
    },
    "api": {
        "media_upload": "auto",
        "media_upload_cmd": "",
        "minimax_provider": "auto",
        "minimax_base_url": "https://api.minimax.io/v2",
        "minimax_video_model": "MiniMax-H3",
        "minimax_image_model": "minimax-h3-image",
        "seedance_base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "seedance_model": "doubao-seedance-2-5-260628",
        "kling_base_url": "https://api.klingai.com/v1",
        "kling_model": "kling-video-v4",
        "dashscope_base_url": "https://dashscope.aliyuncs.com/api/v1",
        "happywan_model": "happywan",
        "wan_r2v_model": "wan2.7-r2v",
        "qwen_image_api_model": "qwen-image-2.0-pro",
        "magi2_provider": "auto",
        "magi2_base_url": "https://api.wavespeed.ai/api/v3",
        "magi2_model": "magi-2",
        "magi2_fal_endpoint": "sand-ai/magi-2",
        "wan_vace_fal_endpoint": "fal-ai/wan-22-vace-fun-a14b/depth",
        "runway_base_url": "https://api.dev.runwayml.com/v1",
        "runway_model": "gen4.5",
        "seedream_model": "doubao-seedream-5-5-261028",
        "bfl_base_url": "https://api.bfl.ai/v1",
        "flux2_api_model": "flux-2-pro",
        "gemini_image_model": "gemini-3-pro-image-preview",
        "openai_image_model": "gpt-image-2.6",
    },
}


ENV_MAP: list[tuple[tuple[str, ...], str, str]] = [
    (("VECODE_BLENDER_BIN", "BLENDER_BIN"), "paths", "blender_bin"),
    (("VECODE_FFMPEG_BIN", "FFMPEG_BIN"), "paths", "ffmpeg_bin"),
    (("VECODE_FFPROBE_BIN", "FFPROBE_BIN"), "paths", "ffprobe_bin"),
    (("VECODE_MAVE_ROOT", "MAVE_ROOT"), "paths", "mave_root"),
    (("VECODE_MAVE_PYTHON", "MAVE_PYTHON"), "paths", "mave_python"),
    (("VECODE_SR_PYTHON", "SR_PYTHON"), "paths", "sr_python"),
    (("VECODE_DIFFUSERS_SRC", "DIFFUSERS_SRC"), "paths", "diffusers_src"),
    (("VECODE_H3_DIR", "MINIMAX_H3_DIR", "H3_ROOT"), "models", "minimax_h3_dir"),
    (("VECODE_H3_IMAGE_DIR", "MINIMAX_H3_IMAGE_DIR"), "models", "minimax_h3_image_dir"),
    (("VECODE_SOLAR_ROOT", "SOLAR_ROOT"), "models", "solar_root"),
    (("VECODE_SOLAR_CONTROL_LORA", "SOLAR_CONTROL_LORA"), "models", "solar_control_lora"),
    (("VECODE_SOLAR_DMD_LORA", "SOLAR_DMD_LORA"), "models", "solar_dmd_lora"),
    (("VECODE_QWEN_IMAGE_MODEL", "QWEN_IMAGE_MODEL"), "models", "qwen_image_model"),
    (("VECODE_FLUX2_MODEL", "FLUX2_MODEL"), "models", "flux2_model"),
    (("VECODE_AGENT",), "defaults", "agent"),
    (("VECODE_AGENT_MODEL",), "defaults", "agent_model"),
    (("VECODE_REASONING_EFFORT",), "defaults", "reasoning_effort"),
    (("VECODE_RENDERER",), "defaults", "renderer"),
    (("VECODE_IMAGE_BACKEND",), "defaults", "image_backend"),
    (("VECODE_RECON_BACKEND",), "defaults", "recon_backend"),
    (("VECODE_MEDIA_UPLOAD",), "api", "media_upload"),
    (("VECODE_MEDIA_UPLOAD_CMD",), "api", "media_upload_cmd"),
    (("MINIMAX_BASE_URL",), "api", "minimax_base_url"),
    (("MINIMAX_VIDEO_MODEL",), "api", "minimax_video_model"),
    (("MINIMAX_IMAGE_MODEL",), "api", "minimax_image_model"),
    (("SEEDANCE_BASE_URL", "ARK_BASE_URL"), "api", "seedance_base_url"),
    (("SEEDANCE_MODEL",), "api", "seedance_model"),
    (("KLING_BASE_URL",), "api", "kling_base_url"),
    (("KLING_MODEL",), "api", "kling_model"),
    (("DASHSCOPE_BASE_URL",), "api", "dashscope_base_url"),
    (("HAPPYWAN_MODEL",), "api", "happywan_model"),
    (("WAN_R2V_MODEL",), "api", "wan_r2v_model"),
    (("QWEN_IMAGE_API_MODEL",), "api", "qwen_image_api_model"),
    (("MAGI2_BASE_URL",), "api", "magi2_base_url"),
    (("MAGI2_MODEL",), "api", "magi2_model"),
    (("MAGI2_FAL_ENDPOINT",), "api", "magi2_fal_endpoint"),
    (("WAN_VACE_FAL_ENDPOINT",), "api", "wan_vace_fal_endpoint"),
    (("RUNWAY_BASE_URL",), "api", "runway_base_url"),
    (("RUNWAY_MODEL",), "api", "runway_model"),
    (("SEEDREAM_MODEL",), "api", "seedream_model"),
    (("BFL_BASE_URL",), "api", "bfl_base_url"),
    (("FLUX2_API_MODEL",), "api", "flux2_api_model"),
    (("GEMINI_IMAGE_MODEL",), "api", "gemini_image_model"),
    (("OPENAI_IMAGE_MODEL",), "api", "openai_image_model"),
]


@dataclass
class VecodeConfig:
    data: dict[str, Any] = field(default_factory=lambda: _deep_merge({}, DEFAULT_CONFIG))
    repo_root: Path = field(default_factory=find_repo_root)
    config_file: Path | None = None
    explicit_keys: set[tuple[str, str]] = field(default_factory=set)

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self.data.get(section, {}).get(key, default)

    def has_override(self, section: str, key: str) -> bool:
        return (section, key) in self.explicit_keys

    def resolve_blender(self) -> str:
        """Auto-discover Blender binary across env, config, repo tools/, PATH, and macOS app bundle."""
        explicit = self.get("paths", "blender_bin")
        if explicit:
            p = Path(explicit).expanduser()
            if p.is_file():
                return str(p.resolve())
            found = shutil.which(explicit)
            if found:
                return found

        candidates = [
            self.repo_root / "tools" / "blender" / "blender",
            self.repo_root / "tools" / "blender_bin",
        ]
        if sys.platform == "darwin":
            candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))
        for c in candidates:
            if c.is_file() and os.access(c, os.X_OK):
                return str(c.resolve())

        found = shutil.which("blender")
        return found or "blender"

    def resolve_ffmpeg(self) -> str:
        val = self.get("paths", "ffmpeg_bin", "ffmpeg")
        return shutil.which(val) or val

    def resolve_ffprobe(self) -> str:
        val = self.get("paths", "ffprobe_bin", "ffprobe")
        return shutil.which(val) or val

    def resolve_python(self, which: str = "current") -> str:
        if which == "mave":
            val = self.get("paths", "mave_python")
            if val:
                return str(Path(val).expanduser())
        elif which == "sr":
            val = self.get("paths", "sr_python")
            if val:
                return str(Path(val).expanduser())
        return sys.executable

    def resolve_mave_pipeline(self) -> Path | None:
        explicit = self.get("paths", "mave_root")
        candidates = []
        if explicit:
            p = Path(explicit).expanduser()
            candidates.extend([p, p / "code" / "pipeline"])
        candidates.append(self.repo_root / "third_party" / "MAVE" / "code" / "pipeline")
        for c in candidates:
            if (c / "run_one.py").is_file():
                return c.resolve()
        return None


def load_config(config_path: str | Path | None = None) -> VecodeConfig:
    repo_root = find_repo_root()
    merged = _deep_merge({}, DEFAULT_CONFIG)

    search_paths: list[Path] = []
    if config_path:
        search_paths.append(Path(config_path).expanduser())
    elif os.environ.get("VECODE_CONFIG"):
        search_paths.append(Path(os.environ["VECODE_CONFIG"]).expanduser())
    else:
        search_paths.extend([
            Path.cwd() / "vecode.yaml",
            Path.cwd() / "vecode.local.yaml",
            repo_root / "vecode.yaml",
            Path.home() / ".config" / "vecode" / "config.yaml",
        ])

    loaded_file: Path | None = None
    explicit_keys: set[tuple[str, str]] = set()
    for cand in search_paths:
        if cand.is_file():
            raw_text = cand.read_text(encoding="utf-8")
            if cand.suffix.lower() == ".json":
                raw = json.loads(raw_text) or {}
            elif yaml is not None:
                raw = yaml.safe_load(raw_text) or {}
            else:
                raise RuntimeError(f"Found {cand} but PyYAML is not installed (`pip install pyyaml`).")
            if isinstance(raw, dict):
                for sec, sec_vals in raw.items():
                    if isinstance(sec_vals, dict):
                        for k, v in sec_vals.items():
                            if v is not None:
                                explicit_keys.add((str(sec), str(k)))
                merged = _deep_merge(merged, raw)
                loaded_file = cand.resolve()
                break

    for env_names, section, key in ENV_MAP:
        for ename in env_names:
            val = os.environ.get(ename)
            if val is not None and val != "":
                merged[section][key] = val
                explicit_keys.add((section, key))
                break

    # Numeric / boolean env overrides
    for ename, key, caster in (
        ("RENDER_VIDEO_MAX_CALLS", "max_renders", int),
        ("EDIT_FIRST_MAX_CALLS", "max_image_edits", int),
        ("RENDER_VIDEO_SP_SIZE", "sp_size", int),
        ("VECODE_RENDER_STEPS", "render_steps", int),
        ("VECODE_STRUCTURE_UNTIL", "default_structure_until", float),
    ):
        val = os.environ.get(ename)
        if val:
            try:
                merged["defaults"][key] = caster(val)
                explicit_keys.add(("defaults", key))
            except ValueError:
                pass

    for ename, key in (
        ("VECODE_KEEP_AUDIO", "keep_audio"),
        ("VECODE_NATIVE_AUDIO", "native_audio"),
    ):
        val = os.environ.get(ename)
        if val is not None and val != "":
            merged["defaults"][key] = val.strip().lower() in ("1", "true", "yes", "on")
            explicit_keys.add(("defaults", key))

    return VecodeConfig(data=merged, repo_root=repo_root, config_file=loaded_file, explicit_keys=explicit_keys)
