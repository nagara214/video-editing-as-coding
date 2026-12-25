"""Transparent preflight detection & 1-Key auto-pairing for `vecode`.

Design principle:
  - Explicit user flags (e.g. `--recon-backend mave`, `--renderer h3`) are NEVER silently downgraded:
    if a required checkpoint/key is missing, raise an actionable error immediately before wasting time.
  - `auto` mode transparently detects available local checkpoints / API keys, pairs 1-Key platforms
    (MiniMax / Volcengine Ark / DashScope) for both first-frame editing and video rendering, and
    clearly announces the exact plan (including `export-pack` web-UI handoff when zero video keys exist).
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from vecode.config import VecodeConfig, load_config

_CLI_AGENT_BINARIES: tuple[tuple[str, str, str], ...] = (
    ("codex", "CODEX_BIN", "codex"),
    ("claude", "CLAUDE_BIN", "claude"),
    ("dsh", "DSH_BIN", "dsh"),
    ("zcode", "ZCODE_BIN", "zcode"),
    ("gemini", "GEMINI_BIN", "gemini"),
    ("opencode", "OPENCODE_BIN", "opencode"),
    ("qwen-code", "QWEN_CODE_BIN", "qwen"),
    ("kimi", "KIMI_BIN", "kimi"),
)


@dataclass
class RuntimePlan:
    recon_backend: str
    recon_note: str
    image_backend: str
    image_note: str
    renderer: str
    renderer_note: str
    agent: str = ""
    agent_note: str = ""
    warnings: list[str] = field(default_factory=list)


def _has_dir(val: str) -> bool:
    return bool(val and Path(val).expanduser().is_dir())


def _has_file(val: str) -> bool:
    return bool(val and Path(val).expanduser().is_file())


def _find_cli_agent(env_var: str, default_bin: str) -> str | None:
    explicit = os.environ.get(env_var, "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_file():
            return str(p)
        found = shutil.which(explicit)
        if found:
            return found
        return None
    return shutil.which(default_bin)


def resolve_agent_backend(agent: str = "auto", custom_agent_cmd: str = "") -> tuple[str, str]:
    """Resolve coding agent driver (`auto` probes installed CLIs / API keys; explicit flags fail fast)."""
    norm = (agent or "auto").strip().lower()
    has_openai_loop = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("DEEPSEEK_API_KEY"))
    has_custom = bool((custom_agent_cmd or os.environ.get("VECODE_AGENT_CMD", "")).strip())

    if norm == "auto":
        for name, env_var, bin_name in _CLI_AGENT_BINARIES:
            found = _find_cli_agent(env_var, bin_name)
            if found:
                return name, f"detected `{name}` CLI at {found}"
        if has_openai_loop:
            return "openai-api", "OPENAI_API_KEY / DEEPSEEK_API_KEY detected -> built-in multimodal loop"
        if has_custom:
            return "custom-cmd", "VECODE_AGENT_CMD detected"
        raise RuntimeError(
            "No headless coding agent CLI or API key detected for `--agent auto`. "
            "Install one of (`codex`, `claude`, `dsh`, `zcode`, `gemini`, `opencode`, `qwen`, `kimi`), "
            "or set `OPENAI_API_KEY` / `DEEPSEEK_API_KEY` for `--agent openai-api`, "
            "or use `vecode` directly as a Skill / MCP inside Antigravity, Cursor, or Claude Desktop."
        )

    cli_map = {name: (env_var, bin_name) for name, env_var, bin_name in _CLI_AGENT_BINARIES}
    if norm in cli_map:
        env_var, bin_name = cli_map[norm]
        found = _find_cli_agent(env_var, bin_name)
        if found:
            return norm, f"explicit `{norm}` ({found})"
        if norm == "dsh" and shutil.which("npx"):
            return "dsh", "explicit `dsh` (via `npx -y @deepseek-ai/dsh --profile headless`)"
        raise RuntimeError(
            f"Explicit `--agent {norm}` requested, but `{bin_name}` was not found on PATH (and `{env_var}` is unset). "
            f"Install `{bin_name}`, set `{env_var}`, or use `--agent auto` / `--agent openai-api`."
        )
    if norm == "openai-api":
        if not has_openai_loop:
            raise RuntimeError("Explicit `--agent openai-api` requires `OPENAI_API_KEY` or `DEEPSEEK_API_KEY`.")
        return "openai-api", "explicit `openai-api`"
    if norm == "custom-cmd":
        if not has_custom:
            raise RuntimeError("Explicit `--agent custom-cmd` requires `--agent-cmd` or `VECODE_AGENT_CMD`.")
        return "custom-cmd", "explicit `custom-cmd`"
    raise RuntimeError(f"Unsupported `--agent {agent}`.")


def resolve_runtime_plan(
    *,
    recon_backend: str = "auto",
    renderer: str = "auto",
    image_backend: str = "auto",
    agent: str = "",
    custom_agent_cmd: str = "",
    has_existing_blend: bool = False,
    inner_only: bool = False,
    cfg: VecodeConfig | None = None,
) -> RuntimePlan:
    cfg = cfg or load_config()
    warnings: list[str] = []

    res_agent, agent_note = ("", "")
    if agent:
        res_agent, agent_note = resolve_agent_backend(agent=agent, custom_agent_cmd=custom_agent_cmd)

    mave_ok = cfg.resolve_mave_pipeline() is not None
    local_h3_ok = _has_dir(cfg.get("models", "minimax_h3_dir", ""))
    local_solar_ok = _has_dir(cfg.get("models", "solar_root", "")) and _has_file(cfg.get("models", "solar_control_lora", "")) and local_h3_ok
    local_solar_4step_ok = local_solar_ok and _has_file(cfg.get("models", "solar_dmd_lora", ""))
    local_h3_img_ok = _has_dir(cfg.get("models", "minimax_h3_image_dir", ""))

    has_minimax = bool(os.environ.get("MINIMAX_API_KEY"))
    has_dashscope = bool(os.environ.get("DASHSCOPE_API_KEY"))
    has_ark = bool(os.environ.get("ARK_API_KEY") or os.environ.get("SEEDANCE_API_KEY"))
    has_seedream = bool(os.environ.get("ARK_API_KEY") or os.environ.get("SEEDREAM_API_KEY"))
    has_kling = bool(os.environ.get("KLING_API_KEY"))
    has_magi = bool(os.environ.get("MAGI_API_KEY") or os.environ.get("WAVESPEED_API_KEY"))
    has_fal = bool(os.environ.get("FAL_KEY"))
    has_runway = bool(os.environ.get("RUNWAY_API_KEY"))
    has_openai = bool(os.environ.get("OPENAI_API_KEY"))
    has_bfl = bool(os.environ.get("BFL_API_KEY"))
    has_gemini = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))

    # 1. Phase 1: 3D Scene Lifting
    if has_existing_blend:
        res_recon = "existing-blend"
        recon_note = "reusing provided .blend scene (skipping Phase 1)"
    elif recon_backend == "auto":
        if mave_ok:
            res_recon = "mave"
            recon_note = "MAVE detected locally -> automated 3D camera & object lifting"
        else:
            res_recon = "agent-direct"
            recon_note = "MAVE not installed -> Coding Agent builds coarse white-model .blend directly (install MAVE for automated 3D tracking on complex scenes)"
    elif recon_backend == "mave":
        if not mave_ok:
            raise RuntimeError(
                "Explicit `--recon-backend mave` requested, but MAVE is not installed. "
                "Install MAVE into `third_party/MAVE` (or set `MAVE_ROOT`), or pass `--recon-backend agent-direct` / `--blend scene.blend`."
            )
        res_recon = "mave"
        recon_note = "explicit MAVE pipeline"
    else:
        res_recon = recon_backend
        recon_note = "explicit direct agent coarse 3D modeling"

    # 2. Video Renderer
    if inner_only:
        res_renderer = "export-pack"
        renderer_note = "`--inner-only` enabled -> building 3D white-model + first frame + export_pack/ (no video API/GPU spend)"
    elif renderer == "auto":
        if local_h3_ok:
            res_renderer = "h3"
            renderer_note = "local MiniMax-H3 Ref2VA checkpoint detected (recommended default)"
        elif has_minimax:
            res_renderer = "h3-api"
            renderer_note = "MINIMAX_API_KEY detected -> MiniMax Hailuo H3 API"
        elif has_dashscope:
            res_renderer = "happywan-api"
            renderer_note = "DASHSCOPE_API_KEY detected -> Alibaba HappyWan API"
        elif has_ark:
            res_renderer = "seedance-api"
            renderer_note = "ARK_API_KEY detected -> ByteDance Seedance 2.5 API"
        elif has_kling:
            res_renderer = "kling-api"
            renderer_note = "KLING_API_KEY detected -> Kling 4.0/4.5 Omni API"
        elif has_magi:
            res_renderer = "magi2-api"
            renderer_note = "MAGI_API_KEY / WAVESPEED_API_KEY detected -> Sand.ai MAGI-2 API"
        elif has_fal:
            res_renderer = "h3-api"
            renderer_note = "FAL_KEY detected -> MiniMax H3 Ref2V via fal.ai"
        elif has_runway:
            res_renderer = "runway-api"
            renderer_note = "RUNWAY_API_KEY detected -> Runway Gen-4.5 / Veo 3.1 API"
        else:
            res_renderer = "export-pack"
            renderer_note = (
                "no local video GPU weights or video API key detected -> will export `export_pack/` "
                "(edited_whitemodel.mp4 + first_frame.png + prompt_ready.txt) for Hailuo / Jimeng / Kling / HappyWan web UIs"
            )
    else:
        # Strict validation on explicit renderer choices
        if renderer == "h3" and not local_h3_ok:
            raise RuntimeError(
                "Explicit `--renderer h3` requires `MINIMAX_H3_DIR`. "
                "Set it in env/vecode.yaml, or switch to `--renderer h3-api` / `--renderer auto` / `--renderer export-pack`."
            )
        if renderer == "solar" and not local_solar_ok:
            raise RuntimeError(
                "Explicit `--renderer solar` requires `MINIMAX_H3_DIR`, `SOLAR_ROOT`, and `SOLAR_CONTROL_LORA`."
            )
        if renderer == "solar-4step" and not local_solar_4step_ok:
            raise RuntimeError(
                "Explicit `--renderer solar-4step` requires `MINIMAX_H3_DIR`, `SOLAR_ROOT`, `SOLAR_CONTROL_LORA`, and `SOLAR_DMD_LORA`."
            )
        if renderer == "h3-api" and not (has_minimax or has_fal):
            raise RuntimeError("Explicit `--renderer h3-api` requires `MINIMAX_API_KEY` or `FAL_KEY`.")
        if renderer in ("happywan-api", "wan-r2v-api") and not has_dashscope:
            raise RuntimeError(f"Explicit `--renderer {renderer}` requires `DASHSCOPE_API_KEY`.")
        if renderer == "seedance-api" and not has_ark:
            raise RuntimeError("Explicit `--renderer seedance-api` requires `ARK_API_KEY` or `SEEDANCE_API_KEY`.")
        if renderer == "kling-api" and not has_kling:
            raise RuntimeError("Explicit `--renderer kling-api` requires `KLING_API_KEY`.")
        if renderer == "magi2-api" and not (has_magi or has_fal):
            raise RuntimeError("Explicit `--renderer magi2-api` requires `MAGI_API_KEY` / `WAVESPEED_API_KEY` or `FAL_KEY`.")
        if renderer == "wan-vace-api" and not has_fal:
            raise RuntimeError("Explicit `--renderer wan-vace-api` requires `FAL_KEY`.")
        if renderer == "runway-api" and not has_runway:
            raise RuntimeError("Explicit `--renderer runway-api` requires `RUNWAY_API_KEY`.")
        res_renderer = renderer
        renderer_note = f"explicit `{renderer}`"

    # 3. First-Frame Image Editor (1-Key auto-pairing with video platform when `--image-backend auto`)
    if image_backend == "auto":
        if local_h3_img_ok:
            res_img = "minimax-h3-image"
            img_note = "local MiniMax-H3-Image checkpoint detected"
        elif res_renderer == "h3-api" and has_minimax:
            res_img = "h3-image-api"
            img_note = "1-Key pairing via MINIMAX_API_KEY -> MiniMax H3-Image API"
        elif res_renderer == "seedance-api" and has_seedream:
            res_img = "seedream-api"
            img_note = "1-Key pairing via ARK_API_KEY -> Seedream 5.5 API"
        elif res_renderer in ("happywan-api", "wan-r2v-api") and has_dashscope:
            res_img = "qwen-image-2.0-api"
            img_note = "1-Key pairing via DASHSCOPE_API_KEY -> Qwen-Image-2.0-Pro API"
        elif has_minimax:
            res_img = "h3-image-api"
            img_note = "MINIMAX_API_KEY detected -> MiniMax H3-Image API"
        elif has_seedream:
            res_img = "seedream-api"
            img_note = "ARK_API_KEY / SEEDREAM_API_KEY detected -> Seedream 5.5 API"
        elif has_dashscope:
            res_img = "qwen-image-2.0-api"
            img_note = "DASHSCOPE_API_KEY detected -> Qwen-Image-2.0-Pro API"
        elif has_openai:
            res_img = "openai-image-api"
            img_note = "OPENAI_API_KEY detected -> GPT Image 2.6 API"
        elif has_bfl:
            res_img = "flux2-api"
            img_note = "BFL_API_KEY detected -> FLUX.2 Pro/Max API"
        elif has_gemini:
            res_img = "gemini-image-api"
            img_note = "GEMINI_API_KEY detected -> Nano Banana 3 API"
        else:
            res_img = "manual"
            img_note = (
                "no image-edit API/checkpoint detected -> reuses orig_first.png for motion/camera-only edits, "
                "or exports `first_frame_prompt.txt` for external editing (or pass `--image-backend native` if your agent has built-in image editing)"
            )
    else:
        # Strict validation on explicit image-backend choices (never silently downgrade!)
        if image_backend in ("minimax-h3-image", "minimax_h3_image") and not local_h3_img_ok:
            raise RuntimeError(
                "Explicit `--image-backend minimax-h3-image` requires `MINIMAX_H3_IMAGE_DIR`. "
                "Set it in env/vecode.yaml, or switch to `--image-backend native` / `--image-backend auto`."
            )
        if image_backend == "h3-image-api" and not has_minimax:
            raise RuntimeError("Explicit `--image-backend h3-image-api` requires `MINIMAX_API_KEY`.")
        if image_backend == "seedream-api" and not has_seedream:
            raise RuntimeError("Explicit `--image-backend seedream-api` requires `ARK_API_KEY` or `SEEDREAM_API_KEY`.")
        if image_backend == "qwen-image-2.0-api" and not has_dashscope:
            raise RuntimeError("Explicit `--image-backend qwen-image-2.0-api` requires `DASHSCOPE_API_KEY`.")
        if image_backend == "openai-image-api" and not has_openai:
            raise RuntimeError("Explicit `--image-backend openai-image-api` requires `OPENAI_API_KEY`.")
        if image_backend == "flux2-api" and not has_bfl:
            raise RuntimeError("Explicit `--image-backend flux2-api` requires `BFL_API_KEY`.")
        if image_backend == "gemini-image-api" and not has_gemini:
            raise RuntimeError("Explicit `--image-backend gemini-image-api` requires `GEMINI_API_KEY` or `GOOGLE_API_KEY`.")
        res_img = image_backend
        img_note = (
            "using host agent's built-in image editing tool (no extra image API needed)"
            if image_backend == "native"
            else f"explicit `{image_backend}`"
        )

    return RuntimePlan(
        recon_backend=res_recon,
        recon_note=recon_note,
        image_backend=res_img,
        image_note=img_note,
        renderer=res_renderer,
        renderer_note=renderer_note,
        agent=res_agent,
        agent_note=agent_note,
        warnings=warnings,
    )


def format_preflight_plan(plan: RuntimePlan) -> str:
    lines = ["=== vecode Preflight Plan ==="]
    if plan.agent:
        lines.append(f"  • Coding Agent     : {plan.agent} — {plan.agent_note}")
    lines.extend([
        f"  • 3D Scene Lifting : {plan.recon_backend} — {plan.recon_note}",
        f"  • First-Frame Edit : {plan.image_backend} — {plan.image_note}",
        f"  • Video Renderer   : {plan.renderer} — {plan.renderer_note}",
    ])
    for w in plan.warnings:
        lines.append(f"  ! Warning          : {w}")
    return "\n".join(lines)
