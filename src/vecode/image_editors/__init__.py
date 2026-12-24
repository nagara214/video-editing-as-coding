"""Unified first-frame image editor dispatcher (supports native agent tools, local models, and optional APIs)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from vecode.config import VecodeConfig, load_config
from vecode.image_editors.api_editors import run_api_image_editor
from vecode.image_editors.local_flux2 import run_flux2_local
from vecode.image_editors.local_h3_image import run_minimax_h3_image
from vecode.image_editors.local_qwen21 import run_qwen_image_21

IMAGE_BACKENDS = (
    "native",
    "manual",
    "minimax-h3-image",
    "minimax_h3_image",  # legacy alias
    "qwen-image-2.1",
    "qwen",              # alias -> qwen-image-2.1
    "flux2",
    "openai-image-api",
    "seedream-api",
    "flux2-api",
    "gemini-image-api",
    "h3-image-api",
    "qwen-image-2.0-api",
    "custom-cmd",
)


def edit_first_frame(
    *,
    source: Path,
    prompt: str,
    out: Path,
    backend: str = "minimax-h3-image",
    blockout: Path | None = None,
    refs: list[Path] | None = None,
    seed: int = 0,
    steps: int = 40,
    min_area: int = 4194304,
    true_cfg_scale: float = 1.0,
    device: str = "cuda:0",
    max_calls: int | None = None,
    counter_dir: Path | None = None,
    custom_cmd: str = "",
    cfg: VecodeConfig | None = None,
) -> Path:
    cfg = cfg or load_config()
    norm = backend.strip().lower()
    if norm == "auto":
        from vecode.preflight import resolve_runtime_plan

        norm = resolve_runtime_plan(image_backend="auto", has_existing_blend=True, cfg=cfg).image_backend
    if norm == "native":
        raise RuntimeError(
            "Image backend is set to `native`: use your host agent's built-in image editing/generation tool "
            "directly to produce `edited_first.png` (from `orig_first.png` + any `--refs`), or pass an explicit "
            "CLI backend (`--backend minimax-h3-image | qwen-image-2.1 | flux2 | h3-image-api | seedream-api | openai-image-api`)."
        )
    if norm == "manual":
        prompt_out = out.parent / "export_pack" / "first_frame_prompt.txt"
        prompt_out.parent.mkdir(parents=True, exist_ok=True)
        prompt_out.write_text(
            "Manual First-Frame Edit Prompt\n"
            "==============================\n"
            f"Source image: {source}\n"
            f"Save edited result to: {out}\n\n"
            f"{prompt}\n",
            encoding="utf-8",
        )
        print(f"MANUAL_FIRST_FRAME_PROMPT_SAVED: {prompt_out}", flush=True)
        return prompt_out

    if max_calls is not None and max_calls > 0:
        cdir = (counter_dir or out.parent).resolve()
        ctr = cdir / ".edit_first_frame_calls.count"
        cur = int(ctr.read_text(encoding="utf-8").strip()) if ctr.is_file() else 0
        if cur >= max_calls:
            raise RuntimeError(
                f"edit_first_frame budget exhausted ({cur}/{max_calls} calls). Pick your best existing edited image and continue."
            )
        ctr.parent.mkdir(parents=True, exist_ok=True)
        ctr.write_text(str(cur + 1), encoding="utf-8")

    if norm in ("minimax-h3-image", "minimax_h3_image", "h3"):
        return run_minimax_h3_image(
            source_path=str(source),
            blockout_path=str(blockout) if blockout else "",
            prompt=prompt,
            out_path=str(out),
            refs=[str(r) for r in (refs or [])],
            seed=seed,
            min_area=min_area,
            device=device,
            cfg=cfg,
        )
    if norm in ("qwen-image-2.1", "qwen", "qwen21"):
        return run_qwen_image_21(
            source_path=str(source),
            prompt=prompt,
            out_path=str(out),
            blockout_path=str(blockout) if blockout else "",
            refs=[str(r) for r in (refs or [])],
            steps=steps,
            true_cfg_scale=true_cfg_scale,
            seed=seed,
            device=device,
            cfg=cfg,
        )
    if norm in ("flux2", "flux.2"):
        return run_flux2_local(
            source_path=str(source),
            prompt=prompt,
            out_path=str(out),
            blockout_path=str(blockout) if blockout else "",
            refs=[str(r) for r in (refs or [])],
            steps=steps,
            seed=seed,
            device=device,
            cfg=cfg,
        )
    return run_api_image_editor(
        backend=norm,
        source_path=source,
        prompt=prompt,
        out_path=out,
        refs=refs,
        custom_cmd=custom_cmd,
        cfg=cfg,
    )


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="First-frame image editing tool (MiniMax-H3-Image, Qwen-Image-2.1, or optional cloud APIs).")
    ap.add_argument("--source", required=True, help="Original video first frame (PNG/JPG)")
    ap.add_argument("--blockout", default="", help="Optional blockout frame (not recommended for grey clay)")
    ap.add_argument("--refs", nargs="*", default=[], help="Optional extra reference image(s)")
    ap.add_argument("--prompt", required=True, help="Detailed English editing instruction")
    ap.add_argument("--out", required=True, help="Output edited first frame path (PNG)")
    ap.add_argument("--backend", default=cfg.get("defaults", "image_backend", "minimax-h3-image"), choices=("auto",) + IMAGE_BACKENDS)
    ap.add_argument("--min-area", type=int, default=4194304)
    ap.add_argument("--steps", type=int, default=40, help="Inference steps for Qwen-Image-2.1 (default 40)")
    ap.add_argument("--true-cfg-scale", type=float, default=1.0, help="CFG scale for Qwen-Image-2.1 (>1 enables negative prompt)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-calls", type=int, default=int(os.environ.get("EDIT_FIRST_MAX_CALLS", "0")))
    ap.add_argument("--image-cmd", default="", help="Shell template for --backend custom-cmd")
    args = ap.parse_args(argv)

    try:
        edit_first_frame(
            source=Path(args.source).resolve(),
            prompt=args.prompt,
            out=Path(args.out).resolve(),
            backend=args.backend,
            blockout=Path(args.blockout).resolve() if args.blockout else None,
            refs=[Path(r).resolve() for r in (args.refs or [])],
            seed=args.seed,
            steps=args.steps,
            min_area=args.min_area,
            true_cfg_scale=args.true_cfg_scale,
            device=args.device,
            max_calls=args.max_calls if args.max_calls > 0 else None,
            counter_dir=Path.cwd(),
            custom_cmd=args.image_cmd,
            cfg=cfg,
        )
    except RuntimeError as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(2 if "budget exhausted" in str(e) else 1)


if __name__ == "__main__":
    main()
