#!/usr/bin/env python3
"""Multi-turn stateful editing & partial rollback experiment runner (`lazy_ir` vs `cascaded`).

Compares:
  1. `lazy_ir`: Mutates the versioned 3D IR across turns (including exact IR rollback of an earlier
     turn) and compiles V0 -> V_final in a single neural render pass (zero cascaded drift).
  2. `cascaded`: Sequentially renders pixels turn-by-turn (V0 -> V1 -> V2 -> V3 -> V4) as a baseline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vecode.config import load_config
from vecode.core.harness import run_edit_case


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Multi-turn stateful editing & partial rollback experiment runner.")
    ap.add_argument("--suite", required=True, help="JSON suite of multi-turn tasks")
    ap.add_argument("--mave-root", required=True, help="Root containing Phase 1 MAVE scenes")
    ap.add_argument("--out-root", required=True, help="Output root directory")
    ap.add_argument("--mode", choices=("lazy_ir", "cascaded"), required=True)
    default_agent = cfg.get("defaults", "agent", "codex")
    ap.add_argument("--agent", default="codex" if default_agent == "auto" else default_agent)
    ap.add_argument("--model", default=cfg.get("defaults", "agent_model", "") or "deepseek-v4.1-flash-1214")
    ap.add_argument("--renderer", default=cfg.get("defaults", "renderer", "h3"))
    ap.add_argument("--image-backend", default="minimax-h3-image")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--reasoning-effort", default="high")
    args = ap.parse_args()

    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    mine = [x for i, x in enumerate(suite) if i % args.world_size == args.rank]
    mave_root = Path(args.mave_root)
    out_root = Path(args.out_root) / args.mode
    out_root.mkdir(parents=True, exist_ok=True)

    for item in mine:
        cid = item["case_id"]
        orig_cid = item["orig_case_id"]
        t1, t2, t3, t4 = [t["instruction"] for t in item["turns"]]
        if args.mode == "lazy_ir":
            stages = [
                ("t3_all", f"Apply ALL THREE edits simultaneously to the original video: (1) {t1} (2) {t2} (3) {t3}", None),
                ("t4_rollback", f"Apply BOTH active edits directly to the original video (Turn 2 '{t2}' was rolled back in the IR): (1) {t1} (2) {t3}", None),
            ]
        else:
            stages = [("t1", t1, None), ("t2", t2, "t1"), ("t3", t3, "t2"), ("t4_rollback", t4, "t3")]

        base_mave = mave_root / orig_cid
        prev_mp4 = Path(item["source_video_720p"])
        prev_blend = base_mave / "scene.blend"
        prev_wm = base_mave / "whitemodel.mp4"

        for st_name, instr, prior_stage in stages:
            sub_id = f"{cid}__{st_name}"
            if args.mode == "cascaded" and prior_stage is not None:
                prev_sub = f"{cid}__{prior_stage}"
                cand_mp4 = out_root / "rendered" / prev_sub / "final.mp4"
                if not cand_mp4.is_file():
                    print(f"[SKIP] {sub_id}: missing prior {cand_mp4}", flush=True)
                    break
                prev_mp4 = cand_mp4
                prior_ed = out_root / "edited" / prev_sub
                if (prior_ed / "edited_scene.blend").is_file() and (prior_ed / "edited_whitemodel.mp4").is_file():
                    prev_blend = prior_ed / "edited_scene.blend"
                    prev_wm = prior_ed / "edited_whitemodel.mp4"

            run_edit_case(
                case={"case_id": sub_id, "edit_prompt": instr, "category": "multiturn", "subcategory": st_name},
                scene_blend=prev_blend,
                orig_whitemodel=prev_wm,
                work_dir=out_root / "edited" / sub_id,
                render_case_dir=out_root / "rendered" / sub_id,
                source_video=prev_mp4,
                agent=args.agent,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                renderer=args.renderer,
                image_backend=args.image_backend,
                max_renders=1,
                gpu=args.gpu,
                cfg=cfg,
            )


if __name__ == "__main__":
    main()
