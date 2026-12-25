"""Phase 1 (MAVE) standalone single-video and shard-safe batch 3D scene reconstruction runner.

Preserves the verified default budget (900s target / 1800s hard limit) and removes all hardcoded cluster paths.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from vecode.config import VecodeConfig, load_config
from vecode.media import ensure_720p, extract_first_frame


def _mave_env(mave_pipe: Path, gpu: str) -> dict[str, str]:
    env_sh = mave_pipe / "env.sh"
    if env_sh.is_file():
        out = subprocess.check_output(["bash", "-c", f"source '{env_sh}' && env -0"])
        env = dict(item.split("=", 1) for item in out.decode("utf-8", errors="ignore").split("\0") if "=" in item)
    else:
        env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["WHITEBOX_GPU"] = str(gpu)
    return env


def reconstruct_single_with_mave(
    *,
    source_video: Path,
    out_dir: Path,
    case_id: str | None = None,
    gpu: str = "0",
    harness: str = "codex",
    model: str = "deepseek-v4.1-flash-1214",
    mave_target: float = 900.0,
    mave_limit: float = 1800.0,
    force: bool = False,
    cfg: VecodeConfig | None = None,
) -> Path:
    """Lift a single source video into `out_dir/{scene.blend, whitemodel.mp4}` via MAVE."""
    cfg = cfg or load_config()
    mave_pipe = cfg.resolve_mave_pipeline()
    if mave_pipe is None:
        raise FileNotFoundError(
            "MAVE pipeline not found. Clone MAVE into `third_party/MAVE` or set `MAVE_ROOT`, "
            "or use `--recon-backend agent-direct` / `--blend scene.blend` for zero-MAVE operation."
        )
    mave_py = cfg.resolve_python("mave")
    iid = case_id or source_video.stem
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not force and (out_dir / "scene.blend").is_file() and (out_dir / "whitemodel.mp4").is_file():
        return out_dir
    if force:
        for stale in (out_dir / "scene.blend", out_dir / "whitemodel.mp4"):
            stale.unlink(missing_ok=True)

    with tempfile.TemporaryDirectory(prefix="vecode_mave_") as tmp:
        tmp_p = Path(tmp)
        v720 = tmp_p / f"{iid}.mp4"
        f0 = tmp_p / f"{iid}.png"
        ensure_720p(source_video, v720, cfg=cfg)
        extract_first_frame(v720, f0, cfg=cfg)
        vlist = tmp_p / "list.txt"
        vlist.write_text(f"{v720}\n", encoding="utf-8")
        prep_dir = tmp_p / "prepared"
        mave_stage_out = tmp_p / "mave_out"
        mave_stage_out.mkdir(parents=True, exist_ok=True)
        env_m = _mave_env(mave_pipe, gpu)
        env_obs = dict(env_m)
        env_obs.pop("CUDA_VISIBLE_DEVICES", None)

        subprocess.run([
            mave_py, str(mave_pipe / "observe" / "run.py"),
            "--list", str(vlist),
            "--out", str(prep_dir),
            "--gpus", str(gpu),
        ], env=env_obs, check=True)

        subprocess.run([
            mave_py, str(mave_pipe / "run_one.py"),
            "--case", iid,
            "--harness", harness,
            "--model", model,
            "--gpu", str(gpu),
            "--data-root", str(prep_dir),
            "--out-root", str(mave_stage_out),
            "--target", str(mave_target),
            "--limit", str(mave_limit),
        ], env=env_m, check=True)

        produced = mave_stage_out / iid
        if (produced / "scene.blend").is_file() and (produced / "whitemodel.mp4").is_file():
            for child in produced.iterdir():
                dst = out_dir / child.name
                if dst.exists():
                    if dst.is_dir():
                        shutil.rmtree(dst)
                    else:
                        dst.unlink()
                shutil.move(str(child), str(dst))

    if not ((out_dir / "scene.blend").is_file() and (out_dir / "whitemodel.mp4").is_file()):
        raise RuntimeError(f"MAVE did not produce scene.blend + whitemodel.mp4 in {out_dir}")
    return out_dir


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Phase 1 (MAVE) shard-safe 3D scene reconstruction runner.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--shared-mave-out", default="")
    ap.add_argument("--shared-prep", default="")
    ap.add_argument("--shared-720p", default="")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--shard-tag", required=True)
    ap.add_argument("--wave-size", type=int, default=4)
    ap.add_argument("--harness", default="codex")
    ap.add_argument("--model", default=cfg.get("defaults", "agent_model", "deepseek-v4.1-flash-1214"))
    ap.add_argument("--mave-target", type=float, default=float(cfg.get("defaults", "mave_target_sec", 900.0)))
    ap.add_argument("--mave-limit", type=float, default=float(cfg.get("defaults", "mave_limit_sec", 1800.0)))
    ap.add_argument("--max-duration", type=float, default=0.0)
    args = ap.parse_args()

    mave_pipe = cfg.resolve_mave_pipeline()
    if mave_pipe is None:
        raise FileNotFoundError("MAVE pipeline not found. Set `MAVE_ROOT` or clone MAVE into `third_party/MAVE`.")
    mave_py = cfg.resolve_python("mave")

    out_root = Path(args.out_root)
    vid_dir = Path(args.shared_720p) if args.shared_720p else (out_root / "videos_720p")
    f0_dir = out_root / "first_frames"
    prep_dir = out_root / "prepared_shards" / args.shard_tag
    shared_prep = Path(args.shared_prep) if args.shared_prep else (out_root / "prepared")
    mave_out = Path(args.shared_mave_out) if args.shared_mave_out else (out_root / "mave_out")
    tmp_dir = out_root / "tmp_lists"
    for d in (vid_dir, f0_dir, prep_dir, mave_out, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    items = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.max_duration > 0:
        items = [x for x in items if 0 < float(x.get("duration", 1.0)) <= args.max_duration]
    mine = [x for i, x in enumerate(items) if i % args.world_size == args.rank]

    def is_done(iid: str) -> bool:
        md = mave_out / iid
        return (md / "scene.blend").is_file() and (md / "whitemodel.mp4").is_file()

    def resolve_prep(iid: str) -> Path | None:
        if (shared_prep / iid / "data_ready.json").is_file():
            return shared_prep
        if (prep_dir / iid / "data_ready.json").is_file():
            return prep_dir
        return None

    todo = [x for x in mine if not is_done(x["item_id"])]
    print(f"[mave_only:{args.shard_tag}] rank={args.rank}/{args.world_size} gpu={args.gpu} mine={len(mine)} todo={len(todo)}", flush=True)
    if not todo:
        return

    env_m = _mave_env(mave_pipe, args.gpu)
    ok_cnt, fail_cnt = 0, 0
    for wi in range(0, len(todo), args.wave_size):
        wave = [x for x in todo[wi : wi + args.wave_size] if not is_done(x["item_id"])]
        if not wave:
            continue
        prepped_wave = []
        for x in wave:
            iid = x["item_id"]
            v720 = vid_dir / f"{iid}.mp4"
            f0 = f0_dir / f"{iid}.png"
            try:
                ensure_720p(Path(x["source_video_orig"]), v720, cfg=cfg)
                extract_first_frame(v720, f0, cfg=cfg)
                prepped_wave.append((iid, v720))
            except Exception as e:
                print(f"[ERROR] ffmpeg failed for {iid}: {e}", flush=True)
                fail_cnt += 1

        need_obs = [(iid, v720) for iid, v720 in prepped_wave if resolve_prep(iid) is None]
        if need_obs:
            t0 = time.perf_counter()
            vlist = tmp_dir / f"obs_{args.shard_tag}_{int(t0)}.txt"
            vlist.write_text("\n".join(str(v) for _, v in need_obs) + "\n", encoding="utf-8")
            env_obs = dict(env_m)
            env_obs.pop("CUDA_VISIBLE_DEVICES", None)
            subprocess.run([
                mave_py, str(mave_pipe / "observe" / "run.py"),
                "--list", str(vlist),
                "--out", str(prep_dir),
                "--gpus", str(args.gpu),
            ], env=env_obs, check=False)

        for iid, _ in prepped_wave:
            if is_done(iid):
                ok_cnt += 1
                continue
            pdir = resolve_prep(iid)
            if pdir is None:
                fail_cnt += 1
                continue
            success = False
            for attempt in (1, 2):
                t0 = time.perf_counter()
                rc = subprocess.run([
                    mave_py, str(mave_pipe / "run_one.py"),
                    "--case", iid,
                    "--harness", args.harness,
                    "--model", args.model,
                    "--gpu", str(args.gpu),
                    "--data-root", str(pdir),
                    "--out-root", str(mave_out),
                    "--target", str(args.mave_target),
                    "--limit", str(args.mave_limit),
                ], env=env_m, check=False).returncode
                if is_done(iid):
                    print(f"[OK] {iid} in {time.perf_counter() - t0:.1f}s (attempt {attempt})", flush=True)
                    success = True
                    ok_cnt += 1
                    break
                print(f"[WARN] {iid} failed rc={rc} (attempt {attempt})", flush=True)
                if attempt == 1:
                    time.sleep(30)
            if not success:
                fail_cnt += 1
    print(f"=== [mave_only:{args.shard_tag}] DONE ok={ok_cnt} fail={fail_cnt} ===", flush=True)


if __name__ == "__main__":
    main()
