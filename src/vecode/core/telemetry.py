"""Aggregate Harness v1 telemetry_v1.json files for experiment reporting."""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


def aggregate_telemetry(render_root: str | Path, manifest: str | Path | None = None) -> dict[str, Any]:
    cat_map: dict[str, str] = {}
    if manifest and Path(manifest).is_file():
        for x in json.loads(Path(manifest).read_text(encoding="utf-8")):
            cat_map[x["case_id"]] = x.get("category", "unknown")

    root = Path(render_root)
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/telemetry_v1.json"))]
    if not recs and (root / "telemetry_v1.json").is_file():
        recs = [json.loads((root / "telemetry_v1.json").read_text(encoding="utf-8"))]
    if not recs:
        return {"count": 0}

    n = len(recs)
    retried = sum(1 for r in recs if r.get("retried_after_render"))
    picked_r2 = sum(1 for r in recs if r.get("final_source") == "render_2.mp4")
    picked_r1_after_retry = sum(
        1 for r in recs if r.get("retried_after_render") and r.get("final_source") == "render_1.mp4"
    )
    timed_out = sum(1 for r in recs if r.get("timed_out"))
    fallback = sum(1 for r in recs if r.get("used_fallback_render"))
    ffmpeg_post = sum(1 for r in recs if r.get("used_ffmpeg_post"))
    elapsed = [r["elapsed_sec"] for r in recs if "elapsed_sec" in r]
    img_edits = [r.get("num_image_edits", 0) for r in recs]

    u1_bins: Counter[str] = Counter()
    u_cat: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        us = r.get("structure_untils") or []
        u1 = us[0] if us else -1.0
        if u1 >= 0.99:
            b = "1.0 (strict 3D)"
        elif u1 > 0.01:
            b = f"{u1:.2f} (relaxed)"
        elif u1 >= 0.0:
            b = "0.0 (no 3D I2V)"
        else:
            b = "none"
        u1_bins[b] += 1
        u_cat[cat_map.get(r["case_id"], "all")].append(u1)

    def _cat_stats(vs: list[float]) -> dict[str, Any]:
        valid = [v for v in vs if v >= 0]
        return {
            "count": len(vs),
            "mean_u1": round(statistics.mean(valid), 3) if valid else -1.0,
            "frac_relaxed": f"{sum(v < 0.99 for v in valid)}/{len(valid)}" if valid else "0/0",
        }

    return {
        "count": n,
        "avg_elapsed_min": round(statistics.mean(elapsed) / 60.0, 2) if elapsed else 0.0,
        "median_elapsed_min": round(statistics.median(elapsed) / 60.0, 2) if elapsed else 0.0,
        "max_elapsed_min": round(max(elapsed) / 60.0, 2) if elapsed else 0.0,
        "avg_image_edits": round(statistics.mean(img_edits), 2) if img_edits else 0.0,
        "timed_out": timed_out,
        "fallback": fallback,
        "ffmpeg_post": ffmpeg_post,
        "retried": retried,
        "retried_pct": round(100.0 * retried / n, 1),
        "picked_r2": picked_r2,
        "picked_r1_after_retry": picked_r1_after_retry,
        "u1_bins": dict(u1_bins),
        "per_category": {
            c: _cat_stats(vs)
            for c, vs in sorted(u_cat.items())
        } if cat_map else {},
    }


def print_telemetry_summary(render_root: str | Path, manifest: str | Path | None = None) -> None:
    s = aggregate_telemetry(render_root, manifest)
    if s["count"] == 0:
        print("No telemetry_v1.json found.")
        return
    n = s["count"]
    print(f"=== Harness v1 Telemetry ({render_root}) n={n} ===")
    print(f"  Avg elapsed: {s['avg_elapsed_min']:.1f} min | Median: {s['median_elapsed_min']:.1f} min | Max: {s['max_elapsed_min']:.1f} min")
    print(f"  Avg image edits: {s['avg_image_edits']:.2f} | Timed out: {s['timed_out']} | Fallback render: {s['fallback']} | ffmpeg post: {s['ffmpeg_post']}")
    print(f"  Retried (Render #2): {s['retried']}/{n} ({s['retried_pct']:.1f}%) | Kept Render #2: {s['picked_r2']}/{s['retried'] or 1} | Reverted to #1: {s['picked_r1_after_retry']}/{s['retried'] or 1}")
    print(f"  Render #1 structure_until routing: {s['u1_bins']}")
    if s["per_category"]:
        print("\n  Per-category mean u1 (and count):")
        for c, info in s["per_category"].items():
            print(f"    {c:28s}: n={info['count']:3d}  mean_u1={info['mean_u1']:.3f}  frac_u<1={info['frac_relaxed']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Aggregate telemetry_v1.json across a rendered directory.")
    ap.add_argument("render_root")
    ap.add_argument("--manifest", default="")
    args = ap.parse_args()
    print_telemetry_summary(args.render_root, args.manifest or None)


if __name__ == "__main__":
    main()
