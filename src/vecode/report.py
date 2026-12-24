"""Generate a self-contained interactive HTML inspection report (`report.html`) for any run directory.

Features synchronized split-curtain white-model sliders (Source <-> Recon 3D and Edited <-> Edited 3D),
first-frame before/after preview, Blender `apply_edit.py` code viewer, caption, and telemetry summary.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any


def _rel(target: Path | None, base: Path) -> str:
    if not target or not target.is_file():
        return ""
    try:
        return os.path.relpath(target.resolve(), base.resolve()).replace("\\", "/")
    except ValueError:
        return target.resolve().as_uri()


def _pick_edited_video(run_dir: Path) -> Path | None:
    for cand in (
        run_dir / "final.mp4",
        run_dir / "renders" / "final_post.mp4",
        run_dir / "renders" / "render_2.mp4",
        run_dir / "renders" / "render_1.mp4",
    ):
        if cand.is_file() and cand.stat().st_size > 10_000:
            return cand
    return None


def generate_report(run_dir: str | Path, out_html: str | Path | None = None) -> Path:
    rdir = Path(run_dir).resolve()
    out_p = Path(out_html).resolve() if out_html else (rdir / "report.html")
    base = out_p.parent

    meta: dict[str, Any] = json.loads((rdir / "run_meta.json").read_text(encoding="utf-8")) if (rdir / "run_meta.json").is_file() else {}
    telem: dict[str, Any] = json.loads((rdir / "telemetry_v1.json").read_text(encoding="utf-8")) if (rdir / "telemetry_v1.json").is_file() else {}
    ed_res: dict[str, Any] = json.loads((rdir / "edit_result.json").read_text(encoding="utf-8")) if (rdir / "edit_result.json").is_file() else {}

    src_vid = _rel(rdir / "source_720p.mp4", base) or _rel(Path(meta.get("source_video", "")), base)
    orig_wm = _rel(rdir / "orig_whitemodel.mp4", base)
    edited_vid = _rel(_pick_edited_video(rdir), base)
    edited_wm = _rel(rdir / "edited_whitemodel.mp4", base)
    orig_f0 = _rel(rdir / "orig_first.png", base)
    edited_f0 = _rel(rdir / "edited_first.png", base)

    apply_py = (rdir / "apply_edit.py").read_text(encoding="utf-8", errors="replace") if (rdir / "apply_edit.py").is_file() else ""
    caption_txt = ""
    if (rdir / "caption.json").is_file():
        caption_txt = (rdir / "caption.json").read_text(encoding="utf-8", errors="replace")
    elif "free_caption" in ed_res:
        caption_txt = json.dumps(ed_res["free_caption"], indent=2, ensure_ascii=False)

    case_id = html.escape(str(meta.get("case_id") or telem.get("case_id") or rdir.name))
    instruction = html.escape(str(meta.get("edit_prompt") or ed_res.get("edit_prompt") or "(No instruction recorded)"))
    agent = html.escape(str(telem.get("agent") or meta.get("agent") or "-"))
    model = html.escape(str(telem.get("model") or meta.get("model") or "-"))
    renderer = html.escape(str(telem.get("renderer") or meta.get("renderer") or "-"))
    img_be = html.escape(str(telem.get("image_backend") or meta.get("image_backend") or "-"))
    elapsed = telem.get("elapsed_sec", "-")
    n_renders = telem.get("num_renders", 0)
    n_img = telem.get("num_image_edits", 0)
    blender_sum = html.escape(str(ed_res.get("blender_edit_summary") or ""))
    verify_notes = html.escape(str(ed_res.get("verification_notes") or ""))

    def _curtain_card(title: str, top_src: str, under_src: str, badge_top: str, badge_under: str, cid: str) -> str:
        if not top_src and not under_src:
            return f'<div class="card"><h3>{title}</h3><p class="empty">Video not available yet.</p></div>'
        primary = top_src or under_src
        has_split = bool(top_src and under_src)
        under_html = (
            f'<video class="vid-under" src="{html.escape(under_src)}" muted loop playsinline preload="metadata"></video>'
            if has_split else ""
        )
        slider_html = (
            f'<div class="divider" data-for="{cid}"><div class="handle">↔</div></div>'
            f'<span class="tag tag-l">{badge_top}</span><span class="tag tag-r">{badge_under}</span>'
            if has_split else f'<span class="tag tag-l">{badge_top if top_src else badge_under}</span>'
        )
        return f"""
        <div class="card">
          <h3>{title}</h3>
          <div class="stage" id="{cid}" data-split="50">
            {under_html}
            <video class="vid-top" src="{html.escape(primary)}" muted loop playsinline preload="metadata"></video>
            {slider_html}
          </div>
        </div>"""

    left_card = _curtain_card("Source ↔ Reconstructed 3D", src_vid, orig_wm, "Source", "Recon 3D", "curtain-src")
    right_card = _curtain_card(
        "Edited Result ↔ Edited 3D" if edited_vid else "Edited 3D White-Model (Inner-Loop Preview)",
        edited_vid,
        edited_wm,
        "Ours" if edited_vid else "Edited 3D",
        "Edited 3D",
        "curtain-out",
    )

    f0_section = ""
    if orig_f0 or edited_f0:
        f0_section = f"""
        <section class="panel">
          <h2>First-Frame Appearance IR</h2>
          <div class="grid-2">
            <figure><figcaption>Original First Frame</figcaption>{f'<img src="{html.escape(orig_f0)}">' if orig_f0 else '<p class="empty">N/A</p>'}</figure>
            <figure><figcaption>Edited First Frame</figcaption>{f'<img src="{html.escape(edited_f0)}">' if edited_f0 else '<p class="empty">Reused original first frame</p>'}</figure>
          </div>
        </section>"""

    code_section = f"""
        <section class="panel">
          <h2>3D Scene Edit Program (<code>apply_edit.py</code>)</h2>
          {f'<p class="note">{blender_sum}</p>' if blender_sum else ''}
          <pre><code>{html.escape(apply_py or '# Scene kept unchanged (pure appearance edit or no apply_edit.py written)')}</code></pre>
        </section>"""

    caption_section = f"""
        <section class="panel">
          <h2>Renderer Caption &amp; Verification</h2>
          {f'<p class="note"><strong>Visual Verification:</strong> {verify_notes}</p>' if verify_notes else ''}
          <pre><code>{html.escape(caption_txt or '{}')}</code></pre>
        </section>"""

    doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VE-Code Report — {case_id}</title>
  <style>
    :root {{ --bg:#0f141a; --card:#171e27; --ink:#eef2f6; --muted:#95a3b3; --accent:#58b4ff; --line:#283444; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--ink); line-height:1.5; }}
    main {{ max-width:1200px; margin:0 auto; padding:28px 20px 64px; }}
    header {{ margin-bottom:22px; }}
    h1 {{ margin:0 0 8px; font-size:22px; font-weight:700; }}
    h2 {{ margin:0 0 12px; font-size:16px; color:#d7e2ee; }}
    h3 {{ margin:0 0 10px; font-size:14px; color:var(--muted); font-weight:600; }}
    .instr {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; font-size:15px; }}
    .meta {{ display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }}
    .pill {{ background:#1d2733; border:1px solid var(--line); border-radius:999px; padding:3px 10px; font-size:12px; color:#c8d6e5; }}
    .controls {{ display:flex; align-items:center; gap:10px; margin:16px 0; }}
    button {{ background:var(--accent); color:#07131e; border:0; border-radius:8px; padding:7px 14px; font-weight:600; cursor:pointer; }}
    button.sec {{ background:#223041; color:var(--ink); }}
    .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(360px, 1fr)); gap:16px; }}
    .card, .panel {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px; margin-bottom:16px; }}
    .stage {{ position:relative; width:100%; aspect-ratio:16/9; background:#000; border-radius:8px; overflow:hidden; user-select:none; cursor:ew-resize; }}
    .stage video {{ position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }}
    .stage .vid-top {{ clip-path:inset(0 50% 0 0); }}
    .divider {{ position:absolute; top:0; bottom:0; left:50%; width:2px; background:#fff; transform:translateX(-1px); pointer-events:none; box-shadow:0 0 8px rgba(0,0,0,.7); }}
    .handle {{ position:absolute; top:50%; left:50%; transform:translate(-50%,-50%); width:28px; height:28px; border-radius:50%; background:#fff; color:#111; display:grid; place-items:center; font-size:13px; font-weight:700; }}
    .tag {{ position:absolute; bottom:8px; padding:2px 8px; border-radius:6px; font-size:11px; background:rgba(0,0,0,.65); color:#fff; pointer-events:none; }}
    .tag-l {{ left:8px; }} .tag-r {{ right:8px; }}
    figure {{ margin:0; }} figcaption {{ font-size:12px; color:var(--muted); margin-bottom:6px; }}
    figure img {{ width:100%; border-radius:8px; border:1px solid var(--line); display:block; }}
    pre {{ background:#0b1015; border:1px solid var(--line); border-radius:8px; padding:12px; overflow:auto; max-height:420px; font-size:12.5px; color:#d4e2f0; margin:0; }}
    .note {{ font-size:13px; color:#c8d6e5; margin:0 0 10px; }}
    .empty {{ color:var(--muted); font-size:13px; }}
  </style>
</head>
<body>
<main>
  <header>
    <h1>Video Editing as Coding — Run Report (<code>{case_id}</code>)</h1>
    <div class="instr"><strong>Instruction:</strong> {instruction}</div>
    <div class="meta">
      <span class="pill">Agent: {agent} ({model})</span>
      <span class="pill">Renderer: {renderer}</span>
      <span class="pill">First-Frame Editor: {img_be}</span>
      <span class="pill">Renders: {n_renders}</span>
      <span class="pill">Image Edits: {n_img}</span>
      <span class="pill">Elapsed: {elapsed}s</span>
    </div>
  </header>

  <div class="controls">
    <button id="btn-play">Play / Pause All</button>
    <button id="btn-restart" class="sec">Restart Sync</button>
    <span style="font-size:12px;color:var(--muted)">Drag the vertical divider on either panel to inspect the 3D scene program underneath.</span>
  </div>

  <div class="grid-2">
    {left_card}
    {right_card}
  </div>

  {f0_section}
  {code_section}
  {caption_section}
</main>
<script>
  const allVideos = Array.from(document.querySelectorAll('video'));
  document.getElementById('btn-play').onclick = () => {{
    const paused = allVideos.every(v => v.paused);
    allVideos.forEach(v => paused ? v.play().catch(()=>{{}}) : v.pause());
  }};
  document.getElementById('btn-restart').onclick = () => {{
    allVideos.forEach(v => {{ v.currentTime = 0; v.play().catch(()=>{{}}); }});
  }};
  document.querySelectorAll('.stage').forEach(stage => {{
    const topVid = stage.querySelector('.vid-top');
    const div = stage.querySelector('.divider');
    if (!div) return;
    const setSplit = pct => {{
      const p = Math.max(0, Math.min(100, pct));
      topVid.style.clipPath = `inset(0 ${{100 - p}}% 0 0)`;
      div.style.left = p + '%';
    }};
    setSplit(50);
    let dragging = false;
    const update = e => {{
      const rect = stage.getBoundingClientRect();
      const x = (e.touches ? e.touches[0].clientX : e.clientX) - rect.left;
      setSplit((x / Math.max(rect.width, 1)) * 100);
    }};
    stage.addEventListener('pointerdown', e => {{ dragging = true; update(e); }});
    window.addEventListener('pointermove', e => {{ if (dragging) update(e); }});
    window.addEventListener('pointerup', () => {{ dragging = false; }});
  }});
</script>
</body>
</html>
"""
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(doc, encoding="utf-8")
    return out_p
