"""Automated verification suite for `video-editing-as-coding` (`vecode`)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from vecode.agents.drivers import AGENT_DRIVERS, build_agent_command
from vecode.blender.render_blend import inspect_blend
from vecode.config import load_config
from vecode.core.prompt import build_edit_prompt
from vecode.doctor import run_doctor
from vecode.export_pack import build_export_pack
from vecode.image_editors.api_editors import (
    build_flux2_bfl_api_payload,
    build_minimax_h3_image_api_payload,
    build_qwen_image_20_api_payload,
    build_seedream_55_api_payload,
)
from vecode.image_editors.local_flux2 import normalize_flux2_prompt
from vecode.image_editors.local_h3_image import normalize_h3_image_prompt
from vecode.image_editors.local_qwen21 import normalize_qwen21_prompt
from vecode.mcp_server import handle_rpc_message
from vecode.preflight import format_preflight_plan, resolve_runtime_plan
from vecode.renderers import invoke_render_video
from vecode.renderers.api_renderers import (
    build_happywan_payload,
    build_kling_4_omni_payload,
    build_magi2_payload,
    build_minimax_h3_api_payload,
    build_runway_payload,
    build_seedance_25_payload,
    build_wan_27_r2v_payload,
    build_wan_vace_depth_payload,
)
from vecode.renderers.local_h3 import build_h3_ref2va_prompt
from vecode.report import generate_report


def test_default_config_is_h3_and_clean():
    cfg = load_config()
    assert cfg.get("defaults", "renderer") == "h3"
    assert cfg.get("defaults", "render_steps") == 30
    assert cfg.get("defaults", "max_renders") == 2
    assert cfg.get("defaults", "image_backend") == "native"
    assert cfg.get("defaults", "mave_target_sec") == 900.0
    assert cfg.get("defaults", "mave_limit_sec") == 1800.0
    assert cfg.get("models", "qwen_image_model") == "Qwen/Qwen-Image-2.1"
    assert cfg.get("models", "flux2_model") == "black-forest-labs/FLUX.2-dev"
    assert cfg.get("api", "happywan_model") == "happywan"
    assert cfg.get("api", "magi2_model") == "magi-2"
    assert cfg.get("api", "seedance_model") == "doubao-seedance-2-5-260628"
    assert cfg.get("api", "kling_model") == "kling-video-v4"
    assert cfg.get("api", "seedream_model") == "doubao-seedream-5-5-261028"
    assert cfg.get("api", "openai_image_model") == "gpt-image-2.6"


def test_core_prompt_preserves_verified_invariants():
    vinfo = {"width": 1280, "height": 720, "nb_frames": 120, "duration": 5.0, "r_frame_rate": "24/1"}
    prompt = build_edit_prompt(
        case_id="demo_01",
        edit_prompt="Orbit the camera 180 degrees and replace the chair with a red armchair.",
        source_video="/tmp/src.mp4",
        video_info=vinfo,
        work_dir="/tmp/work",
        blender_bin="blender",
        render_blend_cmd="vecode render-blend",
        edit_first_cmd="vecode edit-frame",
        render_video_cmd="vecode render-video",
        renderer="h3",
        image_backend="native",
    )
    # Critical invariants from verified edit_agent_v1.py
    assert "NEVER write `[Shot 2]`, `[Shot 3]`" in prompt
    assert "NEVER pass untextured grey clay `--blockout edited_blockout_f0.png`" in prompt
    assert "Audit & re-optimize edit-relevant objects in `scene.blend`" in prompt
    assert "Native Agent Image Tool Mode" in prompt
    assert "--backend h3" in prompt

    # Inner-only preview mode disables video renderer cleanly
    inner_prompt = build_edit_prompt(
        case_id="demo_02",
        edit_prompt="Zoom out smoothly",
        source_video="/tmp/src.mp4",
        video_info=vinfo,
        work_dir="/tmp/work",
        blender_bin="blender",
        render_blend_cmd="vecode render-blend",
        edit_first_cmd="vecode edit-frame",
        render_video_cmd="vecode render-video",
        renderer="wan-vace-api",
        image_backend="qwen-image-2.1",
        inner_only=True,
        needs_depth_pass=True,
    )
    assert "export-pack" in inner_prompt and "--inner-only" in inner_prompt
    assert "--out-depth-mp4 edited_depth.mp4" in inner_prompt
    assert "--backend qwen-image-2.1" in inner_prompt


@pytest.mark.parametrize("agent", [a for a in AGENT_DRIVERS if a != "openai-api"])
def test_all_agent_drivers_build_valid_commands(agent: str, tmp_path: Path):
    pf = tmp_path / "prompt.txt"
    pf.write_text("Edit the scene cleanly.", encoding="utf-8")
    inv = build_agent_command(
        agent=agent,
        prompt_file=pf,
        work_dir=tmp_path,
        model="deepseek-v4.1-flash-1214",
        reasoning_effort="high",
        custom_cmd="my-agent --prompt {prompt_file} --cwd {work_dir}",
    )
    if agent == "custom-cmd":
        assert inv.use_shell and "my-agent" in inv.shell_cmd
    else:
        assert inv.cmd and isinstance(inv.cmd[0], str)
    if agent == "dsh":
        assert "--profile" in inv.cmd and "headless" in inv.cmd and inv.use_stdin_prompt
    if agent == "zcode":
        assert "--prompt" in inv.cmd and "--mode" in inv.cmd and "yolo" in inv.cmd


def test_late_2026_video_api_payload_builders():
    cap = {
        "summary": "A cinematic shot of a red sports car driving through rain.",
        "detailed_description": "[Shot 1] The shot begins from the first frame. Raindrops glint on wet asphalt.",
        "overall_soundscape": "Engine rumble and steady rain.",
        "non_diegetic_music": "N/A",
    }

    h3_prompt = build_h3_ref2va_prompt(cap, has_first=True, has_source_ref=False, num_extra_refs=1)
    assert "<Video 1>" in h3_prompt and "<Picture 1>" in h3_prompt and "<Picture 2>" in h3_prompt

    p_h3_off = build_minimax_h3_api_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png",
        ref_urls=["https://x/r1.png"], duration=6, ratio="16:9", use_fal=False,
    )
    assert p_h3_off["model"] == "MiniMax-H3"
    assert "content" not in p_h3_off
    assert p_h3_off["aspect_ratio"] == "16:9"
    assert p_h3_off["resolution"] == "768p"
    assert p_h3_off["reference_images"] == ["https://x/f0.png", "https://x/r1.png"]
    assert p_h3_off["reference_videos"] == ["https://x/wm.mp4"]
    assert "<Picture 1>" in p_h3_off["prompt"] and "<Video 1>" in p_h3_off["prompt"]

    p_h3_fal = build_minimax_h3_api_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png",
        ref_urls=[], duration=6, ratio="16:9", use_fal=True,
    )
    assert p_h3_fal["prompt_expansion_mode"] == "disabled"
    assert len(p_h3_fal["reference_video_urls"]) == 1

    p_sd25 = build_seedance_25_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png",
        ref_urls=[], duration=8, ratio="16:9", native_audio=True,
    )
    assert p_sd25["model"] == "doubao-seedance-2-5-260628"
    assert p_sd25["generate_audio"] is True
    assert any(c.get("tag") == "reference_video_1" for c in p_sd25["content"])

    p_k4 = build_kling_4_omni_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png",
        ref_urls=[], duration=6, ratio="16:9", native_audio=True,
    )
    assert p_k4["model"] == "kling-video-v4"
    assert "@image_1" in p_k4["prompt"] and "@video_1" in p_k4["prompt"]

    p_hw = build_happywan_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png",
        ref_urls=["https://x/r1.png"], duration=12, ratio="16:9", native_audio=True,
    )
    assert p_hw["model"] == "happywan" and p_hw["parameters"]["audio"] is True
    assert len(p_hw["input"]["reference_medias"]) == 3

    p_m2 = build_magi2_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png",
        ref_urls=["https://x/r1.png"], duration=10, ratio="16:9", native_audio=True,
    )
    assert p_m2["model"] == "magi-2" and p_m2["generate_audio"] is True
    assert {r["role"] for r in p_m2["references"]} == {"first_frame", "reference_image", "reference_video"}

    p_wan27 = build_wan_27_r2v_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png",
        ref_urls=[], duration=5, ratio="16:9", native_audio=False,
    )
    assert p_wan27["model"] == "wan2.7-r2v"
    assert len(p_wan27["input"]["reference_medias"]) == 2

    p_vace = build_wan_vace_depth_payload(
        free_caption=cap, depth_url="https://x/depth.mp4", first_url="https://x/f0.png", num_frames=81,
    )
    assert p_vace["video_url"] == "https://x/depth.mp4"
    assert p_vace["first_frame_url"] == "https://x/f0.png"

    p_rw = build_runway_payload(
        free_caption=cap, struct_url="https://x/wm.mp4", first_url="https://x/f0.png", duration=5, ratio="16:9",
    )
    assert p_rw["referenceVideos"] == ["https://x/wm.mp4"]


def test_image_editor_prompt_normalization_and_payloads():
    assert "<Picture 1>" in normalize_h3_image_prompt("Change the coat in Image 1 to red.", has_blockout=False)
    assert "the first image" in normalize_qwen21_prompt("Keep lighting from <Picture 1> and outfit from <Picture 2>.")
    assert "image 1" in normalize_flux2_prompt("Replace the hat in <Picture 1>.")

    h3_img = build_minimax_h3_image_api_payload(prompt="Edit <Picture 1>", image_urls=["https://x/1.png"], width=1280, height=720)
    assert h3_img["model"] == "minimax-h3-image"

    q20 = build_qwen_image_20_api_payload(prompt="Edit the coat", image_urls=["https://x/1.png"])
    assert q20["model"] == "qwen-image-2.0-pro"

    sd55 = build_seedream_55_api_payload(prompt="Change outfit", image_urls=["https://x/1.png", "https://x/2.png"])
    assert sd55["model"] == "doubao-seedream-5-5-261028" and isinstance(sd55["image"], list)

    fl2 = build_flux2_bfl_api_payload(prompt="Change weather", image_urls=["https://x/1.png", "https://x/2.png"], width=1280, height=720)
    assert fl2["input_image"] == "https://x/1.png" and fl2["input_image_2"] == "https://x/2.png"


def test_render_budget_enforcement(tmp_path: Path):
    # Pre-populate 2 calls to verify K_max=2 hard budget enforcement
    (tmp_path / ".render_video_calls.json").write_text(json.dumps([
        {"call": 1, "mp4_path": "r1.mp4", "sheet_path": "s1.png"},
        {"call": 2, "mp4_path": "r2.mp4", "sheet_path": "s2.png"},
    ]), encoding="utf-8")
    cap_p = tmp_path / "caption.json"
    cap_p.write_text(json.dumps({"summary": "s", "detailed_description": "d"}), encoding="utf-8")
    resp = invoke_render_video(
        work_dir=tmp_path,
        case_id="budget_test",
        source_video=tmp_path / "src.mp4",
        structure=tmp_path / "wm.mp4",
        first_frame=tmp_path / "f0.png",
        caption_json=cap_p,
        max_renders=2,
    )
    assert resp["ok"] is False and resp["budget_exhausted"] is True


def test_report_generation_and_mcp_and_doctor(tmp_path: Path):
    (tmp_path / "run_meta.json").write_text(json.dumps({
        "case_id": "test_case", "edit_prompt": "Turn cube red", "agent": "dsh", "renderer": "h3-api", "image_backend": "native"
    }), encoding="utf-8")
    (tmp_path / "apply_edit.py").write_text("import bpy\n# demo\n", encoding="utf-8")
    (tmp_path / "caption.json").write_text(json.dumps({"summary": "Red cube slides right."}), encoding="utf-8")

    html_p = generate_report(tmp_path)
    assert html_p.is_file()
    txt = html_p.read_text(encoding="utf-8")
    assert "Turn cube red" in txt and "apply_edit.py" in txt

    # MCP JSON-RPC initialize + tools/list + tools/call(build_report)
    r_init = handle_rpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert r_init and r_init["result"]["serverInfo"]["name"] == "vecode-mcp"
    r_list = handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    tool_names = [t["name"] for t in r_list["result"]["tools"]]
    assert set(tool_names) == {
        "inspect_scene", "render_whitemodel", "edit_first_frame", "render_video", "build_report", "export_pack"
    }
    r_call = handle_rpc_message({
        "jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "build_report", "arguments": {"run_dir": str(tmp_path)}},
    })
    assert r_call and r_call["result"]["isError"] is False

    doc = run_doctor()
    assert "core_tools" in doc and "agents" in doc and "dsh" in doc["agents"] and "zcode" in doc["agents"]


def test_real_blender_scene_create_and_inspect(tmp_path: Path):
    cfg = load_config()
    blender_bin = cfg.resolve_blender()
    if not Path(blender_bin).is_file():
        pytest.skip(f"Blender binary not found locally ({blender_bin})")

    repo_root = Path(__file__).resolve().parent.parent
    demo_script = repo_root / "examples" / "create_demo_scene.py"
    blend_p = tmp_path / "demo.blend"
    subprocess.run(
        [blender_bin, "--background", "--python", str(demo_script), "--", str(blend_p)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert blend_p.is_file()

    info_p = inspect_blend(blend_p, tmp_path / "scene_info.json", cfg=cfg)
    info = json.loads(info_p.read_text(encoding="utf-8"))
    assert info["active_camera"] == "MainCamera"
    assert info["frame_start"] == 1 and info["frame_end"] == 24
    names = {o["name"] for o in info["objects"]}
    assert {"GroundPlane", "SubjectCube", "RefSphere", "MainCamera"}.issubset(names)
    cube = next(o for o in info["objects"] if o["name"] == "SubjectCube")
    assert cube["has_animation"] is True

    # Also verify standalone white-model + exact 3D Z-depth pass rendering (2 frames)
    render_script = repo_root / "src" / "vecode" / "blender" / "render_whitemodel_bl.py"
    out_dir = tmp_path / "render_out"
    depth_dir = tmp_path / "depth_out"
    env = dict(**__import__("os").environ)
    env.update({"WB_SIZE": "320 180", "WB_SAMPLES": "2", "WB_DEPTH_DIR": str(depth_dir)})
    subprocess.run(
        [
            blender_bin, "--background", str(blend_p),
            "--python-expr", "import bpy; bpy.context.scene.frame_end = 2",
            "--python", str(render_script), "--", str(out_dir),
        ],
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert len(list((out_dir / "frames").glob("frame_*.png"))) == 2
    assert len(list(depth_dir.glob("depth_*.png"))) == 2


def test_preflight_explicit_no_silent_downgrade_and_1key_pairing(monkeypatch, tmp_path: Path):
    for var in (
        "MINIMAX_API_KEY", "DASHSCOPE_API_KEY", "ARK_API_KEY", "SEEDANCE_API_KEY",
        "KLING_API_KEY", "MAGI_API_KEY", "WAVESPEED_API_KEY", "FAL_KEY",
        "RUNWAY_API_KEY", "OPENAI_API_KEY", "BFL_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
        "MINIMAX_H3_DIR", "MINIMAX_H3_IMAGE_DIR", "MAVE_ROOT", "SOLAR_ROOT", "SOLAR_CONTROL_LORA",
    ):
        monkeypatch.delenv(var, raising=False)

    # Zero-key auto mode transparently announces agent-direct + manual + export-pack
    p0 = resolve_runtime_plan(recon_backend="auto", renderer="auto", image_backend="auto")
    assert p0.recon_backend == "agent-direct"
    assert p0.image_backend == "manual"
    assert p0.renderer == "export-pack"
    assert "export_pack" in format_preflight_plan(p0)

    # Explicit flags NEVER silently downgrade!
    with pytest.raises(RuntimeError, match="Explicit `--recon-backend mave`"):
        resolve_runtime_plan(recon_backend="mave", renderer="auto", image_backend="auto")
    with pytest.raises(RuntimeError, match="Explicit `--renderer h3`"):
        resolve_runtime_plan(recon_backend="auto", renderer="h3", image_backend="auto")

    # 1-Key auto-pairing tests
    monkeypatch.setenv("ARK_API_KEY", "test_ark_key")
    p_ark = resolve_runtime_plan(recon_backend="auto", renderer="auto", image_backend="auto")
    assert p_ark.renderer == "seedance-api" and p_ark.image_backend == "seedream-api"
    monkeypatch.delenv("ARK_API_KEY")

    monkeypatch.setenv("DASHSCOPE_API_KEY", "test_ds_key")
    p_ds = resolve_runtime_plan(recon_backend="auto", renderer="auto", image_backend="auto")
    assert p_ds.renderer == "happywan-api" and p_ds.image_backend == "qwen-image-2.0-api"
    monkeypatch.delenv("DASHSCOPE_API_KEY")

    monkeypatch.setenv("MINIMAX_API_KEY", "test_mm_key")
    p_mm = resolve_runtime_plan(recon_backend="auto", renderer="auto", image_backend="auto")
    assert p_mm.renderer == "h3-api" and p_mm.image_backend == "h3-image-api"

    # Web-UI export_pack builder test
    (tmp_path / "edited_whitemodel.mp4").write_bytes(b"fake_mp4_bytes")
    (tmp_path / "orig_first.png").write_bytes(b"fake_png_bytes")
    (tmp_path / "caption.json").write_text(json.dumps({
        "summary": "A cyberpunk car drifts under neon rain.",
        "detailed_description": "[Shot 1] Starts from the first frame and follows the drift.",
    }), encoding="utf-8")
    ep = build_export_pack(tmp_path)
    assert ep["ok"] is True
    assert Path(ep["prompt_ready"]).is_file()
    txt = Path(ep["prompt_ready"]).read_text(encoding="utf-8")
    assert "Seedance 2.5" in txt and "MiniMax Hailuo H3" in txt and "<Video 1>" in txt

    # Strict validation for explicit solar-4step & explicit image backends
    with pytest.raises(RuntimeError, match="Explicit `--renderer solar-4step`"):
        resolve_runtime_plan(renderer="solar-4step")
    with pytest.raises(RuntimeError, match="Explicit `--image-backend openai-image-api`"):
        resolve_runtime_plan(image_backend="openai-image-api")
    with pytest.raises(RuntimeError, match="Explicit `--image-backend minimax-h3-image`"):
        resolve_runtime_plan(image_backend="minimax-h3-image")


def test_invoke_render_video_api_path_and_inner_only_same_dir_and_render_last(monkeypatch, tmp_path: Path):
    """Regression test for:
      - invoke_render_video API branch (`free_cap` NameError fix)
      - keep_audio fallback to unstripped source_video in run_meta.json
      - run_edit_case `--inner-only` / `export-pack` when work_dir == render_case_dir (SameFileError fix)
      - render_last_run auto-resolving out of `export-pack` when an API key is later configured
      - audio flags propagation via config & prompt
      - aggregate_telemetry per-category calculation
    """
    from vecode.core.harness import render_last_run, run_edit_case
    from vecode.core.telemetry import aggregate_telemetry
    import vecode.core.harness as harness_mod
    import vecode.renderers as renderers_mod

    cfg = load_config()
    orig_mp4 = tmp_path / "orig_with_audio.mp4"
    orig_mp4.write_bytes(b"\x00" * 16_000)
    src_mp4 = tmp_path / "src_silent.mp4"
    src_mp4.write_bytes(b"\x00" * 16_000)
    struct_mp4 = tmp_path / "edited_whitemodel.mp4"
    struct_mp4.write_bytes(b"\x00" * 16_000)
    first_png = tmp_path / "orig_first.png"
    first_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)

    def _fake_probe(p, cfg=None):
        has_aud = Path(p).name == "orig_with_audio.mp4"
        return {"width": 1280, "height": 720, "fps": 24.0, "nb_frames": 24, "duration": 1.0, "r_frame_rate": "24/1", "has_audio": has_aud}

    monkeypatch.setattr(renderers_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(renderers_mod, "make_compare_sheet", lambda s, t, out, **kw: (Path(out).write_bytes(b"PNG"), Path(out))[1])
    mux_sources = []
    monkeypatch.setattr(renderers_mod, "mux_source_audio", lambda out_p, aud_p, **kw: (mux_sources.append(Path(aud_p)), True)[1])

    # 1. Test invoke_render_video -> render_via_api dispatch (verifies free_cap passed properly + keep_audio run_meta fallback)
    wdir = tmp_path / "api_run"
    wdir.mkdir()
    (wdir / "run_meta.json").write_text(json.dumps({"source_video": str(orig_mp4)}), encoding="utf-8")
    cap_json = wdir / "caption.json"
    cap_json.write_text(json.dumps({
        "summary": "Blue screen turns red.",
        "detailed_description": "[Shot 1] Starts cleanly from the first frame.",
    }), encoding="utf-8")

    captured = {}

    def _fake_render_via_api(**kwargs):
        captured.update(kwargs)
        Path(kwargs["out_mp4"]).write_bytes(src_mp4.read_bytes())
        return {"provider": "mock-api", "native_audio": False}

    monkeypatch.setattr(renderers_mod, "render_via_api", _fake_render_via_api)
    resp = invoke_render_video(
        work_dir=wdir,
        case_id="api_case",
        source_video=src_mp4,
        structure=struct_mp4,
        first_frame=first_png,
        caption_json=cap_json,
        backend="h3-api",
        max_renders=2,
        keep_audio=True,
        cfg=cfg,
    )
    assert resp["ok"] is True
    assert captured["free_caption"]["summary"] == "Blue screen turns red."
    assert resp["keep_audio"] is True
    assert mux_sources == [orig_mp4]
    assert Path(resp["mp4_path"]).is_file()
    assert Path(resp["sheet_path"]).is_file()

    # 2. Test run_edit_case with work_dir == render_case_dir & inner_only=True (catches SameFileError!)
    same_dir = tmp_path / "same_dir_run"
    same_dir.mkdir()
    fake_blend = tmp_path / "scene.blend"
    fake_blend.write_bytes(b"BLENDER_DUMMY")

    monkeypatch.setattr(harness_mod, "ensure_720p", lambda s, d, force=False, cfg=None: (Path(d).write_bytes(src_mp4.read_bytes()), Path(d))[1])
    monkeypatch.setattr(harness_mod, "extract_first_frame", lambda s, d, cfg=None: (Path(d).write_bytes(first_png.read_bytes()), Path(d))[1])
    monkeypatch.setattr(harness_mod, "make_single_sheet", lambda s, d, overwrite=False, cfg=None: (Path(d).write_bytes(b"PNG"), Path(d))[1])
    monkeypatch.setattr(harness_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(harness_mod, "inspect_blend", lambda b, out, cfg=None: (Path(out).write_text("{}", encoding="utf-8"), Path(out))[1])

    def _fake_agent_session(**kwargs):
        wd = Path(kwargs["work_dir"])
        (wd / "edited_whitemodel.mp4").write_bytes(struct_mp4.read_bytes())
        (wd / "caption.json").write_text(cap_json.read_text(encoding="utf-8"), encoding="utf-8")
        (wd / "edit_result.json").write_text(json.dumps({
            "case_id": "same_case",
            "final_video_path": str(wd / "edited_whitemodel.mp4"),
            "free_caption": json.loads(cap_json.read_text(encoding="utf-8")),
        }), encoding="utf-8")
        return 0, False, 1.2

    monkeypatch.setattr(harness_mod, "run_agent_session", _fake_agent_session)
    out_p = run_edit_case(
        case={"case_id": "same_case", "edit_prompt": "Test inner only"},
        scene_blend=fake_blend,
        orig_whitemodel=struct_mp4,
        work_dir=same_dir,
        render_case_dir=same_dir,
        source_video=orig_mp4,
        renderer="export-pack",
        image_backend="manual",
        inner_only=True,
        keep_audio=True,
        native_audio=True,
        cfg=cfg,
    )
    assert out_p == (same_dir / "edited_whitemodel.mp4")
    assert (same_dir / "export_pack" / "prompt_ready.txt").is_file()
    assert (same_dir / "report.html").is_file()
    assert (same_dir / "telemetry_v1.json").is_file()

    # 3. Test render_last_run auto-resolving out of `export-pack` once MINIMAX_API_KEY is set
    monkeypatch.setenv("MINIMAX_API_KEY", "test_key_later")
    monkeypatch.delenv("MINIMAX_H3_DIR", raising=False)
    monkeypatch.setattr(harness_mod, "invoke_render_video", lambda **kw: {"ok": True, "backend": kw["backend"], "mp4_path": str(src_mp4)})
    rl = render_last_run(same_dir, cfg=cfg)
    assert rl["ok"] is True
    assert rl["backend"] == "h3-api"

    # 4. Test audio env var parsing + prompt audio flags + telemetry per-category aggregation
    monkeypatch.setenv("VECODE_KEEP_AUDIO", "1")
    monkeypatch.setenv("VECODE_NATIVE_AUDIO", "true")
    cfg_aud = load_config()
    assert cfg_aud.get("defaults", "keep_audio") is True
    assert cfg_aud.get("defaults", "native_audio") is True
    p_aud = build_edit_prompt(
        case_id="aud", edit_prompt="Edit", source_video="/tmp/s.mp4",
        video_info={"width": 1280, "height": 720, "nb_frames": 24, "duration": 1.0, "r_frame_rate": "24/1"},
        work_dir="/tmp/w", blender_bin="blender", render_blend_cmd="rb",
        edit_first_cmd="ef", render_video_cmd="rv", renderer="happywan-api",
        keep_audio=True, native_audio=True,
    )
    assert "--keep-audio" in p_aud and "--native-audio" in p_aud

    manifest_p = tmp_path / "manifest.json"
    manifest_p.write_text(json.dumps([{"case_id": "same_case", "category": "camera"}]), encoding="utf-8")
    t_agg = aggregate_telemetry(same_dir, manifest=manifest_p)
    assert t_agg["count"] == 1
    assert "camera" in t_agg["per_category"]

    # 5. Test leading `--config` before pass-through subcommands (`render-video`, `edit-frame`)
    import os
    import vecode.cli as cli_mod

    seen = {}
    monkeypatch.setattr(cli_mod, "render_video_main", lambda a: seen.update({"rv": a, "cfg": os.environ.get("VECODE_CONFIG")}))
    monkeypatch.setattr(cli_mod, "edit_frame_main", lambda a: seen.update({"ef": a, "cfg": os.environ.get("VECODE_CONFIG")}))
    cli_mod.main(["--config", "/tmp/custom.yaml", "render-video", "--backend", "h3-api"])
    assert seen["rv"] == ["--backend", "h3-api"] and seen["cfg"] == "/tmp/custom.yaml"
    cli_mod.main(["--config=/tmp/custom2.yaml", "edit-frame", "--backend", "manual"])
    assert seen["ef"] == ["--backend", "manual"] and seen["cfg"] == "/tmp/custom2.yaml"
    monkeypatch.delenv("VECODE_CONFIG", raising=False)


def test_agent_auto_detection_and_empty_default_model(monkeypatch, tmp_path: Path):
    import shutil
    from vecode.cli import build_parser
    from vecode.preflight import resolve_agent_backend

    for v in (
        "CODEX_BIN", "CLAUDE_BIN", "DSH_BIN", "ZCODE_BIN", "GEMINI_BIN",
        "OPENCODE_BIN", "QWEN_CODE_BIN", "KIMI_BIN",
        "OPENAI_API_KEY", "DEEPSEEK_API_KEY", "VECODE_AGENT_CMD",
        "VECODE_AGENT", "VECODE_AGENT_MODEL",
    ):
        monkeypatch.delenv(v, raising=False)

    # 1. `vecode edit` defaults to `--agent auto` and empty `--model` (never forces deepseek model onto claude/gemini)
    p = build_parser()
    ns_edit = p.parse_args(["edit", "in.mp4", "Orbit 180"])
    assert ns_edit.agent == "auto"
    assert ns_edit.model == ""

    # `vecode batch` keeps benchmark reproduction defaults
    ns_batch = p.parse_args([
        "batch", "--manifest", "m.json", "--mave-root", "m",
        "--edit-root", "e", "--render-root", "r", "--vid-720p-dir", "v",
    ])
    assert ns_batch.agent == "codex"
    assert ns_batch.model == "deepseek-v4.1-flash-1214"

    # Empty model omits `--model` / `-m` on claude, gemini, codex
    pf = tmp_path / "p.txt"
    pf.write_text("hi", encoding="utf-8")
    inv_claude = build_agent_command(agent="claude", prompt_file=pf, work_dir=tmp_path, model="")
    assert "--model" not in inv_claude.cmd

    # 2. Auto-detect installed CLI (e.g. only `claude` present)
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/local/bin/claude" if name == "claude" else None)
    ag, note = resolve_agent_backend("auto")
    assert ag == "claude" and "/usr/local/bin/claude" in note

    # Explicit missing agent fails fast (never silently downgrades)
    with pytest.raises(RuntimeError, match="Explicit `--agent zcode`"):
        resolve_agent_backend("zcode")

    # 3. No CLI installed, falls back to `openai-api` if API key present, else errors clearly
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="No headless coding agent CLI"):
        resolve_agent_backend("auto")

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test_ds")
    ag2, _ = resolve_agent_backend("auto")
    assert ag2 == "openai-api"


def test_deepseek_only_openai_loop_defaults_base_url(monkeypatch, tmp_path: Path):
    """Review #2: DEEPSEEK_API_KEY without OPENAI_API_KEY must target DeepSeek endpoint, not OpenAI."""
    import types
    from vecode.agents.openai_loop import run_openai_agent_loop

    for v in ("OPENAI_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_BASE_URL", "DEEPSEEK_BASE_URL"):
        monkeypatch.delenv(v, raising=False)

    created_clients: list[dict] = []

    class _FakeMsg:
        content = "done"
        tool_calls = None

    class _FakeResp:
        choices = [types.SimpleNamespace(message=_FakeMsg())]

    class _FakeOpenAI:
        def __init__(self, api_key=None, base_url=None):
            created_clients.append({"api_key": api_key, "base_url": base_url})
            self.chat = types.SimpleNamespace(
                completions=types.SimpleNamespace(create=lambda **kw: _FakeResp())
            )

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))

    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds_secret")
    rc = run_openai_agent_loop(
        prompt_text="hi", work_dir=tmp_path, log_path=tmp_path / "l1.log",
        env={}, model="deepseek-chat", max_turns=1,
    )
    assert rc == 0
    assert created_clients[-1] == {"api_key": "ds_secret", "base_url": "https://api.deepseek.com/v1"}

    monkeypatch.setenv("OPENAI_API_KEY", "oa_secret")
    rc2 = run_openai_agent_loop(
        prompt_text="hi", work_dir=tmp_path, log_path=tmp_path / "l2.log",
        env={}, model="gpt-5", max_turns=1,
    )
    assert rc2 == 0
    assert created_clients[-1] == {"api_key": "oa_secret", "base_url": None}


def test_explicit_export_pack_never_escalates_to_paid_cloud(monkeypatch, tmp_path: Path):
    """Review #3: Explicit `--renderer export-pack` in edit / render-last must never auto-pick a paid API."""
    import vecode.core.harness as harness_mod
    import vecode.renderers as renderers_mod

    monkeypatch.setenv("MINIMAX_API_KEY", "paid_key_present")
    plan = resolve_runtime_plan(renderer="export-pack", has_existing_blend=True)
    assert plan.renderer == "export-pack"

    run_dir = tmp_path / "ep_run"
    run_dir.mkdir()
    (run_dir / "source_720p.mp4").write_bytes(b"\x00" * 16_000)
    (run_dir / "edited_whitemodel.mp4").write_bytes(b"\x00" * 16_000)
    (run_dir / "orig_first.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    (run_dir / "caption.json").write_text(json.dumps({
        "summary": "Keep car red.", "detailed_description": "[Shot 1] Starts cleanly."
    }), encoding="utf-8")
    (run_dir / "run_meta.json").write_text(json.dumps({
        "case_id": "ep_case", "renderer": "export-pack",
    }), encoding="utf-8")

    def _forbid_api(**kwargs):
        raise AssertionError("Paid cloud API must not be called when export-pack is explicitly requested!")

    monkeypatch.setattr(renderers_mod, "render_via_api", _forbid_api)
    resp = harness_mod.render_last_run(run_dir, renderer="export-pack")
    assert resp["ok"] is True
    assert resp["backend"] == "export-pack"
    assert Path(resp["prompt_ready"]).is_file()


def test_force_refreshes_inputs_and_cleans_stale_outputs(monkeypatch, tmp_path: Path):
    """Review #4: `--force` must refresh source_720p/sheets/recon and clear stale outputs."""
    import vecode.core.harness as harness_mod
    import vecode.media as media_mod
    import vecode.recon.agent_direct as ad_mod

    # 1. ensure_720p respects force=True even when dst already exists
    ffmpeg_calls: list[list[str]] = []

    def _fake_subproc_run(cmd, check=True, **kw):
        ffmpeg_calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"NEW_720P" * 300)

    monkeypatch.setattr(media_mod.subprocess, "run", _fake_subproc_run)
    src_new = tmp_path / "new_video.mp4"
    src_new.write_bytes(b"SRC" * 300)
    dst_720 = tmp_path / "source_720p.mp4"
    dst_720.write_bytes(b"OLD_720P" * 300)
    media_mod.ensure_720p(src_new, dst_720, force=False)
    assert len(ffmpeg_calls) == 0 and dst_720.read_bytes().startswith(b"OLD_720P")
    media_mod.ensure_720p(src_new, dst_720, force=True)
    assert len(ffmpeg_calls) == 1 and dst_720.read_bytes().startswith(b"NEW_720P")

    # 2. run_edit_case with force=True forwards force/overwrite and deletes stale workspace outputs
    # (including when scene_blend == work_dir/edited_scene.blend as in `--from-run <dir> --out-dir <dir> --force`!)
    wdir = tmp_path / "force_work"
    wdir.mkdir()
    (wdir / "edited_scene.blend").write_bytes(b"PREV_EDITED_BLEND")
    (wdir / "edited_whitemodel.mp4").write_bytes(b"STALE" * 4000)
    (wdir / "caption.json").write_text('{"summary": "old", "detailed_description": "old"}', encoding="utf-8")
    (wdir / "edit_result.json").write_text('{"stale": true}', encoding="utf-8")
    (wdir / ".render_video_calls.json").write_text("[]", encoding="utf-8")
    (wdir / "renders").mkdir()
    (wdir / "renders" / "render_1.mp4").write_bytes(b"OLD_R1")

    seen_flags: dict = {}

    def _rec_720(s, d, force=False, cfg=None):
        seen_flags["ensure_720p_force"] = force
        Path(d).write_bytes(b"V" * 16_000)
        return Path(d)

    def _rec_sheet(s, d, overwrite=False, cfg=None):
        seen_flags.setdefault("sheet_overwrites", []).append(overwrite)
        Path(d).write_bytes(b"PNG")
        return Path(d)

    monkeypatch.setattr(harness_mod, "ensure_720p", _rec_720)
    monkeypatch.setattr(harness_mod, "extract_first_frame", lambda s, d, cfg=None: (Path(d).write_bytes(b"PNG"), Path(d))[1])
    monkeypatch.setattr(harness_mod, "make_single_sheet", _rec_sheet)
    monkeypatch.setattr(harness_mod, "probe_video", lambda p, cfg=None: {
        "width": 1280, "height": 720, "fps": 24.0, "nb_frames": 24, "duration": 1.0, "r_frame_rate": "24/1", "has_audio": False,
    })
    monkeypatch.setattr(harness_mod, "inspect_blend", lambda b, out, cfg=None: (Path(out).write_text("{}", encoding="utf-8"), Path(out))[1])

    def _check_cleaned_agent(**kwargs):
        wd = Path(kwargs["work_dir"])
        seen_flags["promoted_prev_blend"] = (wd / "scene.blend").read_bytes() == b"PREV_EDITED_BLEND"
        seen_flags["promoted_prev_wm"] = (wd / "orig_whitemodel.mp4").read_bytes().startswith(b"STALE")
        seen_flags["stale_wm_deleted"] = not (wd / "edited_whitemodel.mp4").exists()
        seen_flags["stale_cap_deleted"] = not (wd / "caption.json").exists()
        seen_flags["stale_res_deleted"] = not (wd / "edit_result.json").exists()
        seen_flags["stale_calls_deleted"] = not (wd / ".render_video_calls.json").exists()
        seen_flags["stale_r1_deleted"] = not (wd / "renders" / "render_1.mp4").exists()
        (wd / "edited_whitemodel.mp4").write_bytes(b"FRESH" * 4000)
        (wd / "caption.json").write_text(json.dumps({"summary": "ok", "detailed_description": "[Shot 1] ok"}), encoding="utf-8")
        return 0, False, 0.5

    monkeypatch.setattr(harness_mod, "run_agent_session", _check_cleaned_agent)
    harness_mod.run_edit_case(
        case={"case_id": "force_case", "edit_prompt": "Switch video"},
        scene_blend=wdir / "edited_scene.blend", orig_whitemodel=wdir / "edited_whitemodel.mp4",
        work_dir=wdir, render_case_dir=wdir, source_video=src_new,
        renderer="export-pack", image_backend="manual", inner_only=True, force=True,
    )
    assert seen_flags["ensure_720p_force"] is True
    assert seen_flags["sheet_overwrites"] == [True, True]
    assert (
        seen_flags["promoted_prev_blend"]
        and seen_flags["promoted_prev_wm"]
        and seen_flags["stale_wm_deleted"]
        and seen_flags["stale_cap_deleted"]
        and seen_flags["stale_res_deleted"]
        and seen_flags["stale_calls_deleted"]
        and seen_flags["stale_r1_deleted"]
    )

    # 3. agent_direct reconstruction refreshes inputs & cleans stale scene on force=True
    rdir = tmp_path / "recon_force"
    rdir.mkdir()
    (rdir / "scene.blend").write_bytes(b"OLD_BLEND")
    (rdir / "whitemodel.mp4").write_bytes(b"OLD_WM" * 4000)
    ad_seen: dict = {}
    monkeypatch.setattr(ad_mod, "ensure_720p", lambda s, d, force=False, cfg=None: (ad_seen.update({"f": force}), Path(d).write_bytes(b"V" * 16_000), Path(d))[2])
    monkeypatch.setattr(ad_mod, "extract_first_frame", lambda s, d, cfg=None: (Path(d).write_bytes(b"PNG"), Path(d))[1])
    monkeypatch.setattr(ad_mod, "make_single_sheet", lambda s, d, n_cols=8, tile_w=384, overwrite=False, cfg=None: (ad_seen.update({"ow": overwrite}), Path(d).write_bytes(b"PNG"), Path(d))[2])
    monkeypatch.setattr(ad_mod, "probe_video", lambda p, cfg=None: {"width": 1280, "height": 720, "fps": 24.0, "nb_frames": 24, "duration": 1.0})

    def _ad_agent(**kwargs):
        wd = Path(kwargs["work_dir"])
        ad_seen["unlinked"] = (not (wd / "scene.blend").exists()) and (not (wd / "whitemodel.mp4").exists())
        (wd / "scene.blend").write_bytes(b"NEW_BLEND")
        (wd / "whitemodel.mp4").write_bytes(b"NEW_WM" * 4000)
        return 0, False, 0.2

    monkeypatch.setattr(ad_mod, "run_agent_session", _ad_agent)
    ad_mod.reconstruct_direct_with_agent(source_video=src_new, out_dir=rdir, force=True)
    assert ad_seen == {"f": True, "ow": True, "unlinked": True}


def test_agent_failure_or_zero_byte_output_raises(monkeypatch, tmp_path: Path):
    """Review #5: Agent non-zero exit or 0-byte video must fail instead of reporting success."""
    import vecode.core.harness as harness_mod

    src = tmp_path / "src.mp4"
    src.write_bytes(b"\x00" * 16_000)
    blend = tmp_path / "scene.blend"
    blend.write_bytes(b"BLEND")
    wm = tmp_path / "orig_wm.mp4"
    wm.write_bytes(b"\x00" * 16_000)

    monkeypatch.setattr(harness_mod, "ensure_720p", lambda s, d, force=False, cfg=None: (Path(d).write_bytes(b"\x00" * 16_000), Path(d))[1])
    monkeypatch.setattr(harness_mod, "extract_first_frame", lambda s, d, cfg=None: (Path(d).write_bytes(b"PNG"), Path(d))[1])
    monkeypatch.setattr(harness_mod, "make_single_sheet", lambda s, d, overwrite=False, cfg=None: (Path(d).write_bytes(b"PNG"), Path(d))[1])
    monkeypatch.setattr(harness_mod, "probe_video", lambda p, cfg=None: {
        "width": 1280, "height": 720, "fps": 24.0, "nb_frames": 24, "duration": 1.0, "r_frame_rate": "24/1", "has_audio": False,
    })
    monkeypatch.setattr(harness_mod, "inspect_blend", lambda b, out, cfg=None: (Path(out).write_text("{}", encoding="utf-8"), Path(out))[1])

    # Case 1: export-pack + rc=1 even with a valid-sized file -> must raise
    def _fail_rc(**kwargs):
        (Path(kwargs["work_dir"]) / "edited_whitemodel.mp4").write_bytes(b"\x00" * 20_000)
        return 1, False, 0.3

    monkeypatch.setattr(harness_mod, "run_agent_session", _fail_rc)
    with pytest.raises(RuntimeError, match="agent failed"):
        harness_mod.run_edit_case(
            case={"case_id": "fail_rc", "edit_prompt": "x"},
            scene_blend=blend, orig_whitemodel=wm,
            work_dir=tmp_path / "w1", render_case_dir=tmp_path / "w1",
            source_video=src, renderer="export-pack", inner_only=True,
        )

    # Case 2: export-pack + rc=0 but 0-byte edited_whitemodel.mp4 -> must raise
    def _zero_bytes(**kwargs):
        (Path(kwargs["work_dir"]) / "edited_whitemodel.mp4").write_bytes(b"")
        return 0, False, 0.3

    monkeypatch.setattr(harness_mod, "run_agent_session", _zero_bytes)
    with pytest.raises(RuntimeError, match="non-empty edited_whitemodel.mp4"):
        harness_mod.run_edit_case(
            case={"case_id": "zero_b", "edit_prompt": "x"},
            scene_blend=blend, orig_whitemodel=wm,
            work_dir=tmp_path / "w2", render_case_dir=tmp_path / "w2",
            source_video=src, renderer="export-pack", inner_only=True,
        )

    # Case 3: non-export mode + rc=1 + 0-byte file -> must NOT trigger fallback render and must raise
    fallback_called = []
    monkeypatch.setattr(harness_mod, "invoke_render_video", lambda **kw: fallback_called.append(kw) or {"ok": True})

    def _fail_with_zero_and_cap(**kwargs):
        wd = Path(kwargs["work_dir"])
        (wd / "edited_whitemodel.mp4").write_bytes(b"")
        (wd / "caption.json").write_text('{"summary":"s","detailed_description":"d"}', encoding="utf-8")
        return 1, False, 0.3

    monkeypatch.setattr(harness_mod, "run_agent_session", _fail_with_zero_and_cap)
    with pytest.raises(RuntimeError, match="produced no final video"):
        harness_mod.run_edit_case(
            case={"case_id": "fail_norm", "edit_prompt": "x"},
            scene_blend=blend, orig_whitemodel=wm,
            work_dir=tmp_path / "w3", render_case_dir=tmp_path / "w3",
            source_video=src, renderer="h3-api", inner_only=False,
        )
    assert fallback_called == []


def test_minimax_h3_v2_api_dispatch_and_image_v1_mapping(monkeypatch, tmp_path: Path):
    """Review #6: Official MiniMax H3 uses V2 `/v2/video_generation` & `/v2/query/video_generation/{id}`."""
    import requests
    import vecode.renderers.api_renderers as api_r

    monkeypatch.setenv("MINIMAX_API_KEY", "mm_key")
    monkeypatch.delenv("FAL_KEY", raising=False)

    src = tmp_path / "src.mp4"
    src.write_bytes(b"\x00" * 2048)
    wm = tmp_path / "wm.mp4"
    wm.write_bytes(b"\x00" * 2048)
    f0 = tmp_path / "f0.png"
    f0.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    out_mp4 = tmp_path / "out.mp4"

    monkeypatch.setattr(api_r, "probe_video", lambda p, cfg=None: {"width": 1280, "height": 720, "duration": 6.0, "fps": 24.0})
    monkeypatch.setattr(api_r, "upload_media_asset", lambda p, cfg, prefer_fal=False: f"https://cdn/{Path(p).name}")
    monkeypatch.setattr(api_r, "_download_file", lambda url, dst, headers=None: (Path(dst).write_bytes(b"RAW" * 4000), Path(dst))[1])
    monkeypatch.setattr(api_r, "match_video_to_source", lambda raw, dur, src, out, preserve_audio=False, cfg=None: (Path(out).write_bytes(b"OUT" * 4000), Path(out))[1])

    posted: list[tuple[str, dict]] = []
    polled: list[str] = []

    class _FakeResp:
        def __init__(self, data):
            self._data = data
            self.text = json.dumps(data)

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    def _fake_post(url, headers=None, json=None, timeout=None):
        posted.append((url, json))
        return _FakeResp({"task": {"id": "task_v2_123"}})

    def _fake_get(url, headers=None, timeout=None):
        polled.append(url)
        return _FakeResp({"task": {"id": "task_v2_123", "status": "succeeded", "content": {"url": "https://cdn/final.mp4"}}})

    monkeypatch.setattr(requests, "post", _fake_post)
    monkeypatch.setattr(requests, "get", _fake_get)

    # Even if user config still specifies legacy `/v1`, h3-api upgrades to `/v2`
    monkeypatch.setenv("MINIMAX_BASE_URL", "https://api.minimax.io/v1")
    cfg = load_config()
    meta = api_r.render_via_api(
        backend="h3-api",
        source_video=src,
        structure_video=wm,
        first_frame=f0,
        free_caption={"summary": "A red car.", "detailed_description": "[Shot 1] Drives forward."},
        out_mp4=out_mp4,
        cfg=cfg,
    )
    assert meta["provider"] == "minimax-official"
    assert meta["task_id"] == "task_v2_123"
    assert posted[0][0] == "https://api.minimax.io/v2/video_generation"
    assert posted[0][1]["reference_videos"] == ["https://cdn/wm.mp4"]
    assert posted[0][1]["reference_images"] == ["https://cdn/f0.png"]
    assert polled == ["https://api.minimax.io/v2/query/video_generation/task_v2_123"]


def test_python_module_entrypoints_exist():
    """Review #7: `python -m vecode.renderers` and `python -m vecode.image_editors` must work."""
    for mod in ("vecode.renderers", "vecode.image_editors"):
        proc = subprocess.run(
            [sys.executable, "-m", mod, "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{mod} failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_batch_sharding_with_cases_and_all_skipped_exit_code(monkeypatch, tmp_path: Path):
    """Review #9 & #12: `--cases` still shards across multi-GPU ranks; all-skipped returns exit code 1."""
    import vecode.cli as cli_mod

    manifest = tmp_path / "manifest.json"
    items = [{"case_id": f"c{i}", "vid_id": f"v{i}", "edit_prompt": f"edit {i}"} for i in range(4)]
    manifest.write_text(json.dumps(items), encoding="utf-8")

    mave_root = tmp_path / "mave"
    vid_dir = tmp_path / "vids"
    vid_dir.mkdir()
    for i in range(4):
        d = mave_root / f"v{i}"
        d.mkdir(parents=True)
        (d / "scene.blend").write_bytes(b"B")
        (d / "whitemodel.mp4").write_bytes(b"W")
        (vid_dir / f"v{i}.mp4").write_bytes(b"V")

    ran_by_rank: dict[int, list[str]] = {0: [], 1: []}
    monkeypatch.setattr(
        cli_mod, "run_edit_case",
        lambda **kw: ran_by_rank[int(kw["gpu"])].append(kw["case"]["case_id"]) or tmp_path / "out.mp4",
    )

    for rank in (0, 1):
        parser = cli_mod.build_parser()
        ns = parser.parse_args([
            "batch",
            "--manifest", str(manifest),
            "--cases", "c0", "c1", "c2", "c3",
            "--rank", str(rank), "--world-size", "2", "--gpu", str(rank),
            "--mave-root", str(mave_root),
            "--edit-root", str(tmp_path / "edit"),
            "--render-root", str(tmp_path / "render"),
            "--vid-720p-dir", str(vid_dir),
        ])
        assert cli_mod._cmd_batch(ns) == 0

    assert ran_by_rank[0] == ["c0", "c2"]
    assert ran_by_rank[1] == ["c1", "c3"]

    # All-skipped batch must return exit code 1
    empty_mave = tmp_path / "empty_mave"
    empty_mave.mkdir()
    ns_skip = cli_mod.build_parser().parse_args([
        "batch",
        "--manifest", str(manifest),
        "--mave-root", str(empty_mave),
        "--edit-root", str(tmp_path / "edit2"),
        "--render-root", str(tmp_path / "render2"),
        "--vid-720p-dir", str(vid_dir),
    ])
    assert cli_mod._cmd_batch(ns_skip) == 1


def test_config_yaml_overrides_cli_defaults_and_propagates_env(monkeypatch, tmp_path: Path):
    """Review #10: `--config custom.yaml` must populate CLI parser defaults and propagate `VECODE_CONFIG`."""
    import vecode.cli as cli_mod
    import vecode.core.harness as harness_mod

    for v in (
        "VECODE_CONFIG", "VECODE_AGENT", "VECODE_AGENT_MODEL", "VECODE_RENDERER",
        "VECODE_IMAGE_BACKEND", "VECODE_RECON_BACKEND", "VECODE_KEEP_AUDIO", "VECODE_NATIVE_AUDIO",
        "RENDER_VIDEO_MAX_CALLS", "VECODE_RENDER_STEPS",
    ):
        monkeypatch.delenv(v, raising=False)

    cfg_p = tmp_path / "custom.yaml"
    cfg_p.write_text(
        "defaults:\n"
        "  agent: claude\n"
        "  agent_model: claude-custom\n"
        "  reasoning_effort: medium\n"
        "  recon_backend: agent-direct\n"
        "  renderer: seedance-api\n"
        "  image_backend: seedream-api\n"
        "  max_renders: 1\n"
        "  max_image_edits: 2\n"
        "  render_steps: 20\n"
        "  keep_audio: true\n"
        "  native_audio: true\n",
        encoding="utf-8",
    )
    parser = cli_mod.build_parser(str(cfg_p))
    ns = parser.parse_args(["--config", str(cfg_p), "edit", "in.mp4", "Orbit 90"])
    assert ns.agent == "claude"
    assert ns.model == "claude-custom"
    assert ns.reasoning_effort == "medium"
    assert ns.recon_backend == "agent-direct"
    assert ns.renderer == "seedance-api"
    assert ns.image_backend == "seedream-api"
    assert ns.max_renders == 1
    assert ns.max_image_edits == 2
    assert ns.steps == 20
    assert ns.keep_audio is True
    assert ns.native_audio is True

    ns_b = parser.parse_args([
        "--config", str(cfg_p), "batch",
        "--manifest", "m.json", "--mave-root", "m",
        "--edit-root", "e", "--render-root", "r", "--vid-720p-dir", "v",
    ])
    assert ns_b.agent == "claude"
    assert ns_b.image_backend == "seedream-api"
    assert ns_b.max_renders == 1
    assert ns_b.steps == 20
    assert ns_b.keep_audio is True

    # Ensure `_extract_config_arg` ignores `--config` inside subcommand args & `batch` clamps `auto`
    assert cli_mod._extract_config_arg(["edit", "in.mp4", "--agent-cmd", "tool --config x.yaml"]) == ""
    cfg_auto = tmp_path / "auto.yaml"
    cfg_auto.write_text("defaults:\n  renderer: auto\n  image_backend: auto\n", encoding="utf-8")
    ns_b_auto = cli_mod.build_parser(str(cfg_auto)).parse_args([
        "batch", "--manifest", "m.json", "--mave-root", "m",
        "--edit-root", "e", "--render-root", "r", "--vid-720p-dir", "v",
    ])
    assert ns_b_auto.renderer == "h3" and ns_b_auto.image_backend == "minimax-h3-image"

    # Verify VECODE_CONFIG is injected into agent subprocess environment
    seen_env: dict[str, str] = {}
    monkeypatch.setattr(harness_mod, "ensure_720p", lambda s, d, force=False, cfg=None: (Path(d).write_bytes(b"\x00" * 16_000), Path(d))[1])
    monkeypatch.setattr(harness_mod, "extract_first_frame", lambda s, d, cfg=None: (Path(d).write_bytes(b"PNG"), Path(d))[1])
    monkeypatch.setattr(harness_mod, "make_single_sheet", lambda s, d, overwrite=False, cfg=None: (Path(d).write_bytes(b"PNG"), Path(d))[1])
    monkeypatch.setattr(harness_mod, "probe_video", lambda p, cfg=None: {
        "width": 1280, "height": 720, "fps": 24.0, "nb_frames": 24, "duration": 1.0, "r_frame_rate": "24/1", "has_audio": False,
    })
    monkeypatch.setattr(harness_mod, "inspect_blend", lambda b, out, cfg=None: (Path(out).write_text("{}", encoding="utf-8"), Path(out))[1])

    def _cap_env(**kwargs):
        seen_env.update(kwargs["env"])
        wd = Path(kwargs["work_dir"])
        (wd / "edited_whitemodel.mp4").write_bytes(b"\x00" * 16_000)
        (wd / "caption.json").write_text('{"summary":"s","detailed_description":"d"}', encoding="utf-8")
        return 0, False, 0.1

    monkeypatch.setattr(harness_mod, "run_agent_session", _cap_env)
    src = tmp_path / "src.mp4"
    src.write_bytes(b"\x00" * 16_000)
    blend = tmp_path / "s.blend"
    blend.write_bytes(b"B")
    wm = tmp_path / "wm.mp4"
    wm.write_bytes(b"\x00" * 16_000)
    harness_mod.run_edit_case(
        case={"case_id": "cfg_env", "edit_prompt": "x"},
        scene_blend=blend, orig_whitemodel=wm,
        work_dir=tmp_path / "wcfg", render_case_dir=tmp_path / "wcfg",
        source_video=src, renderer="export-pack", inner_only=True,
        cfg=load_config(cfg_p),
    )
    assert seen_env.get("VECODE_CONFIG") == str(cfg_p.resolve())


def test_mcp_stdio_redirects_tool_stdout_to_stderr(monkeypatch, capsys, tmp_path: Path):
    """Review #11: MCP tool prints must never pollute JSON-RPC stdout."""
    import vecode.mcp_server as mcp_mod

    def _noisy_tool(name, args):
        print("NOISY_NON_JSON_STDOUT_LOG")
        return {"ok": True, "tool": name}

    monkeypatch.setattr(mcp_mod, "dispatch_tool", _noisy_tool)
    resp = mcp_mod.handle_rpc_message({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": "build_report", "arguments": {}},
    })
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "NOISY_NON_JSON_STDOUT_LOG" in captured.err
    assert resp and resp["result"]["isError"] is False

    # End-to-end stdio subprocess smoke test using `edit_first_frame` (manual backend prints to stdout!)
    src_img = tmp_path / "orig_first.png"
    src_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    req_lines = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {
                "name": "edit_first_frame",
                "arguments": {
                    "source_path": str(src_img),
                    "prompt": "Make the jacket bright red.",
                    "out_path": str(tmp_path / "edited_first.png"),
                    "backend": "manual",
                },
            },
        }),
    ]) + "\n"
    proc = subprocess.run(
        [sys.executable, "-m", "vecode.mcp_server"],
        input=req_lines,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == 2
    parsed = [json.loads(ln) for ln in out_lines]
    assert parsed[0]["id"] == 1
    assert parsed[1]["id"] == 2 and parsed[1]["result"]["isError"] is False
    assert "MANUAL_FIRST_FRAME_PROMPT_SAVED" in proc.stderr


def test_doctor_exit_codes_and_short_clip_duration_padding(monkeypatch, tmp_path: Path):
    """Review #12: doctor fails on broken/missing core tools & honors *_BIN; match_video_to_source pads short clips."""
    import vecode.doctor as doc_mod
    import vecode.media as media_mod

    # 1. Broken binary (non-zero `--version`) reports ok=False
    bad_bin = tmp_path / "broken_tool"
    bad_bin.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    bad_bin.chmod(0o755)
    ok, msg = doc_mod._check_bin_version(str(bad_bin), "--version")
    assert ok is False and "version check failed" in msg

    # 2. doctor honors *_BIN env overrides
    fake_codex = tmp_path / "my_codex"
    fake_codex.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
    fake_codex.chmod(0o755)
    monkeypatch.setenv("CODEX_BIN", str(fake_codex))
    rep = doc_mod.run_doctor()
    assert rep["agents"]["codex"] is True

    # 3. print_doctor returns 1 whenever any core tool is missing (both text & json)
    fake_report_missing_ffmpeg = {
        "python": "3.12",
        "config_file": None,
        "core_tools": {
            "blender": {"ok": True, "detail": "ok"},
            "ffmpeg": {"ok": False, "detail": "NOT FOUND"},
            "ffprobe": {"ok": False, "detail": "NOT FOUND"},
        },
        "gpu": {"type": "cpu", "devices": []},
        "agents": {},
        "local_backends": {},
        "cloud_api_backends": {},
    }
    monkeypatch.setattr(doc_mod, "run_doctor", lambda cfg=None: fake_report_missing_ffmpeg)
    assert doc_mod.print_doctor(as_json=False) == 1
    assert doc_mod.print_doctor(as_json=True) == 1

    fake_report_all_ok = {
        **fake_report_missing_ffmpeg,
        "core_tools": {
            "blender": {"ok": True, "detail": "ok"},
            "ffmpeg": {"ok": True, "detail": "ok"},
            "ffprobe": {"ok": True, "detail": "ok"},
        },
    }
    monkeypatch.setattr(doc_mod, "run_doctor", lambda cfg=None: fake_report_all_ok)
    assert doc_mod.print_doctor(as_json=False) == 0
    assert doc_mod.print_doctor(as_json=True) == 0

    # 4. match_video_to_source adds tpad when raw_mp4 is shorter than orig_dur
    ffmpeg_cmds: list[list[str]] = []

    def _fake_probe(p, cfg=None):
        dur = 3.0 if Path(p).name == "short_raw.mp4" else 6.0
        return {"width": 1280, "height": 720, "fps": 24.0, "duration": dur, "nb_frames": int(dur * 24), "r_frame_rate": "24/1", "has_audio": False}

    def _fake_run(cmd, check=True, **kw):
        ffmpeg_cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"MP4")

    monkeypatch.setattr(media_mod, "probe_video", _fake_probe)
    monkeypatch.setattr(media_mod.subprocess, "run", _fake_run)

    raw_short = tmp_path / "short_raw.mp4"
    raw_short.write_bytes(b"R")
    raw_long = tmp_path / "long_raw.mp4"
    raw_long.write_bytes(b"R")
    src = tmp_path / "src.mp4"
    src.write_bytes(b"S")

    media_mod.match_video_to_source(raw_short, 6.0, src, tmp_path / "out1.mp4")
    vf1 = ffmpeg_cmds[-1][ffmpeg_cmds[-1].index("-vf") + 1]
    assert "tpad=stop_mode=clone:stop_duration=" in vf1

    media_mod.match_video_to_source(raw_long, 6.0, src, tmp_path / "out2.mp4")
    vf2 = ffmpeg_cmds[-1][ffmpeg_cmds[-1].index("-vf") + 1]
    assert "tpad=" not in vf2


def test_multi_agent_plugin_manifests_and_zero_install_mcp_launcher():
    """Verify native plugin manifests (Claude, Codex, Antigravity, Gemini CLI, Cursor, DSH/.agents) and stdio MCP launcher."""
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    manifests = [
        root / ".claude-plugin" / "plugin.json",
        root / ".claude-plugin" / "marketplace.json",
        root / ".codex-plugin" / "plugin.json",
        root / ".codex-plugin" / "mcp.json",
        root / ".agents" / "plugins" / "marketplace.json",
        root / ".antigravity-plugin" / "plugin.json",
        root / "mcp_config.json",
        root / "gemini-extension.json",
        root / ".cursor-plugin" / "plugin.json",
        root / ".mcp.json",
    ]
    for mf in manifests:
        assert mf.is_file(), f"Missing manifest: {mf}"
        parsed = json.loads(mf.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and parsed, f"Invalid JSON object in {mf}"

    # Universal .agents/skills symlink resolves to canonical SKILL.md (DSH, OpenCode, ZCode, Cursor, Codex)
    canonical_skill = (root / "skills" / "video-editing-as-coding" / "SKILL.md").resolve()
    agents_skill = (root / ".agents" / "skills" / "video-editing-as-coding" / "SKILL.md").resolve()
    assert canonical_skill.is_file()
    assert agents_skill == canonical_skill

    # Zero-install MCP launcher works via stdlib fallback even when `vecode-mcp` is NOT on PATH
    launcher = root / "scripts" / "plugin_mcp_launcher.py"
    assert launcher.is_file()
    reqs = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}) + "\n"
    )
    for force_flag in ("0", "1"):
        clean_env = {
            "PATH": "/usr/bin:/bin",
            "HOME": os.environ.get("HOME", ""),
            "VECODE_MCP_FORCE_STDLIB": force_flag,
        }
        proc = subprocess.run(
            [sys.executable, str(launcher)],
            input=reqs,
            text=True,
            capture_output=True,
            env=clean_env,
            timeout=15,
        )
        assert proc.returncode == 0, f"launcher (force_stdlib={force_flag}) failed: stderr={proc.stderr}"
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        assert len(lines) == 2, f"Expected 2 pure JSON-RPC lines, got: {lines}"
        init_resp = json.loads(lines[0])
        list_resp = json.loads(lines[1])
        assert init_resp["result"]["serverInfo"]["name"] == "vecode-mcp"
        tool_names = {t["name"] for t in list_resp["result"]["tools"]}
        assert {"inspect_scene", "render_whitemodel", "edit_first_frame", "render_video", "export_pack", "build_report"} <= tool_names


def test_blender_invocations_pass_python_exit_code_1(monkeypatch, tmp_path: Path):
    """Ensure Blender calls always pass `--python-exit-code 1` so Python errors fail loudly."""
    import vecode.blender.render_blend as rb_mod
    from vecode.core.prompt import build_edit_prompt
    from vecode.recon.agent_direct import AGENT_RECON_PROMPT

    cmds: list[list[str]] = []

    def _fake_run(cmd, **kw):
        cmds.append(list(cmd))

    monkeypatch.setattr(rb_mod.subprocess, "run", _fake_run)
    blend = tmp_path / "s.blend"
    blend.write_bytes(b"BLENDER")
    rb_mod.inspect_blend(blend, tmp_path / "info.json")
    assert "--python-exit-code" in cmds[-1]
    assert cmds[-1][cmds[-1].index("--python-exit-code") + 1] == "1"

    prompt_txt = build_edit_prompt(
        case_id="t",
        edit_prompt="Orbit",
        work_dir=str(tmp_path),
        source_video=str(tmp_path / "src.mp4"),
        video_info={"width": 1280, "height": 720, "nb_frames": 24, "duration": 1.0, "r_frame_rate": "24/1"},
        blender_bin="blender",
        render_blend_cmd="vecode render-blend",
        edit_first_cmd="vecode edit-frame",
        render_video_cmd="vecode render-video",
    )
    assert "--python-exit-code 1" in prompt_txt
    assert "--python-exit-code 1" in AGENT_RECON_PROMPT
    skill_txt = (Path(__file__).resolve().parents[1] / "skills" / "video-editing-as-coding" / "SKILL.md").read_text(encoding="utf-8")
    assert "--python-exit-code 1" in skill_txt
