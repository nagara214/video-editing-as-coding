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
    roles = [c.get("role") for c in p_h3_off["content"] if "role" in c]
    assert roles == ["reference_image", "reference_image", "reference_video"]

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
