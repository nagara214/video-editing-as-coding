"""Built-in zero-CLI multimodal OpenAI-compatible agent loop (`--agent openai-api`).

Works with any OpenAI-compatible Vision + Tool-Calling endpoint (DeepSeek, GPT-6.3 Astra,
Claude/Gemini OpenAI gateways, local vLLM) — requires only `OPENAI_API_KEY` (and optional
`OPENAI_BASE_URL` + `OPENAI_MODEL`), with no external coding-agent CLI installed.
"""
from __future__ import annotations

import base64
import json
import mimetypes
import os
import subprocess
import time
from pathlib import Path
from typing import Any

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": "Execute a shell command inside the editing working directory and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "timeout_sec": {"type": "integer", "description": "Command timeout in seconds (default 1800)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_text_file",
            "description": "Read a text/JSON/Python file inside the working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute path."},
                    "max_chars": {"type": "integer", "description": "Max characters to return (default 24000)."},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_text_file",
            "description": "Create or overwrite a text/JSON/Python file inside the working directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative or absolute path."},
                    "content": {"type": "string", "description": "Full file contents."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_image",
            "description": "Visually inspect a PNG/JPG image (contact sheet, first frame, or white-model preview).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to PNG/JPG image inside working directory."},
                },
                "required": ["path"],
            },
        },
    },
]


def _resolve_in_workdir(work_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (work_dir / p).resolve()


def _image_to_data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def run_openai_agent_loop(
    *,
    prompt_text: str,
    work_dir: Path,
    log_path: Path,
    env: dict[str, str],
    model: str,
    timeout: int = 8400,
    max_turns: int = 40,
) -> int:
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as e:
        raise RuntimeError("`--agent openai-api` requires the `openai` package (`pip install openai`).") from e

    openai_key = os.environ.get("OPENAI_API_KEY")
    deepseek_key = os.environ.get("DEEPSEEK_API_KEY")
    api_key = openai_key or deepseek_key
    if not api_key:
        raise RuntimeError("`--agent openai-api` requires `OPENAI_API_KEY` (or `DEEPSEEK_API_KEY`).")
    base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("DEEPSEEK_BASE_URL") or None
    if base_url is None and deepseek_key and not openai_key:
        base_url = "https://api.deepseek.com/v1"

    client = OpenAI(api_key=api_key, base_url=base_url)
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous multimodal Code Agent editing videos via Blender 3D scene programs. "
                "Use the provided tools (`run_bash`, `read_text_file`, `write_text_file`, `inspect_image`) to "
                "complete the entire workflow and produce `edit_result.json` without asking the user questions."
            ),
        },
        {"role": "user", "content": prompt_text},
    ]

    t0 = time.monotonic()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as lf:
        for turn in range(1, max_turns + 1):
            if time.monotonic() - t0 > timeout:
                lf.write(f"\n[TIMEOUT] Exceeded {timeout}s at turn {turn}\n")
                return 124
            resp = None
            for api_try in range(1, 5):
                try:
                    resp = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=TOOLS_SCHEMA,
                        tool_choice="auto",
                    )
                    break
                except Exception as e:
                    err_s = str(e).lower()
                    is_transient = any(t in err_s for t in ("429", "rate limit", "502", "503", "504", "timeout", "temporarily"))
                    if is_transient and api_try < 4:
                        sleep_s = 10 * api_try
                        lf.write(f"\n[WARN] Transient API error on turn {turn} (try {api_try}/4): {e}; retrying in {sleep_s}s\n")
                        lf.flush()
                        time.sleep(sleep_s)
                        continue
                    raise
            if not resp or not getattr(resp, "choices", None):
                lf.write(f"\n[ERROR] Empty completion choices on turn {turn}\n")
                return 1
            msg = resp.choices[0].message
            lf.write(f"\n=== TURN {turn} ===\n")
            if msg.content:
                lf.write(msg.content + "\n")
            lf.flush()

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                assistant_entry["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            messages.append(assistant_entry)

            if not msg.tool_calls:
                return 0

            pending_images: list[tuple[str, str]] = []
            for tc in msg.tool_calls:
                fname = tc.function.name
                try:
                    fargs = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    fargs = {}
                lf.write(f"[TOOL] {fname}({json.dumps(fargs)[:400]})\n")

                if fname == "run_bash":
                    cmd = str(fargs.get("command", ""))
                    t_cmd = int(fargs.get("timeout_sec") or 1800)
                    try:
                        p = subprocess.run(
                            cmd, shell=True, cwd=str(work_dir), env=env,
                            capture_output=True, text=True, timeout=t_cmd,
                        )
                        out_str = f"exit_code={p.returncode}\nSTDOUT:\n{p.stdout[-8000:]}\nSTDERR:\n{p.stderr[-4000:]}"
                    except subprocess.TimeoutExpired:
                        out_str = f"ERROR: command timed out after {t_cmd}s"
                    except Exception as e:
                        out_str = f"ERROR: {e}"
                elif fname == "read_text_file":
                    target = _resolve_in_workdir(work_dir, str(fargs.get("path", "")))
                    max_c = int(fargs.get("max_chars") or 24000)
                    out_str = target.read_text(encoding="utf-8", errors="replace")[:max_c] if target.is_file() else f"ERROR: file not found: {target}"
                elif fname == "write_text_file":
                    target = _resolve_in_workdir(work_dir, str(fargs.get("path", "")))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(str(fargs.get("content", "")), encoding="utf-8")
                    out_str = f"OK: wrote {len(str(fargs.get('content', '')))} chars to {target}"
                elif fname == "inspect_image":
                    target = _resolve_in_workdir(work_dir, str(fargs.get("path", "")))
                    if target.is_file():
                        pending_images.append((str(target), _image_to_data_uri(target)))
                        out_str = f"OK: loaded image {target}; attached in the next user message for visual inspection."
                    else:
                        out_str = f"ERROR: image not found: {target}"
                else:
                    out_str = f"ERROR: unknown tool {fname}"

                lf.write(f"[RESULT] {out_str[:600]}\n")
                lf.flush()
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": out_str})

            if pending_images:
                blocks: list[dict[str, Any]] = [{"type": "text", "text": "Attached image(s) requested via inspect_image:"}]
                for label, uri in pending_images:
                    blocks.append({"type": "text", "text": f"Image: {label}"})
                    blocks.append({"type": "image_url", "image_url": {"url": uri}})
                messages.append({"role": "user", "content": blocks})

    return 0
