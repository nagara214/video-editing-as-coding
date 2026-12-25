"""Headless coding-agent command builders and resilient session runner.

Supports 10 coding agents out of the box (without altering the core dual-loop protocol):
  - `codex`      OpenAI Codex CLI (`codex exec ...`)
  - `claude`     Claude Code (`claude -p --dangerously-skip-permissions`)
  - `dsh`        DeepSeek Harness (`dsh --profile headless` / `npx -y @deepseek-ai/dsh --profile headless`)
  - `zcode`      Z.ai GLM ZCode CLI (`zcode --prompt ... --cwd ... --mode yolo`)
  - `gemini`     Gemini CLI (`gemini -p ... --approval-mode yolo`)
  - `opencode`   OpenCode (`opencode run ...`)
  - `qwen-code`  Qwen Code (`qwen -p ... --yolo`)
  - `kimi`       Kimi Code CLI (`kimi -p --file ...`)
  - `openai-api` Built-in zero-CLI multimodal Vision + Tool-Calling loop (`vecode.agents.openai_loop`)
  - `custom-cmd` User-provided shell command template (`--agent-cmd` / `VECODE_AGENT_CMD`)
"""
from __future__ import annotations

import json
import os
import random
import shlex
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AGENT_DRIVERS = (
    "codex",
    "claude",
    "dsh",
    "zcode",
    "gemini",
    "opencode",
    "qwen-code",
    "kimi",
    "openai-api",
    "custom-cmd",
)


@dataclass
class AgentInvocation:
    cmd: list[str]
    use_stdin_prompt: bool = False
    use_shell: bool = False
    shell_cmd: str = ""


def _resolve_bin(env_var: str, default_name: str) -> str:
    val = os.environ.get(env_var, "").strip()
    if val:
        return val
    return shutil.which(default_name) or default_name


def build_agent_command(
    *,
    agent: str,
    prompt_file: Path,
    work_dir: Path,
    model: str = "",
    reasoning_effort: str = "high",
    custom_cmd: str = "",
) -> AgentInvocation:
    name = agent.strip().lower()
    prompt_text = prompt_file.read_text(encoding="utf-8") if prompt_file.is_file() else ""

    if name == "codex":
        bin_path = _resolve_bin("CODEX_BIN", "codex")
        cmd = [bin_path, "exec"]
        if model:
            cmd += ["-m", model]
        if reasoning_effort:
            cmd += ["-c", f'model_reasoning_effort="{reasoning_effort}"']
        cmd += [
            "--ephemeral",
            "--skip-git-repo-check",
            "--dangerously-bypass-approvals-and-sandbox",
            "-C", str(work_dir),
            "-",
        ]
        return AgentInvocation(cmd=cmd, use_stdin_prompt=True)

    if name == "claude":
        bin_path = _resolve_bin("CLAUDE_BIN", "claude")
        cmd = [bin_path, "-p", "--dangerously-skip-permissions"]
        if model:
            cmd += ["--model", model]
        return AgentInvocation(cmd=cmd, use_stdin_prompt=True)

    if name == "dsh":
        # DeepSeek Harness (`dsh` or `npx -y @deepseek-ai/dsh --profile headless`)
        dsh_bin = os.environ.get("DSH_BIN", "").strip() or shutil.which("dsh")
        if dsh_bin:
            cmd = [dsh_bin, "--profile", "headless"]
        else:
            cmd = [shutil.which("npx") or "npx", "-y", "@deepseek-ai/dsh", "--profile", "headless"]
        return AgentInvocation(cmd=cmd, use_stdin_prompt=True)

    if name == "zcode":
        bin_path = _resolve_bin("ZCODE_BIN", "zcode")
        cmd = [bin_path, "--prompt", prompt_text, "--cwd", str(work_dir), "--mode", "yolo"]
        return AgentInvocation(cmd=cmd, use_stdin_prompt=False)

    if name == "gemini":
        bin_path = _resolve_bin("GEMINI_BIN", "gemini")
        cmd = [bin_path, "-p", prompt_text, "--approval-mode", "yolo"]
        if model:
            cmd += ["-m", model]
        return AgentInvocation(cmd=cmd, use_stdin_prompt=False)

    if name == "opencode":
        bin_path = _resolve_bin("OPENCODE_BIN", "opencode")
        cmd = [bin_path, "run"]
        if model:
            cmd += ["-m", model]
        cmd.append(prompt_text)
        return AgentInvocation(cmd=cmd, use_stdin_prompt=False)

    if name == "qwen-code":
        bin_path = _resolve_bin("QWEN_CODE_BIN", "qwen")
        cmd = [bin_path, "-p", prompt_text, "--yolo"]
        if model:
            cmd += ["-m", model]
        return AgentInvocation(cmd=cmd, use_stdin_prompt=False)

    if name == "kimi":
        bin_path = _resolve_bin("KIMI_BIN", "kimi")
        cmd = [bin_path, "-p", "--file", str(prompt_file)]
        return AgentInvocation(cmd=cmd, use_stdin_prompt=False)

    if name == "custom-cmd":
        tmpl = custom_cmd or os.environ.get("VECODE_AGENT_CMD", "").strip()
        if not tmpl:
            raise ValueError("`custom-cmd` agent requires `--agent-cmd` or `VECODE_AGENT_CMD`.")
        rendered = tmpl.format(
            prompt_file=shlex.quote(str(prompt_file)),
            work_dir=shlex.quote(str(work_dir)),
            model=shlex.quote(model),
        )
        return AgentInvocation(cmd=[], use_shell=True, shell_cmd=rendered)

    raise ValueError(f"Unsupported agent driver: {agent}. Choose from: {', '.join(AGENT_DRIVERS)}")


def run_agent_session(
    *,
    agent: str,
    prompt_file: Path,
    work_dir: Path,
    log_path: Path,
    env: dict[str, str],
    model: str = "",
    reasoning_effort: str = "high",
    timeout: int = 8400,
    max_api_attempts: int = 10,
    custom_cmd: str = "",
    case_id: str = "case",
) -> tuple[int, bool, float]:
    """Execute a coding-agent session with clean process-group timeout and transient API retry."""
    t0 = time.perf_counter()

    if agent.strip().lower() == "openai-api":
        from vecode.agents.openai_loop import run_openai_agent_loop

        default_openai_model = (
            os.environ.get("OPENAI_MODEL")
            or ("deepseek-chat" if (os.environ.get("DEEPSEEK_API_KEY") and not os.environ.get("OPENAI_API_KEY")) else "gpt-4o")
        )
        rc = run_openai_agent_loop(
            prompt_text=prompt_file.read_text(encoding="utf-8"),
            work_dir=work_dir,
            log_path=log_path,
            env=env,
            model=model or default_openai_model,
            timeout=timeout,
        )
        return rc, False, round(time.perf_counter() - t0, 2)

    inv = build_agent_command(
        agent=agent,
        prompt_file=prompt_file,
        work_dir=work_dir,
        model=model,
        reasoning_effort=reasoning_effort,
        custom_cmd=custom_cmd,
    )

    timed_out = False
    rc = -1
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")

    for attempt in range(1, max_api_attempts + 1):
        timed_out = False
        rc = -1
        mode = "w" if attempt == 1 else "a"
        with open(log_path, mode, encoding="utf-8") as lf:
            if attempt > 1:
                lf.write(
                    f"\n\n=== [RETRY attempt {attempt}/{max_api_attempts} at "
                    f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] ===\n"
                )
                lf.flush()
            stdin_handle = open(prompt_file, "r", encoding="utf-8") if inv.use_stdin_prompt else subprocess.DEVNULL
            try:
                proc = subprocess.Popen(
                    inv.shell_cmd if inv.use_shell else inv.cmd,
                    stdin=stdin_handle,
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    cwd=str(work_dir),
                    env=env,
                    shell=inv.use_shell,
                    start_new_session=True,
                )
                try:
                    rc = proc.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    print(f"[WARN] {case_id} ({agent}) timed out after {timeout}s; killing process group {proc.pid}", flush=True)
                    for sig, wait_s in ((signal.SIGTERM, 15), (signal.SIGKILL, 10)):
                        try:
                            os.killpg(proc.pid, sig)
                            proc.wait(timeout=wait_s)
                            break
                        except Exception:
                            pass
                    time.sleep(2)
            finally:
                if hasattr(stdin_handle, "close"):
                    stdin_handle.close()

        if rc == 0 or timed_out:
            break

        calls_chk = work_dir / ".render_video_calls.json"
        has_render = calls_chk.is_file() and bool(json.loads(calls_chk.read_text(encoding="utf-8") or "[]"))
        tail_txt = log_path.read_text(errors="ignore")[-4000:]
        is_transient = any(tok in tail_txt for tok in (
            "429 Too Many Requests",
            "exceeded retry limit",
            "502 Bad Gateway",
            "503 Service Unavailable",
            "504 Gateway Timeout",
            "rate limit",
        ))
        if is_transient and not has_render and attempt < max_api_attempts:
            wait_s = min(300.0, 45.0 * attempt) + random.uniform(15.0, 90.0)
            print(
                f"[WARN] {case_id} ({agent}) hit transient API error (attempt {attempt}/{max_api_attempts}, rc={rc}); "
                f"sleeping {wait_s:.0f}s before retry",
                flush=True,
            )
            ctr_p = work_dir / ".edit_first_frame_calls.count"
            if ctr_p.is_file() and not (work_dir / "edited_first.png").is_file():
                ctr_p.unlink()
            time.sleep(wait_s)
            continue
        break

    return rc, timed_out, round(time.perf_counter() - t0, 2)
