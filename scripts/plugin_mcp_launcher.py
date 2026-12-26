#!/usr/bin/env python3
"""Zero-install stdio MCP launcher for multi-agent plugins (Claude Code, Codex, Antigravity, Gemini CLI, Cursor, DSH, ZCode, OpenCode).

Resolution order:
  1. Installed `vecode-mcp` console script on PATH (preserves user's venv/extras).
  2. Local repo virtualenv `<plugin_root>/.venv/bin/vecode-mcp` (or Scripts/vecode-mcp.exe on Windows).
  3. Zero-dependency stdlib fallback running `vecode.mcp_server` directly from `<plugin_root>/src`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def _exec_or_run(cmd: list[str], env: dict[str, str] | None = None) -> int:
    if os.name != "nt":
        if env is not None:
            os.execve(cmd[0], cmd, env)
        else:
            os.execv(cmd[0], cmd)
        return 0
    return subprocess.call(cmd, env=env)


def main() -> int:
    plugin_root = Path(__file__).resolve().parents[1]
    force_stdlib = os.environ.get("VECODE_MCP_FORCE_STDLIB", "").strip().lower() in ("1", "true", "yes")

    # 1. Prefer an installed `vecode-mcp` binary on PATH (inherits Pillow/requests/etc. if installed)
    if not force_stdlib:
        installed = shutil.which("vecode-mcp")
        if installed:
            return _exec_or_run([installed, *sys.argv[1:]])

        # 2. Check a repo-local .venv if present
        venv_candidates = [
            plugin_root / ".venv" / "bin" / "vecode-mcp",
            plugin_root / ".venv" / "Scripts" / "vecode-mcp.exe",
        ]
        for cand in venv_candidates:
            if cand.is_file():
                return _exec_or_run([str(cand), *sys.argv[1:]])

    # 3. Zero-dependency fallback directly from `<plugin_root>/src`
    src_dir = plugin_root / "src"
    if not (src_dir / "vecode" / "mcp_server.py").is_file():
        sys.stderr.write(
            f"vecode plugin launcher could not locate `src/vecode/mcp_server.py` under {plugin_root}.\n"
            "Install the package with: pip install -e '.[vision,api]'\n"
        )
        return 1

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else str(src_dir)
    return _exec_or_run([sys.executable, "-m", "vecode.mcp_server", *sys.argv[1:]], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
