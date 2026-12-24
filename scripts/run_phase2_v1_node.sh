#!/usr/bin/env bash
# Launch 8-GPU Phase 2 (v1) batch job with isolated per-GPU CODEX_HOME & clean process-tree teardown.
# Usage: bash scripts/run_phase2_v1_node.sh <job_tag> <node_rank> <num_nodes> <log_dir> [vecode batch args...]
set -euo pipefail

JOB_TAG="${1:?}"
NODE_RANK="${2:?}"
NUM_NODES="${3:?}"
LOG_DIR="${4:?}"
shift 4
EXTRA_ARGS=("$@")

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${VECODE_SR_PYTHON:-${SR_PYTHON:-python3}}"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$LOG_DIR"
TOTAL_GPUS=$((NUM_NODES * 8))
echo "=== [PHASE2-V1:${JOB_TAG}] node=${NODE_RANK}/${NUM_NODES} host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

PIDS=()
TMPS=()
kill_tree() {
  local sig="$1" pid="$2" k
  for k in $(pgrep -P "$pid" 2>/dev/null || true); do kill_tree "$sig" "$k"; done
  kill -"$sig" "$pid" 2>/dev/null || true
}
cleanup() {
  for p in "${PIDS[@]:-}"; do kill_tree TERM "$p"; done
  sleep 2
  for p in "${PIDS[@]:-}"; do kill_tree KILL "$p"; done
  for t in "${TMPS[@]:-}"; do rm -rf "$t" 2>/dev/null || true; done
}
trap cleanup EXIT INT TERM

for g in 0 1 2 3 4 5 6 7; do
  RANK=$((NODE_RANK * 8 + g))
  TMP_HOME="$(mktemp -d "/tmp/vecode_codex_p2_${JOB_TAG}_g${g}_XXXXXX")"
  TMPS+=("$TMP_HOME")
  if [ -n "${CODEX_HOME:-}" ] && [ -d "${CODEX_HOME}" ]; then
    cp -a "${CODEX_HOME}/." "$TMP_HOME/" 2>/dev/null || true
  fi
  (
    export CODEX_HOME="$TMP_HOME"
    exec "$PY" -u -m vecode.cli batch \
      --gpu "$g" \
      --rank "$RANK" \
      --world-size "$TOTAL_GPUS" \
      "${EXTRA_ARGS[@]}"
  ) > "$LOG_DIR/n${NODE_RANK}_g${g}.log" 2>&1 &
  PIDS+=("$!")
  sleep 4
done

FAIL=0
for p in "${PIDS[@]}"; do
  wait "$p" || FAIL=$((FAIL + 1))
done
echo "=== [PHASE2-V1:${JOB_TAG}] DONE fail=${FAIL} ==="
exit "$FAIL"
