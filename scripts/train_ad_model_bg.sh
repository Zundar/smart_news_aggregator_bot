#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

LOG_DIR="${LOG_DIR:-$ROOT_DIR/logs}"
PID_FILE="${PID_FILE:-$LOG_DIR/train_ad_model.pid}"
STATE_FILE="${STATE_FILE:-$LOG_DIR/train_ad_model.state}"
PYTHON_BIN="${PYTHON_BIN:-$ROOT_DIR/.venv/bin/python}"

usage() {
  cat <<'EOF'
Usage:
  scripts/train_ad_model_bg.sh start
  scripts/train_ad_model_bg.sh status
  scripts/train_ad_model_bg.sh tail
  scripts/train_ad_model_bg.sh stop

Environment overrides:
  LOG_DIR     Directory for stdout/stderr logs and state files
  PID_FILE    PID file path
  STATE_FILE  State file path (stores run_id and log file path)
EOF
}

get_pid() {
  if [[ -f "$PID_FILE" ]]; then
    cat "$PID_FILE"
  fi
}

is_running() {
  local pid
  pid="$(get_pid || true)"
  [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null
}

print_state() {
  if [[ -f "$STATE_FILE" ]]; then
    cat "$STATE_FILE"
  fi
}

cleanup_stale_pid() {
  if [[ -f "$PID_FILE" ]] && ! is_running; then
    rm -f "$PID_FILE"
  fi
}

start() {
  if is_running; then
    local pid
    pid="$(get_pid)"
    echo "Training is already running (PID: $pid)."
    exit 0
  fi

  cleanup_stale_pid

  mkdir -p "$LOG_DIR"

  local run_id
  run_id="$(date +%Y%m%d_%H%M%S)"
  local log_file="$LOG_DIR/train_ad_model_${run_id}.log"
  local -a runner
  if [[ -x "$PYTHON_BIN" ]]; then
    runner=("$PYTHON_BIN")
  elif command -v uv >/dev/null 2>&1; then
    runner=(uv run python)
  else
    echo "Python runner not found. Expected $PYTHON_BIN or uv in PATH." >&2
    exit 1
  fi

  (
    cd "$ROOT_DIR"
    nohup "${runner[@]}" -u scripts/train_ad_model.py >"$log_file" 2>&1 &
    echo "$!" >"$PID_FILE"
  )

  echo "RUN_ID=$run_id" >"$STATE_FILE"
  echo "LOG_FILE=$log_file" >>"$STATE_FILE"
  echo "PID_FILE=$PID_FILE" >>"$STATE_FILE"

  local pid
  pid="$(get_pid)"
  echo "Started training in background."
  echo "PID: $pid"
  echo "Log: $log_file"
}

status() {
  cleanup_stale_pid

  if is_running; then
    local pid
    pid="$(get_pid)"
    echo "Training is running (PID: $pid)."
    print_state
  else
    echo "Training is not running."
  fi
}

tail_logs() {
  local log_file
  log_file="$(awk -F= '/^LOG_FILE=/{print $2}' "$STATE_FILE" 2>/dev/null || true)"
  if [[ -z "${log_file:-}" || ! -f "$log_file" ]]; then
    echo "Log file not found. Start training first."
    exit 1
  fi
  tail -f "$log_file"
}

stop() {
  cleanup_stale_pid

  if ! is_running; then
    echo "Training is not running."
    exit 0
  fi

  local pid
  pid="$(get_pid)"
  kill "$pid"

  for _ in {1..20}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "Training stopped."
      return
    fi
    sleep 1
  done

  echo "Process did not stop gracefully, sending SIGKILL..."
  kill -9 "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  echo "Training killed."
}

main() {
  local cmd="${1:-}"
  case "$cmd" in
    start) start ;;
    status) status ;;
    tail) tail_logs ;;
    stop) stop ;;
    *) usage; exit 1 ;;
  esac
}

main "$@"
