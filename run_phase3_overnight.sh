#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
CONFIG_FILE="${PHASE3_CONFIG:-$ROOT_DIR/phase3_config.json}"
REPORT_DIR="$ROOT_DIR/reports/phase3"
LOCK_FILE="$REPORT_DIR/overnight.lock"
WORKER_PID_FILE="$REPORT_DIR/overnight.worker.pid"
SERVICE_UNIT="phase3-continuous-search.service"

# systemd user services run outside a foreground command's process group and
# cgroup. setsid alone cannot survive supervisors that terminate the caller's
# entire command scope.
if [[ "${1:-}" == "--status" ]]; then
    systemctl --user status --no-pager "$SERVICE_UNIT" 2>&1 || true
    "$PYTHON_BIN" "$ROOT_DIR/phase3_research.py" status --root "$ROOT_DIR" --config "$CONFIG_FILE"
    exit 0
fi

if [[ "${1:-}" == "--stop" ]]; then
    systemctl --user stop "$SERVICE_UNIT"
    exit $?
fi

if [[ "${1:-}" != "--worker" ]]; then
    mkdir -p "$REPORT_DIR"
    if [[ ! -x "$PYTHON_BIN" ]]; then
        printf 'ERROR: project virtualenv Python not found: %s\n' "$PYTHON_BIN" >&2
        exit 2
    fi
    if [[ ! -f "$CONFIG_FILE" ]]; then
        printf 'ERROR: configuration file not found: %s\n' "$CONFIG_FILE" >&2
        exit 2
    fi
    if ! command -v systemd-run >/dev/null 2>&1 || ! command -v systemctl >/dev/null 2>&1; then
        printf 'ERROR: systemd-run and systemctl are required for persistent Phase 3 execution.\n' >&2
        exit 2
    fi
    if systemctl --user is-active --quiet "$SERVICE_UNIT"; then
        printf 'ERROR: Phase 3 search service is already active (%s).\n' "$SERVICE_UNIT" >&2
        exit 4
    fi
    systemctl --user reset-failed "$SERVICE_UNIT" >/dev/null 2>&1 || true

    STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
    LOG_FILE="$REPORT_DIR/overnight-$STAMP.log"
    : > "$LOG_FILE"
    printf '[%s] Phase 3 persistent service launcher starting\n' "$(date -u +%FT%TZ)" | tee -a "$LOG_FILE"
    printf 'Root: %s\nConfig: %s\nLog: %s\n' "$ROOT_DIR" "$CONFIG_FILE" "$LOG_FILE" | tee -a "$LOG_FILE"
    systemd-run --user \
        --unit="$SERVICE_UNIT" \
        --property=Type=exec \
        --property=KillMode=mixed \
        --property=TimeoutStopSec=300s \
        --property=Restart=on-failure \
        --property=RestartSec=30s \
        --property="RestartPreventExitStatus=1 2 3 4 5 130 143" \
        --property=StartLimitIntervalSec=1h \
        --property=StartLimitBurst=3 \
        --property="WorkingDirectory=$ROOT_DIR" \
        --setenv="PHASE3_CONFIG=$CONFIG_FILE" \
        --setenv=PYTHONUNBUFFERED=1 \
        "$ROOT_DIR/run_phase3_overnight.sh" --worker "$LOG_FILE"
    printf 'Phase 3 is running as %s. Log: %s\n' "$SERVICE_UNIT" "$LOG_FILE"
    printf 'Inspect with: %s --status\nStop gracefully with: %s --stop\n' "$ROOT_DIR/run_phase3_overnight.sh" "$ROOT_DIR/run_phase3_overnight.sh"
    exit 0
fi

LOG_FILE="${2:?internal worker requires its log file path}"
mkdir -p "$REPORT_DIR"
exec >> "$LOG_FILE" 2>&1
export PYTHONUNBUFFERED=1

if [[ ! -x "$PYTHON_BIN" ]]; then
    printf 'ERROR: project virtualenv Python not found: %s\n' "$PYTHON_BIN"
    exit 2
fi
if [[ ! -f "$CONFIG_FILE" ]]; then
    printf 'ERROR: configuration file not found: %s\n' "$CONFIG_FILE"
    exit 2
fi

exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    printf 'ERROR: another Phase 3 overnight run already holds %s\n' "$LOCK_FILE"
    exit 4
fi

WORKER_PID_FILE="$REPORT_DIR/overnight.worker.pid"
WORKER_PID_TEMP="$WORKER_PID_FILE.tmp"
printf '%s\n' "$$" > "$WORKER_PID_TEMP"
mv -f "$WORKER_PID_TEMP" "$WORKER_PID_FILE"
trap 'rm -f "$WORKER_PID_FILE" "$WORKER_PID_TEMP"' EXIT

printf '[%s] Phase 3 overnight worker starting (PID %s)\n' "$(date -u +%FT%TZ)" "$$"
printf 'Root: %s\nConfig: %s\nLog: %s\n' "$ROOT_DIR" "$CONFIG_FILE" "$LOG_FILE"

set +e
"$PYTHON_BIN" "$ROOT_DIR/phase3_research.py" config-check --root "$ROOT_DIR" --config "$CONFIG_FILE"
CONFIG_RC=$?
set -e
if [[ $CONFIG_RC -ne 0 ]]; then
    printf 'ERROR: Phase 3 configuration is incomplete or invalid (exit %s). No research data was opened.\n' "$CONFIG_RC"
    exit "$CONFIG_RC"
fi

STATUS_JSON="$("$PYTHON_BIN" "$ROOT_DIR/phase3_research.py" status --root "$ROOT_DIR" --config "$CONFIG_FILE")"
if ! printf '%s\n' "$STATUS_JSON" | "$PYTHON_BIN" -c 'import json,sys; state=json.load(sys.stdin).get("phase2", {}); sys.exit(0 if isinstance(state, dict) and state.get("status") != "not_ready" else 1)'; then
    printf '[%s] Waiting for Phase 2 development and holdout manifests.\n' "$(date -u +%FT%TZ)"
    PHASE2_RESTARTED=0
    while true; do
        STATUS_JSON="$("$PYTHON_BIN" "$ROOT_DIR/phase3_research.py" status --root "$ROOT_DIR" --config "$CONFIG_FILE")"
        if printf '%s\n' "$STATUS_JSON" | "$PYTHON_BIN" -c 'import json,sys; state=json.load(sys.stdin).get("phase2", {}); sys.exit(0 if isinstance(state, dict) and state.get("status") != "not_ready" else 1)'; then
            break
        fi
        PHASE2_STATUS="$("$PYTHON_BIN" "$ROOT_DIR/phase2_prepare.py" status --root "$ROOT_DIR")"
        if ! printf '%s\n' "$PHASE2_STATUS" | "$PYTHON_BIN" -c 'import json,sys; sys.exit(0 if json.load(sys.stdin).get("process_running") else 1)'; then
            if [[ $PHASE2_RESTARTED -eq 0 ]]; then
                printf '[%s] Phase 2 stopped before writing final manifests; resuming from its saved partition checkpoints.\n' "$(date -u +%FT%TZ)"
                "$PYTHON_BIN" "$ROOT_DIR/phase2_prepare.py" launch --root "$ROOT_DIR"
                PHASE2_RESTARTED=1
                sleep 5
                continue
            fi
            printf 'ERROR: Phase 2 stopped again before completion. Check reports/phase2/processing.log.\n'
            printf '%s\n' "$PHASE2_STATUS"
            exit 3
        fi
        printf '%s\n' "$PHASE2_STATUS" | "$PYTHON_BIN" -c 'import json,sys; s=json.load(sys.stdin); print("Phase 2 status:", s.get("status"), "progress:", s.get("progress_counts", {}))'
        sleep 60
    done
fi
printf '%s\n' "$STATUS_JSON"

if ! "$PYTHON_BIN" -c 'import sklearn, xgboost; print("scikit-learn", sklearn.__version__); print("xgboost", xgboost.__version__)'; then
    printf 'ERROR: ML dependencies are unavailable. Install requirements.txt before rerunning.\n'
    exit 5
fi

printf '[%s] Preflight passed; starting continuous Phase 3 search\n' "$(date -u +%FT%TZ)"
SEARCH_PID=""
stop_search() {
    trap - TERM INT
    printf '[%s] Stop requested; forwarding SIGTERM to Phase 3 (PID %s) for checkpointed shutdown.\n' "$(date -u +%FT%TZ)" "${SEARCH_PID:-unknown}"
    if [[ "$SEARCH_PID" =~ ^[0-9]+$ ]] && kill -0 "$SEARCH_PID" 2>/dev/null; then
        kill -TERM "$SEARCH_PID" 2>/dev/null || true
        set +e
        wait "$SEARCH_PID"
        set -e
    fi
    exit 143
}
trap stop_search TERM INT
set +e
"$PYTHON_BIN" "$ROOT_DIR/phase3_research.py" search-until-accepted --root "$ROOT_DIR" --config "$CONFIG_FILE" &
SEARCH_PID=$!
wait "$SEARCH_PID"
RUN_RC=$?
set -e
trap - TERM INT
printf '[%s] Phase 3 continuous search finished with exit code %s\n' "$(date -u +%FT%TZ)" "$RUN_RC"
exit "$RUN_RC"
