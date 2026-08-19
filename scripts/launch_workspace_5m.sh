#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPT_PATH="${PROJECT_ROOT}/scripts/launch_workspace_5m.sh"
OUTPUT_ROOT="${PROJECT_ROOT}/work_dirs/koopman_workspace_5m_v1"
ANCHOR_PATH="${PROJECT_ROOT}/work_dirs/koopman_workspace_assets/v1/anchor_library_quarter_turn.npz"
STATUS_PATH="${OUTPUT_ROOT}/batch_status.json"
PID_PATH="${OUTPUT_ROOT}/batch.pid"
LOG_PATH="${OUTPUT_ROOT}/batch.log"

write_status() {
    local status="$1"
    local exit_code="$2"
    local timestamp
    timestamp="$(date -u +'%Y-%m-%dT%H:%M:%SZ')"
    printf '{\n  "status": "%s",\n  "pid": %s,\n  "exit_code": %s,\n  "updated_at_utc": "%s",\n  "requested_transitions": 5376000,\n  "output_root": "%s"\n}\n' \
        "${status}" "$$" "${exit_code}" "${timestamp}" "${OUTPUT_ROOT}" \
        > "${STATUS_PATH}"
}

if [[ "${1:-}" == "--worker" ]]; then
    write_status "running" -1
    set +e
    WORKSPACE_OUTPUT_ROOT="${OUTPUT_ROOT}" \
    WORKSPACE_ANCHOR_PATH="${ANCHOR_PATH}" \
    WORKSPACE_WORKER_COUNT=16 \
    WORKSPACE_EPISODES_PER_WORKER=56 \
    WORKSPACE_EPISODE_SECONDS=120 \
    WORKSPACE_BASE_SEED=12000 \
        "${PROJECT_ROOT}/scripts/collect_workspace_batch.sh"
    result=$?
    set -e
    if ((result == 0)); then
        write_status "completed" 0
    else
        write_status "failed" "${result}"
    fi
    exit "${result}"
fi

mkdir -p "${OUTPUT_ROOT}"
if [[ -f "${PID_PATH}" ]]; then
    read -r existing_pid < "${PID_PATH}"
    if [[ "${existing_pid}" =~ ^[0-9]+$ ]] && kill -0 "${existing_pid}" 2>/dev/null; then
        echo "workspace 5M collection is already running: pid=${existing_pid}"
        exit 0
    fi
fi
if find "${OUTPUT_ROOT}" -name 'episode_*.npz' -print -quit | grep -q .; then
    echo "Refusing to overwrite an existing 5M collection in ${OUTPUT_ROOT}" >&2
    exit 1
fi

setsid "${SCRIPT_PATH}" --worker > "${LOG_PATH}" 2>&1 < /dev/null &
job_pid=$!
printf '%s\n' "${job_pid}" > "${PID_PATH}"
echo "workspace 5M collection launched: pid=${job_pid}"
echo "status: ${STATUS_PATH}"
echo "log: ${LOG_PATH}"
