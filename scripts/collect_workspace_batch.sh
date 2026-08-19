#!/usr/bin/env bash
set -uo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${WORKSPACE_PYTHON_BIN:-/root/miniconda3/envs/manisoft/bin/python}"
CONFIG_PATH="${WORKSPACE_CONFIG_PATH:-${PROJECT_ROOT}/configs/demo_elastica_fast.yaml}"
ANCHOR_PATH="${WORKSPACE_ANCHOR_PATH:-${PROJECT_ROOT}/work_dirs/koopman_workspace_assets/v1/anchor_library.npz}"
OUTPUT_ROOT="${WORKSPACE_OUTPUT_ROOT:-${PROJECT_ROOT}/work_dirs/koopman_workspace_above_table_v1}"
WORKER_COUNT="${WORKSPACE_WORKER_COUNT:-16}"
EPISODES_PER_WORKER="${WORKSPACE_EPISODES_PER_WORKER:-7}"
EPISODE_SECONDS="${WORKSPACE_EPISODE_SECONDS:-120}"
BASE_SEED="${WORKSPACE_BASE_SEED:-5200}"

mkdir -p "${OUTPUT_ROOT}"
pids=()

for ((worker = 0; worker < WORKER_COUNT; worker++)); do
    worker_name="$(printf 'worker_%02d' "${worker}")"
    worker_dir="${OUTPUT_ROOT}/${worker_name}"
    worker_seed=$((BASE_SEED + worker))
    mkdir -p "${worker_dir}"
    "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/collect_koopman_data.py" \
        --config "${CONFIG_PATH}" \
        --output-dir "${worker_dir}" \
        --episodes "${EPISODES_PER_WORKER}" \
        --episode-seconds "${EPISODE_SECONDS}" \
        --seed "${worker_seed}" \
        --excitation workspace \
        --workspace-anchor-file "${ANCHOR_PATH}" \
        --min-tip-height 0.4 \
        --max-tip-speed 0.75 \
        --min-valid-prefix-steps 32 \
        > "${worker_dir}/collector.log" 2>&1 &
    pids+=("$!")
done

failure_count=0
for pid in "${pids[@]}"; do
    if ! wait "${pid}"; then
        failure_count=$((failure_count + 1))
    fi
done

if ((failure_count > 0)); then
    echo "${failure_count} workspace collection workers failed" >&2
    exit 1
fi

"${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/analyze_koopman_workspace.py" \
    --input-root "${OUTPUT_ROOT}" \
    --anchor-file "${ANCHOR_PATH}" \
    --output "${OUTPUT_ROOT}/workspace_report.json" \
    --z-min 0.4 \
    --voxel-size 0.05

echo "workspace dataset: ${OUTPUT_ROOT}"
