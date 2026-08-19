#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${TABLE_PLANE_PYTHON_BIN:-/root/miniconda3/envs/manisoft/bin/python}"
CONFIG_PATH="${TABLE_PLANE_CONFIG_PATH:-${PROJECT_ROOT}/configs/demo_elastica_fast.yaml}"
ANCHOR_PATH="${TABLE_PLANE_ANCHOR_PATH:-${PROJECT_ROOT}/work_dirs/koopman_workspace_assets/v1/anchor_library_quarter_turn.npz}"
OUTPUT_ROOT="${TABLE_PLANE_OUTPUT_ROOT:-${PROJECT_ROOT}/work_dirs/koopman_table_plane_supplement_v1}"
WORKER_COUNT="${TABLE_PLANE_WORKER_COUNT:-16}"
EPISODES_PER_WORKER="${TABLE_PLANE_EPISODES_PER_WORKER:-8}"
EPISODE_SECONDS="${TABLE_PLANE_EPISODE_SECONDS:-120}"
BASE_SEED="${TABLE_PLANE_BASE_SEED:-24000}"

mkdir -p "${OUTPUT_ROOT}"
pids=()

for ((worker = 0; worker < WORKER_COUNT; worker++)); do
    # Half of the workers target the actual +y table sector.  The other half
    # cover its quarter-turn copies so horizontal x/y dynamics remain balanced
    # under the axisymmetric robot physics.
    sector_slot=$((worker % 16))
    if ((sector_slot < 8)); then
        x_min=-0.56; x_max=0.56; y_min=0.10; y_max=0.85
        sector_name="positive_y_table"
    elif ((sector_slot < 11)); then
        x_min=0.10; x_max=0.85; y_min=-0.56; y_max=0.56
        sector_name="positive_x_rotated"
    elif ((sector_slot < 14)); then
        x_min=-0.85; x_max=-0.10; y_min=-0.56; y_max=0.56
        sector_name="negative_x_rotated"
    else
        x_min=-0.56; x_max=0.56; y_min=-0.85; y_max=-0.10
        sector_name="negative_y_rotated"
    fi

    worker_name="$(printf 'worker_%02d' "${worker}")"
    worker_dir="${OUTPUT_ROOT}/${worker_name}"
    worker_seed=$((BASE_SEED + worker))
    mkdir -p "${worker_dir}"
    printf '%s\n' "${sector_name}" > "${worker_dir}/sector.txt"
    "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/collect_koopman_data.py" \
        --config "${CONFIG_PATH}" \
        --output-dir "${worker_dir}" \
        --episodes "${EPISODES_PER_WORKER}" \
        --episode-seconds "${EPISODE_SECONDS}" \
        --seed "${worker_seed}" \
        --excitation table_plane \
        --workspace-anchor-file "${ANCHOR_PATH}" \
        --min-tip-height 0.4 \
        --max-tip-speed 0.4 \
        --table-plane-z-min 0.40 \
        --table-plane-z-max 0.54 \
        --table-plane-x-min "${x_min}" \
        --table-plane-x-max "${x_max}" \
        --table-plane-y-min "${y_min}" \
        --table-plane-y-max "${y_max}" \
        --table-plane-neighbor-xy-min 0.035 \
        --table-plane-neighbor-xy-max 0.25 \
        --table-plane-neighbor-z-max 0.06 \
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
    echo "${failure_count} table-plane collection workers failed" >&2
    exit 1
fi

"${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/analyze_table_plane_data.py" \
    --input-root "${OUTPUT_ROOT}" \
    --z-min 0.42 --z-max 0.58 \
    --x-min -0.85 --x-max 0.85 \
    --y-min -0.85 --y-max 0.85 \
    --output "${OUTPUT_ROOT}/table_plane_report_all.json"

"${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/analyze_table_plane_data.py" \
    --input-root "${OUTPUT_ROOT}" \
    --z-min 0.42 --z-max 0.58 \
    --x-min -0.56 --x-max 0.56 \
    --y-min 0.10 --y-max 0.85 \
    --output "${OUTPUT_ROOT}/table_plane_report_task_sector.json"

echo "table-plane dataset: ${OUTPUT_ROOT}"
