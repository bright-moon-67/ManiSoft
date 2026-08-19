#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${TABLE_PLANE_PYTHON_BIN:-/root/miniconda3/envs/manisoft/bin/python}"
CONFIG_PATH="${TABLE_PLANE_CONFIG_PATH:-${PROJECT_ROOT}/configs/demo_elastica_fast.yaml}"
ANCHOR_PATH="${TABLE_PLANE_ANCHOR_PATH:-${PROJECT_ROOT}/work_dirs/koopman_workspace_assets/v1/anchor_library_quarter_turn.npz}"
OUTPUT_ROOT="${TABLE_PLANE_OUTPUT_ROOT:-${PROJECT_ROOT}/work_dirs/koopman_table_plane_supplement_v2}"
WORKER_COUNT="${TABLE_PLANE_WORKER_COUNT:-16}"
EPISODES_PER_WORKER="${TABLE_PLANE_EPISODES_PER_WORKER:-16}"
EPISODE_SECONDS="${TABLE_PLANE_EPISODE_SECONDS:-120}"
BASE_SEED="${TABLE_PLANE_BASE_SEED:-27000}"

mkdir -p "${OUTPUT_ROOT}"
pids=()

for ((worker = 0; worker < WORKER_COUNT; worker++)); do
    # Twelve of sixteen workers collect in the real +y table sector. The
    # remaining quarter keeps global orientation coverage. Every sector puts
    # three times as many requests on its sparse radial axis as its dense
    # tangential axis.
    if ((worker < 12)); then
        x_min=-0.56; x_max=0.56; y_min=0.10; y_max=0.85
        x_repeats=1; y_repeats=3
        sector_name="positive_y_table"
    elif ((worker < 14)); then
        x_min=0.10; x_max=0.85; y_min=-0.56; y_max=0.56
        x_repeats=3; y_repeats=1
        sector_name="positive_x_rotated"
    elif ((worker < 15)); then
        x_min=-0.85; x_max=-0.10; y_min=-0.56; y_max=0.56
        x_repeats=3; y_repeats=1
        sector_name="negative_x_rotated"
    else
        x_min=-0.56; x_max=0.56; y_min=-0.85; y_max=-0.10
        x_repeats=1; y_repeats=3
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
        --table-plane-z-max 0.55 \
        --table-plane-x-min "${x_min}" \
        --table-plane-x-max "${x_max}" \
        --table-plane-y-min "${y_min}" \
        --table-plane-y-max "${y_max}" \
        --table-plane-neighbor-xy-min 0.025 \
        --table-plane-neighbor-xy-max 0.30 \
        --table-plane-neighbor-z-max 0.08 \
        --table-plane-x-direction-repeats "${x_repeats}" \
        --table-plane-y-direction-repeats "${y_repeats}" \
        --table-plane-speed-scale 1.60 \
        --table-plane-hold-seconds-min 0.05 \
        --table-plane-hold-seconds-max 0.20 \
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
    echo "${failure_count} table-plane v2 collection workers failed" >&2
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

echo "table-plane v2 dataset: ${OUTPUT_ROOT}"
