#!/usr/bin/env bash
# Live VNC visualization of Koopman data collection (decoupled ElasticaBackend).
#
# Usage:
#   bash scripts/live_koopman_vnc.sh                        # defaults below
#   EXCITATION=fast EPISODE_SECONDS=20 bash scripts/live_koopman_vnc.sh
#
# Tunable environment variables:
#   DISPLAY          X display to render the MuJoCo window on (default :1)
#   CONFIG           ManiSoft yaml config (default configs/demo_elastica_fast.yaml)
#   OUTPUT_DIR       episode output directory (default work_dirs/koopman_live)
#   EXCITATION       coverage | balanced | fast | reference | control (default coverage)
#   EPISODES         number of episodes (default 1)
#   EPISODE_SECONDS  seconds per episode (default 180)
#   VIEWER_FPS       MuJoCo viewer refresh rate (default 30)
#   PYTHON_BIN       python executable (default python; expects conda env active)
set -euo pipefail

# Resolve the repo root from this script's location so it works from any cwd.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
DISPLAY="${DISPLAY:-:1}"
CONFIG="${CONFIG:-configs/demo_elastica_fast.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-work_dirs/koopman_live5612}"
EXCITATION="${EXCITATION:-coverage}"
EPISODES="${EPISODES:-1}"
EPISODE_SECONDS="${EPISODE_SECONDS:-180}"
VIEWER_FPS="${VIEWER_FPS:-30}"

export PYTHONPATH="$PWD/third_party/pyelastica:$PWD/third_party/liegroups:$PWD:${PYTHONPATH:-}"

echo "==> live Koopman collection"
echo "    config=${CONFIG} excitation=${EXCITATION} episodes=${EPISODES} "
echo "    seconds=${EPISODE_SECONDS} fps=${VIEWER_FPS} display=${DISPLAY}"
echo "    output=${OUTPUT_DIR}"

exec env DISPLAY="${DISPLAY}" "${PYTHON_BIN}" scripts/collect_koopman_data.py \
  --config "${CONFIG}" \
  --output-dir "${OUTPUT_DIR}" \
  --episodes "${EPISODES}" \
  --episode-seconds "${EPISODE_SECONDS}" \
  --settle-seconds 1 \
  --control-hz 50 \
  --muscle-torque-scale 30 \
  --viewer-fps "${VIEWER_FPS}" \
  --excitation "${EXCITATION}" \
  --no-tip-height-check \
  --live
