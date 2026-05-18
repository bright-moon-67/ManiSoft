#!/bin/bash
set -euo pipefail

export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

usage() {
  cat <<'EOF'
Usage: bash scripts/policy_eval/parallel_rollout.sh --data-path <path> --model-dir <path> --output-dir <path> --available-gpus <ids> --num-processes <n> --mode <inference|eval> [options]

Required arguments:
  --data-path         Root directory of evaluation cases
  --model-dir         Model directory
  --output-dir        Rollout output directory
  --available-gpus    Comma-separated GPU ids, e.g. 0,1,2,3
  --num-processes     Number of concurrent processes
  --mode              inference or eval

Optional arguments:
  --policy            Registered policy name, default: DummyPolicy
  -h, --help          Show this help message

EOF
}

available_gpus=""
data_path=""
model_dir=""
output_dir=""
num_processes=""
mode=""
policy="DummyPolicy"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --available-gpus)
      available_gpus="${2:-}"
      shift 2
      ;;
    --data-path)
      data_path="${2:-}"
      shift 2
      ;;
    --model-dir)
      model_dir="${2:-}"
      shift 2
      ;;
    --output-dir)
      output_dir="${2:-}"
      shift 2
      ;;
    --num-processes)
      num_processes="${2:-}"
      shift 2
      ;;
    --mode)
      mode="${2:-}"
      shift 2
      ;;
    --policy)
      policy="${2:-}"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

if [[ -z "$data_path" || -z "$model_dir" || -z "$output_dir" || -z "$available_gpus" || -z "$num_processes" || -z "$mode" ]]; then
  echo "Error: --data-path, --model-dir, --output-dir, --available-gpus, --num-processes, and --mode are required." >&2
  usage
  exit 1
fi

if [[ "$mode" != "inference" && "$mode" != "eval" ]]; then
  echo "Error: --mode must be either inference or eval." >&2
  exit 1
fi

if ! [[ "$num_processes" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --num-processes must be a positive integer." >&2
  exit 1
fi

if [[ ! -d "$data_path" ]]; then
  echo "Error: data path does not exist: $data_path" >&2
  exit 1
fi

mkdir -p "$output_dir"

gpu_array=()
if [[ -n "$available_gpus" ]]; then
  IFS=',' read -ra raw_gpu_array <<< "$available_gpus"
  for gpu_id in "${raw_gpu_array[@]}"; do
    gpu_id="${gpu_id//[[:space:]]/}"
    if [[ -n "$gpu_id" ]]; then
      gpu_array+=("$gpu_id")
    fi
  done
fi
gpu_num=${#gpu_array[@]}

task_dirs=()
while IFS= read -r file_path; do
  task_dirs+=("$(dirname "$file_path")")
done < <(find -L "$data_path" -type f -name "instructions.txt" | sort)

echo "Found ${#task_dirs[@]} task directories under $data_path"
if [[ ${#task_dirs[@]} -eq 0 ]]; then
  echo "Error: no task directories containing instructions.txt were found." >&2
  exit 1
fi

run_rollout() {
  local task_dir="$1"
  local visible_device="$2"
  local policy_device="$3"

  if [[ -n "$visible_device" ]]; then
    CUDA_VISIBLE_DEVICES="$visible_device" python scripts/policy_eval/rollout.py \
      --policy "$policy" \
      --model-dir "$model_dir" \
      --device "$policy_device" \
      --task-dir "$task_dir" \
      --output-dir "$output_dir"
  else
    CUDA_VISIBLE_DEVICES="" python scripts/policy_eval/rollout.py \
      --policy "$policy" \
      --model-dir "$model_dir" \
      --device "$policy_device" \
      --task-dir "$task_dir" \
      --output-dir "$output_dir"
  fi
}

echo "Starting $mode rollout with up to $num_processes concurrent processes..."

running_jobs=0
submitted_jobs=0
for task_dir in "${task_dirs[@]}"; do
  category_name="$(basename "$(dirname "$task_dir")")"
  task_id="$(basename "$task_dir")"
  history_file="$output_dir/$category_name/$task_id/history.pkl"

  if [[ "$mode" == "inference" && -f "$history_file" ]]; then
    echo "Skipping existing rollout: $task_dir"
    continue
  fi

  if [[ $gpu_num -gt 0 ]]; then
    gpu_idx=$((submitted_jobs % gpu_num))
    visible_device="${gpu_array[$gpu_idx]}"
    policy_device="cuda:0"
  else
    visible_device=""
    policy_device="cpu"
  fi

  submitted_jobs=$((submitted_jobs + 1))
  echo "[$submitted_jobs/${#task_dirs[@]}] $task_dir -> $output_dir/$category_name/$task_id (device: ${policy_device}, visible: ${visible_device:-cpu})"
  run_rollout "$task_dir" "$visible_device" "$policy_device" &

  running_jobs=$((running_jobs + 1))
  if [[ $running_jobs -ge $num_processes ]]; then
    wait -n
    running_jobs=$((running_jobs - 1))
  fi
done

wait
echo "All rollout workers finished."

if [[ "$mode" == "eval" ]]; then
  echo "Computing aggregated metrics..."
  python scripts/policy_eval/compute_metrics.py --eval-dir "$output_dir"
  echo "Aggregated metrics saved to: $output_dir/metrics.json"
fi
