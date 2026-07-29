[中文版](rl_train_ch.md)

# RL Executor Training

## Overview

ManiSoft generates expert trajectories with a hierarchical pipeline. A task-specific rule-based planner produces a sequence of waypoints, each defined as a target 6-DoF end-effector pose. A low-level RL-trained executor then maps the target pose and the current soft-arm state to distributed torque commands.

This module trains and evaluates the executor using an MLP policy and Soft Actor-Critic (SAC), following the setup described in the [ManiSoft paper](https://arxiv.org/abs/2605.18617).

- Entry point: `scripts/rl_train/main.py`
- Environment: `manisoft.envs.TargetPoseTrainEnv`
- Configuration: [`configs/rl_train.yaml`](../configs/rl_train.yaml)

## Configuration

Simulation, environment, soft-arm, and Gym-space settings are defined in [`configs/rl_train.yaml`](../configs/rl_train.yaml). Edit that file directly or override selected environment parameters from the command line.

### Target-pose Sampling

`environment.boundary` accepts either one 12-value list or a list of such boundaries. When multiple boundaries are provided, one is sampled for each episode.

| Indices | Range |
|---------|-------|
| 0-1 | End-effector x position |
| 2-3 | End-effector y position |
| 4-5 | End-effector z position |
| 6-7 | Euler-angle x rotation in degrees |
| 8-9 | Euler-angle y rotation in degrees |
| 10-11 | Euler-angle z rotation in degrees |

Use `--overwrite_configs` for runtime overrides:

```bash
--overwrite_configs environment.global_weight=1.0,environment.relative_weight=0.15
```

Multiple overrides are comma-separated.

## Observation Space (52 Dimensions)

| Component | Dimension | Description |
|-----------|-----------|-------------|
| Sampled soft-arm positions | 33 | 11 points sampled along the 20-element arm, with 3 coordinates per point |
| End-effector velocity magnitude | 1 | Scalar linear speed |
| End-effector velocity direction | 3 | Unit direction vector |
| Current end-effector orientation | 4 | Quaternion in wxyz order |
| Target end-effector position | 3 | xyz coordinates |
| Target velocity magnitude | 1 | Always 0 for a static waypoint |
| Target velocity direction | 3 | Always 0 for a static waypoint |
| Target end-effector orientation | 4 | Quaternion in wxyz order |
| **Total** | **52** | |

## Action Space (18 Dimensions)

Each action contains six 3D spline control points. `SplineMuscle` converts these 18 values into distributed torque commands along the soft arm.

## Reward

Following the paper, the reward combines a **pose difference reward** $R_d$ and a **stability reward** $R_s$. The implementation obtains translational and axis-angle rotational errors from the SE(3) logarithm map, then forms the weighted pose difference

```text
e = global_weight * [position_error; relative_weight * rotation_error]
d = ||e||_2
```

- **Pose difference reward (`R_d`)**: uses `-d` and adds bonuses of `0.5` and `1.5` when `d` is below `0.1` and `0.05`, respectively.
- **Stability reward (`R_s`)**: when `d < reward_change_threshold` ($D$), rewards a decrease in pose difference and penalizes a non-decrease by `reward_change_weight` ($\beta$).
- **Invalid-state penalty**: returns `-10000` if NaNs are detected in the soft-arm positions or observation.

## Training

Run:

```bash
python scripts/rl_train/main.py \
    --work-dir work_dirs/rl_train/experiment_name \
    --config configs/rl_train.yaml \
    --env-parallel-num 128 \
    --total-timesteps 160000000 \
    --overwrite_configs environment.global_weight=1.0,environment.relative_weight=0.15
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--work-dir` | `""` | Directory for checkpoints, logs, and evaluation outputs |
| `--config` | `""` | Path to the YAML configuration |
| `--overwrite_configs` | `""` | Comma-separated runtime configuration overrides |
| `--pretrained` | `""` | Pretrained model used when no step checkpoint exists |
| `--seed` | `42` | Random seed |
| `--total-timesteps` | `10000000` | Total number of environment transitions |
| `--env-parallel-num` | `1` | Number of parallel environments |

### Outputs and Checkpoints

- Step checkpoints are saved as `policy_step_{N}.zip`; only the latest two are retained.
- `N` counts vector-environment updates rather than the total number of transitions when parallel environments are used.
- If step checkpoints already exist in `work_dir`, the latest model is loaded. The replay buffer is not saved.
- If `--pretrained` is provided and no step checkpoint exists, that model is loaded for further training.
- The final model and convergence plot are saved as `policy.zip` and `convergence_plot.png`.
- The resolved configuration is saved as `work_dir/config.yaml` and reused by subsequent training runs in the same directory.
- After training, the script runs evaluation using the evaluation arguments below.

`convergence_plot.png` is generated from completed episodes in the Monitor logs. With the default `max_step=10000` and `update_interval=7`, one episode takes approximately `ceil(10000 / 7) = 1429` policy steps. For a quick smoke test, use one environment and at least 2000 timesteps:

```bash
--env-parallel-num 1 --total-timesteps 2000
```

If training stops before any episode finishes, `policy.zip` is still saved, but Stable-Baselines3 cannot plot an empty Monitor log and raises an `IndexError`.

## Evaluation

Run:

```bash
python scripts/rl_train/main.py \
    --work-dir work_dirs/rl_train/experiment_name \
    --eval \
    --eval-num 100 \
    --eval-sub-dir eval \
    --eval-thresholds 0.03,0.3
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--eval` | `false` | Enable evaluation-only mode |
| `--eval-num` | `1` | Number of evaluation episodes |
| `--eval-sub-dir` | `eval` | Evaluation subdirectory under `work_dir` |
| `--eval-thresholds` | `0.03,0.3` | Success thresholds for translation in meters and rotation in radians |
| `--checkpoint` | `""` | Checkpoint to evaluate; defaults to `policy.zip`, then the latest step checkpoint |

### Output Structure

```text
work_dir/
└── eval/
    ├── config.yaml
    ├── visual/
    │   ├── visual_0.mp4
    │   └── ...
    ├── history/
    │   ├── 0.pkl
    │   └── ...
    └── metrics_0.03,0.3.json
```

The metrics file contains one JSON object per line. Each episode records:

| Metric | Description |
|--------|-------------|
| `min_pose_diff` | Minimum norm of the unweighted SE(3) logarithm vector |
| `min_pos_diff` | Minimum translational difference |
| `min_rot_diff` | Minimum axis-angle rotational difference |
| `min_weighted_pose_diff` | Minimum weighted pose difference used by the reward |
| `last_pose_diff` / `last_pos_diff` / `last_rot_diff` | Differences at the final recorded step |
| `end_pose_mean` / `end_pose_std` | Mean and standard deviation of pose difference after convergence |
| `end_pos_mean` / `end_pos_std` | Mean and standard deviation of translational difference after convergence |
| `end_rot_mean` / `end_rot_std` | Mean and standard deviation of rotational difference after convergence |
| `finished_index` | First recorded step that satisfies both success thresholds, or `-1` |
| `success_rate` | Percentage of successful episodes in the final summary entry |

The final line is the average summary over all evaluation episodes.
