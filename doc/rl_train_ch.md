[English](rl_train.md)

# RL Executor Training

## Overview

ManiSoft 通过分层流程生成专家轨迹。高层的任务特定规则规划器生成一系列 waypoint，每个 waypoint 由目标 6-DoF 末端执行器位姿定义。低层的 RL-trained executor 则将目标位姿和当前软体机械臂状态映射为分布式扭矩命令。

本模块使用 MLP policy 和 Soft Actor-Critic (SAC) 训练与评测 executor，设置与 [ManiSoft 论文](https://arxiv.org/abs/2605.18617) 一致。

- 入口：`scripts/rl_train/main.py`
- 环境：`manisoft.envs.TargetPoseTrainEnv`
- 配置：[`configs/rl_train.yaml`](../configs/rl_train.yaml)

## Configuration

仿真、环境、软体机械臂和 Gym space 的设置均位于 [`configs/rl_train.yaml`](../configs/rl_train.yaml)。可直接修改该文件，也可从命令行覆盖指定的环境参数。

### Target-pose Sampling

`environment.boundary` 可以是单个包含 12 个数值的列表，也可以是多个 boundary 组成的列表。提供多个 boundary 时，每个 episode 会随机选择其中一个。

| Indices | Range |
|---------|-------|
| 0-1 | 末端执行器 x 坐标范围 |
| 2-3 | 末端执行器 y 坐标范围 |
| 4-5 | 末端执行器 z 坐标范围 |
| 6-7 | x 轴欧拉角范围（度） |
| 8-9 | y 轴欧拉角范围（度） |
| 10-11 | z 轴欧拉角范围（度） |

使用 `--overwrite_configs` 在运行时覆盖配置：

```bash
--overwrite_configs environment.global_weight=1.0,environment.relative_weight=0.15
```

多个覆盖项使用逗号分隔。

## Observation Space (52 Dimensions)

| Component | Dimension | Description |
|-----------|-----------|-------------|
| 软体机械臂采样位置 | 33 | 在包含 20 个 element 的机械臂上采样 11 个点，每个点包含 3 个坐标 |
| 末端执行器速度大小 | 1 | 线速度标量 |
| 末端执行器速度方向 | 3 | 单位方向向量 |
| 当前末端执行器姿态 | 4 | wxyz 顺序的四元数 |
| 目标末端执行器位置 | 3 | xyz 坐标 |
| 目标速度大小 | 1 | waypoint 静止，因此始终为 0 |
| 目标速度方向 | 3 | waypoint 静止，因此始终为 0 |
| 目标末端执行器姿态 | 4 | wxyz 顺序的四元数 |
| **总计** | **52** | |

## Action Space (18 Dimensions)

每个 action 包含 6 个三维样条控制点。`SplineMuscle` 将这 18 个数值转换为沿软体机械臂分布的扭矩命令。

## Reward

根据论文，reward 由**位姿差奖励**（pose difference reward）$R_d$ 和**稳定性奖励**（stability reward）$R_s$ 组成。实现通过 SE(3) 对数映射得到平移误差和轴角旋转误差，并计算加权位姿差：

```text
e = global_weight * [position_error; relative_weight * rotation_error]
d = ||e||_2
```

- **位姿差奖励（`R_d`）**：基础奖励为 `-d`；当 `d` 分别小于 `0.1` 和 `0.05` 时，额外加上 `0.5` 和 `1.5`。
- **稳定性奖励（`R_s`）**：当 `d < reward_change_threshold` ($D$) 时，位姿差减少则奖励 `reward_change_weight` ($\beta$)，否则给予等量惩罚。
- **非法状态惩罚**：软体机械臂位置或 observation 中出现 NaN 时返回 `-10000`。

## Training

运行：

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
| `--work-dir` | `""` | checkpoint、日志和评测输出目录 |
| `--config` | `""` | YAML 配置文件路径 |
| `--overwrite_configs` | `""` | 使用逗号分隔的运行时配置覆盖项 |
| `--pretrained` | `""` | 不存在 step checkpoint 时使用的预训练模型 |
| `--seed` | `42` | 随机种子 |
| `--total-timesteps` | `10000000` | 环境 transition 总数 |
| `--env-parallel-num` | `1` | 并行环境数量 |

### Outputs and Checkpoints

- Step checkpoint 保存为 `policy_step_{N}.zip`，仅保留最新的两个。
- 使用并行环境时，`N` 表示 vector-environment update 次数，而非 transition 总数。
- `work_dir` 中已有 step checkpoint 时会自动加载最新模型，但 replay buffer 不会被保存。
- 如果指定了 `--pretrained` 且不存在 step checkpoint，则加载该模型继续训练。
- 最终模型和收敛曲线分别保存为 `policy.zip` 和 `convergence_plot.png`。
- 解析后的配置保存为 `work_dir/config.yaml`，同一目录中的后续训练会复用该配置。
- 训练结束后，脚本会使用下文的评测参数执行评测。

`convergence_plot.png` 使用 Monitor 日志中已完成的 episode 生成。在默认的 `max_step=10000` 和 `update_interval=7` 下，每个 episode 约需 `ceil(10000 / 7) = 1429` 个 policy step。进行快速 smoke test 时，建议使用单个环境并运行至少 2000 timesteps：

```bash
--env-parallel-num 1 --total-timesteps 2000
```

如果训练在任何 episode 完成前结束，`policy.zip` 仍会被保存，但 Stable-Baselines3 无法从空 Monitor 日志绘图，并会抛出 `IndexError`。

## Evaluation

运行：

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
| `--eval` | `false` | 启用仅评测模式 |
| `--eval-num` | `1` | 评测 episode 数量 |
| `--eval-sub-dir` | `eval` | `work_dir` 下的评测子目录 |
| `--eval-thresholds` | `0.03,0.3` | 平移和旋转成功阈值，单位分别为米和弧度 |
| `--checkpoint` | `""` | 待评测 checkpoint；默认优先使用 `policy.zip`，否则使用最新的 step checkpoint |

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

metrics 文件每行包含一个 JSON 对象。每个 episode 记录以下指标：

| Metric | Description |
|--------|-------------|
| `min_pose_diff` | 未加权 SE(3) 对数向量的最小范数 |
| `min_pos_diff` | 最小平移差异 |
| `min_rot_diff` | 最小轴角旋转差异 |
| `min_weighted_pose_diff` | reward 使用的最小加权位姿差 |
| `last_pose_diff` / `last_pos_diff` / `last_rot_diff` | 最后一个记录步的差异 |
| `end_pose_mean` / `end_pose_std` | 收敛后位姿差的均值和标准差 |
| `end_pos_mean` / `end_pos_std` | 收敛后平移差异的均值和标准差 |
| `end_rot_mean` / `end_rot_std` | 收敛后旋转差异的均值和标准差 |
| `finished_index` | 首个同时满足两个成功阈值的记录步；从未满足时为 `-1` |
| `success_rate` | 最后一条汇总记录中的 episode 成功率 |

文件的最后一行是所有评测 episode 的平均汇总。
