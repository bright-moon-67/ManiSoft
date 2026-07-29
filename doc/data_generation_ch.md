[English](data_generation.md)

# Data Generation

## Overview

本模块用于生成 ManiSoft 数据集，包含场景配置、操作轨迹、语言指令和渲染视频。生成流程分为两个阶段：

1. **Clean Data Generation**: 生成无障碍物的"干净"数据
2. **Domain Randomization**: 对干净数据进行域随机化，添加障碍物、光照和纹理变化

数据生成过程中使用已训练好的 RL 模型控制软体机器人。如需自行训练 RL 模型，请参考 [rl_train.md](rl_train.md)。

## Tasks

支持四种任务类型：

| Task | Description | Script |
|------|-------------|--------|
| COLL (Collect) | 将物体放入收纳盒中 | `main_COLL.py` |
| STK (Stack) | 堆叠碗 | `main_STK.py` |
| ARR (Arrange) | 将物体A放置到物体B的左侧 | `main_ARR.py` |
| ALN (Alignment) | 将物体移动到目标区域并对齐方向 | `main_ALN.py` |

## Prerequisites

### RL Models

RL Executor 用于控制软体机器人，驱动末端执行器到达指定的目标位姿。运行数据生成脚本前，请从 [🤗 Hugging Face](https://huggingface.co/datasets/JobsWei/ManiSoft) 下载预训练模型，并将其解压到 `work_dirs/rl_models/`：

```bash
mkdir -p work_dirs
hf download JobsWei/ManiSoft \
    --repo-type dataset \
    --local-dir work_dirs \
    --include "rl_models.tar"
tar -xf work_dirs/rl_models.tar -C work_dirs
```

解压后，目录中应包含以下两个模型：

| Model | Configuration | Recommended Use |
|-------|---------------|-----------------|
| `model_1.zip` | `bd0+, glo1.0, rela0.2, thre0.3, weight1.0, 210k` | 默认模型，适用于大多数抓取和操作场景 |
| `model_2.zip` | `bd1-2+, glo1.0, rela0.15, thre0.3, weight1.5, 650k` | 采用更大的边界范围，适用于需要精确旋转对齐的场景，如 ALN 任务 |

如需针对特定任务训练自定义模型，请参考 [RL 模型训练指南](rl_train.md)。

### Assets

- Objects: `assets/objects/`
- Object Info: `assets/objects_info/`
- Textures: `assets/textures/table/`
- Object Descriptions: `assets/objects_description/`

## Stage 1: Clean Data Generation

生成无障碍物的干净数据。

### Usage

```bash
conda activate manisoft

# COLL Task
python scripts/data_generation/main_COLL.py \
    --category bottle \
    --num 10 \
    --seed 42 \
    --output-dir work_dirs/data_gen/COLL

# STK Task
python scripts/data_generation/main_STK.py \
    --category default \
    --num 10 \
    --seed 42 \
    --output-dir work_dirs/data_gen/STK

# ARR Task
python scripts/data_generation/main_ARR.py \
    --category bottle \
    --num 10 \
    --seed 42 \
    --output-dir work_dirs/data_gen/ARR

# ALN Task
python scripts/data_generation/main_ALN.py \
    --category bottle \
    --num 10 \
    --seed 42 \
    --output-dir work_dirs/data_gen/ALN
```

### Arguments

| Argument | Description |
|----------|-------------|
| `--category` | 物体类别 |
| `--num` | 生成数据数量 |
| `--seed` | 随机种子 |
| `--output-dir` | 输出目录 |

### Supported Categories

| Task | Categories |
|------|------------|
| ALN | bottle, candlestick, shoe |
| ARR | bottle, pencup, shoe, rubikscube |
| COLL | bottle, boxdrink, can, candlestick, cup, kettle, pencup, pillbottle, rubikscube, sand_clock, sauce_can, shoe, trophy |
| STK | default |

### Output Structure

```
output_dir/
└── {category}/
    ├── scenarios/
    │   └── {id}/
    │       ├── config.yaml        # 场景配置
    │       └── annotation.json    # 语言指令
    └── trajectories/
        └── {id}/
            ├── trajectory.pkl     # 轨迹数据
            └── visual/
                ├── third/         # 第三人称视角帧
                └── third.mp4      # 视频
```

### Trajectory Data Format

`trajectory.pkl` 包含以下字段：

| Field | Description |
|-------|-------------|
| `torques` | 肌肉扭矩序列 |
| `relax_indices` | 松弛阶段的帧索引范围 |
| `softrobot_actions` | 软体机器人动作 |
| `gripper_actions` | 夹爪动作 (1=抓取, 0=释放) |
| `softrobot_positions` | 软体机器人位置 |
| `softrobot_directions` | 软体机器人方向 |
| `softrobot_velocities` | 软体机器人速度 |
| `softrobot_angular_velocities` | 软体机器人角速度 |
| `softrobot_lengths` | 软体机器人长度 |
| `gripper_positions` | 夹爪位置 |
| `gripper_rotations` | 夹爪旋转 |
| `object_positions` | 物体位置 |

## Stage 2: Domain Randomization

对 Stage 1 生成的干净数据进行域随机化。

### Usage

```bash
python scripts/data_generation/domain_randomize.py \
    --task ALN \
    --clean-dir work_dirs/data_gen/ALN/bottle \
    --randomize-dir work_dirs/data_gen/ALN_random/bottle \
    --num-per-scene 2 \
    --seed 42
```

### Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--task` | `ALN` | 任务类型 (ALN/ARR/COLL/STK) |
| `--clean-dir` | - | 干净数据目录 |
| `--randomize-dir` | - | 输出目录 |
| `--num-per-scene` | `2` | 每个场景生成的随机化版本数量 |
| `--seed` | `42` | 随机种子 |

### Randomization Details

域随机化包含以下变化：

| Type | Range |
|------|-------|
| Light Energy | 100 ~ 1000 |
| Obstacle Count | 5 ~ 10 |
| Table Texture | 随机选择 |

障碍物会自动避开：
- 已有物体的 bounding box
- 软体机器人轨迹
- 夹爪轨迹
- 操作物体轨迹

## Pipeline Flow

```
场景配置 → 加载 RL 模型 → 抓取姿态规划 → 执行轨迹 → 验证成功 → 保存数据
```

每个任务的执行流程：

1. **Pre-grasp**: 移动到预抓取位置
2. **Grasp**: 移动到抓取位置
3. **Pick**: 执行抓取
4. **Relax**: 软体机器人松弛
5. **Move**: 移动到放置位置 (可能切换 RL 模型)
6. **Place**: 执行放置
7. **Verify**: 验证任务完成

失败的轨迹会被丢弃并重试。
