[中文版](data_generation_ch.md)

# Data Generation

## Overview

This module generates the ManiSoft dataset, including scene configurations, manipulation trajectories, language instructions, and rendered videos. The generation pipeline consists of two stages:

1. **Clean Data Generation**: Generates obstacle-free clean data
2. **Domain Randomization**: Adds obstacles and varies lighting and textures in the clean data

During data generation, pretrained RL models control the soft robot. To train a custom RL model, refer to the [RL training guide](rl_train.md).

## Tasks

Four task types are supported:

| Task | Description | Script |
|------|-------------|--------|
| COLL (Collect) | Place an object into a container | `main_COLL.py` |
| STK (Stack) | Stack bowls | `main_STK.py` |
| ARR (Arrange) | Place object A to the left of object B | `main_ARR.py` |
| ALN (Alignment) | Move an object to the target region and align its orientation | `main_ALN.py` |

## Prerequisites

### RL Models

The RL executor controls the soft robot and drives its end effector to a specified target pose. Before running the data generation scripts, download the pretrained models from [🤗 Hugging Face](https://huggingface.co/datasets/JobsWei/ManiSoft) and extract them to `work_dirs/rl_models/`:

```bash
mkdir -p work_dirs
hf download JobsWei/ManiSoft \
    --repo-type dataset \
    --local-dir work_dirs \
    --include "rl_models.tar"
tar -xf work_dirs/rl_models.tar -C work_dirs
```

After extraction, the directory should contain the following two models:

| Model | Configuration | Recommended Use |
|-------|---------------|-----------------|
| `model_1.zip` | `bd0+, glo1.0, rela0.2, thre0.3, weight1.0, 210k` | Default model for most grasping and manipulation scenarios |
| `model_2.zip` | `bd1-2+, glo1.0, rela0.15, thre0.3, weight1.5, 650k` | Uses a larger boundary range and is intended for scenarios that require precise rotational alignment, such as ALN |

To train a custom model for a specific task, refer to the [RL training guide](rl_train.md).

### Assets

- Objects: `assets/objects/`
- Object Info: `assets/objects_info/`
- Textures: `assets/textures/table/`
- Object Descriptions: `assets/objects_description/`

## Stage 1: Clean Data Generation

This stage generates obstacle-free clean data.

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
| `--category` | Object category |
| `--num` | Number of samples to generate |
| `--seed` | Random seed |
| `--output-dir` | Output directory |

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
    │       ├── config.yaml        # Scene configuration
    │       └── annotation.json    # Language instruction
    └── trajectories/
        └── {id}/
            ├── trajectory.pkl     # Trajectory data
            └── visual/
                ├── third/         # Third-person-view frames
                └── third.mp4      # Video
```

### Trajectory Data Format

Each `trajectory.pkl` file contains the following fields:

| Field | Description |
|-------|-------------|
| `torques` | Muscle torque sequence |
| `relax_indices` | Frame-index range of the relaxation phase |
| `softrobot_actions` | Soft robot actions |
| `gripper_actions` | Gripper actions (1 = grasp, 0 = release) |
| `softrobot_positions` | Soft robot positions |
| `softrobot_directions` | Soft robot orientations |
| `softrobot_velocities` | Soft robot velocities |
| `softrobot_angular_velocities` | Soft robot angular velocities |
| `softrobot_lengths` | Soft robot lengths |
| `gripper_positions` | Gripper positions |
| `gripper_rotations` | Gripper rotations |
| `object_positions` | Object positions |

## Stage 2: Domain Randomization

This stage applies domain randomization to the clean data generated in Stage 1.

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
| `--task` | `ALN` | Task type (ALN/ARR/COLL/STK) |
| `--clean-dir` | - | Clean data directory |
| `--randomize-dir` | - | Output directory |
| `--num-per-scene` | `2` | Number of randomized variants generated per scene |
| `--seed` | `42` | Random seed |

### Randomization Details

Domain randomization varies the following properties:

| Type | Range |
|------|-------|
| Light Energy | 100 ~ 1000 |
| Obstacle Count | 5 ~ 10 |
| Table Texture | Randomly selected |

Obstacles are automatically placed to avoid:

- Bounding boxes of existing objects
- The soft robot trajectory
- The gripper trajectory
- The manipulated object trajectory

## Pipeline Flow

```
Scene configuration → Load RL model → Plan grasp pose → Execute trajectory → Verify success → Save data
```

Each task follows these steps:

1. **Pre-grasp**: Move to the pre-grasp pose
2. **Grasp**: Move to the grasp pose
3. **Pick**: Grasp the object
4. **Relax**: Relax the soft robot
5. **Move**: Move to the placement pose (the RL model may be switched)
6. **Place**: Place the object
7. **Verify**: Verify task completion

Failed trajectories are discarded and regenerated.
