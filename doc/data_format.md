[中文版](data_format_ch.md)

## Data Format

The dataset is organized by task type, data split, object category, and case ID. Using `work_dirs/data5/open_source/clean/ALN/train/bottle/0/` as an example, a single case directory typically contains:

- `instructions.txt`: language instructions for the case, usually including multiple semantically equivalent rewrites for language-conditioned policy training or evaluation
- `environment.yaml`: scene configuration file defining the task type, target object, target pose, soft robotic arm parameters, gripper, renderer, and the initial states of objects in the scene
- `trajectory.pkl`: expert trajectory containing time-step-aligned state sequences for the soft robot, gripper, and control signals
- `visual/`: visualization assets for the case

Among them, `trajectory.pkl` is a time-indexed `dict`. Using `ALN/train/bottle/0` as an example, the trajectory length is `1142`, and the main fields are:

| Key | Shape | Description |
|------|------|-------------|
| `softrobot_actions` | `[T, 6, 3]` | Control inputs of the soft robotic arm. Each time step contains `6` control points, and each control point has `3` activation channels |
| `gripper_actions` | `[T]` | Gripper open/close actions. `0` indicates place / open, and `1` indicates pick / close |
| `torques` | `[T, 20, 3]` | Per-segment torques computed from `softrobot_actions` and the current segment lengths, where `20` corresponds to the soft arm's `num_elements` |
| `softrobot_positions` | `[T, 21, 3]` | Positions of soft robotic arm nodes. Since `20` segments correspond to `21` nodes, the second dimension is `21` |
| `softrobot_directions` | `[T, 20, 3, 3]` | Local coordinate system / director matrix of each segment |
| `softrobot_velocities` | `[T, 21, 3]` | Linear velocities of soft robotic arm nodes |
| `softrobot_angular_velocities` | `[T, 20, 3]` | Angular velocities of each soft robotic arm segment |
| `softrobot_lengths` | `[T, 20]` | Lengths of each soft robotic arm segment |
| `gripper_positions` | `[T, 3, 3]` | Position sequences of gripper-related rigid bodies. In this example there are `3` rigid body instances, so each frame records `3` three-dimensional positions |
| `gripper_rotations` | `[T, 3, 3]` | Euler-angle rotations corresponding to `gripper_positions` |
| `relax_indices` | `[2]` | Start and end indices of the relax phase in the trajectory, which can be used as auxiliary markers for segmented analysis |

For ManiSoft vision-language-action tasks, the only strictly required fields are `softrobot_actions` and `gripper_actions`. The remaining fields provide more complete state supervision and can be used for trajectory analysis, auxiliary prediction, or constructing custom observations, but they are not required in the standard ManiSoft usage pipeline.
