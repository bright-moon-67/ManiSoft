[English](data_format.md)

## Data Format
数据集按照任务类型、数据划分、物体类别和 case ID 进行组织。以 `work_dirs/data5/open_source/clean/ALN/train/bottle/0/` 为例，单个 case 目录通常包含以下内容：

- `instructions.txt`：该 case 的语言指令，通常包含多条语义等价的改写，供语言条件策略训练或评测使用
- `environment.yaml`：场景配置文件，定义任务类型、目标物体、目标位姿、软体机械臂参数、夹爪、渲染器以及场景中物体的初始状态
- `trajectory.pkl`：专家轨迹，按时间步保存软体机器人、夹爪以及控制信号的状态序列
- `visual/`：该 case 的可视化资源

其中，`trajectory.pkl` 是一个按时间步组织的 `dict`。以上述 `ALN/train/bottle/0` 为例，轨迹长度为 `1142`，主要字段如下：

| Key | Shape | Description |
|------|------|-------------|
| `softrobot_actions` | `[T, 6, 3]` | 软体机械臂的控制输入。每个时间步包含 `6` 个控制点，每个控制点包含 `3` 个通道的 activation |
| `gripper_actions` | `[T]` | 夹爪开合动作，`0` 表示 place / open，`1` 表示 pick / close |
| `torques` | `[T, 20, 3]` | 根据 `softrobot_actions` 和当前杆段长度计算得到的逐段 torque，其中 `20` 对应软体机械臂的 `num_elements` |
| `softrobot_positions` | `[T, 21, 3]` | 软体机械臂节点位置。由于 `20` 个杆段对应 `21` 个节点，所以这里的第二维是 `21` |
| `softrobot_directions` | `[T, 20, 3, 3]` | 每个杆段的局部坐标系 / director matrix |
| `softrobot_velocities` | `[T, 21, 3]` | 软体机械臂节点线速度 |
| `softrobot_angular_velocities` | `[T, 20, 3]` | 软体机械臂各杆段角速度 |
| `softrobot_lengths` | `[T, 20]` | 软体机械臂各杆段长度 |
| `gripper_positions` | `[T, 3, 3]` | 夹爪相关刚体的位置序列。该示例中共有 `3` 个刚体实例，因此每帧记录 `3` 个三维位置 |
| `gripper_rotations` | `[T, 3, 3]` | 与 `gripper_positions` 对应的欧拉角旋转 |
| `relax_indices` | `[2]` | 轨迹中 relax 阶段的起止索引，可作为分段分析时的辅助标记 |

对于 ManiSoft 中的 vision-language-action 任务，实际必需的字段只有 `softrobot_actions` 和 `gripper_actions`。其余字段提供了更完整的状态监督，可用于轨迹分析、辅助预测或构造自定义 observation，但并不属于 ManiSoft 标准使用流程中的必需部分。
