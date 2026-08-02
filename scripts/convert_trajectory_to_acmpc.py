import argparse
import pickle
from pathlib import Path

import numpy as np

from manisoft.utils import Rotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="输入 trajectory.pkl")
    parser.add_argument("--output", required=True, help="输出 NPZ 文件")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with input_path.open("rb") as file:
        data = pickle.load(file)

    positions = np.asarray(
        data["softrobot_positions"], dtype=np.float32
    )
    velocities = np.asarray(
        data["softrobot_velocities"], dtype=np.float32
    )
    directions = np.asarray(
        data["softrobot_directions"], dtype=np.float32
    )
    actions = np.asarray(
        data["softrobot_actions"], dtype=np.float32
    ).reshape(-1, 18)

    T = min(
        len(positions),
        len(velocities),
        len(directions),
        len(actions),
    )

    if T < 2:
        raise ValueError(f"轨迹过短：T={T}")

    positions = positions[:T]
    velocities = velocities[:T]
    directions = directions[:T]
    actions = actions[:T]

    # 采样11个杆节点：11×3=33维
    sampled_positions = positions[:, ::2, :]
    compact_positions = sampled_positions.transpose(
        0, 2, 1
    ).reshape(T, -1)

    # 末端速度：模长1维、方向3维
    tip_velocity = velocities[:, -1, :]
    tip_speed = np.linalg.norm(
        tip_velocity, axis=1, keepdims=True
    )
    tip_velocity_direction = np.divide(
        tip_velocity,
        tip_speed,
        out=np.zeros_like(tip_velocity),
        where=tip_speed > 1e-8,
    )

    # 末端姿态：四元数4维
    tip_quaternion = np.stack([
        Rotation.from_directions(matrix[-1]).to_wxyz()
        for matrix in directions
    ]).astype(np.float32)

    # 物理观测：33+1+3+4=41维
    observation = np.concatenate(
        [
            compact_positions,
            tip_speed,
            tip_velocity_direction,
            tip_quaternion,
        ],
        axis=1,
    ).astype(np.float32)

    if observation.shape != (T, 41):
        raise ValueError(
            f"观测形状错误：{observation.shape}"
        )

    # 最后一个动作没有对应的后继状态，因此丢弃
    current_action = actions[:-1]

    previous_action = np.zeros_like(current_action)
    previous_action[1:] = current_action[:-1]

    delta_action = current_action - previous_action

    # 增广状态：41维观测+18维上一动作=59维
    state = np.concatenate(
        [observation[:-1], previous_action],
        axis=1,
    ).astype(np.float32)

    next_state = np.concatenate(
        [observation[1:], current_action],
        axis=1,
    ).astype(np.float32)

    transition_count = len(state)

    terminal = np.zeros(transition_count, dtype=bool)
    timeout = np.zeros(transition_count, dtype=bool)
    timeout[-1] = True

    # 仅用于 Koopman 动力学训练，占位为0
    reward = np.zeros(
        transition_count, dtype=np.float32
    )

    np.savez_compressed(
        output_path,
        state=state,
        action=delta_action.astype(np.float32),
        next_state=next_state,
        reward=reward,
        done=terminal | timeout,
        terminal=terminal,
        timeout=timeout,
        episode_id=np.zeros(
            transition_count, dtype=np.int64
        ),
        step_index=np.arange(
            transition_count, dtype=np.int64
        ),
        current_action=current_action.astype(np.float32),
    )

    reconstruction_error = np.max(
        np.abs(
            current_action
            - (state[:, -18:] + delta_action)
        )
    )

    print(f"输入：{input_path}")
    print(f"输出：{output_path}")
    print(f"transitions：{transition_count}")
    print(f"state：{state.shape}")
    print(f"delta_action：{delta_action.shape}")
    print(f"next_state：{next_state.shape}")
    print(f"动作重构误差：{reconstruction_error}")


if __name__ == "__main__":
    main()