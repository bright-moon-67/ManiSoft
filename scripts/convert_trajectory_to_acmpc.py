import argparse
import pickle
from pathlib import Path

import numpy as np

from manisoft.utils import (
    KOOPMAN_SECTION_ELEMENT_INDICES,
    KOOPMAN_SECTION_NODE_INDICES,
    Rotation,
)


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
    angular_velocities = np.asarray(
        data["softrobot_angular_velocities"], dtype=np.float32
    )
    actions = np.asarray(
        data["softrobot_actions"], dtype=np.float32
    ).reshape(-1, 18)

    T = min(
        len(positions),
        len(velocities),
        len(directions),
        len(angular_velocities),
        len(actions),
    )

    if T < 2:
        raise ValueError(f"轨迹过短：T={T}")

    positions = positions[:T]
    velocities = velocities[:T]
    directions = directions[:T]
    angular_velocities = angular_velocities[:T]
    actions = actions[:T]

    sections = []
    for node_index, element_index in zip(
        KOOPMAN_SECTION_NODE_INDICES,
        KOOPMAN_SECTION_ELEMENT_INDICES,
    ):
        rotation_6d = np.stack([
            Rotation.from_directions(frame[element_index])
            .to_matrix()[:, :2].T.reshape(-1)
            for frame in directions
        ])
        sections.append(np.concatenate(
            (
                positions[:, node_index],
                rotation_6d,
                velocities[:, node_index],
                angular_velocities[:, element_index],
            ),
            axis=1,
        ))
    observation = np.concatenate(sections, axis=1).astype(np.float32)

    if observation.shape != (T, 45):
        raise ValueError(
            f"观测形状错误：{observation.shape}"
        )

    # 最后一个动作没有对应的后继状态，因此丢弃
    current_action = actions[:-1]

    previous_action = np.zeros_like(current_action)
    previous_action[1:] = current_action[:-1]

    delta_action = current_action - previous_action

    # 增广状态：45维观测+18维上一动作=63维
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
