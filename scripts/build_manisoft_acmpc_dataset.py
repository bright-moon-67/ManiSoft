import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from manisoft.utils import Rotation


ARRAY_FIELDS = (
    "state",
    "action",
    "next_state",
    "reward",
    "done",
    "terminal",
    "timeout",
    "episode_id",
    "step_index",
    "current_action",
)


def build_observation(data):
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

    length = min(
        len(positions),
        len(velocities),
        len(directions),
        len(actions),
    )

    if length < 2:
        raise ValueError(f"轨迹过短：{length}")

    positions = positions[:length]
    velocities = velocities[:length]
    directions = directions[:length]
    actions = actions[:length]

    # 11个采样节点，共33维；排列与ManiSoft SAC观测一致
    sampled = positions[:, ::2, :]
    compact_positions = sampled.transpose(
        0, 2, 1
    ).reshape(length, -1)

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

    tip_quaternion = np.stack([
        Rotation.from_directions(matrix[-1]).to_wxyz()
        for matrix in directions
    ]).astype(np.float32)

    # 消除q和-q造成的四元数符号跳变
    for index in range(1, len(tip_quaternion)):
        if np.dot(
            tip_quaternion[index - 1],
            tip_quaternion[index],
        ) < 0:
            tip_quaternion[index] *= -1

    observation = np.concatenate(
        (
            compact_positions,
            tip_speed,
            tip_velocity_direction,
            tip_quaternion,
        ),
        axis=1,
    ).astype(np.float32)

    if observation.shape != (length, 41):
        raise ValueError(
            f"观测形状错误：{observation.shape}"
        )

    if not np.isfinite(observation).all():
        raise ValueError("观测中包含NaN或Inf")

    if not np.isfinite(actions).all():
        raise ValueError("动作中包含NaN或Inf")

    return observation, actions


def convert_episode(path, episode_id):
    with path.open("rb") as file:
        data = pickle.load(file)

    observation, actions = build_observation(data)

    # 最后一个动作没有对应的后继状态
    current_action = actions[:-1]

    previous_action = np.zeros_like(current_action)
    previous_action[1:] = current_action[:-1]

    delta_action = current_action - previous_action

    state = np.concatenate(
        (observation[:-1], previous_action),
        axis=1,
    ).astype(np.float32)

    next_state = np.concatenate(
        (observation[1:], current_action),
        axis=1,
    ).astype(np.float32)

    transition_count = len(state)

    terminal = np.zeros(transition_count, dtype=bool)
    timeout = np.zeros(transition_count, dtype=bool)
    timeout[-1] = True

    episode_ids = np.full(
        transition_count,
        episode_id,
        dtype=np.int64,
    )

    result = {
        "state": state,
        "action": delta_action.astype(np.float32),
        "next_state": next_state,
        # 仅用于Koopman训练的格式占位
        "reward": np.zeros(
            transition_count, dtype=np.float32
        ),
        "done": terminal | timeout,
        "terminal": terminal,
        "timeout": timeout,
        "episode_id": episode_ids,
        "step_index": np.arange(
            transition_count, dtype=np.int64
        ),
        "current_action": current_action.astype(np.float32),
    }

    reconstruction_error = np.max(
        np.abs(
            result["current_action"]
            - (
                result["state"][:, -18:]
                + result["action"]
            )
        )
    )

    if reconstruction_error >= 1e-5:
        raise ValueError(
            f"{path} 动作重构误差过大："
            f"{reconstruction_error}"
        )

    return result


def concatenate_episodes(episodes):
    return {
        field: np.concatenate(
            [episode[field] for episode in episodes],
            axis=0,
        )
        for field in ARRAY_FIELDS
    }


def valid_window_starts(dataset, k_step):
    starts = []

    for episode_id in np.unique(dataset["episode_id"]):
        indices = np.flatnonzero(
            dataset["episode_id"] == episode_id
        )

        if len(indices) < k_step:
            continue

        first = int(indices[0])
        last = int(indices[-1]) + 1

        for start in range(
            first,
            last - k_step + 1,
        ):
            stop = start + k_step

            if np.any(
                dataset["terminal"][start:stop]
                | dataset["timeout"][start:stop]
            ):
                continue

            expected_steps = np.arange(
                dataset["step_index"][start],
                dataset["step_index"][start] + k_step,
            )

            if np.array_equal(
                dataset["step_index"][start:stop],
                expected_steps,
            ):
                starts.append(start)

    return np.asarray(starts, dtype=np.int64)


def save_dataset(path, dataset):
    np.savez_compressed(path, **dataset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        action="append",
        required=True,
        help="可重复指定多个轨迹根目录",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-episodes", type=int, default=None)
    parser.add_argument("--k-step", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    trajectory_paths = []

    for root_string in args.input_root:
        root = Path(root_string)

        if not root.exists():
            raise FileNotFoundError(root)

        trajectory_paths.extend(
            root.rglob("trajectory.pkl")
        )

    # 防止不同根目录重复扫描同一文件
    trajectory_paths = sorted({
        path.resolve()
        for path in trajectory_paths
    })

    if args.expected_episodes is not None:
        if len(trajectory_paths) != args.expected_episodes:
            raise ValueError(
                f"期望{args.expected_episodes}条轨迹，"
                f"实际发现{len(trajectory_paths)}条"
            )

    if len(trajectory_paths) < 3:
        raise ValueError(
            "至少需要3条episode才能划分训练、验证和测试集"
        )

    print(f"发现 {len(trajectory_paths)} 条轨迹")

    episodes = []

    for episode_id, trajectory_path in enumerate(
        trajectory_paths
    ):
        print(
            f"[{episode_id + 1}/{len(trajectory_paths)}] "
            f"{trajectory_path}"
        )
        episodes.append(
            convert_episode(
                trajectory_path,
                episode_id,
            )
        )

    rng = np.random.default_rng(args.seed)
    episode_order = rng.permutation(len(episodes))

    validation_count = max(
        1, round(len(episodes) * 0.1)
    )
    test_count = max(
        1, round(len(episodes) * 0.1)
    )
    train_count = (
        len(episodes)
        - validation_count
        - test_count
    )

    split_indices = {
        "train": episode_order[:train_count],
        "validation": episode_order[
            train_count:
            train_count + validation_count
        ],
        "test": episode_order[
            train_count + validation_count:
        ],
    }

    split_datasets = {}

    for split_name, indices in split_indices.items():
        split_datasets[split_name] = concatenate_episodes(
            [episodes[int(index)] for index in indices]
        )

    # 只能使用训练集计算归一化参数
    train_states = split_datasets["train"]["state"]
    normalizer_mean = train_states.mean(
        axis=0, dtype=np.float64
    ).astype(np.float32)
    normalizer_std = train_states.std(
        axis=0, dtype=np.float64
    ).astype(np.float32)
    normalizer_std = np.maximum(
        normalizer_std, 1e-6
    )

    metadata = {
        "dataset_schema_version": 2,
        "source_episode_count": len(episodes),
        "observation_dim": 41,
        "action_dim": 18,
        "augmented_state_dim": 59,
        "k_step": args.k_step,
        "seed": args.seed,
        "reward": (
            "all zeros; valid only for Koopman dynamics training"
        ),
        "transition_semantics": {
            "state": "[observation_t, previous_action]",
            "action": "current_action - previous_action",
            "next_state": "[observation_t+1, current_action]",
        },
        "normalizer": {
            "mean": normalizer_mean.tolist(),
            "std": normalizer_std.tolist(),
        },
        "splits": {},
    }

    for split_name, dataset in split_datasets.items():
        save_dataset(
            output_dir / f"{split_name}.npz",
            dataset,
        )

        starts = valid_window_starts(
            dataset,
            args.k_step,
        )

        np.save(
            output_dir
            / f"{split_name}_K{args.k_step}_starts.npy",
            starts,
        )

        metadata["splits"][split_name] = {
            "episodes": len(split_indices[split_name]),
            "transitions": len(dataset["state"]),
            "valid_windows": len(starts),
            "episode_ids": [
                int(value)
                for value in split_indices[split_name]
            ],
        }

    with (
        output_dir / "metadata.json"
    ).open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
        )

    print("\n转换完成")
    print(f"输出目录：{output_dir}")
    print(json.dumps(
        metadata["splits"],
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()