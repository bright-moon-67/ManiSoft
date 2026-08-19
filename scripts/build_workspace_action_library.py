"""Mine safe action anchors that uniformly cover the soft-arm workspace.

The source transitions are used only to discover near-equilibrium actions.
One best action is retained per Cartesian tip-position voxel, so frequently
visited upright states cannot dominate the subsequent collection schedule.
"""

import argparse
import json
from pathlib import Path

import numpy as np


TIP_POSITION_SLICE = slice(30, 33)
TIP_VELOCITY_SLICE = slice(39, 42)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        required=True,
        help="Dataset directory or episode NPZ; may be repeated.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--z-min", type=float, default=0.40)
    parser.add_argument(
        "--z-margin",
        type=float,
        default=0.005,
        help="Keep anchor tips this far above z-min.",
    )
    parser.add_argument("--z-max", type=float, default=1.001)
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--max-tip-speed", type=float, default=0.025)
    parser.add_argument("--max-action-rate", type=float, default=0.001)
    parser.add_argument("--robot-length", type=float, default=1.0)
    return parser.parse_args()


def episode_files(input_roots: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for root in input_roots:
        if root.is_file():
            files.add(root.resolve())
        elif root.is_dir():
            files.update(path.resolve() for path in root.rglob("episode_*.npz"))
        else:
            raise FileNotFoundError(f"Input dataset does not exist: {root}")
    result = sorted(files)
    if not result:
        raise FileNotFoundError("No episode_*.npz files found")
    return result


def voxel_index(
    position: np.ndarray,
    robot_length: float,
    z_min: float,
    voxel_size: float,
) -> np.ndarray:
    origin = np.array([-robot_length, -robot_length, z_min])
    return np.floor((position - origin) / voxel_size).astype(np.int64)


def main() -> None:
    args = parse_args()
    if args.voxel_size <= 0 or args.robot_length <= 0:
        raise ValueError("voxel-size and robot-length must be positive")
    if args.z_min + args.z_margin >= args.z_max:
        raise ValueError("z-min + z-margin must be below z-max")
    if args.max_tip_speed <= 0 or args.max_action_rate < 0:
        raise ValueError("speed must be positive and action rate non-negative")

    files = episode_files(args.input_root)
    best_by_voxel: dict[tuple[int, int, int], dict] = {}
    examined = 0
    eligible = 0

    for file_index, path in enumerate(files):
        with np.load(path) as data:
            states = np.asarray(data["state"])
            actions = np.asarray(data["action"])
        if states.ndim != 2 or states.shape[1] != 45:
            raise ValueError(f"Expected 45-D state in {path}, got {states.shape}")
        if actions.shape != (states.shape[0], 18):
            raise ValueError(
                f"Expected actions with shape ({states.shape[0]}, 18) in "
                f"{path}, got {actions.shape}"
            )

        positions = states[:, TIP_POSITION_SLICE].astype(np.float64)
        speeds = np.linalg.norm(
            states[:, TIP_VELOCITY_SLICE].astype(np.float64), axis=1
        )
        previous_actions = np.vstack((actions[:1], actions[:-1]))
        action_rates = np.max(np.abs(actions - previous_actions), axis=1)
        radial_squared = np.sum(positions[:, :2] ** 2, axis=1)
        spherical_cap = (
            radial_squared + positions[:, 2] ** 2
            <= (args.robot_length + 1e-3) ** 2
        )
        mask = (
            (positions[:, 2] > args.z_min + args.z_margin)
            & (positions[:, 2] <= args.z_max)
            & (speeds <= args.max_tip_speed)
            & (action_rates <= args.max_action_rate)
            & (np.max(np.abs(actions), axis=1) <= 0.300001)
            & spherical_cap
        )
        examined += states.shape[0]
        eligible_indices = np.flatnonzero(mask)
        eligible += eligible_indices.size

        if eligible_indices.size == 0:
            continue
        eligible_positions = positions[eligible_indices]
        origin = np.array([-args.robot_length, -args.robot_length, args.z_min])
        eligible_voxels = np.floor(
            (eligible_positions - origin) / args.voxel_size
        ).astype(np.int64)
        centers = origin + (eligible_voxels + 0.5) * args.voxel_size
        scores = (
            np.linalg.norm(eligible_positions - centers, axis=1)
            / args.voxel_size
            + speeds[eligible_indices] / args.max_tip_speed
            + action_rates[eligible_indices]
            / max(args.max_action_rate, 1e-12)
        )
        score_order = np.argsort(scores)
        _, first_in_score_order = np.unique(
            eligible_voxels[score_order], axis=0, return_index=True
        )
        local_candidates = score_order[first_in_score_order]

        for local_index in local_candidates:
            step_index = int(eligible_indices[local_index])
            position = eligible_positions[local_index]
            index = eligible_voxels[local_index]
            key = tuple(int(value) for value in index)
            score = float(scores[local_index])
            current = best_by_voxel.get(key)
            if current is None or score < current["score"]:
                best_by_voxel[key] = {
                    "score": score,
                    "action": actions[step_index].astype(np.float32),
                    "position": position.astype(np.float32),
                    "speed": float(speeds[step_index]),
                    "action_rate": float(action_rates[step_index]),
                    "voxel": index.astype(np.int32),
                    "file_index": file_index,
                    "step_index": int(step_index),
                }

    if not best_by_voxel:
        raise RuntimeError("No safe workspace anchors met the requested filters")

    records = [best_by_voxel[key] for key in sorted(best_by_voxel)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        actions=np.stack([record["action"] for record in records]),
        tip_positions=np.stack([record["position"] for record in records]),
        tip_speeds=np.asarray(
            [record["speed"] for record in records], dtype=np.float32
        ),
        action_rates=np.asarray(
            [record["action_rate"] for record in records], dtype=np.float32
        ),
        voxel_indices=np.stack([record["voxel"] for record in records]),
        source_file_indices=np.asarray(
            [record["file_index"] for record in records], dtype=np.int32
        ),
        source_step_indices=np.asarray(
            [record["step_index"] for record in records], dtype=np.int32
        ),
        source_files=np.asarray([str(path) for path in files]),
    )

    positions = np.stack([record["position"] for record in records])
    z_edges = np.arange(args.z_min, args.z_max + args.voxel_size, args.voxel_size)
    z_counts = np.histogram(positions[:, 2], bins=z_edges)[0]
    summary = {
        "source_file_count": len(files),
        "examined_transitions": examined,
        "eligible_transitions": eligible,
        "unique_workspace_voxels": len(records),
        "voxel_size": args.voxel_size,
        "z_min": args.z_min,
        "z_margin": args.z_margin,
        "z_max": args.z_max,
        "max_tip_speed": args.max_tip_speed,
        "max_action_rate": args.max_action_rate,
        "tip_position_min": positions.min(axis=0).tolist(),
        "tip_position_max": positions.max(axis=0).tolist(),
        "z_bin_edges": z_edges.tolist(),
        "z_bin_anchor_counts": z_counts.tolist(),
    }
    summary_path = args.output.with_suffix(".json")
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"anchor_library: {args.output.resolve()}")
    print(f"summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
