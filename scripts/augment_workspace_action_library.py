"""Augment workspace anchors using exact quarter-turn rotational symmetry."""

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--z-min", type=float, default=0.40)
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--robot-length", type=float, default=1.0)
    return parser.parse_args()


def rotate_xy(values: np.ndarray, quarter_turn: int) -> np.ndarray:
    """Rotate xyz rows by an integer multiple of 90 degrees about z."""
    rotated = values.copy()
    x = values[..., 0]
    y = values[..., 1]
    turn = quarter_turn % 4
    if turn == 0:
        return rotated
    if turn == 1:
        rotated[..., 0] = -y
        rotated[..., 1] = x
    elif turn == 2:
        rotated[..., 0] = -x
        rotated[..., 1] = -y
    else:
        rotated[..., 0] = y
        rotated[..., 1] = -x
    return rotated


def main() -> None:
    args = parse_args()
    if args.voxel_size <= 0 or args.robot_length <= 0:
        raise ValueError("voxel-size and robot-length must be positive")
    with np.load(args.input) as data:
        actions = np.asarray(data["actions"], dtype=np.float32).reshape(-1, 6, 3)
        positions = np.asarray(data["tip_positions"], dtype=np.float32)
    if positions.shape != (actions.shape[0], 3):
        raise ValueError("Anchor actions and positions have inconsistent lengths")

    augmented_actions = []
    augmented_positions = []
    for quarter_turn in range(4):
        augmented_actions.append(rotate_xy(actions, quarter_turn))
        augmented_positions.append(rotate_xy(positions, quarter_turn))
    all_actions = np.concatenate(augmented_actions)
    all_positions = np.concatenate(augmented_positions)
    if np.max(np.abs(all_actions)) > 0.300001:
        raise RuntimeError("Quarter-turn augmentation violated |u| <= 0.30")

    origin = np.array([-args.robot_length, -args.robot_length, args.z_min])
    all_voxels = np.floor(
        (all_positions - origin) / args.voxel_size
    ).astype(np.int32)
    centers = origin + (all_voxels + 0.5) * args.voxel_size
    center_errors = np.linalg.norm(all_positions - centers, axis=1)
    score_order = np.argsort(center_errors)
    _, first_in_score_order = np.unique(
        all_voxels[score_order], axis=0, return_index=True
    )
    selected = score_order[first_in_score_order]
    selected = selected[np.lexsort(all_voxels[selected].T[::-1])]

    output_actions = all_actions[selected]
    output_positions = all_positions[selected]
    output_voxels = all_voxels[selected]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        actions=output_actions.reshape(-1, 18),
        tip_positions=output_positions,
        voxel_indices=output_voxels,
    )

    z_indices = output_voxels[:, 2]
    radial = np.linalg.norm(output_positions[:, :2], axis=1)
    angles = (
        np.arctan2(output_positions[:, 1], output_positions[:, 0])
        + 2.0 * np.pi
    ) % (2.0 * np.pi)
    angle_indices = np.floor(angles / (2.0 * np.pi / 16)).astype(int)
    layer_summary = []
    for z_index in sorted(np.unique(z_indices)):
        layer = z_indices == z_index
        active_angles = np.unique(angle_indices[layer & (radial > 0.05)])
        layer_summary.append(
            {
                "z_low": args.z_min + z_index * args.voxel_size,
                "z_high": args.z_min + (z_index + 1) * args.voxel_size,
                "anchor_voxels": int(np.count_nonzero(layer)),
                "occupied_angular_bins_of_16": int(active_angles.size),
            }
        )
    summary = {
        "source_anchors": int(actions.shape[0]),
        "quarter_turn_candidates": int(all_actions.shape[0]),
        "unique_augmented_voxels": int(output_actions.shape[0]),
        "voxel_size": args.voxel_size,
        "absolute_action_max": float(np.max(np.abs(output_actions))),
        "z_layers": layer_summary,
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"augmented_library: {args.output.resolve()}")


if __name__ == "__main__":
    main()
