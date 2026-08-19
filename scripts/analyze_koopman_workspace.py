"""Report spatial, velocity, and action-rate coverage of Koopman episodes."""

import argparse
import json
from pathlib import Path

import numpy as np


TIP_POSITION_SLICE = slice(30, 33)
TIP_VELOCITY_SLICE = slice(39, 42)
SPEED_EDGES = np.array(
    [0.0, 0.005, 0.010, 0.025, 0.050, 0.10, 0.20, 0.40, 0.60, 0.80, np.inf]
)
ACTION_RATE_EDGES = np.array(
    [0.0, 0.0005, 0.001, 0.002, 0.005, 0.010, 0.020, 0.040, 0.060, np.inf]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        required=True,
        help="Dataset directory or episode NPZ; may be repeated.",
    )
    parser.add_argument("--anchor-file", type=Path)
    parser.add_argument(
        "--anchor-min-count",
        type=int,
        default=1,
        help="Minimum samples required for an anchor voxel to be adequate.",
    )
    parser.add_argument(
        "--underrepresented-anchor-output",
        type=Path,
        help="Write anchor subset whose observed count is below anchor-min-count.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--z-min", type=float, default=0.40)
    parser.add_argument("--z-max", type=float, default=1.001)
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--robot-length", type=float, default=1.0)
    return parser.parse_args()


def find_episodes(roots: list[Path]) -> list[Path]:
    files: set[Path] = set()
    for root in roots:
        if root.is_file():
            files.add(root.resolve())
        elif root.is_dir():
            files.update(path.resolve() for path in root.rglob("episode_*.npz"))
        else:
            raise FileNotFoundError(root)
    result = sorted(files)
    if not result:
        raise FileNotFoundError("No episode_*.npz files found")
    return result


def quantiles(values: np.ndarray) -> dict:
    levels = np.array([0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0])
    return {
        str(level): float(value)
        for level, value in zip(levels, np.quantile(values, levels))
    }


def finite_edges(edges: np.ndarray) -> list:
    return [float(value) if np.isfinite(value) else "inf" for value in edges]


def main() -> None:
    args = parse_args()
    if args.voxel_size <= 0 or args.robot_length <= 0:
        raise ValueError("voxel-size and robot-length must be positive")
    if args.anchor_min_count < 1:
        raise ValueError("anchor-min-count must be at least one")
    files = find_episodes(args.input_root)
    positions = []
    speeds = []
    action_rates = []
    total_transitions = 0
    all_finite = True
    next_state_min_tip_z = np.inf
    next_state_max_tip_speed = 0.0
    maximum_absolute_action = 0.0
    maximum_action_rate = 0.0
    maximum_continuity_error = 0.0

    for path in files:
        with np.load(path) as data:
            states = np.asarray(data["state"])
            actions = np.asarray(data["action"])
            next_states = np.asarray(data["next_state"])
        if states.ndim != 2 or states.shape[1] != 45:
            raise ValueError(f"Expected 45-D state in {path}, got {states.shape}")
        if actions.shape != (states.shape[0], 18):
            raise ValueError(f"Unexpected action shape in {path}: {actions.shape}")
        if next_states.shape != states.shape:
            raise ValueError(
                f"next_state shape differs from state in {path}: "
                f"{next_states.shape} versus {states.shape}"
            )
        all_finite = bool(
            all_finite
            and np.isfinite(states).all()
            and np.isfinite(actions).all()
            and np.isfinite(next_states).all()
        )
        tip_positions = states[:, TIP_POSITION_SLICE].astype(np.float64)
        tip_speeds = np.linalg.norm(
            states[:, TIP_VELOCITY_SLICE].astype(np.float64), axis=1
        )
        previous_actions = np.vstack(
            (np.zeros((1, 18), dtype=actions.dtype), actions[:-1])
        )
        rates = np.max(np.abs(actions - previous_actions), axis=1)
        next_state_min_tip_z = min(
            next_state_min_tip_z,
            float(np.min(next_states[:, TIP_POSITION_SLICE][:, 2])),
        )
        next_state_max_tip_speed = max(
            next_state_max_tip_speed,
            float(
                np.max(
                    np.linalg.norm(
                        next_states[:, TIP_VELOCITY_SLICE], axis=1
                    )
                )
            ),
        )
        maximum_absolute_action = max(
            maximum_absolute_action, float(np.max(np.abs(actions)))
        )
        maximum_action_rate = max(
            maximum_action_rate, float(np.max(rates))
        )
        if states.shape[0] > 1:
            maximum_continuity_error = max(
                maximum_continuity_error,
                float(np.max(np.abs(next_states[:-1] - states[1:]))),
            )
        valid = (
            (tip_positions[:, 2] > args.z_min)
            & (tip_positions[:, 2] <= args.z_max)
        )
        positions.append(tip_positions[valid])
        speeds.append(tip_speeds[valid])
        action_rates.append(rates[valid])
        total_transitions += states.shape[0]

    positions_array = np.concatenate(positions)
    speeds_array = np.concatenate(speeds)
    rates_array = np.concatenate(action_rates)
    if positions_array.shape[0] == 0:
        raise RuntimeError("Dataset has no transitions in the requested z range")

    origin = np.array([-args.robot_length, -args.robot_length, args.z_min])
    indices = np.floor(
        (positions_array - origin) / args.voxel_size
    ).astype(np.int64)
    unique_indices, counts = np.unique(indices, axis=0, return_counts=True)
    observed = {tuple(int(value) for value in row): int(count)
                for row, count in zip(unique_indices, counts)}

    axis_count = int(np.ceil(2.0 * args.robot_length / args.voxel_size))
    z_count = int(np.ceil((args.z_max - args.z_min) / args.voxel_size))
    x_centers = -args.robot_length + (np.arange(axis_count) + 0.5) * args.voxel_size
    y_centers = x_centers.copy()
    z_centers = args.z_min + (np.arange(z_count) + 0.5) * args.voxel_size
    xx, yy, zz = np.meshgrid(x_centers, y_centers, z_centers, indexing="ij")
    cap_mask = xx**2 + yy**2 + zz**2 <= args.robot_length**2
    cap_indices = np.argwhere(cap_mask)
    occupied_cap = sum(tuple(int(value) for value in row) in observed
                       for row in cap_indices)

    anchor_summary = None
    if args.anchor_file is not None:
        with np.load(args.anchor_file) as data:
            anchor_actions = np.asarray(data["actions"])
            anchor_positions = np.asarray(data["tip_positions"])
            anchor_indices = np.asarray(data["voxel_indices"], dtype=np.int64)
        reference = [tuple(int(value) for value in row) for row in anchor_indices]
        reference_counts = np.asarray(
            [observed.get(index, 0) for index in reference],
            dtype=np.int64,
        )
        underrepresented = reference_counts < args.anchor_min_count
        anchor_summary = {
            "reference_voxels": len(reference),
            "visited_voxels": int(np.count_nonzero(reference_counts)),
            "coverage_fraction": float(np.mean(reference_counts > 0)),
            "minimum_adequate_count": args.anchor_min_count,
            "adequately_sampled_voxels": int(
                np.count_nonzero(~underrepresented)
            ),
            "adequately_sampled_fraction": float(
                np.mean(~underrepresented)
            ),
            "underrepresented_voxels": int(np.count_nonzero(underrepresented)),
            "count_quantiles": quantiles(reference_counts),
            "count_coefficient_of_variation": float(
                np.std(reference_counts) / max(np.mean(reference_counts), 1e-12)
            ),
        }
        if args.underrepresented_anchor_output is not None:
            if not np.any(underrepresented):
                raise RuntimeError(
                    "No underrepresented anchors at the requested count"
                )
            args.underrepresented_anchor_output.parent.mkdir(
                parents=True, exist_ok=True
            )
            np.savez_compressed(
                args.underrepresented_anchor_output,
                actions=anchor_actions[underrepresented],
                tip_positions=anchor_positions[underrepresented],
                voxel_indices=anchor_indices[underrepresented],
            )

    z_edges = np.arange(
        args.z_min,
        args.z_max + args.voxel_size,
        args.voxel_size,
    )
    z_sample_counts = np.histogram(positions_array[:, 2], bins=z_edges)[0]
    z_voxel_counts = []
    z_anchor_counts = []
    z_anchor_adequate_counts = []
    for z_index in range(len(z_edges) - 1):
        z_voxel_counts.append(
            sum(index[2] == z_index for index in observed)
        )
        if args.anchor_file is not None:
            z_reference_mask = anchor_indices[:, 2] == z_index
            z_anchor_counts.append(int(np.count_nonzero(z_reference_mask)))
            z_anchor_adequate_counts.append(
                int(
                    np.count_nonzero(
                        z_reference_mask
                        & (reference_counts >= args.anchor_min_count)
                    )
                )
            )

    radial = np.linalg.norm(positions_array[:, :2], axis=1)
    speed_histogram = np.histogram(speeds_array, bins=SPEED_EDGES)[0]
    rate_histogram = np.histogram(rates_array, bins=ACTION_RATE_EDGES)[0]
    summary = {
        "episode_files": len(files),
        "total_transitions": total_transitions,
        "transitions_with_z_above_min": int(positions_array.shape[0]),
        "z_valid_fraction": float(positions_array.shape[0] / total_transitions),
        "workspace": {
            "z_min_strict": args.z_min,
            "z_max": args.z_max,
            "voxel_size": args.voxel_size,
            "position_min": positions_array.min(axis=0).tolist(),
            "position_max": positions_array.max(axis=0).tolist(),
            "x_quantiles": quantiles(positions_array[:, 0]),
            "y_quantiles": quantiles(positions_array[:, 1]),
            "z_quantiles": quantiles(positions_array[:, 2]),
            "radial_quantiles": quantiles(radial),
            "occupied_cartesian_voxels": len(observed),
            "geometric_cap_voxels": int(cap_indices.shape[0]),
            "geometric_cap_occupied_voxels": int(occupied_cap),
            "geometric_cap_coverage_fraction": float(
                occupied_cap / cap_indices.shape[0]
            ),
            "anchor_reference": anchor_summary,
            "z_layers": {
                "edges": z_edges.tolist(),
                "sample_counts": z_sample_counts.tolist(),
                "occupied_voxel_counts": z_voxel_counts,
                "anchor_voxel_counts": z_anchor_counts,
                "adequately_sampled_anchor_counts": z_anchor_adequate_counts,
            },
        },
        "tip_speed": {
            "quantiles": quantiles(speeds_array),
            "histogram_edges": finite_edges(SPEED_EDGES),
            "histogram_counts": speed_histogram.tolist(),
        },
        "action_rate": {
            "quantiles": quantiles(rates_array),
            "histogram_edges": finite_edges(ACTION_RATE_EDGES),
            "histogram_counts": rate_histogram.tolist(),
        },
        "integrity": {
            "all_arrays_finite": all_finite,
            "next_state_min_tip_z": next_state_min_tip_z,
            "next_state_max_tip_speed": next_state_max_tip_speed,
            "maximum_absolute_action": maximum_absolute_action,
            "maximum_action_rate": maximum_action_rate,
            "maximum_episode_internal_continuity_error": (
                maximum_continuity_error
            ),
        },
    }
    rendered = json.dumps(summary, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"summary: {args.output.resolve()}")


if __name__ == "__main__":
    main()
