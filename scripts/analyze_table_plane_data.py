"""Audit task-directed near-table Koopman collection episodes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


TIP_POSITION = slice(30, 33)
TIP_VELOCITY = slice(39, 42)
HORIZONTAL_SPEED_EDGES = np.array(
    [0.0, 0.005, 0.010, 0.025, 0.050, 0.080, 0.120, 0.200, 0.300, np.inf]
)
ABS_VERTICAL_SPEED_EDGES = np.array(
    [0.0, 0.005, 0.010, 0.020, 0.040, 0.080, 0.150, 0.300, np.inf]
)
ACTION_RATE_EDGES = np.array(
    [0.0, 0.0005, 0.001, 0.002, 0.005, 0.010, 0.020, 0.040, np.inf]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--z-min", type=float, default=0.44)
    parser.add_argument("--z-max", type=float, default=0.60)
    parser.add_argument("--x-min", type=float, default=-0.50)
    parser.add_argument("--x-max", type=float, default=0.50)
    parser.add_argument("--y-min", type=float, default=0.15)
    parser.add_argument("--y-max", type=float, default=0.82)
    parser.add_argument("--history-steps", type=int, default=10)
    parser.add_argument("--rollout-steps", type=int, default=20)
    parser.add_argument(
        "--moving-horizontal-speed",
        type=float,
        default=0.010,
        help="Minimum mean horizontal speed for a sustained moving window.",
    )
    parser.add_argument(
        "--moving-vertical-speed",
        type=float,
        default=0.020,
        help="Maximum mean absolute vertical speed for a sustained planar window.",
    )
    return parser.parse_args()


def finite_edges(values: np.ndarray) -> list[float | str]:
    return [float(value) if np.isfinite(value) else "inf" for value in values]


def quantiles(values: np.ndarray) -> dict[str, float]:
    levels = (0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)
    return {
        str(level): float(value)
        for level, value in zip(levels, np.quantile(values, levels))
    }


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


def main() -> None:
    args = parse_args()
    if not (
        args.z_min < args.z_max
        and args.x_min < args.x_max
        and args.y_min < args.y_max
        and args.history_steps > 0
        and args.rollout_steps > 0
    ):
        raise ValueError("invalid task band or window length")

    files = find_episodes(args.input_root)
    total = 0
    lengths = []
    positions = []
    horizontal_speeds = []
    absolute_vertical_speeds = []
    action_rates = []
    in_band_count = 0
    stationary_count = 0
    low_planar_count = 0
    medium_planar_count = 0
    fast_planar_count = 0
    direction_counts = {"+x": 0, "-x": 0, "+y": 0, "-y": 0}
    possible_windows = 0
    complete_band_windows = 0
    sustained_planar_windows = 0
    all_finite = True
    maximum_continuity_error = 0.0
    maximum_absolute_action = 0.0
    maximum_action_rate = 0.0
    next_tip_z_min = np.inf

    window_span = args.history_steps + args.rollout_steps
    for path in files:
        with np.load(path, allow_pickle=False) as archive:
            states = np.asarray(archive["state"], dtype=np.float32)
            actions = np.asarray(archive["action"], dtype=np.float32)
            next_states = np.asarray(archive["next_state"], dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != 45:
            raise ValueError(f"{path}: expected state [T,45], got {states.shape}")
        if actions.shape != (len(states), 18) or next_states.shape != states.shape:
            raise ValueError(f"{path}: action/next_state shape mismatch")
        finite = bool(
            np.isfinite(states).all()
            and np.isfinite(actions).all()
            and np.isfinite(next_states).all()
        )
        all_finite = all_finite and finite
        if not finite:
            raise ValueError(f"{path}: NaN or Inf")
        if len(states) > 1:
            maximum_continuity_error = max(
                maximum_continuity_error,
                float(np.max(np.abs(next_states[:-1] - states[1:]))),
            )

        tip = states[:, TIP_POSITION].astype(np.float64)
        velocity = states[:, TIP_VELOCITY].astype(np.float64)
        horizontal = np.linalg.norm(velocity[:, :2], axis=1)
        absolute_vertical = np.abs(velocity[:, 2])
        previous_actions = np.zeros_like(actions)
        previous_actions[1:] = actions[:-1]
        rates = np.max(np.abs(actions - previous_actions), axis=1).astype(np.float64)
        in_band = (
            (tip[:, 2] > args.z_min)
            & (tip[:, 2] <= args.z_max)
            & (tip[:, 0] >= args.x_min)
            & (tip[:, 0] <= args.x_max)
            & (tip[:, 1] >= args.y_min)
            & (tip[:, 1] <= args.y_max)
        )

        stationary = in_band & (horizontal < 0.005) & (absolute_vertical < 0.005)
        low_planar = (
            in_band
            & (horizontal >= 0.005)
            & (horizontal < 0.025)
            & (absolute_vertical < 0.010)
        )
        medium_planar = (
            in_band
            & (horizontal >= 0.025)
            & (horizontal < 0.080)
            & (absolute_vertical < 0.020)
        )
        fast_planar = (
            in_band
            & (horizontal >= 0.080)
            & (horizontal < 0.200)
            & (absolute_vertical < 0.030)
        )
        directional = (
            in_band
            & (horizontal >= args.moving_horizontal_speed)
            & (absolute_vertical <= args.moving_vertical_speed)
        )
        x_dominant = np.abs(velocity[:, 0]) >= np.abs(velocity[:, 1])
        direction_counts["+x"] += int(
            np.count_nonzero(directional & x_dominant & (velocity[:, 0] > 0))
        )
        direction_counts["-x"] += int(
            np.count_nonzero(directional & x_dominant & (velocity[:, 0] < 0))
        )
        direction_counts["+y"] += int(
            np.count_nonzero(directional & ~x_dominant & (velocity[:, 1] > 0))
        )
        direction_counts["-y"] += int(
            np.count_nonzero(directional & ~x_dominant & (velocity[:, 1] < 0))
        )

        if len(states) >= window_span:
            band_windows = np.lib.stride_tricks.sliding_window_view(
                in_band, window_span
            )
            horizontal_windows = np.lib.stride_tricks.sliding_window_view(
                horizontal, window_span
            )
            vertical_windows = np.lib.stride_tricks.sliding_window_view(
                absolute_vertical, window_span
            )
            complete = np.all(band_windows, axis=1)
            sustained = (
                complete
                & (np.mean(horizontal_windows, axis=1) >= args.moving_horizontal_speed)
                & (np.mean(vertical_windows, axis=1) <= args.moving_vertical_speed)
            )
            possible_windows += len(complete)
            complete_band_windows += int(np.count_nonzero(complete))
            sustained_planar_windows += int(np.count_nonzero(sustained))

        total += len(states)
        lengths.append(len(states))
        positions.append(tip)
        horizontal_speeds.append(horizontal)
        absolute_vertical_speeds.append(absolute_vertical)
        action_rates.append(rates)
        in_band_count += int(np.count_nonzero(in_band))
        stationary_count += int(np.count_nonzero(stationary))
        low_planar_count += int(np.count_nonzero(low_planar))
        medium_planar_count += int(np.count_nonzero(medium_planar))
        fast_planar_count += int(np.count_nonzero(fast_planar))
        maximum_absolute_action = max(
            maximum_absolute_action, float(np.max(np.abs(actions)))
        )
        maximum_action_rate = max(maximum_action_rate, float(np.max(rates)))
        next_tip_z_min = min(
            next_tip_z_min,
            float(np.min(next_states[:, TIP_POSITION][:, 2])),
        )

    position = np.concatenate(positions)
    horizontal = np.concatenate(horizontal_speeds)
    absolute_vertical = np.concatenate(absolute_vertical_speeds)
    rates = np.concatenate(action_rates)
    lengths_array = np.asarray(lengths)
    summary = {
        "episode_files": len(files),
        "transitions": total,
        "episode_length": {
            "minimum": int(lengths_array.min()),
            "median": float(np.median(lengths_array)),
            "maximum": int(lengths_array.max()),
        },
        "task_band": {
            "z": [args.z_min, args.z_max],
            "x": [args.x_min, args.x_max],
            "y": [args.y_min, args.y_max],
            "transitions": in_band_count,
            "fraction": float(in_band_count / total),
        },
        "tip_position": {
            "minimum": position.min(axis=0).tolist(),
            "maximum": position.max(axis=0).tolist(),
            "z_quantiles": quantiles(position[:, 2]),
        },
        "transition_classes": {
            "stationary": stationary_count,
            "low_planar": low_planar_count,
            "medium_planar": medium_planar_count,
            "fast_planar": fast_planar_count,
            "fractions_of_task_band": {
                "stationary": float(stationary_count / max(in_band_count, 1)),
                "low_planar": float(low_planar_count / max(in_band_count, 1)),
                "medium_planar": float(medium_planar_count / max(in_band_count, 1)),
                "fast_planar": float(fast_planar_count / max(in_band_count, 1)),
            },
        },
        "direction_counts": direction_counts,
        "koopman_windows": {
            "history_steps": args.history_steps,
            "rollout_steps": args.rollout_steps,
            "span_frames": window_span,
            "possible": possible_windows,
            "complete_task_band": complete_band_windows,
            "complete_task_band_fraction": float(
                complete_band_windows / max(possible_windows, 1)
            ),
            "sustained_planar": sustained_planar_windows,
            "sustained_planar_fraction": float(
                sustained_planar_windows / max(possible_windows, 1)
            ),
            "moving_definition": {
                "minimum_mean_horizontal_speed": args.moving_horizontal_speed,
                "maximum_mean_absolute_vertical_speed": args.moving_vertical_speed,
            },
        },
        "horizontal_speed": {
            "edges": finite_edges(HORIZONTAL_SPEED_EDGES),
            "counts": np.histogram(horizontal, HORIZONTAL_SPEED_EDGES)[0].tolist(),
            "quantiles": quantiles(horizontal),
        },
        "absolute_vertical_speed": {
            "edges": finite_edges(ABS_VERTICAL_SPEED_EDGES),
            "counts": np.histogram(
                absolute_vertical, ABS_VERTICAL_SPEED_EDGES
            )[0].tolist(),
            "quantiles": quantiles(absolute_vertical),
        },
        "action_rate": {
            "edges": finite_edges(ACTION_RATE_EDGES),
            "counts": np.histogram(rates, ACTION_RATE_EDGES)[0].tolist(),
            "quantiles": quantiles(rates),
        },
        "integrity": {
            "all_finite": all_finite,
            "maximum_continuity_error": maximum_continuity_error,
            "maximum_absolute_action": maximum_absolute_action,
            "maximum_action_rate": maximum_action_rate,
            "minimum_next_tip_z": next_tip_z_min,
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
