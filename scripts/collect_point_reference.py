"""Apply one fixed action from the first step and save it if the tip settles.

The fixed 18-D action is converted to a 6x3 SplineMuscle activation and held
unchanged for the complete run.  The script does not constrain tip attitude.
It saves a reference only after the final rolling window satisfies both the
tip-position and tip-speed stability limits.
"""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from manisoft.backend.base import SoftRobotState
from manisoft.muscle import SplineMuscle

try:
    from collect_koopman_data import (
        compact_state,
        create_environment,
        has_ground_clearance,
        spatial_basis,
        state_layout,
    )
except ModuleNotFoundError:
    from scripts.collect_koopman_data import (
        compact_state,
        create_environment,
        has_ground_clearance,
        spatial_basis,
        state_layout,
    )


ACTION_SHAPE = (6, 3)
ACTION_DIM = 18
# Bending axes dominate so random trials normally create a tip displacement.
MODE_WEIGHTS = np.array([1.0, 0.8, 0.6, 0.35, 0.2, 0.12])
AXIS_WEIGHTS = np.array([1.0, 1.0, 0.25])


def sample_random_action(
    rng: np.random.Generator,
    peak: float,
) -> npt.NDArray[np.float32]:
    """Sample a spatially smooth 18-D activation with a given peak."""
    modal_coefficients = rng.normal(size=ACTION_SHAPE)
    modal_coefficients *= MODE_WEIGHTS[:, None]
    modal_coefficients *= AXIS_WEIGHTS[None, :]
    action = spatial_basis() @ modal_coefficients
    raw_peak = float(np.max(np.abs(action)))
    if raw_peak <= 0:
        raise RuntimeError("sampled a zero random action")
    action *= peak / raw_peak
    return action.astype(np.float32)


@dataclass
class FixedReferenceResult:
    initial_state: npt.NDArray[np.float32]
    initial_tip_position: npt.NDArray[np.float64]
    action: npt.NDArray[np.float32]
    states: npt.NDArray[np.float32]
    tip_positions: npt.NDArray[np.float64]
    tip_speeds: npt.NDArray[np.float64]
    stable_window_start: int
    target_position: npt.NDArray[np.float64]
    position_rms: float
    position_max: float
    speed_mean: float
    speed_max: float
    reference_index: int
    reference_full_state: SoftRobotState
    reference_torque: npt.NDArray[np.float64]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/demo_elastica_fast.yaml"),
        help="ManiSoft environment configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work_dirs/fixed_u_reference"),
    )
    action_group = parser.add_mutually_exclusive_group(required=True)
    action_group.add_argument(
        "--u",
        type=float,
        nargs=ACTION_DIM,
        metavar="U",
        help="Exactly 18 fixed SplineMuscle activation values.",
    )
    action_group.add_argument(
        "--u-file",
        type=Path,
        help=(
            "Read 18 values from .npy/.npz/.json/.txt. NPZ/JSON keys "
            "u, reference_action, or action are supported."
        ),
    )
    action_group.add_argument(
        "--random",
        action="store_true",
        help="Sample a smooth random 18-D activation and hold it constant.",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Seed for --random activation sampling.",
    )
    parser.add_argument(
        "--random-peak",
        type=float,
        default=0.3,
        help="Peak activation magnitude for --random sampling.",
    )
    parser.add_argument(
        "--min-hold-steps",
        type=int,
        default=500,
        help="Do not accept stability before this many control steps.",
    )
    parser.add_argument(
        "--stable-steps",
        type=int,
        default=150,
        help="Number of consecutive final samples required to be stable.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2000,
        help="Maximum number of fixed-action control steps.",
    )
    parser.add_argument(
        "--position-stability-tolerance",
        type=float,
        default=0.005,
        help="Maximum tip deviation from the window mean, in metres.",
    )
    parser.add_argument(
        "--speed-stability-tolerance",
        type=float,
        default=0.01,
        help="Maximum tip speed in the stable window, in metres/second.",
    )
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--muscle-torque-scale", type=float, default=30.0)
    parser.add_argument("--min-tip-height", type=float, default=0.15)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Display the run in the interactive MuJoCo viewer.",
    )
    parser.add_argument("--viewer-fps", type=float, default=50.0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace reference.npz and summary.json if they already exist.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    positive_ints = {
        "min-hold-steps": args.min_hold_steps,
        "stable-steps": args.stable_steps,
        "max-steps": args.max_steps,
        "report-every": args.report_every,
    }
    invalid_ints = [
        name for name, value in positive_ints.items() if value <= 0
    ]
    if invalid_ints:
        raise ValueError(f"these arguments must be positive: {invalid_ints}")

    positive_floats = {
        "position-stability-tolerance": (
            args.position_stability_tolerance
        ),
        "speed-stability-tolerance": args.speed_stability_tolerance,
        "control-hz": args.control_hz,
        "muscle-torque-scale": args.muscle_torque_scale,
        "random-peak": args.random_peak,
        "viewer-fps": args.viewer_fps,
    }
    invalid_floats = [
        name for name, value in positive_floats.items() if value <= 0
    ]
    if invalid_floats:
        raise ValueError(
            f"these arguments must be positive: {invalid_floats}"
        )
    if args.stable_steps > args.min_hold_steps:
        raise ValueError("stable-steps cannot exceed min-hold-steps")
    if args.min_hold_steps > args.max_steps:
        raise ValueError("min-hold-steps cannot exceed max-steps")


def _select_action_value(data, source: Path) -> np.ndarray:
    if isinstance(data, dict):
        for key in ("u", "reference_action", "action"):
            if key in data:
                return np.asarray(data[key], dtype=np.float64)
        raise KeyError(
            f"{source} must contain u, reference_action, or action"
        )
    return np.asarray(data, dtype=np.float64)


def load_fixed_action(args: argparse.Namespace) -> np.ndarray:
    """Load or sample the fixed 18-D action requested by the user."""
    if args.random:
        rng = np.random.default_rng(args.random_seed)
        action = sample_random_action(rng, args.random_peak)
    elif args.u is not None:
        action = np.asarray(args.u, dtype=np.float64)
    else:
        path = args.u_file
        suffix = path.suffix.lower()
        if suffix == ".json":
            with path.open("r", encoding="utf-8") as file:
                action = _select_action_value(json.load(file), path)
        elif suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                action = _select_action_value(
                    {key: archive[key] for key in archive.files}, path
                )
        elif suffix == ".npy":
            action = np.asarray(
                np.load(path, allow_pickle=False), dtype=np.float64
            )
        elif suffix in (".txt", ".csv"):
            delimiter = "," if suffix == ".csv" else None
            action = np.loadtxt(path, delimiter=delimiter, dtype=np.float64)
        else:
            raise ValueError(
                "u-file must use .npy, .npz, .json, .txt, or .csv"
            )

    if action.size != ACTION_DIM:
        raise ValueError(
            f"fixed u must contain exactly {ACTION_DIM} values, got "
            f"shape {action.shape}"
        )
    action = action.reshape(ACTION_SHAPE)
    if not np.isfinite(action).all():
        raise ValueError("fixed u contains NaN or Inf")
    return action.astype(np.float32)


def stability_metrics(
    tip_positions: npt.NDArray[np.float64],
    tip_speeds: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], float, float, float, float]:
    target_position = np.mean(tip_positions, axis=0)
    position_errors = np.linalg.norm(
        tip_positions - target_position[None, :], axis=1
    )
    return (
        target_position,
        float(np.sqrt(np.mean(position_errors**2))),
        float(np.max(position_errors)),
        float(np.mean(tip_speeds)),
        float(np.max(tip_speeds)),
    )


def select_reference_index(
    tip_positions: npt.NDArray[np.float64],
    tip_speeds: npt.NDArray[np.float64],
    target_position: npt.NDArray[np.float64],
    position_scale: float,
    speed_scale: float,
) -> int:
    position_error = np.linalg.norm(
        tip_positions - target_position[None, :], axis=1
    )
    score = position_error / position_scale + tip_speeds / speed_scale
    return int(np.argmin(score))


def get_tip(state: SoftRobotState) -> tuple[np.ndarray, float]:
    position = np.asarray(state.element_positions[-1], dtype=np.float64)
    velocity = np.asarray(state.element_velocities[-1], dtype=np.float64)
    return position, float(np.linalg.norm(velocity))


def launch_live_viewer(env):
    """Launch the ManiSoft MuJoCo viewer for the VNC display.

    Mirrors validate_koopman_mpc_tip.launch_live_viewer but reads the
    backend directly from the VisionLanguageManipulationEnvironment.
    """
    from manisoft.backend import ManiSoftSimBackend
    from manisoft.visualize.mujoco_viewer import SoftRobotMujocoViewer

    backend = env.backend
    if not isinstance(backend, ManiSoftSimBackend):
        raise TypeError("--live requires backend.type=ManiSoftSimBackend")

    viewer = SoftRobotMujocoViewer(
        backend.mujoco_model,
        backend.mujoco_data,
        backend.softrobot_radius,
    ).launch()
    _, soft_state = env.get_state(has_image=False)
    if not viewer.sync(soft_state.element_positions):
        viewer.close()
        raise RuntimeError("Live viewer closed during initialization")
    return viewer


def sync_live_viewer(viewer, env) -> bool:
    """Refresh the live soft-robot geometry from the true simulator state."""
    _, soft_state = env.get_state(has_image=False)
    return viewer.sync(soft_state.element_positions)


def validate_control_period(
    configs: dict,
    env,
    control_hz: float,
) -> None:
    physics_dt = float(configs["backend"]["dt"])
    control_dt = 1.0 / control_hz
    actual_control_dt = physics_dt * env.update_interval
    if not np.isclose(actual_control_dt, control_dt, atol=1e-12, rtol=0):
        expected_interval = round(control_dt / physics_dt)
        raise ValueError(
            f"config gives control period {actual_control_dt:.8f} s, "
            f"but {control_hz:g} Hz requires {control_dt:.8f} s; set "
            f"environment.update_interval to {expected_interval}"
        )


def output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    return (
        args.output_dir / "reference.npz",
        args.output_dir / "summary.json",
    )


def ensure_output_available(args: argparse.Namespace) -> None:
    existing = [path for path in output_paths(args) if path.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            f"reference output already exists: {existing}; use a new "
            "--output-dir or pass --overwrite"
        )


def run_fixed_action(
    args: argparse.Namespace,
    action: np.ndarray,
) -> FixedReferenceResult:
    env, configs = create_environment(args.config)
    viewer = None
    try:
        validate_control_period(configs, env, args.control_hz)
        env.place()
        _, initial_soft_state = env.get_state(has_image=False)
        initial_state = compact_state(initial_soft_state)
        initial_tip_position, _ = get_tip(initial_soft_state)

        muscle = SplineMuscle(
            robot_length=float(configs["softrobot"]["length"]),
            robot_num_elements=int(configs["softrobot"]["num_elements"]),
            number_of_control_points=ACTION_SHAPE[0],
            muscle_torque_scale=args.muscle_torque_scale,
        )
        # Set u before the first call to env.step_with_torque_callback().
        muscle.set_activation(action)

        def fixed_torque(element_lengths) -> np.ndarray:
            return muscle.evaluate(element_lengths)

        if args.live:
            viewer = launch_live_viewer(env)

        states = []
        tip_positions = []
        tip_speeds = []
        full_states = []
        final_metrics = None

        for step_index in range(args.max_steps):
            frame_start = time.perf_counter()
            env.step_with_torque_callback(fixed_torque)
            _, soft_state = env.get_state(has_image=False)
            if not has_ground_clearance(soft_state, args.min_tip_height):
                raise RuntimeError(
                    f"ground-clearance constraint failed at control step "
                    f"{step_index + 1}"
                )

            current_state = compact_state(soft_state)
            tip_position, tip_speed = get_tip(soft_state)
            states.append(current_state)
            tip_positions.append(tip_position)
            tip_speeds.append(tip_speed)
            full_states.append(soft_state)

            if viewer is not None:
                if not sync_live_viewer(viewer, env):
                    raise RuntimeError("live viewer was closed")
                remaining = 1.0 / args.viewer_fps - (
                    time.perf_counter() - frame_start
                )
                if remaining > 0:
                    time.sleep(remaining)

            completed_steps = step_index + 1
            can_check = completed_steps >= args.min_hold_steps
            if can_check:
                final_metrics = stability_metrics(
                    np.asarray(tip_positions[-args.stable_steps:]),
                    np.asarray(tip_speeds[-args.stable_steps:]),
                )
                _, _, position_max, _, speed_max = final_metrics
                if (
                    position_max <= args.position_stability_tolerance
                    and speed_max <= args.speed_stability_tolerance
                ):
                    break

            if completed_steps % args.report_every == 0:
                if final_metrics is None:
                    print(
                        f"[{completed_steps}/{args.max_steps}] fixed u | "
                        "waiting for min-hold-steps"
                    )
                else:
                    _, _, position_max, _, speed_max = final_metrics
                    print(
                        f"[{completed_steps}/{args.max_steps}] fixed u | "
                        f"position_max={position_max:.6f} m | "
                        f"speed_max={speed_max:.6f} m/s"
                    )

        states_array = np.asarray(states, dtype=np.float32)
        positions_array = np.asarray(tip_positions, dtype=np.float64)
        speeds_array = np.asarray(tip_speeds, dtype=np.float64)
        window_start = len(states) - args.stable_steps
        stable_positions = positions_array[window_start:]
        stable_speeds = speeds_array[window_start:]
        metrics = stability_metrics(stable_positions, stable_speeds)
        target, position_rms, position_max, speed_mean, speed_max = metrics
        stable = (
            position_max <= args.position_stability_tolerance
            and speed_max <= args.speed_stability_tolerance
        )
        if not stable:
            raise RuntimeError(
                f"fixed u did not stabilize within {args.max_steps} control "
                f"steps: position_max={position_max:.6f} m, "
                f"speed_max={speed_max:.6f} m/s. No reference was saved."
            )

        local_index = select_reference_index(
            stable_positions,
            stable_speeds,
            target,
            args.position_stability_tolerance,
            args.speed_stability_tolerance,
        )
        reference_index = window_start + local_index
        reference_full_state = full_states[reference_index]
        reference_torque = muscle.evaluate(
            reference_full_state.element_lengths
        )
        return FixedReferenceResult(
            initial_state=initial_state,
            initial_tip_position=initial_tip_position,
            action=action,
            states=states_array,
            tip_positions=positions_array,
            tip_speeds=speeds_array,
            stable_window_start=window_start,
            target_position=target,
            position_rms=position_rms,
            position_max=position_max,
            speed_mean=speed_mean,
            speed_max=speed_max,
            reference_index=reference_index,
            reference_full_state=reference_full_state,
            reference_torque=reference_torque,
        )
    finally:
        if viewer is not None:
            viewer.close()


def save_result(
    result: FixedReferenceResult,
    args: argparse.Namespace,
) -> tuple[Path, Path]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    npz_path, summary_path = output_paths(args)
    stable_slice = slice(result.stable_window_start, None)
    stable_count = result.states[stable_slice].shape[0]
    repeated_actions = np.repeat(
        result.action.reshape(1, ACTION_DIM), result.states.shape[0], axis=0
    )
    state = result.reference_full_state

    np.savez_compressed(
        npz_path,
        schema_version=np.array(2, dtype=np.int32),
        initial_state=result.initial_state,
        initial_tip_position=result.initial_tip_position,
        target_position=result.target_position,
        reference_state=result.states[result.reference_index],
        reference_action=result.action.reshape(-1),
        reference_action_matrix=result.action,
        reference_torque=result.reference_torque,
        reference_tip_position=result.tip_positions[result.reference_index],
        reference_full_positions=np.asarray(state.element_positions),
        reference_full_directors=np.asarray(state.element_directors),
        reference_full_velocities=np.asarray(state.element_velocities),
        reference_full_angular_velocities=np.asarray(
            state.element_angular_velocities
        ),
        reference_element_lengths=np.asarray(state.element_lengths),
        stable_window_states=result.states[stable_slice],
        stable_window_actions=np.repeat(
            result.action.reshape(1, ACTION_DIM), stable_count, axis=0
        ),
        stable_window_tip_positions=result.tip_positions[stable_slice],
        stable_window_tip_speeds=result.tip_speeds[stable_slice],
        trajectory_states=result.states,
        trajectory_actions=repeated_actions,
        trajectory_tip_positions=result.tip_positions,
        trajectory_tip_speeds=result.tip_speeds,
    )

    summary = {
        "schema_version": 2,
        "valid_reference": True,
        "reference_kind": "fixed-action open-loop equilibrium",
        "action_applied_from_first_step": True,
        "orientation_constrained": False,
        "state_dim": 45,
        "state_layout": state_layout(),
        "action_dim": ACTION_DIM,
        "action_shape": list(ACTION_SHAPE),
        "fixed_action": result.action.reshape(-1).tolist(),
        "control_hz": args.control_hz,
        "muscle_torque_scale": args.muscle_torque_scale,
        "completed_steps": int(result.states.shape[0]),
        "min_hold_steps": args.min_hold_steps,
        "stable_steps": args.stable_steps,
        "reference_step": result.reference_index + 1,
        "initial_tip_position_m": result.initial_tip_position.tolist(),
        "target_position_m": result.target_position.tolist(),
        "reference_tip_position_m": (
            result.tip_positions[result.reference_index].tolist()
        ),
        "stable_window_position_rms_m": result.position_rms,
        "stable_window_position_max_m": result.position_max,
        "position_stability_tolerance_m": (
            args.position_stability_tolerance
        ),
        "stable_window_speed_mean_m_per_s": result.speed_mean,
        "stable_window_speed_max_m_per_s": result.speed_max,
        "speed_stability_tolerance_m_per_s": (
            args.speed_stability_tolerance
        ),
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
        file.write("\n")
    return npz_path, summary_path


def main() -> None:
    args = parse_args()
    validate_args(args)
    ensure_output_available(args)
    action = load_fixed_action(args)
    print(
        "Applying fixed u from the first control step: "
        + np.array2string(action.reshape(-1), precision=6)
    )
    result = run_fixed_action(args, action)
    npz_path, summary_path = save_result(result, args)
    print(
        f"Stable for {args.stable_steps} consecutive samples after "
        f"{result.states.shape[0]} control steps."
    )
    print(
        f"position_max={result.position_max:.6f} m | "
        f"speed_max={result.speed_max:.6f} m/s"
    )
    print(f"Reference saved to {npz_path}")
    print(f"Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
