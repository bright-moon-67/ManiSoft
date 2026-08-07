"""Collect free-motion transitions for Koopman dynamics training."""

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from manisoft.backend.base import SoftRobotState
from manisoft.envs import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.utils import Rotation, load_yaml


AMPLITUDE_LEVELS = np.array([0.15, 0.30, 0.50, 0.70])
AMPLITUDE_PROBABILITIES = np.array([0.15, 0.30, 0.35, 0.20])
MODE_WEIGHTS = np.array([1.0, 0.8, 0.6, 0.35, 0.2, 0.12])
AXIS_WEIGHTS = np.array([1.0, 1.0, 0.65])


def compact_state(
    state: SoftRobotState,
    previous_quaternion: np.ndarray | None = None,
) -> np.ndarray:
    """Build the 41-D compact ManiSoft soft-robot observation."""
    positions = np.asarray(state.element_positions, dtype=np.float32)
    velocities = np.asarray(state.element_velocities, dtype=np.float32)
    directors = np.asarray(state.element_directors, dtype=np.float64)

    if positions.shape != (21, 3):
        raise ValueError(
            "41-D compact state requires 20 elements/21 position nodes; "
            f"got positions with shape {positions.shape}"
        )
    if velocities.shape != positions.shape:
        raise ValueError(
            "soft-robot velocities must match position shape; "
            f"got {velocities.shape} and {positions.shape}"
        )
    if directors.shape != (20, 3, 3):
        raise ValueError(
            "41-D compact state requires directors with shape (20, 3, 3); "
            f"got {directors.shape}"
        )

    # Match the existing ManiSoft SAC/AC-MPC convention: sample nodes
    # 0, 2, ..., 20, then flatten coordinate-major (all x, all y, all z).
    compact_positions = positions[::2].transpose(1, 0).reshape(-1)

    tip_velocity = velocities[-1]
    tip_speed = float(np.linalg.norm(tip_velocity))
    if tip_speed > 1e-8:
        tip_velocity_direction = tip_velocity / tip_speed
    else:
        tip_velocity_direction = np.zeros(3, dtype=np.float32)

    tip_quaternion = np.asarray(
        Rotation.from_directions(directors[-1]).to_wxyz(),
        dtype=np.float32,
    )
    if (
        previous_quaternion is not None
        and np.dot(previous_quaternion, tip_quaternion) < 0
    ):
        tip_quaternion *= -1

    observation = np.concatenate((
        compact_positions,
        np.array([tip_speed], dtype=np.float32),
        tip_velocity_direction.astype(np.float32, copy=False),
        tip_quaternion,
    )).astype(np.float32, copy=False)
    if observation.shape != (41,):
        raise ValueError(
            f"compact soft-robot state must have shape (41,), got "
            f"{observation.shape}"
        )
    if not np.isfinite(observation).all():
        raise ValueError("compact soft-robot state contains NaN or Inf")
    return observation


def state_layout() -> dict:
    """Describe the slices stored in the 41-D compact observation."""
    return {
        "compact_positions": {
            "slice": [0, 33],
            "shape": [3, 11],
            "description": (
                "nodes 0,2,...,20 flattened coordinate-major"
            ),
        },
        "tip_speed": {"slice": [33, 34], "shape": [1]},
        "tip_velocity_direction": {
            "slice": [34, 37],
            "shape": [3],
        },
        "tip_quaternion_wxyz": {
            "slice": [37, 41],
            "shape": [4],
        },
    }


def has_ground_clearance(
    state: SoftRobotState,
    min_tip_height: float,
) -> bool:
    """Return whether the robot remains in the above-ground workspace."""
    positions = np.asarray(state.element_positions, dtype=np.float64)
    if np.min(positions[1:, 2]) < 0.0:
        return False
    if positions[-1, 2] < min_tip_height:
        return False
    return True


def minimum_jerk(alpha: np.ndarray) -> np.ndarray:
    """Quintic interpolation with zero endpoint velocity and acceleration."""
    return 10 * alpha**3 - 15 * alpha**4 + 6 * alpha**5


def spatial_basis(num_control_points: int = 6) -> np.ndarray:
    """Return an orthonormal discrete-sine basis over internal points."""
    point = np.arange(1, num_control_points + 1)[:, None]
    mode = np.arange(1, num_control_points + 1)[None, :]
    return np.sqrt(2.0 / (num_control_points + 1)) * np.sin(
        np.pi * point * mode / (num_control_points + 1)
    )


def smooth_random_coefficients(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
) -> np.ndarray:
    """Generate smooth random waypoints in six spatial modes."""
    coefficients = np.zeros((num_steps, 6, 3), dtype=np.float64)
    targets = [np.zeros((6, 3), dtype=np.float64)]
    knots = [0]

    while knots[-1] < num_steps - 1:
        duration = rng.uniform(0.75, 2.5)
        next_knot = min(
            num_steps - 1,
            knots[-1] + max(2, round(duration / control_dt)),
        )
        knots.append(next_knot)
        if next_knot == num_steps - 1:
            targets.append(np.zeros((6, 3), dtype=np.float64))
        else:
            target = rng.uniform(-1.0, 1.0, size=(6, 3))
            target *= MODE_WEIGHTS[:, None]
            target *= AXIS_WEIGHTS[None, :]
            targets.append(target)

    for segment in range(len(knots) - 1):
        start = knots[segment]
        stop = knots[segment + 1]
        alpha = np.linspace(0.0, 1.0, stop - start + 1)
        blend = minimum_jerk(alpha)[:, None, None]
        coefficients[start:stop + 1] = (
            (1.0 - blend) * targets[segment]
            + blend * targets[segment + 1]
        )
    return coefficients


def multisine_coefficients(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
) -> np.ndarray:
    """Generate low-bandwidth persistent excitation in every input mode."""
    time = np.arange(num_steps, dtype=np.float64) * control_dt
    duration = max(control_dt, num_steps * control_dt)
    envelope = np.sin(np.pi * time / duration)**2
    coefficients = np.zeros((num_steps, 6, 3), dtype=np.float64)

    for mode in range(6):
        frequency_high = 0.8 if mode < 3 else 1.5
        for axis in range(3):
            frequencies = rng.uniform(0.1, frequency_high, size=2)
            phases = rng.uniform(0.0, 2.0 * np.pi, size=2)
            weights = rng.uniform(0.5, 1.0, size=2)
            wave = sum(
                weight * np.sin(2.0 * np.pi * frequency * time + phase)
                for frequency, phase, weight in zip(
                    frequencies, phases, weights
                )
            )
            wave /= np.sum(weights)
            coefficients[:, mode, axis] = (
                envelope
                * MODE_WEIGHTS[mode]
                * AXIS_WEIGHTS[axis]
                * wave
            )
    return coefficients


def generate_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
    peak_amplitude: float,
) -> np.ndarray:
    """Generate smooth, spatially coherent and full-rank 18-D actions."""
    waypoint = smooth_random_coefficients(rng, num_steps, control_dt)
    multisine = multisine_coefficients(rng, num_steps, control_dt)
    coefficients = 0.8 * waypoint + 0.2 * multisine
    actions = np.einsum(
        "im,tma->tia", spatial_basis(), coefficients
    )

    raw_peak = np.max(np.abs(actions))
    if raw_peak <= 0:
        raise ValueError("generated action trajectory is identically zero")
    actions *= peak_amplitude / raw_peak
    actions = np.clip(actions, -peak_amplitude, peak_amplitude)
    actions[0] = 0.0
    actions[-1] = 0.0
    return actions.astype(np.float32)


def create_environment(config_path: Path):
    """Create a non-rendering environment from the collection config."""
    configs = load_yaml(config_path)
    configs["renderer"] = None
    env = VisionLanguageManipulationEnvironment.from_dict(configs)
    return env, configs


def write_metadata(path: Path, metadata: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)


def update_live_viewer(
    viewer,
    state: SoftRobotState,
    frame_start: float,
    control_dt: float,
    refresh: bool,
) -> None:
    """Refresh the VNC viewer and keep live collection near real time."""
    if refresh and not viewer.sync(state.element_positions):
        raise RuntimeError("live viewer was closed")
    remaining = control_dt - (time.perf_counter() - frame_start)
    if remaining > 0:
        time.sleep(remaining)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect 50 Hz free-motion Koopman transitions."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/demo.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work_dirs/koopman_free_motion"),
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--muscle-torque-scale", type=float, default=75.0)
    parser.add_argument("--min-tip-height", type=float, default=0.15)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Show a live MuJoCo window and collect near real time.",
    )
    parser.add_argument(
        "--viewer-fps",
        type=float,
        default=50.0,
        help="Maximum live-view refresh rate; control remains at 50 Hz.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if (
        args.episode_seconds <= 0
        or args.settle_seconds < 0
        or args.control_hz <= 0
        or args.viewer_fps <= 0
    ):
        raise ValueError(
            "episode-seconds/control-hz/viewer-fps must be positive and "
            "settle-seconds must be non-negative"
        )

    existing_episodes = list(args.output_dir.glob("episode_*.npz"))
    if existing_episodes:
        raise FileExistsError(
            f"{args.output_dir} already contains collected episodes; "
            "choose a new output directory"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    num_steps = round(args.episode_seconds * args.control_hz)
    if num_steps < 2:
        raise ValueError("each episode must contain at least two transitions")
    control_dt = 1.0 / args.control_hz
    viewer_interval = max(1, round(args.control_hz / args.viewer_fps))
    metadata = None
    episode_amplitudes = []
    saved_episode_count = 0

    for episode_id in range(args.episodes):
        env, configs = create_environment(args.config)
        physics_dt = float(configs["backend"]["dt"])
        actual_control_dt = physics_dt * env.update_interval
        if not np.isclose(actual_control_dt, control_dt, rtol=0, atol=1e-12):
            expected_interval = round(control_dt / physics_dt)
            raise ValueError(
                f"config gives control period {actual_control_dt:.8f} s, "
                f"but {args.control_hz:g} Hz requires {control_dt:.8f} s; "
                f"set environment.update_interval to {expected_interval}"
            )

        env.place()
        _, initial_soft_state = env.get_state(has_image=False)
        if not has_ground_clearance(
            initial_soft_state, args.min_tip_height
        ):
            del env
            gc.collect()
            continue
        layout = state_layout()

        viewer = None
        if args.live:
            from manisoft.backend import ManiSoftSimBackend
            from manisoft.visualize.mujoco_viewer import (
                SoftRobotMujocoViewer,
            )

            backend = env.backend
            if not isinstance(backend, ManiSoftSimBackend):
                raise TypeError(
                    "--live requires backend.type=ManiSoftSimBackend"
                )
            viewer = SoftRobotMujocoViewer(
                backend.mujoco_model,
                backend.mujoco_data,
                backend.softrobot_radius,
            ).launch()
            viewer.sync(initial_soft_state.element_positions)

        muscle = SplineMuscle(
            robot_length=float(configs["softrobot"]["length"]),
            robot_num_elements=int(configs["softrobot"]["num_elements"]),
            number_of_control_points=6,
            muscle_torque_scale=args.muscle_torque_scale,
        )
        muscle.set_activation(np.zeros((6, 3), dtype=np.float64))

        def current_torque(element_lengths) -> np.ndarray:
            return muscle.evaluate(element_lengths)

        settle_steps = round(args.settle_seconds * args.control_hz)
        episode_valid = True
        for settle_index in range(settle_steps):
            frame_start = time.perf_counter()
            env.step_with_torque_callback(current_torque)
            if viewer is not None:
                _, live_state = env.get_state(has_image=False)
                if not has_ground_clearance(
                    live_state, args.min_tip_height
                ):
                    episode_valid = False
                    break
                update_live_viewer(
                    viewer,
                    live_state,
                    frame_start,
                    control_dt,
                    settle_index % viewer_interval == 0,
                )

        _, initial_soft_state = env.get_state(has_image=False)
        episode_valid = episode_valid and has_ground_clearance(
            initial_soft_state, args.min_tip_height
        )
        if not episode_valid:
            if viewer is not None:
                viewer.close()
            del muscle, env
            gc.collect()
            continue
        initial_state = compact_state(initial_soft_state)

        if metadata is None:
            metadata = {
                "schema_version": 2,
                "transition_fields": [
                    "state", "action", "next_state"
                ],
                "state_dim": int(initial_state.size),
                "state_layout": layout,
                "state_description": (
                    "41-D ManiSoft compact soft-robot observation: "
                    "33 sampled-node positions, tip speed, 3-D tip velocity "
                    "direction, and wxyz tip quaternion"
                ),
                "action_shape": [6, 3],
                "action_dim": 18,
                "physics_dt": physics_dt,
                "physics_hz": 1.0 / physics_dt,
                "control_dt": control_dt,
                "control_hz": args.control_hz,
                "physics_substeps_per_control": env.update_interval,
                "episode_seconds": args.episode_seconds,
                "settle_seconds": args.settle_seconds,
                "steps_per_episode": num_steps,
                "requested_episodes": args.episodes,
                "completed_episodes": 0,
                "seed": args.seed,
                "min_tip_height": args.min_tip_height,
                "live_view": args.live,
                "viewer_fps": args.viewer_fps if args.live else None,
                "amplitude_levels": AMPLITUDE_LEVELS.tolist(),
                "episode_peak_amplitudes": episode_amplitudes,
                "action_description": (
                    "minimum-jerk random waypoints plus multisine signals "
                    "in a six-mode discrete-sine spatial basis"
                ),
            }
            write_metadata(args.output_dir / "metadata.json", metadata)
        elif initial_state.size != metadata["state_dim"]:
            raise ValueError("state dimension changed between episodes")

        peak_amplitude = float(
            rng.choice(AMPLITUDE_LEVELS, p=AMPLITUDE_PROBABILITIES)
        )
        actions = generate_actions(
            rng, num_steps, control_dt, peak_amplitude
        )
        states = np.empty(
            (num_steps, initial_state.size), dtype=np.float32
        )
        next_states = np.empty_like(states)
        current_state = initial_state

        for step_index, flat_action in enumerate(actions):
            frame_start = time.perf_counter()
            action = flat_action.reshape(6, 3)
            muscle.set_activation(action)
            states[step_index] = current_state
            env.step_with_torque_callback(current_torque)
            _, soft_state = env.get_state(has_image=False)
            if not has_ground_clearance(
                soft_state, args.min_tip_height
            ):
                episode_valid = False
                break
            current_state = compact_state(
                soft_state,
                previous_quaternion=current_state[-4:],
            )
            next_states[step_index] = current_state
            if viewer is not None:
                update_live_viewer(
                    viewer,
                    soft_state,
                    frame_start,
                    control_dt,
                    step_index % viewer_interval == 0,
                )

        if not episode_valid:
            if viewer is not None:
                viewer.close()
            del muscle, env
            gc.collect()
            continue

        if not np.isfinite(states).all() or not np.isfinite(next_states).all():
            raise ValueError(f"episode {episode_id} contains NaN or Inf")

        episode_path = (
            args.output_dir / f"episode_{saved_episode_count:04d}.npz"
        )
        np.savez_compressed(
            episode_path,
            state=states,
            action=actions.reshape(num_steps, 18),
            next_state=next_states,
        )

        episode_amplitudes.append(peak_amplitude)
        saved_episode_count += 1
        metadata["completed_episodes"] = saved_episode_count
        write_metadata(args.output_dir / "metadata.json", metadata)
        print(
            f"[{episode_id + 1}/{args.episodes}] {episode_path} | "
            f"transitions={num_steps} | peak={peak_amplitude:.2f}"
        )

        if viewer is not None:
            viewer.close()
        del muscle, env
        gc.collect()

    print(
        f"Done: {saved_episode_count * num_steps} transitions in "
        f"{saved_episode_count} episodes saved to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
