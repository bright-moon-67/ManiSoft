"""Collect free-motion transitions for Koopman dynamics training."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from manisoft.backend.base import SoftRobotState
from manisoft.envs import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.utils import (
    KOOPMAN_PHYSICAL_STATE_DIM,
    KOOPMAN_SECTION_ELEMENT_INDICES,
    KOOPMAN_SECTION_NODE_INDICES,
    KOOPMAN_TIP_POSITION_SLICE,
    koopman_section_state,
    load_yaml,
)


# Cover the complete action range that the downstream MPC can actually apply.
# Keeping collection and control at |u| <= 0.30 avoids training on unreachable
# configurations while balancing the interior and boundary of that range.
AMPLITUDE_LEVELS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
AMPLITUDE_PROBABILITIES = np.array([0.15, 0.15, 0.20, 0.20, 0.15, 0.15])
MODE_WEIGHTS = np.array([1.0, 0.8, 0.6, 0.35, 0.2, 0.12])
AXIS_WEIGHTS = np.array([1.0, 1.0, 0.65])


def compact_state(
    state: SoftRobotState,
) -> np.ndarray:
    """Build the 45-D three-section ManiSoft Koopman observation."""
    return koopman_section_state(state)


def state_layout() -> dict:
    """Describe the slices stored in the 45-D three-section observation."""
    layout = {}
    point_numbers = (4, 8, 11)
    for section_index, (point_number, node_index, element_index) in enumerate(
        zip(
            point_numbers,
            KOOPMAN_SECTION_NODE_INDICES,
            KOOPMAN_SECTION_ELEMENT_INDICES,
        )
    ):
        start = 15 * section_index
        layout[f"section_{point_number}"] = {
            "slice": [start, start + 15],
            "node_index": node_index,
            "element_index": element_index,
            "position": [start, start + 3],
            "rotation_6d": [start + 3, start + 9],
            "linear_velocity": [start + 9, start + 12],
            "angular_velocity": [start + 12, start + 15],
        }
    return layout


def has_ground_clearance(
    state: SoftRobotState,
    min_tip_height: float,
    check_tip_height: bool = True,
) -> bool:
    """Return whether the robot remains in the above-ground workspace.

    With ``check_tip_height=False`` only genuine ground penetration
    (any node below z=0) aborts; a low but above-ground tip no longer
    terminates/skips the episode.
    """
    positions = np.asarray(state.element_positions, dtype=np.float64)
    if np.min(positions[1:, 2]) < 0.0:
        return False
    if check_tip_height and positions[-1, 2] < min_tip_height:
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
    knot_range: tuple[float, float] = (0.75, 2.5),
) -> np.ndarray:
    """Generate smooth random waypoints in six spatial modes."""
    coefficients = np.zeros((num_steps, 6, 3), dtype=np.float64)
    targets = [np.zeros((6, 3), dtype=np.float64)]
    knots = [0]

    while knots[-1] < num_steps - 1:
        duration = rng.uniform(*knot_range)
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
    freq_low: float = 0.1,
    freq_high: tuple[float, float] = (0.8, 1.5),
) -> np.ndarray:
    """Generate low-bandwidth persistent excitation in every input mode."""
    time = np.arange(num_steps, dtype=np.float64) * control_dt
    duration = max(control_dt, num_steps * control_dt)
    envelope = np.sin(np.pi * time / duration)**2
    coefficients = np.zeros((num_steps, 6, 3), dtype=np.float64)

    for mode in range(6):
        frequency_high = freq_high[0] if mode < 3 else freq_high[1]
        for axis in range(3):
            frequencies = rng.uniform(freq_low, frequency_high, size=2)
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


def random_spatial_action(
    rng: np.random.Generator,
    peak_amplitude: float,
) -> np.ndarray:
    """Sample one smooth full-rank action anchor with a prescribed peak."""

    coefficients = rng.normal(size=(6, 3))
    coefficients *= MODE_WEIGHTS[:, None]
    coefficients *= AXIS_WEIGHTS[None, :]
    action = spatial_basis() @ coefficients
    raw_peak = float(np.max(np.abs(action)))
    if raw_peak <= 0:
        raise RuntimeError("sampled an identically zero action anchor")
    action *= peak_amplitude / raw_peak
    return np.clip(action, -0.30, 0.30)


def coverage_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
) -> np.ndarray:
    """Generate non-repeating transfer/dwell/local-excitation macro segments.

    Each episode visits several independently sampled non-zero action anchors.
    Minimum-jerk transfers cover large motions, constant dwells provide true
    near-equilibrium data, and low-bandwidth local multisines identify the
    dynamics MPC uses near those equilibria.  Durations and frequencies are
    randomized continuously, so an episode cannot lock into one repeated
    periodic behavior.
    """

    actions = np.zeros((num_steps, 6, 3), dtype=np.float64)
    current = np.zeros((6, 3), dtype=np.float64)
    cursor = 0

    def segment_stop(duration_range: tuple[float, float]) -> int:
        duration = rng.uniform(*duration_range)
        return min(
            num_steps - 1,
            cursor + max(2, round(duration / control_dt)),
        )

    while cursor < num_steps - 1:
        # Periodic returns to zero sample recovery and the unactuated
        # equilibrium; all other anchors span the MPC's complete action box.
        if rng.random() < 0.12:
            target = np.zeros((6, 3), dtype=np.float64)
        else:
            peak = float(
                rng.choice(AMPLITUDE_LEVELS, p=AMPLITUDE_PROBABILITIES)
            )
            target = random_spatial_action(rng, peak)

        stop = segment_stop((6.0, 20.0))
        alpha = np.linspace(0.0, 1.0, stop - cursor + 1)
        blend = minimum_jerk(alpha)[:, None, None]
        actions[cursor:stop + 1] = (
            (1.0 - blend) * current + blend * target
        )
        cursor = stop
        current = target
        if cursor >= num_steps - 1:
            break

        stop = segment_stop((3.0, 8.0))
        actions[cursor:stop + 1] = current
        cursor = stop
        if cursor >= num_steps - 1:
            break

        stop = segment_stop((10.0, 30.0))
        local_steps = stop - cursor + 1
        coefficients = multisine_coefficients(
            rng,
            local_steps,
            control_dt,
            freq_low=0.08,
            freq_high=(0.8, 1.5),
        )
        perturbation = np.einsum(
            "im,tma->tia", spatial_basis(), coefficients
        )
        perturbation_peak = float(np.max(np.abs(perturbation)))
        if perturbation_peak > 0:
            local_peak = float(rng.uniform(0.005, 0.030))
            perturbation *= local_peak / perturbation_peak
        perturbation[0] = 0.0
        perturbation[-1] = 0.0
        actions[cursor:stop + 1] = np.clip(
            current + perturbation,
            -0.30,
            0.30,
        )
        cursor = stop
        if cursor >= num_steps - 1:
            break

        stop = segment_stop((3.0, 8.0))
        actions[cursor:stop + 1] = current
        cursor = stop

    actions[0] = 0.0
    return actions.astype(np.float32)


def generate_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
    peak_amplitude: float,
    excitation: str = "balanced",
) -> np.ndarray:
    """Generate smooth, spatially coherent and full-rank 18-D actions.

    ``excitation`` selects the input bandwidth (all frequencies are 2x the
    original reference so the excitation is doubled overall):
    - "coverage": randomized transfer/dwell/local-excitation macro segments.
    - "balanced": waypoints (0.375-1.25 s) + multisine (0.2-3.0 Hz).
    - "fast": waypoints (0.1-0.3 s) + multisine (2-10 Hz).
    - "reference": 2x the physical LuMo pressure collector in
      reference/collect_koopman_pressure_data.py (cycles of 2.5-10 s,
      equivalent to ~0.1-0.4 Hz); waypoints spaced 1.5-5 s.
    """
    if excitation == "coverage":
        return coverage_actions(rng, num_steps, control_dt)
    if excitation == "fast":
        knot_range = (0.1, 0.3)
        freq_low, freq_high = 2.0, (6.0, 10.0)
    elif excitation == "reference":
        knot_range = (1.5, 5.0)
        freq_low, freq_high = 0.1, (0.2, 0.4)
    elif excitation == "control":
        # Wide-spatial-coverage excitation: pure minimum-jerk waypoints spaced
        # 12-20 s make the tip crawl out to 0-1000 mm at < 0.2 m/s (jerk peak
        # speed ~1.875x the average; 1.2 m over 12 s -> ~0.19 m/s).  No
        # multisine: even a 10% multisine at 0.04 Hz would push the 1 m-range
        # tip to ~0.23 m/s.  Waypoints start/end at rest, so every segment is
        # speed-bounded by construction.
        knot_range = (12.0, 20.0)
        freq_low, freq_high = 0.01, (0.02, 0.04)
    else:
        knot_range = (0.375, 1.25)
        freq_low, freq_high = 0.2, (1.6, 3.0)
    waypoint = smooth_random_coefficients(
        rng, num_steps, control_dt, knot_range
    )
    multisine = multisine_coefficients(
        rng, num_steps, control_dt, freq_low, freq_high
    )
    multisine_weight = 0.0 if excitation == "control" else 0.2
    coefficients = (
        (1.0 - multisine_weight) * waypoint
        + multisine_weight * multisine
    )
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
        default=Path("configs/demo_elastica_fast.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work_dirs/koopman_free_motion"),
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=180.0,
        help=(
            "Episode length in seconds. The 180 s default contains several "
            "random transfer/dwell/local-excitation macro segments."
        ),
    )
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--muscle-torque-scale", type=float, default=30.0)
    parser.add_argument("--min-tip-height", type=float, default=0.15)
    parser.add_argument(
        "--max-tip-speed",
        type=float,
        default=0.5,
        help=(
            "Skip any episode where the tip speed exceeds this many m/s. "
            "Keeps the collected data inside the low-speed MPC working region "
            "(default 0.5 m/s)."
        ),
    )
    parser.add_argument(
        "--no-tip-height-check",
        action="store_true",
        help=(
            "Keep collecting even when the tip drops below min-tip-height; "
            "only ground penetration (any node z < 0) aborts the episode."
        ),
    )
    parser.add_argument(
        "--excitation",
        type=str,
        choices=["coverage", "balanced", "fast", "reference", "control"],
        default="coverage",
        help=(
            "Input profile: 'coverage' (random 6-20 s transfers, 3-8 s "
            "dwells and 10-30 s local excitation; recommended), 'balanced' "
            "(slow waypoints + 0.1-1.5 Hz multisine), 'fast' "
            "(fast waypoints + 1-5 Hz multisine), 'reference' "
            "(5-20 s cycles matching the physical pressure collector), or "
            "'control' (very slow waypoints + near-DC multisine matched to "
            "the closed-loop MPC operating region)."
        ),
    )
    parser.add_argument(
        "--max-tip-displacement",
        type=float,
        default=1.0,
        help=(
            "Abort an episode if the tip ever leaves this many metres from "
            "the settled equilibrium (default 1.0 m -> covers 0-1000 mm "
            "spatial exploration)."
        ),
    )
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
    check_tip_height = not args.no_tip_height_check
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
            from manisoft.backend import ElasticaBackend, ManiSoftSimBackend
            from manisoft.visualize.mujoco_viewer import (
                SoftRobotMujocoViewer,
                create_display_model,
            )

            backend = env.backend
            if isinstance(backend, ManiSoftSimBackend):
                viewer = SoftRobotMujocoViewer(
                    backend.mujoco_model,
                    backend.mujoco_data,
                    backend.softrobot_radius,
                ).launch()
            elif isinstance(backend, ElasticaBackend):
                # Decoupled pure-Elastica backend: open a read-only MuJoCo
                # window that only displays the soft-rod capsules.
                model, data = create_display_model()
                viewer = SoftRobotMujocoViewer(
                    model,
                    data,
                    backend.softrobot_radius,
                ).launch()
            else:
                raise TypeError(
                    "--live requires backend.type=ManiSoftSimBackend or "
                    "ElasticaBackend"
                )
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
                    live_state,
                    args.min_tip_height,
                    check_tip_height=check_tip_height,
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
            initial_soft_state,
            args.min_tip_height,
            check_tip_height=check_tip_height,
        )
        if not episode_valid:
            if viewer is not None:
                viewer.close()
            del muscle, env
            gc.collect()
            continue
        initial_state = compact_state(initial_soft_state)
        if initial_state.shape != (KOOPMAN_PHYSICAL_STATE_DIM,):
            raise RuntimeError(
                f"collector expected a {KOOPMAN_PHYSICAL_STATE_DIM}-D state, "
                f"got {initial_state.shape}"
            )
        initial_tip = initial_state[KOOPMAN_TIP_POSITION_SLICE].astype(
            np.float64
        )

        if metadata is None:
            metadata = {
                "schema_version": 3,
                "scenario_path": str(args.config.resolve()),
                "scenario_sha256": hashlib.sha256(
                    args.config.read_bytes()
                ).hexdigest(),
                "backend_type": configs["backend"]["type"],
                "softrobot_parameters": {
                    key: configs["softrobot"][key]
                    for key in (
                        "length",
                        "num_elements",
                        "radius",
                        "density",
                        "youngs_modulus",
                        "poisson_ratio",
                        "damping_constant",
                    )
                },
                "transition_fields": [
                    "state", "action", "next_state"
                ],
                "state_dim": int(initial_state.size),
                "state_layout": layout,
                "state_description": (
                    "45-D ManiSoft three-section observation: sections at "
                    "legacy points 4, 8 and 11; each stores position(3), "
                    "rotation-6D(6), linear velocity(3), and angular "
                    "velocity(3)"
                ),
                "action_shape": [6, 3],
                "action_dim": 18,
                "absolute_action_limit": 0.30,
                "muscle_torque_scale": args.muscle_torque_scale,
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
                "max_tip_speed": args.max_tip_speed,
                "no_tip_height_check": args.no_tip_height_check,
                "max_tip_displacement": args.max_tip_displacement,
                "live_view": args.live,
                "viewer_fps": args.viewer_fps if args.live else None,
                "amplitude_levels": AMPLITUDE_LEVELS.tolist(),
                "episode_peak_amplitudes": episode_amplitudes,
                "excitation": args.excitation,
                "action_description": (
                    "coverage profile uses randomized minimum-jerk transfers, "
                    "constant-action dwells, and local multisines in a "
                    "six-mode discrete-sine spatial basis; all actions obey "
                    "the downstream MPC limit |u|<=0.30"
                ),
            }
            write_metadata(args.output_dir / "metadata.json", metadata)
        elif initial_state.size != metadata["state_dim"]:
            raise ValueError("state dimension changed between episodes")

        peak_amplitude = float(
            rng.choice(AMPLITUDE_LEVELS, p=AMPLITUDE_PROBABILITIES)
        )
        actions = generate_actions(
            rng, num_steps, control_dt, peak_amplitude, args.excitation
        )
        episode_peak_amplitude = float(np.max(np.abs(actions)))
        if episode_peak_amplitude > 0.300001:
            raise RuntimeError(
                "generated action exceeds downstream MPC limit 0.30: "
                f"{episode_peak_amplitude}"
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
                soft_state,
                args.min_tip_height,
                check_tip_height=check_tip_height,
            ):
                episode_valid = False
                break
            tip_speed = float(
                np.linalg.norm(
                    np.asarray(
                        soft_state.element_velocities[-1], dtype=np.float64
                    )
                )
            )
            if tip_speed > args.max_tip_speed:
                episode_valid = False
                break
            current_state = compact_state(soft_state)
            next_states[step_index] = current_state
            if (
                np.linalg.norm(
                    current_state[KOOPMAN_TIP_POSITION_SLICE] - initial_tip
                )
                > args.max_tip_displacement
            ):
                episode_valid = False
                break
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

        episode_amplitudes.append(episode_peak_amplitude)
        saved_episode_count += 1
        metadata["completed_episodes"] = saved_episode_count
        write_metadata(args.output_dir / "metadata.json", metadata)
        print(
            f"[{episode_id + 1}/{args.episodes}] {episode_path} | "
            f"transitions={num_steps} | peak={episode_peak_amplitude:.2f}"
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
