"""Run the ManiSoft demo in an interactive MuJoCo viewer."""

import argparse
import time
from pathlib import Path

import numpy as np

from manisoft.backend import ManiSoftSimBackend
from manisoft.envs import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.utils import load_yaml
from manisoft.visualize.mujoco_viewer import SoftRobotMujocoViewer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/demo.yaml"),
        help="Path to the ManiSoft environment config.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=60.0,
        help="Maximum viewer refresh rate.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Control steps to run; 0 uses the environment max_step.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError(f"fps must be positive, got {args.fps}.")
    if args.steps < 0:
        raise ValueError(f"steps cannot be negative, got {args.steps}.")

    config = load_yaml(args.config)
    config.pop("renderer", None)
    env = VisionLanguageManipulationEnvironment.from_dict(config)
    backend = env.backend
    if not isinstance(backend, ManiSoftSimBackend):
        raise TypeError(
            "demo_live.py requires backend.type=ManiSoftSimBackend."
        )

    muscle = SplineMuscle(
        robot_length=1.0,
        robot_num_elements=20,
        number_of_control_points=6,
            muscle_torque_scale=30,
    )
    viewer_period = 1.0 / args.fps
    step_idx = 0

    with SoftRobotMujocoViewer(
        backend.mujoco_model,
        backend.mujoco_data,
        backend.softrobot_radius,
    ) as viewer:
        _, robot_state = env.get_state(False)
        viewer.sync(robot_state.element_positions)

        while viewer.is_running() and env.current_step < env.max_step:
            if args.steps and step_idx >= args.steps:
                break
            frame_start = time.perf_counter()

            action = np.zeros((6, 3))
            action[:, 1] = 0.8
            torque = muscle.activate(action, robot_state.element_lengths)
            env.pick_place_step(torque, 0)

            _, robot_state = env.get_state(False)
            if not viewer.sync(robot_state.element_positions):
                break

            step_idx += 1
            remaining = viewer_period - (time.perf_counter() - frame_start)
            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()
