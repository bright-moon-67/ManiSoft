import argparse
from pathlib import Path

import bpy
import numpy as np

from manisoft.envs import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.utils.io import load_pickle
from manisoft.visualize.utils import create_video


def main(task_dir: Path, output_dir: Path, render_interval: int) -> None:
    config_path = task_dir / "environment.yaml"
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory = load_pickle(task_dir / "trajectory.pkl")
    actions = np.array(trajectory["softrobot_actions"])
    grippers = np.array(trajectory["gripper_actions"])
    env = VisionLanguageManipulationEnvironment.from_yaml(config_path)

    muscle = SplineMuscle(
        robot_length=1.0,
        robot_num_elements=20,
        number_of_control_points=6,
        muscle_torque_scale=30,
    )

    for step, (action, gripper) in enumerate(zip(actions, grippers)):
        render = step % render_interval == 0
        _, robot_state = env.get_state(render, output_dir, True)
        torque = muscle.activate(
            action,
            robot_state.element_lengths,
        )
        env.pick_place_step(torque, gripper)
    create_video(
        output_dir / "third",
        output_dir / "third.mp4",
        fps=500 // render_interval,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("work_dirs/replay")
    )
    parser.add_argument("--render-interval", type=int, default=50)
    args = parser.parse_args()
    main(args.task_dir, args.output_dir, args.render_interval)
