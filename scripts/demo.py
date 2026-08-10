from pathlib import Path

import bpy
import numpy as np

from manisoft.envs import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.visualize.utils import create_video


def main() -> None:
    config_path = Path("configs/demo.yaml")
    output_dir = Path("work_dirs/demo")
    output_dir.mkdir(parents=True, exist_ok=True)
    render_interval = 10

    env = VisionLanguageManipulationEnvironment.from_yaml(config_path)

    muscle = SplineMuscle(
        robot_length=1.0,
        robot_num_elements=20,
        number_of_control_points=6,
        muscle_torque_scale=30,
    )

    for step_idx in range(100):
        render = step_idx % render_interval == 0
        _, robot_state = env.get_state(render, output_dir, True)
        action = np.zeros((6, 3))
        action[:, 1] = 0.8
        gripper = 0
        torque = muscle.activate(
            action,
            robot_state.element_lengths,
        )
        env.pick_place_step(torque, gripper)
    create_video(output_dir / "third", output_dir / "third.mp4", fps=20)


if __name__ == "__main__":
    main()
