import argparse
from pathlib import Path

import bpy
import numpy as np
import tqdm

from manisoft.envs.vlm_env import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.policy.base import PolicyAgent
from manisoft.registry import POLICIES
from manisoft.utils import load_pickle, save_json, set_seed
from manisoft.visualize.utils import create_video


def rollout(policy: PolicyAgent, task_dir: Path, output_dir: Path):

    set_seed(42)
    idx = task_dir.name
    category_name = task_dir.parent.name
    local_work_dir = output_dir / category_name / idx
    local_work_dir.mkdir(parents=True, exist_ok=True)
    instru_rng = np.random.default_rng(int(idx) + 80)
    with open(task_dir / "instructions.txt", "r") as f:
        all_instructions = [
            line.strip() for line in f.readlines() if line.strip()
        ]
    instruction = str(instru_rng.choice(all_instructions))
    env_config = task_dir / "environment.yaml"

    env = VisionLanguageManipulationEnvironment.from_yaml(env_config)
    if (local_work_dir / "history.pkl").exists():
        print("Rollout already exists, skipping...")
        history = load_pickle(local_work_dir / "history.pkl")
        metrics = env.compute_metrics(history=history)
        save_json(metrics, local_work_dir / "metrics.json")
        return
    save_json(instruction, local_work_dir / "instruction.json")

    muscle = SplineMuscle(
        robot_length=1.0,
        robot_num_elements=20,
        number_of_control_points=6,
            muscle_torque_scale=30,
    )
    policy.prepare_model()
    env.record()
    max_steps = 1000
    for _ in tqdm.tqdm(range(max_steps), leave=False):

        image, robot_state = env.get_state(
            True, local_work_dir / "visual", True
        )
        image = image["third"]
        actions, grippers = policy.predict_actions(image, instruction)
        for action, gripper in zip(actions, grippers):
            if action.shape[0] == 60:
                torque = action.reshape(20, 3)
            else:
                action = action.reshape(6, 3)
                torque = muscle.activate(
                    action,
                    robot_state.element_lengths,
                )
            torque = list(map(tuple, torque))
            env.pick_place_step(torque, gripper)
    env.export_history(local_work_dir / "history.pkl")
    metrics = env.compute_metrics()
    save_json(metrics, local_work_dir / "metrics.json")
    create_video(
        local_work_dir / "visual" / "third",
        local_work_dir / "visual" / "third.mp4",
        fps=200
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--policy", type=str, default="DummyPolicy")
    parser.add_argument("--model-dir", type=Path, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--task-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    policy = POLICIES.build({
        "type": args.policy,
        "model_dir": args.model_dir,
        "device": args.device,
    })

    rollout(policy, args.task_dir, args.output_dir)
