import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import bpy
import numpy as np

from manisoft.data_gen.base_configs import (
    BackendConfig,
    CameraConfig,
    ObjectConfig,
    RenderConfig,
    SoftRobotConfig,
)
from manisoft.data_gen.utils import (
    get_assets_with_annotation,
    pose_matrix_to_pos_euler,
)
from manisoft.envs.vlm_env import VLMEnvironmentForExecutorControl
from manisoft.utils import (
    get_l2_dist,
    load_json,
    load_yaml,
    save_json,
    save_pickle,
    save_yaml,
)
from manisoft.visualize.utils import create_video


@dataclass
class EnvConfig:
    target_object_id: int
    max_step: int = 20000
    update_interval: int = 7


def args_parser():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--category", type=str, default="bottle")
    arg_parser.add_argument("--num", type=int, default=1)
    arg_parser.add_argument("--seed", type=int, default=42)
    arg_parser.add_argument("--output-dir", type=str)
    args = arg_parser.parse_args()
    return args


assets_dir = Path("assets/objects")
info_dir = Path("assets/objects_info")
templates_path = Path("scripts/data_generation/templates.yaml")
model_path = Path(
    "work_dirs/rl_models/model_1.zip"
)
target_object_categories = [
    "bottle", "boxdrink", "can", "candlestick", "cup", "kettle", "pencup",
    "pillbottle", "rubikscube", "sand_clock", "sauce_can", "shoe", "trophy"
]
x_range = [-0.3, 0.3]
y_range = [0.2, 0.7]
box_y_range = [0.3, 0.6]
table_size = [1.2, 0.6, 0.39]
table_position = [0, 0.5, table_size[2] / 2]
global_scale = 0.8
object_box_min_dist = 0.15
box_size = [-0.12, -0.12, 0.05]

if __name__ == "__main__":
    args = args_parser()
    assert args.category in target_object_categories
    output_dir = Path(args.output_dir) / f"{args.category}"
    rng = np.random.default_rng(args.seed)
    object_candidates = get_assets_with_annotation(args.category, info_dir)
    box_candidates = [f"plasticbox{i}" for i in range(11)]

    success_num = 0
    while success_num < args.num:
        print(f"========== {success_num} ==========")
        local_scenario_dir = output_dir / "scenarios" / f"{success_num}"
        local_trajectory_dir = output_dir / "trajectories" / f"{success_num}"
        local_scenario_dir.mkdir(parents=True, exist_ok=True)
        local_trajectory_dir.mkdir(parents=True, exist_ok=True)

        # ========== scene generate ===========
        object_configs = []
        # table
        table_config = ObjectConfig(
            asset="table",
            position=table_position,
            rotation=[0, 0, 0],
            size=table_size,
            k=0,
            nu=0,
            density=500,
        )
        object_configs.append(table_config)

        # target object
        object_asset = rng.choice(object_candidates)
        info = load_json(info_dir / f"{object_asset}.json")
        object_pos = [
            rng.uniform(x_range[0], x_range[1]),
            rng.uniform(y_range[0], y_range[1]),
            table_size[2],
        ]
        object_rot = info.get("rotation", [0, 0, 0])
        scale = [i * global_scale for i in info["scale"]]
        object_config = ObjectConfig(
            asset=str(object_asset),
            position=object_pos,
            rotation=object_rot,
            size=[-i for i in scale],
            density=info.get("density", 100),
        )
        object_configs.append(object_config)
        # box
        box_asset = str(rng.choice(box_candidates))
        box_pos = [
            rng.uniform(x_range[0], x_range[1]),
            rng.uniform(box_y_range[0], box_y_range[1]),
            table_size[2],
        ]
        while get_l2_dist(box_pos, object_pos) < object_box_min_dist:
            box_pos = [
                rng.uniform(x_range[0], x_range[1]),
                rng.uniform(box_y_range[0], box_y_range[1]),
                table_size[2],
            ]
        if box_asset == "plasticbox0":
            box_rot = [0, 0, 45]
        else:
            if args.category == "shoe":
                angle = 90
            else:
                angle = float(rng.choice([0, 90]))
            box_rot = [0, 0, angle]
        box_config = ObjectConfig(
            asset=box_asset,
            position=box_pos,
            rotation=box_rot,
            size=box_size,
            density=500
        )
        object_configs.append(box_config)

        backend_config = BackendConfig()
        env_config = EnvConfig(target_object_id=1)
        cameras = [CameraConfig()]
        render_config = RenderConfig(cameras=cameras)
        softrobot_config = SoftRobotConfig()

        config: dict = {
            "backend": asdict(backend_config),
            "environment": asdict(env_config),
            "renderer": asdict(render_config),
            "softrobot": asdict(softrobot_config),
            "objects": [asdict(i) for i in object_configs],
        }
        save_yaml(config, local_scenario_dir / "config.yaml")

        # ============= trajectory generate ========== #
        config = load_yaml(local_scenario_dir / "config.yaml")
        config["environment"]["model_path"] = model_path
        env = VLMEnvironmentForExecutorControl.from_dict(config)

        # grasp pose planning
        ## annotations
        info = load_json(info_dir / f"{object_asset}.json")
        contact_pose = np.array(info["contact_points_pose"][0])
        contact_delta_pos, contact_delta_rot = pose_matrix_to_pos_euler(
            contact_pose, degree=True
        )
        pre_grasp_delta_pos = np.array([0, -0.2, 0.0])
        pre_place_delta_pos = np.array([0, 0, 0.05])
        place_delta_pos = np.array([0, 0, 0.05])

        ## poses pre-defination
        grasp_pos = np.array(object_pos) + contact_delta_pos
        grasp_rot = contact_delta_rot
        pre_grasp_pos = grasp_pos + pre_grasp_delta_pos
        if pre_grasp_pos[1] < 0.01:
            pre_grasp_pos[1] = 0.01
        place_pos = np.array(box_pos) + contact_delta_pos + place_delta_pos
        pre_place_pos = place_pos + pre_place_delta_pos

        ## rules & plan & execute
        result = env.move_to(pre_grasp_pos, grasp_rot)
        print("move to pre_grasp:", result)
        result = env.move_to(grasp_pos, grasp_rot)
        print("move to grasp:", result)
        env.pick()
        result = env.keep_still(150, grasp_pos, grasp_rot)
        print("pick:", result)
        relax_start_step = env.current_step
        result = env.relax(200)
        relax_end_step = env.current_step
        relax_indices = [
            relax_start_step // env.update_interval,
            relax_end_step // env.update_interval
        ]
        print("relax:", result)
        result = env.move_to(pre_place_pos, grasp_rot, 2500)
        print("move to pre_place:", result)
        result = env.move_to(place_pos, grasp_rot, 2500)
        print("move to place:", result)
        env.place()
        result = env.keep_still(100, place_pos, grasp_rot)
        print("place:", result)

        box_final_pos = env.object_positions[2]
        object_final_pos = env.object_positions[1]
        is_crack = get_l2_dist(box_final_pos[:2], box_pos[:2]) > 1e-4
        is_inside = get_l2_dist(object_final_pos[:2], box_final_pos[:2]) < 0.05
        finish = not is_crack and is_inside

        if not finish:
            print("Failed, discard")
            continue

        # ========== save trajectory ===========
        historys = env.historys
        state_i = lambda i: [j[i] for j in historys["states"]]
        trajectory = {
            "torques": historys["torques"],
            "relax_indices": relax_indices,
            "softrobot_actions": historys["softrobot_actions"],
            "gripper_actions": historys["gripper_actions"],
            "softrobot_positions": state_i(1),
            "softrobot_directions": state_i(2),
            "softrobot_velocities": state_i(3),
            "softrobot_angular_velocities": state_i(4),
            "softrobot_lengths": state_i(5),
            "gripper_positions": state_i(6),
            "gripper_rotations": state_i(7),
            "object_positions": state_i(8),  # only for domain randomization
        }
        save_pickle(trajectory, local_trajectory_dir / "trajectory.pkl")

        # ========== language ========= #
        templates = load_yaml(templates_path)["COLL"]
        instructions = [
            t.replace("<object>", args.category) for t in templates
        ]
        annotation = {"instructions": instructions}
        save_json(annotation, local_scenario_dir / "annotation.json")

        # ========== render =========== #
        visual_dir = local_trajectory_dir / "visual"
        visual_dir.mkdir(parents=True, exist_ok=True)
        # env.render(visual_dir, 1)
        # create_video(
        #     visual_dir / "third",
        #     visual_dir / "third.mp4",
        #     fps=60,
        # )
        success_num += 1
