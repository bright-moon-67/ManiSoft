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
    Rotation,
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
    target_position: list[float]
    target_orientation: list[float]
    max_step: int = 20000
    update_interval: int = 7


def args_parser():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--category", type=str, default="bottle")
    arg_parser.add_argument("--num", type=int, default=10)
    arg_parser.add_argument("--seed", type=int, default=42)
    arg_parser.add_argument("--output-dir", type=str)
    args = arg_parser.parse_args()
    return args


assets_dir = Path("assets/objects")
info_dir = Path("assets/objects_info")
templates_path = Path("scripts/data_generation/templates.yaml")
model_path1 = Path(
    "work_dirs/rl_models/model_1.zip"
)
model_path2 = Path(
    "work_dirs/rl_models/model_2.zip"
)
target_object_categories = ["bottle", "candlestick", "shoe"]
x_range = [-0.3, 0.3]
y_range = [0.3, 0.7]
target_x_range = [-0.5, 0.5]
target_y_range = [0.3, 0.6]
table_size = [1.2, 0.6, 0.39]
table_position = [0, 0.5, table_size[2] / 2]
num_obstacles = 0
global_scale = 0.8

if __name__ == "__main__":
    args = args_parser()
    assert args.category in target_object_categories
    output_dir = Path(args.output_dir) / f"{args.category}"
    rng = np.random.default_rng(args.seed)
    object_candidates = get_assets_with_annotation(args.category, info_dir)
    if args.category == "candlestick":
        object_candidates = ["candlestick1", "candlestick2"]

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
        extents = info["extents"]
        scale = [i * global_scale for i in info["scale"]]
        if args.category == "bottle":
            scale = [i * 0.8 for i in scale]
            object_pos[2] += extents[2] * scale[2] / 2
            object_rot = [-90, 0, 0]
        target_object_config = ObjectConfig(
            asset=str(object_asset),
            position=object_pos,
            rotation=object_rot,
            size=[-i for i in scale],
            density=10,
        )
        object_configs.append(target_object_config)
        # target area
        target_pos = [
            rng.uniform(target_x_range[0], target_x_range[1]),
            rng.uniform(target_y_range[0], target_y_range[1]),
            table_size[2] + 0.005,
        ]
        while get_l2_dist(target_pos, object_pos) < 0.1:
            target_pos = [
                rng.uniform(target_x_range[0], target_x_range[1]),
                rng.uniform(target_y_range[0], target_y_range[1]),
                table_size[2] + 0.005,
            ]
        if target_pos[0] < 0:
            target_angle = rng.uniform(0, 90)
        else:
            target_angle = rng.uniform(-90, 0)
        target_rot = [0, 0, target_angle]
        # other configs
        backend_config = BackendConfig()
        env_config = EnvConfig(
            target_object_id=1,
            target_position=target_pos,
            target_orientation=target_rot,
        )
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
        config["environment"]["model_path"] = model_path1
        env = VLMEnvironmentForExecutorControl.from_dict(config)

        # grasp pose planning
        ## annotations
        if args.category == "bottle":
            contact_delta_pos = np.array([0, -0.1, 0.02])
            contact_delta_rot = np.array([265, 0, 0])
        else:
            info = load_json(info_dir / f"{object_asset}.json")
            contact_pose = np.array(info["contact_points_pose"][0])
            contact_delta_pos, contact_delta_rot = pose_matrix_to_pos_euler(
                contact_pose, degree=True
            )
        pre_grasp_delta_pos = np.array([0, -0.2, 0.0])
        pre_place_delta_pos = np.array([0, 0, 0.01])
        place_delta_pos = np.array([0, 0, 0.05])

        ## poses pre-defination
        grasp_pos = np.array(object_pos) + contact_delta_pos
        grasp_rot = contact_delta_rot
        pre_grasp_pos = grasp_pos + pre_grasp_delta_pos
        if pre_grasp_pos[1] < 0.01:
            pre_grasp_pos[1] = 0.01
        place_pos = np.array(target_pos) + Rotation.from_euler(
            target_rot
        ).rotation.apply(contact_delta_pos) + pre_place_delta_pos
        place_rot = np.array(target_rot) + contact_delta_rot
        if args.category == "bottle":
            place_pos[2] += 0.005

        ## rules & plan & execute
        result = env.move_to(pre_grasp_pos, grasp_rot, 3000)
        print("move to pre_grasp:", result)
        result = env.move_to(grasp_pos, grasp_rot)
        print("move to grasp:", result)
        env.pick()
        result = env.keep_still(150, grasp_pos, grasp_rot)
        print("pick:", result)
        relax_start_step = env.current_step
        result = env.relax(150)
        relax_end_step = env.current_step
        relax_indices = [
            relax_start_step // env.update_interval,
            relax_end_step // env.update_interval
        ]
        print("relax:", result)
        env.switch_model(model_path2)
        result = env.move_to(place_pos, place_rot, 2000)
        print("orient:", result)
        env.place()
        result = env.keep_still(200, place_pos, place_rot)
        print("place:", result)

        finish = env.is_finished((0.1, ))
        print("Is finished", finish)

        if not finish:
            print("Failed, discard")
            continue

        # =============== refine =============== #
        # correct target pose
        object_final_pos = env.object_positions[1]
        object_final_angle = env.object_rotations[1][2] - object_rot[2]
        refined_target_pos = [
            object_final_pos[0], object_final_pos[1],
            float(target_pos[2])
        ]
        if args.category == "bottle":
            delta = Rotation.from_euler([0, 0, object_final_angle],
                                        degree=True).rotation.apply([
                                            0, extents[2] * scale[2] / 2, 0
                                        ])
            refined_target_pos[0] += float(delta[0])
            refined_target_pos[1] += float(delta[1])
        refined_target_rot = (0, 0, object_final_angle)
        env.reset_target_position(refined_target_pos, refined_target_rot)
        config = load_yaml(local_scenario_dir / "config.yaml")
        config["environment"]["target_position"] = list(refined_target_pos)
        config["environment"]["target_orientation"] = list(refined_target_rot)
        save_yaml(config, local_scenario_dir / "config.yaml")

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
        templates = load_yaml(templates_path)["ALN"]
        instructions = [
            t.replace("<object>", args.category) for t in templates
        ]
        annotation = {"instructions": instructions}
        save_json(annotation, local_scenario_dir / "annotation.json")

        # ========== render =========== #
        visual_dir = local_trajectory_dir / "visual"
        visual_dir.mkdir(parents=True, exist_ok=True)
        env.render(visual_dir, 1)
        create_video(
            visual_dir / "third",
            visual_dir / "third.mp4",
            fps=60,
        )
        success_num += 1
