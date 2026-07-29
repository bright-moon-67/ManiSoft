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
from manisoft.data_gen.utils import pose_matrix_to_pos_euler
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
    large_bowl_id: int
    small_bowl_id: int
    max_step: int = 20000
    update_interval: int = 7


def args_parser():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--category", type=str, default="default")
    arg_parser.add_argument("--num", type=int, default=2)
    arg_parser.add_argument("--seed", type=int, default=12)
    arg_parser.add_argument("--output-dir", type=str)
    args = arg_parser.parse_args()
    return args


assets_dir = Path("assets/objects")
info_dir = Path("assets/objects_info")
templates_path = Path("scripts/data_generation/templates.yaml")
model_path = Path(
    "work_dirs/rl_models/model_1.zip"
)
x_range = [-0.3, 0.3]
y_range = [0.4, 0.6]
table_size = [1.2, 0.6, 0.39]
table_pos = [0, 0.5, table_size[2] / 2]
# problem with bowl5's collision
asset_candidates = ["bowl0", "bowl1", "bowl2", "bowl3", "bowl4", "bowl6"]
large_bowl_size = [0.12, 0.12, 0.03]
small_bowl_size = [0.06, 0.06, 0.05]
large_bowl_rot = [0, 0, 0]
small_bowl_rot = [0, 0, 0]

if __name__ == "__main__":
    args = args_parser()
    assert args.category in ["default"]
    output_dir = Path(args.output_dir) / args.category
    rng = np.random.default_rng(args.seed)

    success_num = 0
    while success_num < args.num:
        print(f"========== {success_num} ==========")
        local_scenario_dir = output_dir / "scenarios" / f"{success_num}"
        local_trajectory_dir = output_dir / "trajectories" / f"{success_num}"
        local_scenario_dir.mkdir(parents=True, exist_ok=True)
        local_trajectory_dir.mkdir(parents=True, exist_ok=True)

        # ========== scene generate =========== #
        object_configs = []
        # table
        table_config = ObjectConfig(
            asset="table",
            position=table_pos,
            rotation=[0, 0, 0],
            size=table_size,
            k=0,
            nu=0,
            density=500,
        )
        object_configs.append(table_config)

        # small / big bowl
        large_bowl_asset = str(rng.choice(asset_candidates))
        large_bowl_pos = [
            rng.uniform(x_range[0], x_range[1]),
            rng.uniform(y_range[0], y_range[1]),
            table_size[2],
        ]
        large_bowl_config = ObjectConfig(
            asset=large_bowl_asset,
            position=large_bowl_pos,
            rotation=large_bowl_rot,
            size=large_bowl_size,
            density=10,
        )
        object_configs.append(large_bowl_config)

        small_bowl_asset = str(rng.choice(asset_candidates))
        small_bowl_pos = [
            rng.uniform(x_range[0], x_range[1]),
            rng.uniform(y_range[0], y_range[1]),
            table_size[2],
        ]
        while get_l2_dist(small_bowl_pos, large_bowl_pos
                          ) < large_bowl_size[0] + small_bowl_size[0]:
            small_bowl_pos = [
                rng.uniform(x_range[0], x_range[1]),
                rng.uniform(y_range[0], y_range[1]),
                table_size[2],
            ]
        small_bowl_config = ObjectConfig(
            asset=small_bowl_asset,
            position=small_bowl_pos,
            rotation=small_bowl_rot,
            size=small_bowl_size,
            density=50,
        )
        object_configs.append(small_bowl_config)

        # other configs
        backend_config = BackendConfig()
        large_bowl_id = object_configs.index(large_bowl_config)
        small_bowl_id = object_configs.index(small_bowl_config)
        env_config = EnvConfig(large_bowl_id, small_bowl_id, max_step=30000)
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
        info = load_json(info_dir / f"{small_bowl_asset}.json")
        contact_pose = np.array(info["contact_points_pose"][0])
        contact_delta_pos, contact_delta_rot = pose_matrix_to_pos_euler(
            contact_pose, degree=True
        )
        if small_bowl_pos[0] > 0.1:
            contact_delta_pos[0] = -0.02
        pre_grasp_delta_pos = np.array([0, -0.2, 0.0])
        pre_place_delta_pos = np.array([0, 0, 0.05])
        place_delta_pos = np.array([0, 0, 0.05])

        ## poses pre-defination
        grasp_pos = np.array(small_bowl_pos) + contact_delta_pos
        grasp_rot = np.array(small_bowl_rot) + contact_delta_rot
        pre_grasp_pos = grasp_pos + pre_grasp_delta_pos
        if pre_grasp_pos[1] < 0.01:
            pre_grasp_pos[1] = 0.01
        place_pos = np.array(
            large_bowl_pos
        ) + place_delta_pos + contact_delta_pos
        pre_place_pos = place_pos + pre_place_delta_pos

        ## rules & plan & execute
        result = env.move_to(pre_grasp_pos, grasp_rot, 4000)
        print("move to pre_grasp:", result)
        result = env.move_to(grasp_pos, grasp_rot, 2500)
        print("move to grasp:", result)
        env.pick()
        result = env.keep_still(300, grasp_pos, grasp_rot)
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
        result = env.keep_still(300, place_pos, grasp_rot)
        print("place:", result)

        is_contact_away = get_l2_dist(
            env.object_positions[large_bowl_id][:2], large_bowl_pos[:2]
        ) > 0.1
        is_inside = get_l2_dist(
            env.object_positions[large_bowl_id][:2],
            env.object_positions[small_bowl_id][:2]
        ) < large_bowl_size[0] / 2
        is_on_table = abs(
            env.object_positions[small_bowl_id][2] - table_size[2]
        ) < 0.1
        finish = (not is_contact_away) and is_inside and is_on_table
        print("finish:", finish)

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
        templates = load_yaml(templates_path)["STK"]
        annotation = {"instructions": templates}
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
