import argparse
import collections
import re
from dataclasses import asdict, dataclass, field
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
    object_a_id: int
    object_b_id: int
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


args = args_parser()
assets_dir = Path("assets/objects")
info_dir = Path("assets/objects_info")
templates_path = Path("scripts/data_generation/templates.yaml")
model_path = Path(
    "work_dirs/rl_models/model_1.zip"
)
object_a_categories = ["bottle", "pencup", "shoe", "rubikscube"]
object_b_categories = [
    "bottle", "pencup", "shoe", "rubikscube", "book", "globe", "kettle",
    "phone"
]
x_range = [-0.3, 0.3]
y_range = [0.2, 0.7]
table_size = [1.2, 0.6, 0.39]
table_position = [0, 0.5, table_size[2] / 2]
global_scale = 0.8
min_object_dist = 0.15

if __name__ == "__main__":
    args = args_parser()
    assert args.category in object_a_categories
    output_dir = Path(args.output_dir) / f"{args.category}"
    rng = np.random.default_rng(args.seed)

    object_a_candidates = get_assets_with_annotation(args.category, info_dir)
    object_b_categories.remove(args.category)
    # make sure each category has proper number of candidates
    object_b_candidates = collections.defaultdict(list)
    for asset in sorted(info_dir.iterdir()):
        for name in object_b_categories:
            asset_class = re.match(r'(.*?)\d+', asset.name).group(1)
            if name == asset_class and len(
                object_b_candidates[asset_class]
            ) < 5:
                object_b_candidates[asset_class].append(
                    asset.name.split(".")[0]
                )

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

        # object a
        object_a_asset = rng.choice(object_a_candidates)
        info_a = load_json(info_dir / f"{object_a_asset}.json")
        object_a_pos = [
            rng.uniform(x_range[0], x_range[1]),
            rng.uniform(y_range[0], y_range[1]),
            table_size[2],
        ]
        object_a_rot = info_a.get("rotation", [0, 0, 0])
        extents_a = info_a["refined_extents"]
        scale_a = [i * global_scale for i in info_a["scale"]]
        size_a = [extents_a[i] * scale_a[i] for i in range(3)]
        object_a_config = ObjectConfig(
            asset=str(object_a_asset),
            position=object_a_pos,
            rotation=object_a_rot,
            size=[-i for i in scale_a],
            density=info_a.get("density", 100),
        )
        object_configs.append(object_a_config)

        # object b
        object_b_category = rng.choice(list(object_b_candidates.keys()))
        object_b_asset = rng.choice(object_b_candidates[object_b_category])
        info_b = load_json(info_dir / f"{object_b_asset}.json")
        force_on_left = rng.random() < 0.4
        if force_on_left:
            x_range_b = [x_range[0], object_a_pos[0]]
        else:
            x_range_b = x_range
        target_pos = [
            rng.uniform(x_range_b[0], x_range_b[1]),
            rng.uniform(y_range[0], y_range[1]),
            table_size[2],
        ]
        while get_l2_dist(target_pos, object_a_pos) < min_object_dist:
            target_pos = [
                rng.uniform(x_range_b[0], x_range_b[1]),
                rng.uniform(y_range[0], y_range[1]),
                table_size[2],
            ]
        ## object b should be right of target position
        object_b_pos = [target_pos[0] + 0.05, target_pos[1], target_pos[2]]
        angle = int(rng.choice([0, 90]))
        object_b_rot = [0, 0, angle]
        extents_b = info_b["refined_extents"]
        scale_b = [i * global_scale for i in info_b["scale"]]
        size_b = [extents_b[i] * scale_b[i] for i in range(3)]

        object_b_config = ObjectConfig(
            asset=str(object_b_asset),
            position=object_b_pos,
            rotation=object_b_rot,
            size=[-i for i in scale_b],
            density=500
        )
        object_configs.append(object_b_config)

        # other configs
        backend_config = BackendConfig()
        env_config = EnvConfig(object_a_id=1, object_b_id=2)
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
        info_a = load_json(info_dir / f"{object_a_asset}.json")
        contact_pose = np.array(info_a["contact_points_pose"][0])
        contact_delta_pos, contact_delta_rot = pose_matrix_to_pos_euler(
            contact_pose, degree=True
        )
        pre_grasp_delta_pos = np.array([0, -0.2, 0.0])
        pre_place_delta_pos = np.array([0, 0, 0.07])
        place_delta_pos = np.array([0, 0, 0.03])

        ## poses pre-defination
        grasp_pos = np.array(object_a_pos) + contact_delta_pos
        grasp_rot = contact_delta_rot
        pre_grasp_pos = grasp_pos + pre_grasp_delta_pos
        if pre_grasp_pos[1] < 0.01:
            pre_grasp_pos[1] = 0.01
        place_pos = np.array(target_pos) + contact_delta_pos + place_delta_pos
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
        result = env.move_to(place_pos, grasp_rot, 1000)
        print("move to place:", result)
        env.place()
        result = env.keep_still(100, place_pos, grasp_rot)
        print("place:", result)

        object_a_final_pos = env.object_positions[1]
        object_b_final_pos = env.object_positions[2]
        is_arrive = get_l2_dist(object_a_final_pos[:2], target_pos[:2]) < 0.05

        if not is_arrive:
            print("Failed, discard")
            continue

        # =============== refine & replay =============== #
        # correct object b position
        object_b_pos[1] = float(object_a_final_pos[1])
        object_a_bbox = env.object_bboxes[1]
        object_b_bbox = env.object_bboxes[2]
        if object_b_rot[2] == 90:
            delta = (size_a[0] + size_b[1]) / 2 + 0.05
        else:
            delta = (size_a[0] + size_b[0]) / 2 + 0.05

        object_b_pos[0] = float(object_a_final_pos[0] + delta)
        config = load_yaml(local_scenario_dir / "config.yaml")
        config["objects"][2]["position"] = object_b_pos
        save_yaml(config, local_scenario_dir / "config.yaml")
        # replay
        softrobot_actions = env.historys["softrobot_actions"]
        gripper_actions = env.historys["gripper_actions"]
        config["environment"]["model_path"] = model_path
        env = VLMEnvironmentForExecutorControl.from_dict(config)
        for r_a, g_a in zip(softrobot_actions, gripper_actions):
            if g_a == 1:
                env.pick()
            else:
                env.place()
            env.muscle_step(np.array(r_a))

        # ========== check finish ========== #
        object_a_final_pos = env.object_positions[1]
        object_b_final_pos = env.object_positions[2]
        arrive_target = get_l2_dist(
            object_a_final_pos[:2], target_pos[:2]
        ) < 0.05
        on_left = object_a_final_pos[0] < object_b_final_pos[0]
        inline_with_b = abs(
            object_a_final_pos[1] - object_b_final_pos[1]
        ) < 0.02
        is_crack = get_l2_dist(object_b_final_pos, object_b_pos) > 0.02
        finish = arrive_target and inline_with_b and not is_crack
        print("Is finished", finish)

        if not finish:
            print("Failed, discard")
            continue

        # ========== save trajectory =========== #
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
        templates = load_yaml(templates_path)["ARR"]
        instructions = [
            t.replace("<objectA>",
                      args.category).replace("<objectB>", object_b_category)
            for t in templates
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
