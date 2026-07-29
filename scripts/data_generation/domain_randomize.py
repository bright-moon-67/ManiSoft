import argparse
import bpy
import collections
import re
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tqdm
from matplotlib.patches import Rectangle

from manisoft.data_gen.base_configs import ObjectConfig
from manisoft.envs.vlm_env import VisionLanguageManipulationEnvironment
from manisoft.utils import (
    BBOX,
    check_points_in,
    check_xyz_overlap,
    get_extents,
    get_xyz_bbox_by_extents,
    load_json,
    load_pickle,
    load_yaml,
    save_yaml,
)
from manisoft.utils.io import save_json
from manisoft.visualize.utils import create_video


def get_xyz_bbox(
    name: str,
    position: list[float],
    rotation: list[float],
    scale: list[float],
) -> BBOX:
    if all(i < 0 for i in scale):
        extents = [1, 1, 1]
    elif (info_dir / f"{name}.json").exists():
        extents = load_json(info_dir / f"{name}.json")["refined_extents"]
    else:
        extents = get_extents(objects_obj_dir / name / "model.obj")
    return get_xyz_bbox_by_extents(extents, position, rotation, scale)


def visual_bboxes(
    bboxes: list[BBOX],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    save_path: Path,
):
    _, ax = plt.subplots()
    table_rect = Rectangle((x_range[0], y_range[0]),
                           x_range[1] - x_range[0],
                           y_range[1] - y_range[0],
                           fill=False,
                           edgecolor='black',
                           linewidth=2,
                           label='Table')
    ax.add_patch(table_rect)
    for i, bbox in enumerate(bboxes):
        bbox_min, bbox_max = bbox
        xmin, ymin = bbox_min[:2]
        xmax, ymax = bbox_max[:2]
        rect = Rectangle((xmin, ymin),
                         xmax - xmin,
                         ymax - ymin,
                         fill=False,
                         edgecolor='red',
                         linestyle='--',
                         linewidth=1.5,
                         label='BBox' if i == 0 else "")
        ax.add_patch(rect)
    ax.set_xlim(x_range[0] - 0.5, x_range[1] + 0.5)
    ax.set_ylim(y_range[0] - 0.5, y_range[1] + 0.5)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.legend()
    plt.grid(True, linestyle=':')
    plt.savefig(str(save_path))
    plt.close()


def replay(
    config: dict,
    trajectory: dict,
    visual_dir: Path,
):
    visual_dir.mkdir(parents=True, exist_ok=True)
    env = VisionLanguageManipulationEnvironment.from_dict(config)
    torques = trajectory["torques"]
    gripper_actions = trajectory["gripper_actions"]
    for torque, gripper_action in zip(torques, gripper_actions):
        env.get_state(True, visual_dir)
        env.pick_place_step(torque, int(gripper_action))

    create_video(
        visual_dir / "third",
        visual_dir / "third.mp4",
        fps=60,
    )


def generate_obstacle_config(
    obstacle_asset: str,
    info_dir: Path,
    bboxes: list[BBOX],
    softrobot_positions: np.ndarray,
    gripper_positions: np.ndarray,
    object_positions: np.ndarray,
    table_height: float,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    global_scale: float,
) -> tuple[bool, ObjectConfig, BBOX]:
    info = load_json(info_dir / f"{obstacle_asset}.json")
    scale = [i * global_scale for i in info["scale"]]

    position = [
        np.random.uniform(x_range[0], x_range[1]),
        np.random.uniform(y_range[0], y_range[1]),
        table_height,
    ]
    angle = np.random.uniform(0, 360)
    obstacle_bbox = get_xyz_bbox(
        obstacle_asset, position, [0, 0, angle], scale
    )
    max_attempt = 1000
    while (
        check_xyz_overlap(bboxes, obstacle_bbox, 0)
        or check_points_in(obstacle_bbox, softrobot_positions, 0.03)
        or check_points_in(obstacle_bbox, gripper_positions, 0.02)
        or check_points_in(obstacle_bbox, object_positions, 0.02)
    ) and max_attempt > 0:
        position = [
            np.random.uniform(x_range[0], x_range[1]),
            np.random.uniform(y_range[0], y_range[1]),
            table_height,
        ]
        angle = np.random.uniform(0, 360)
        obstacle_bbox = get_xyz_bbox(
            obstacle_asset, position, [0, 0, angle], scale
        )
        max_attempt -= 1
    if max_attempt == 0:
        return False, None, None
    obstacle_config = ObjectConfig(
        asset=str(obstacle_asset),
        position=position,
        rotation=[0, 0, angle],
        size=[-i for i in scale],
        density=200,
    )
    return True, obstacle_config, obstacle_bbox


def generate_one_data(
    task: str,
    src_dir: Path,
    tgt_dir: Path,
    num: int,
    textures: list[Path],
    obstacle_assets: dict,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    light_range: tuple[float, float],
    obstacle_num_range: tuple[int, int],
    global_scale: float,
    info_dir: Path,
    templates_path: Path,
    description_dir: Path,
):
    source_scenario_dir = src_dir / "scenarios" / f"{num}"
    source_trajectory_dir = src_dir / "trajectories" / f"{num}"
    target_scenario_dir = tgt_dir / "scenarios" / f"{num}"
    target_trajectory_dir = tgt_dir / "trajectories" / f"{num}"
    target_scenario_dir.mkdir(parents=True, exist_ok=True)
    target_trajectory_dir.mkdir(parents=True, exist_ok=True)

    # ========== scene randomization ========= #
    config = load_yaml(source_scenario_dir / "config.yaml")

    # env randomization
    texture = str(np.random.choice(textures))
    light = float(np.random.uniform(light_range[0], light_range[1]))
    config["renderer"]["light_energy"] = light
    config["objects"][0]["texture"] = texture  # table texture

    # obstacles
    obstacle_num = np.random.randint(*obstacle_num_range)
    obstacle_categories = sorted(obstacle_assets.keys())

    ## make sure obstacles is different from task objects
    task_object_configs = config["objects"][1:]  # 0 is table
    task_object_categories = [
        match.group(1)
        for cfg in task_object_configs
        if (match := re.match(r'(.*?)\d+', cfg["asset"])) is not None
    ]
    for cat in task_object_categories:
        if cat not in obstacle_categories:
            continue
        obstacle_categories.remove(cat)

    ## Maintain a bbox list for all objects to do collision detection on newly added objects.
    bboxes = []
    for cfg in task_object_configs:
        bboxes.append(
            get_xyz_bbox(
                cfg["asset"],
                cfg["position"],
                cfg["rotation"],
                [-i for i in cfg["size"]],
            )
        )

    ## generate obstacles
    trajectory = load_pickle(source_trajectory_dir / "trajectory.pkl")
    get_state = lambda x: np.array(trajectory[x]).reshape(-1, 3)
    softrobot_positions = get_state("softrobot_positions")
    gripper_positions = get_state("gripper_positions")
    object_positions = get_state("object_positions")
    obstacle_configs = []
    failure_count = 0
    while obstacle_num > 0:
        if failure_count == 200:
            break
        obstacle_category = np.random.choice(obstacle_categories)
        obstacle_asset = np.random.choice(obstacle_assets[obstacle_category])
        table_height = config["objects"][0]["size"][2]

        success, obstacle_config, obstacle_bbox = generate_obstacle_config(
            obstacle_asset,
            info_dir,
            bboxes,
            softrobot_positions,
            gripper_positions,
            object_positions,
            table_height,
            x_range,
            y_range,
            global_scale,
        )
        if not success:
            print("Generate obstacle failed, retrying...")
            failure_count += 1
            continue
        bboxes.append(obstacle_bbox)
        obstacle_configs.append(asdict(obstacle_config))
        obstacle_num -= 1

    config["objects"].extend(obstacle_configs)
    save_yaml(config, target_scenario_dir / "config.yaml")
    visual_bboxes(bboxes, x_range, y_range, target_scenario_dir / "bboxes.jpg")
    shutil.copy(
        source_trajectory_dir / "trajectory.pkl",
        target_trajectory_dir / "trajectory.pkl",
    )

    # ========== language ========= #
    templates = load_yaml(templates_path)[task]
    templates = np.random.choice(templates, size=50).tolist()
    if task in ["COLL", "ALN"]:
        object_id = config["environment"]["target_object_id"]
        object_asset = config["objects"][object_id]["asset"]
        desps = load_json(description_dir / f"{object_asset}.json")["seen"]
        instructions = []
        for template in templates:
            obj_desp = np.random.choice(desps)
            instructions.append(template.replace("<object>", obj_desp))
    elif task in ["STK"]:
        instructions = templates
    elif task in ["ARR"]:
        object_a_id = config["environment"]["object_a_id"]
        object_b_id = config["environment"]["object_b_id"]
        object_a_asset = config["objects"][object_a_id]["asset"]
        object_b_asset = config["objects"][object_b_id]["asset"]
        a_desps = load_json(description_dir / f"{object_a_asset}.json")["seen"]
        b_desps = load_json(description_dir / f"{object_b_asset}.json")["seen"]
        instructions = []
        for template in templates:
            a_desp = np.random.choice(a_desps)
            b_desp = np.random.choice(b_desps)
            instructions.append(
                template.replace("<objectA>",
                                 a_desp).replace("<objectB>", b_desp)
            )
    annotation = {"instructions": instructions}
    save_json(annotation, target_scenario_dir / "annotation.json")

    # =============== render ================ #
    replay(config, trajectory, target_trajectory_dir / "visual")


object_categories = [
    "bottle", "bowl", "french_fries", "hamburg", "kettle", "pen", "plant_pot",
    "calculator", "microphone", "hammer", "cup", "cup_with_liquid",
    "tissue_box", "scanner", "chips_tub", "table_tennis", "roll_paper",
    "olive_oil", "drill", "jam_jar", "screw_driver", "fork", "apple",
    "milk_box", "mug", "shoe", "book", "sand_clock", "alarm_clock", "mouse",
    "stapler", "shampoo", "bell", "toy_car", "markpen", "pencup", "battery",
    "msg", "vinegar", "steamer", "boxdrink", "vagetable", "can", "rubikscube",
    "phone", "remotecontrol", "pillbottle", "playingcards", "brush", "waterer",
    "globe", "trophy", "kettle", "brush_pen", "glue", "cleaner", "seal",
    "mulk_tea", "roller", "fruit", "sauce_can", "soap", "block",
    "hydrating_oil", "callbell", "perfume", "whiteboard_eraser", "plant"
]


def args_parser():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--task", type=str, default="ALN")
    arg_parser.add_argument("--clean-dir", type=str, default="work_dirs/debug")
    arg_parser.add_argument(
        "--randomize-dir", type=str, default="work_dirs/debug_r"
    )
    arg_parser.add_argument("--num-per-scene", type=int, default=2)
    arg_parser.add_argument("--seed", type=int, default=42)

    args = arg_parser.parse_args()
    return args


task_list = ["ALN", "ARR", "COLL", "STK"]
info_dir = Path("assets/objects_info")
objects_obj_dir = Path("assets/objects")
texture_dir = Path("assets/textures/table")
templates_path = Path("scripts/data_generation/templates.yaml")
description_dir = Path("assets/objects_description")
global_scale = 0.8
obstacle_num_range = (5, 10)
x_range = (-0.55, 0.55)
y_range = (0.25, 0.8)
light_range = (100, 1000)

if __name__ == "__main__":
    args = args_parser()
    assert args.task in task_list
    np.random.seed(args.seed)

    clean_dir = Path(args.clean_dir)
    randomize_dir = Path(args.randomize_dir)

    # get obstacle assets
    obstacle_assets = collections.defaultdict(list)
    for asset in sorted(info_dir.iterdir()):
        for name in object_categories:
            asset_class = re.match(r'(.*?)\d+', asset.name).group(1)
            if name == asset_class:
                obstacle_assets[asset_class].append(asset.name.split(".")[0])
    for k in obstacle_assets:
        obstacle_assets[k] = sorted(obstacle_assets[k])
    textures = sorted(texture_dir.iterdir())

    for category_dir in sorted(clean_dir.iterdir()):
        print("processing", category_dir.name)
        num_clean_scenes = len(list((category_dir / "scenarios").iterdir()))
        total_num = args.num_per_scene * num_clean_scenes
        pbar = tqdm.tqdm(total=total_num, desc=category_dir.name)

        # generate num_per_scene randomized scenes for each clean scene
        clean_num = 0
        random_num = 0
        while clean_num < num_clean_scenes:
            generate_one_data(
                args.task,
                category_dir,
                randomize_dir / category_dir.name,
                clean_num,
                textures,
                obstacle_assets,
                x_range,
                y_range,
                light_range,
                obstacle_num_range,
                global_scale,
                info_dir,
                templates_path,
                description_dir,
            )
            random_num += 1
            if random_num % args.num_per_scene == 0:
                clean_num += 1
            pbar.update()
