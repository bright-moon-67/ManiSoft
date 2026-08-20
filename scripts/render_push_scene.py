"""Render the push-around-obstacle task or a recorded task trajectory.

This renderer deliberately keeps the PyElastica simulation object-free.  It
loads the original ManiSoft table/object meshes into a separate MuJoCo scene
and overlays a lightweight reconstruction of the original striped soft-arm
mesh. Frames are streamed directly to ffmpeg, avoiding Blender and intermediate
PNG sequences.
"""

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path

# Select headless GPU rendering before importing MuJoCo through ManiSoft.
os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import mujoco
import numpy as np
import trimesh
from PIL import Image, ImageDraw

from manisoft.asset import Asset
from manisoft.envs import VisionLanguageManipulationEnvironment
from manisoft.utils import load_yaml
from manisoft.visualize.mujoco_viewer import update_manisoft_softrobot_geoms


DEFAULT_CONFIG = Path("configs/push_around_obstacle_visual.yaml")
DEFAULT_OUTPUT = Path("work_dirs/push_around_obstacle/scene_overview.mp4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fast offscreen renderer for the visual push task."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=None,
        help="NPZ produced by evaluate_manisoft_kinematic_push.py.",
    )
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Output seconds. By default trajectory duration/speed or 6 s.",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=2.0,
        help="Trajectory playback speed; 2 renders twice real time.",
    )
    parser.add_argument(
        "--legend",
        action="store_true",
        help="Overlay task labels; disabled by default for a clean demo view.",
    )
    return parser.parse_args()


def _vector(values) -> str:
    return " ".join(str(float(value)) for value in values)


def _mesh_scale(asset_path: Path, requested_size) -> np.ndarray:
    mesh = trimesh.load(asset_path, force="mesh")
    extents = np.asarray(mesh.extents, dtype=np.float64)
    if np.any(extents <= 0):
        raise ValueError(f"Asset has invalid extents: {asset_path}")
    size = np.asarray(requested_size, dtype=np.float64)
    if size.shape == ():
        size = np.full(3, float(size))
        extents = np.full(3, float(np.max(extents)))
    if size.shape != (3, ) or np.any(size <= 0):
        raise ValueError(f"Object size must be positive xyz values: {size}")
    return size / extents


def build_display_model(scene_config: dict) -> tuple[
    mujoco.MjModel, mujoco.MjData
]:
    """Build a static visual scene from original ManiSoft mesh assets."""
    root = ET.Element("mujoco", model="push_around_obstacle_visual")
    ET.SubElement(root, "compiler", angle="degree")
    ET.SubElement(
        root,
        "statistic",
        center="0 0.42 0.45",
        extent="1.25",
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(
        visual,
        "headlight",
        ambient="0.55 0.55 0.55",
        diffuse="0.75 0.75 0.75",
        specular="0.15 0.15 0.15",
    )
    ET.SubElement(visual, "rgba", haze="0.88 0.91 0.96 1")

    asset_node = ET.SubElement(root, "asset")
    background = scene_config["background"]
    ET.SubElement(
        asset_node,
        "texture",
        name="background_sky",
        type="skybox",
        builtin="gradient",
        rgb1=_vector(background["rgb1"]),
        rgb2=_vector(background["rgb2"]),
        width="512",
        height="3072",
    )
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        name="key_light",
        pos="-0.7 -0.4 2.4",
        dir="0.3 0.4 -1",
        diffuse="0.85 0.85 0.85",
    )
    ET.SubElement(
        worldbody,
        "light",
        name="fill_light",
        pos="0.8 1.1 1.7",
        dir="-0.3 -0.5 -1",
        diffuse="0.45 0.48 0.55",
    )

    floor = scene_config["floor"]
    ET.SubElement(
        worldbody,
        "geom",
        name="floor",
        type="plane",
        size=_vector(floor["size"]),
        rgba=_vector(floor["rgba"]),
        contype="0",
        conaffinity="0",
    )

    for index, config in enumerate(scene_config["objects"]):
        asset = Asset[config["asset"].upper()]
        asset_path = Path(asset.value).resolve()
        if not asset_path.is_file():
            raise FileNotFoundError(f"Missing scene asset: {asset_path}")
        mesh_name = f"visual_mesh_{index}"
        scale = _mesh_scale(asset_path, config["size"])
        ET.SubElement(
            asset_node,
            "mesh",
            name=mesh_name,
            file=str(asset_path),
            scale=_vector(scale),
        )
        body = ET.SubElement(
            worldbody,
            "body",
            name=config["name"],
            pos=_vector(config["position"]),
            euler=_vector(config["rotation"]),
        )
        ET.SubElement(
            body,
            "geom",
            name=f"{config['name']}_visual",
            type="mesh",
            mesh=mesh_name,
            rgba=_vector(config["rgba"]),
            contype="0",
            conaffinity="0",
        )

    goal = scene_config["goal"]
    ET.SubElement(
        worldbody,
        "site",
        name="target_goal",
        type="cylinder",
        pos=_vector(goal["position"]),
        size=_vector((goal["radius"], goal["height"])),
        rgba=_vector(goal["rgba"]),
    )

    model = mujoco.MjModel.from_xml_string(
        ET.tostring(root, encoding="unicode")
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def settled_softrobot_state(config_path: Path, settle_seconds: float):
    """Return the unactuated arm state without adding physical objects."""
    configs = load_yaml(config_path)
    env = VisionLanguageManipulationEnvironment.from_yaml(config_path)
    physics_dt = float(configs["backend"]["dt"])
    control_dt = physics_dt * env.update_interval
    settle_steps = int(round(settle_seconds / control_dt))
    zero_torque = np.zeros(
        (int(configs["softrobot"]["num_elements"]), 3),
        dtype=np.float64,
    )
    for _ in range(settle_steps):
        env.step(zero_torque)
    _, state = env.get_state(has_image=False)
    return state, env.backend.softrobot_radius


def _smoothstep(value: float) -> float:
    return value * value * (3.0 - 2.0 * value)


def _add_legend(frame: np.ndarray, trajectory: bool = False) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image, "RGBA")
    panel_right = min(image.width - 14, 355)
    draw.rounded_rectangle(
        (14, 14, panel_right, 92),
        radius=8,
        fill=(12, 18, 27, 178),
    )
    draw.text(
        (26, 23),
        "ManiSoft push-around-obstacle scene",
        fill=(255, 255, 255, 255),
    )
    legend = (
        ("arm", (125, 125, 125, 255)),
        ("obstacle", (235, 71, 31, 255)),
        ("target", (26, 140, 242, 255)),
        ("goal", (31, 230, 71, 255)),
    )
    x = 26
    for label, color in legend:
        draw.rectangle((x, 52, x + 11, 63), fill=color)
        draw.text((x + 15, 50), label, fill=(240, 244, 249, 255))
        label_width = draw.textlength(label)
        x += int(label_width) + 32
    draw.text(
        (26, 72),
        (
            "cube follows tip; contact force on arm intentionally disabled"
            if trajectory
            else "visual scene; robot physics remains object-free"
        ),
        fill=(210, 218, 228, 255),
    )
    return np.asarray(image)


def render_video(args: argparse.Namespace) -> tuple[Path, Path]:
    configs = load_yaml(args.config)
    scene_config = configs["visual_scene"]
    state, _ = settled_softrobot_state(
        args.config,
        float(scene_config.get("settle_seconds", 0.0)),
    )
    positions = np.asarray(state.element_positions, dtype=np.float32)[None, ...]
    directors = np.asarray(state.element_directors, dtype=np.float32)[None, ...]
    target_centers = None
    control_hz = 50.0
    if args.trajectory is not None:
        trajectory_path = args.trajectory.expanduser().resolve()
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"Missing trajectory: {trajectory_path}")
        with np.load(trajectory_path, allow_pickle=False) as archive:
            episode_ids = np.asarray(archive["episode_id"], dtype=np.int64)
            selected = episode_ids == args.episode
            if not np.any(selected):
                raise ValueError(
                    f"Trajectory contains no frames for episode {args.episode}"
                )
            positions = np.asarray(
                archive["softrobot_positions"][selected], dtype=np.float32
            )
            directors = np.asarray(
                archive["softrobot_directors"][selected], dtype=np.float32
            )
            target_centers = np.asarray(
                archive["target_center"][selected], dtype=np.float32
            )
            if "control_hz" in archive:
                control_hz = float(np.asarray(archive["control_hz"]))
        if positions.shape[0] != directors.shape[0] or positions.shape[0] < 1:
            raise ValueError("Trajectory arm arrays have inconsistent lengths")
    model, data = build_display_model(scene_config)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    preview_path = args.output.with_name(args.output.stem + "_preview.png")
    if args.trajectory is None:
        duration = 6.0 if args.duration is None else args.duration
        source_indices = np.zeros(
            max(2, int(round(duration * args.fps))), dtype=np.int64
        )
    else:
        natural_duration = max(1.0 / control_hz, len(positions) / control_hz)
        duration = (
            natural_duration / args.speed
            if args.duration is None
            else args.duration
        )
        frame_count = max(2, int(round(duration * args.fps)))
        maximum_source = min(
            len(positions) - 1,
            int(round(duration * control_hz * args.speed)),
        )
        source_indices = np.rint(
            np.linspace(0, maximum_source, frame_count)
        ).astype(np.int64)
    frame_count = len(source_indices)
    camera_config = scene_config["camera"]
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = camera_config["look_at"]
    camera.distance = float(camera_config["distance"])

    writer = imageio.get_writer(
        args.output,
        format="FFMPEG",
        mode="I",
        fps=args.fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=[
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-movflags",
            "+faststart",
        ],
    )
    renderer = mujoco.Renderer(
        model,
        height=args.height,
        width=args.width,
    )
    try:
        target_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "push_target"
        )
        target_visual = next(
            item
            for item in scene_config["objects"]
            if item["name"] == "push_target"
        )
        target_half_height = 0.5 * float(np.asarray(target_visual["size"])[2])
        for frame_index, source_index in enumerate(source_indices):
            phase = frame_index / (frame_count - 1)
            blend = _smoothstep(phase)
            camera.azimuth = (
                camera_config["azimuth_start"]
                + blend
                * (
                    camera_config["azimuth_end"]
                    - camera_config["azimuth_start"]
                )
            )
            camera.elevation = (
                camera_config["elevation_start"]
                + blend
                * (
                    camera_config["elevation_end"]
                    - camera_config["elevation_start"]
                )
            )
            if target_centers is not None:
                target_position = target_centers[source_index].copy()
                target_position[2] -= target_half_height
                model.body_pos[target_body_id] = target_position
                mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=camera)
            softrobot_visual = scene_config["softrobot_visual"]
            update_manisoft_softrobot_geoms(
                renderer.scene,
                positions[source_index],
                directors[source_index],
                body_radius=float(softrobot_visual["body_radius"]),
                band_radius=float(softrobot_visual["band_radius"]),
                band_length=float(softrobot_visual["band_length"]),
                pipe_offset=float(softrobot_visual["pipe_offset"]),
                pipe_radius=float(softrobot_visual["pipe_radius"]),
                body_rgba=softrobot_visual["body_rgba"],
                detail_rgba=softrobot_visual["detail_rgba"],
                clear_existing=False,
            )
            frame = renderer.render()
            if args.legend:
                frame = _add_legend(frame, trajectory=args.trajectory is not None)
            writer.append_data(frame)
            if frame_index == 0:
                imageio.imwrite(preview_path, frame)
    finally:
        renderer.close()
        writer.close()

    return args.output.resolve(), preview_path.resolve()


def main() -> None:
    args = parse_args()
    if args.width <= 0 or args.height <= 0:
        raise ValueError("width and height must be positive")
    if args.fps <= 0 or (args.duration is not None and args.duration <= 0):
        raise ValueError("fps and duration must be positive")
    if args.speed <= 0:
        raise ValueError("speed must be positive")
    output, preview = render_video(args)
    print(f"video: {output}")
    print(f"preview: {preview}")


if __name__ == "__main__":
    main()
