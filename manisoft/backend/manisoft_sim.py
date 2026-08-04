import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable
from xml.dom import minidom

import elastica as ea
import mujoco
import numpy as np
import numpy.typing as npt
import trimesh
from elastica import (
    BaseSystemCollection,
    CallBacks,
    Connections,
    Constraints,
    Contact,
    Damping,
    Forcing,
    OneEndFixedRod,
    PositionVerlet,
)
from scipy.spatial.transform import Rotation

from ..arguments import ObjectArgument, SoftRobotArgument, Vector3D
from ..asset import Asset
from ..registry import BACKENDS
from ..utils import softrobot_object_bbox_distances
from .base import BaseBackend, SoftRobotState
from .elastica import extend_stepper_interface


def get_top_level_parent_bodies(model):
    root_body_id = 0
    top_level_bodies = []
    for body_id in range(model.nbody):
        if body_id == root_body_id:
            continue
        if model.body_parentid[body_id] == root_body_id:
            body_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, body_id
            )
            top_level_bodies.append(body_name)
    return top_level_bodies


def get_all_child_bodies(model, parent_body_id):
    all_bodies = [parent_body_id]
    for body_id in range(model.nbody):
        if model.body_parentid[body_id] == parent_body_id:
            all_bodies.extend(get_all_child_bodies(model, body_id))
    return all_bodies


def check_parent_child_collision(
    model,
    data,
    parent_body_name,
    exclude_self=True,
) -> list:
    parent_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, parent_body_name
    )
    if parent_body_id == -1:
        raise ValueError(
            f"Parent body name '{parent_body_name}' does not exist,"
            " please check the model XML"
        )

    target_body_ids = get_all_child_bodies(model, parent_body_id)

    collisions = []
    for contact_idx in range(data.ncon):
        contact = data.contact[contact_idx]

        geom1_id = contact.geom1
        geom2_id = contact.geom2

        b1_id = model.geom_bodyid[geom1_id]
        b2_id = model.geom_bodyid[geom2_id]

        b1_is_target = b1_id in target_body_ids
        b2_is_target = b2_id in target_body_ids

        if exclude_self:
            if (b1_is_target
                and not b2_is_target) or (b2_is_target and not b1_is_target):
                b1_name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, b1_id
                )
                b2_name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, b2_id
                )
                collision_info = {
                    "body1_name": b1_name,
                    "body1_id": b1_id,
                    "body2_name": b2_name,
                    "body2_id": b2_id,
                    "contact_pos": contact.pos.copy()
                }
                collisions.append(collision_info)
        else:
            if b1_is_target or b2_is_target:
                b1_name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, b1_id
                )
                b2_name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, b2_id
                )
                collision_info = {
                    "body1_name": b1_name,
                    "body1_id": b1_id,
                    "body2_name": b2_name,
                    "body2_id": b2_id,
                    "contact_pos": contact.pos.copy()
                }
                collisions.append(collision_info)

    return collisions


def get_top_parent(model, body_id: int) -> int:
    parent_id = model.body_parentid[body_id]
    if parent_id == 0:
        return body_id
    else:
        return get_top_parent(model, parent_id)


def get_geom_local_aabb(model, geom_id):
    geom_type = model.geom_type[geom_id]
    size = model.geom_size[geom_id].copy()

    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        return -size, size
    elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        radius = size[0]
        return np.array([-radius, -radius,
                         -radius]), np.array([radius, radius, radius])
    elif geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        radius, half_length = size[0], size[1]
        return np.array([-radius, -radius, -half_length]
                        ), np.array([radius, radius, half_length])
    elif geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radius, half_length = size[0], size[1]
        return np.array([-radius, -radius, -half_length]
                        ), np.array([radius, radius, half_length])
    elif geom_type == mujoco.mjtGeom.mjGEOM_PLANE:
        return np.array([-1e5, -1e5, 0]), np.array([1e5, 1e5, 0])
    elif geom_type == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = model.geom_dataid[geom_id]
        vert_start = model.mesh_vertadr[mesh_id]
        vert_count = model.mesh_vertnum[mesh_id]
        vertices = model.mesh_vert[vert_start:vert_start
                                   + vert_count].reshape(-1, 3)
        scaled_vertices = vertices * size
        return scaled_vertices.min(axis=0), scaled_vertices.max(axis=0)
    else:
        return np.array([0, 0, 0]), np.array([0, 0, 0])


def get_all_geoms_aabb(model, data):
    aabb_list = []
    geom_names = []

    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        geom_names.append(name)

        local_min, local_max = get_geom_local_aabb(model, geom_id)

        rot_mat = data.geom_xmat[geom_id].reshape(3, 3).T
        pos = data.geom_xpos[geom_id]

        if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[geom_id]
            vert_start = model.mesh_vertadr[mesh_id]
            vert_count = model.mesh_vertnum[mesh_id]
            vertices = model.mesh_vert[vert_start:vert_start
                                       + vert_count].reshape(-1, 3)
            scaled_vertices = vertices * model.geom_size[geom_id]
            world_vertices = np.dot(scaled_vertices, rot_mat.T) + pos
        else:
            corners = np.array([
                [local_min[0], local_min[1], local_min[2]],
                [local_min[0], local_min[1], local_max[2]],
                [local_min[0], local_max[1], local_min[2]],
                [local_min[0], local_max[1], local_max[2]],
                [local_max[0], local_min[1], local_min[2]],
                [local_max[0], local_min[1], local_max[2]],
                [local_max[0], local_max[1], local_min[2]],
                [local_max[0], local_max[1], local_max[2]],
            ])
            world_vertices = np.dot(corners, rot_mat.T) + pos

        world_min = world_vertices.min(axis=0)
        world_max = world_vertices.max(axis=0)

        aabb_list.append({
            'geom_name': name,
            'geom_id': geom_id,
            'aabb_min': world_min,
            'aabb_max': world_max,
            'center': (world_min + world_max) / 2,
            'extents': world_max - world_min
        })

    return aabb_list, geom_names


def get_all_bodys_aabb(model, data):
    geom_aabbs, _ = get_all_geoms_aabb(model, data)

    geom_body_map = {}
    for geom_info in geom_aabbs:
        geom_id = geom_info['geom_id']
        body_id = model.geom_bodyid[geom_id]  # 获取geom所属的body_id
        if body_id not in geom_body_map:
            geom_body_map[body_id] = []
        geom_body_map[body_id].append(geom_info)

    body_aabbs = []
    for body_id in range(model.nbody):
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)

        all_related_body_ids = []
        for check_id in range(model.nbody):
            top_parent_id = get_top_parent(model, check_id)
            if top_parent_id == body_id:
                all_related_body_ids.append(check_id)

        all_vertices = []
        for bid in all_related_body_ids:
            if bid in geom_body_map:
                for geom_info in geom_body_map[bid]:
                    min_val = geom_info['aabb_min']
                    max_val = geom_info['aabb_max']
                    corners = np.array([
                        [min_val[0], min_val[1], min_val[2]],
                        [min_val[0], min_val[1], max_val[2]],
                        [min_val[0], max_val[1], min_val[2]],
                        [min_val[0], max_val[1], max_val[2]],
                        [max_val[0], min_val[1], min_val[2]],
                        [max_val[0], min_val[1], max_val[2]],
                        [max_val[0], max_val[1], min_val[2]],
                        [max_val[0], max_val[1], max_val[2]],
                    ])
                    all_vertices.extend(corners)

        if all_vertices:
            all_vertices = np.array(all_vertices)
            aabb_min = all_vertices.min(axis=0)
            aabb_max = all_vertices.max(axis=0)
            center = (aabb_min + aabb_max) / 2
            extents = aabb_max - aabb_min
        else:
            aabb_min = data.xpos[body_id].copy()
            aabb_max = data.xpos[body_id].copy()
            center = aabb_min.copy()
            extents = np.array([0.0, 0.0, 0.0])

        body_aabbs.append({
            'body_name': body_name,
            'body_id': body_id,
            'aabb_min': aabb_min,
            'aabb_max': aabb_max,
            'center': center,
            'extents': extents,
            'related_body_ids': all_related_body_ids
        })

    return body_aabbs


class _ElasticaSimulator(
    BaseSystemCollection,
    Constraints,
    Connections,
    Forcing,
    Damping,
    Contact,
    CallBacks,
):

    def __init__(self, dt: float) -> None:
        super().__init__()
        self.dt = dt
        self._stateful_stepper = PositionVerlet()
        self._time_tracker = np.float64(0.0)

    def finalize(self) -> None:
        super().finalize()
        self._do_step, self._stages_and_updates = extend_stepper_interface(
            self._stateful_stepper, self
        )

    def step(self) -> None:
        self._time_tracker = self._do_step(
            self._stateful_stepper,
            self._stages_and_updates,
            self,
            self._time_tracker,
            self.dt,
        )


def directions_to_wxyz(
    directions: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Convert direction vectors to wx, wy, wz representation."""
    normal = directions[0] / np.linalg.norm(directions[0])
    binormal = directions[1] / np.linalg.norm(directions[1])
    tangent = directions[2] / np.linalg.norm(directions[2])
    rot_matrix = np.column_stack([normal, binormal, tangent])
    if np.linalg.det(rot_matrix) < 0:
        rot_matrix[:, 0] *= -1

    rot = Rotation.from_matrix(rot_matrix)
    quat_xyzw = rot.as_quat()
    quat_wxyz = np.array([
        quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]
    ])
    return quat_wxyz


def wxyz_to_directions(
    wxyz: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Convert wx, wy, wz representation to direction vectors."""
    quat_xyzw = np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])
    rot = Rotation.from_quat(quat_xyzw)
    rot_matrix = rot.as_matrix()
    directions = np.stack([
        rot_matrix[:, 0], rot_matrix[:, 1], rot_matrix[:, 2]
    ])
    return directions


class _MujocoSimulator:

    def __init__(
        self,
        xml_string: str,
        gripper_init_pose: npt.NDArray[np.float64] = None,
    ) -> None:
        self.model = mujoco.MjModel.from_xml_string(xml_string)
        self.data = mujoco.MjData(self.model)

        # Find freejoint qpos indices
        joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, 'flying_hand_free'
        )
        self.qpos_addr = self.model.jnt_qposadr[joint_id]
        self.gripper_actuator_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "fingers_actuator"
        )
        self.fx_actuator_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, "fx"
        )
        self.ctrlrange = self._parse_ctrlrange(xml_string)
        if gripper_init_pose is not None:
            self.data.qpos[self.qpos_addr:self.qpos_addr
                           + 7] = gripper_init_pose
            mujoco.mj_forward(self.model, self.data)
        self.gripper_open()

    def _parse_ctrlrange(self, xml_string: str) -> tuple[float, float]:
        gripper_file = ET.fromstring(xml_string).find("include").get("file")
        gripper_config = ET.parse(gripper_file)
        ctrlrange = gripper_config.find(
            ".//actuator/general[@name='fingers_actuator']"
        ).get("ctrlrange")
        ctrl_min, ctrl_max = map(float, ctrlrange.split())
        return ctrl_min, ctrl_max

    def step(
        self,
        gripper_pose: npt.NDArray[np.float64] | None = None,
        gripper_force_and_torque: npt.NDArray[np.float64] | None = None,
    ) -> None:
        """Step the simulation with given gripper commands."""
        if gripper_pose is not None:
            self.data.qpos[self.qpos_addr:self.qpos_addr + 7] = gripper_pose
        elif gripper_force_and_torque is not None:
            self.data.ctrl[self.fx_actuator_id:self.fx_actuator_id
                           + 6] = gripper_force_and_torque
        else:
            raise ValueError(
                "Either gripper_pose or gripper_force_and_torque"
                " must be provided."
            )
        mujoco.mj_step(self.model, self.data)

    def gripper_close(self) -> None:
        self.data.ctrl[self.gripper_actuator_id] = self.ctrlrange[1]

    def gripper_open(self) -> None:
        self.data.ctrl[self.gripper_actuator_id] = self.ctrlrange[0]

    def is_gripper_collision(self) -> bool:
        body_names = get_top_level_parent_bodies(self.model)
        gripper_body = body_names[0]
        collisions = check_parent_child_collision(
            self.model, self.data, gripper_body
        )
        return len(collisions) > 0

    def collision_matrix(self) -> npt.NDArray[np.bool_]:
        top_body_names = get_top_level_parent_bodies(self.model)
        num_top_bodies = len(top_body_names)

        top_body_id_to_idx = {}
        top_body_ids = []
        for idx, name in enumerate(top_body_names):
            body_id = mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_BODY, name
            )
            top_body_ids.append(body_id)
            top_body_id_to_idx[body_id] = idx

        matrix = np.zeros((num_top_bodies, num_top_bodies), dtype=bool)

        for contact_idx in range(self.data.ncon):
            contact = self.data.contact[contact_idx]

            geom1_id = contact.geom1
            geom2_id = contact.geom2

            b1_id = self.model.geom_bodyid[geom1_id]
            b2_id = self.model.geom_bodyid[geom2_id]

            top_b1_id = get_top_parent(self.model, b1_id)
            top_b2_id = get_top_parent(self.model, b2_id)

            if top_b1_id != top_b2_id and top_b1_id in top_body_id_to_idx and top_b2_id in top_body_id_to_idx:
                i = top_body_id_to_idx[top_b1_id]
                j = top_body_id_to_idx[top_b2_id]
                matrix[i, j] = True
                matrix[j, i] = True

        return matrix

    @property
    def grasp_state(self) -> bool:
        return self.data.ctrl[self.gripper_actuator_id
                              ] > sum(self.ctrlrange) / 2

    @property
    def gripper_joint_pose(self) -> npt.NDArray:
        return self.data.qpos[self.qpos_addr:self.qpos_addr + 7]

    @property
    def gripper_joint_velocity(self) -> npt.NDArray:
        return self.data.qvel[self.qpos_addr:self.qpos_addr + 6]

    @property
    def body_positions(self) -> npt.NDArray:
        # For the first is the world body
        return self.data.xpos[1:]

    @property
    def body_rotations(self) -> npt.NDArray:
        quats = self.data.xquat[1:]
        rotations = []
        for quat in quats:
            quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]])
            rot = Rotation.from_quat(quat_xyzw)
            euler_angles = rot.as_euler('xyz')
            euler_degrees = np.rad2deg(euler_angles)
            rotations.append(euler_degrees)
        return np.array(rotations)

    @property
    def geom_bboxes(self) -> npt.NDArray[np.float64]:
        aabb_list, _ = get_all_geoms_aabb(self.model, self.data)
        bboxes = []
        for aabb in aabb_list:
            min_corner = aabb['aabb_min']
            max_corner = aabb['aabb_max']
            bbox = np.stack([min_corner, max_corner])
            bboxes.append(bbox)
        return np.array(bboxes)

    @property
    def body_bboxes(self) -> npt.NDArray[np.float64]:
        aabb_list = get_all_bodys_aabb(self.model, self.data)
        bboxes = []
        for aabb in aabb_list:
            min_corner = aabb['aabb_min']
            max_corner = aabb['aabb_max']
            bbox = np.stack([min_corner, max_corner])
            bboxes.append(bbox)
        return np.array(bboxes)


@BACKENDS.register()
class ManiSoftSimBackend(BaseBackend):

    def __init__(
        self,
        *args,
        softrobot_config: SoftRobotArgument,
        object_configs: Iterable[ObjectArgument],
        dt: int,
        enable_gravity: bool = False,
        enable_friction: bool = False,
        enable_damping: bool = False,
        fix_robot_end: bool = False,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.num_objects = len(object_configs)
        (
            self._elastica_simulator,
            self._softrobot,
        ) = self._build_elastica_simulator(
            softrobot_config,
            dt,
            enable_gravity,
            enable_friction,
            enable_damping,
            fix_robot_end,
        )

        (
            self._mujoco_simulator,
            self._object_meshes,
        ) = self._build_mujoco_simulator(
            softrobot_config.gripper,
            self._tip_pose,
            object_configs,
            dt,
            enable_gravity,
            enable_friction,
            enable_damping,
        )

    @property
    def mujoco_model(self) -> mujoco.MjModel:
        """Return the MuJoCo model used for rigid-body simulation."""
        return self._mujoco_simulator.model

    @property
    def mujoco_data(self) -> mujoco.MjData:
        """Return the live MuJoCo state used for rigid-body simulation."""
        return self._mujoco_simulator.data

    @property
    def softrobot_radius(self) -> float:
        """Return the mean PyElastica rod radius for visualization."""
        return float(np.mean(self._softrobot.radius))

    def _build_elastica_simulator(
        self,
        softrobot_config: SoftRobotArgument,
        dt: float,
        enable_gravity: bool,
        enable_friction: bool,
        enable_damping: bool,
        fix_robot_end: bool,
    ) -> tuple[_ElasticaSimulator, ea.CosseratRod]:
        elastica_sim = _ElasticaSimulator(dt)

        shear_modulus = softrobot_config.youngs_modulus / (
            softrobot_config.poisson_ratio + 1.0
        )
        softrobot = ea.CosseratRod.straight_rod(
            softrobot_config.num_elements,
            np.array(softrobot_config.start, dtype=np.float64),
            np.array(softrobot_config.direction, dtype=np.float64),
            np.array(softrobot_config.normal, dtype=np.float64),
            softrobot_config.length,
            softrobot_config.radius,
            softrobot_config.density,
            youngs_modulus=softrobot_config.youngs_modulus,
            shear_modulus=shear_modulus,
        )
        elastica_sim.append(softrobot)

        gravitational_acc = 9.80665
        if enable_gravity:
            acc_gravity = np.array([0.0, 0.0, -gravitational_acc])
            elastica_sim.add_forcing_to(softrobot).using(
                ea.GravityForces,
                acc_gravity=acc_gravity,
            )

        if enable_damping:
            elastica_sim.dampen(softrobot).using(
                ea.AnalyticalLinearDamper,
                damping_constant=softrobot_config.damping_constant,
                time_step=dt,
            )
        if fix_robot_end:
            elastica_sim.constrain(softrobot).using(
                OneEndFixedRod,
                constrained_position_idx=(0, ),
                constrained_director_idx=(0, )
            )

        elastica_sim.finalize()

        return elastica_sim, softrobot

    def _build_mujoco_simulator(
        self,
        gripper: Asset,
        gripper_init_pose: npt.NDArray[np.float64],
        object_configs: Iterable[ObjectArgument],
        dt: int,
        enable_gravity: bool,
        enable_friction: bool,
        enable_damping: bool,
    ) -> tuple[_MujocoSimulator, list[trimesh.Trimesh]]:
        xml_string = self._get_xml_string(
            gripper,
            object_configs,
            dt,
            enable_gravity,
            enable_friction,
            enable_damping,
        )
        mujoco_simulator = _MujocoSimulator(
            xml_string,
            gripper_init_pose=gripper_init_pose,
        )
        object_meshes = []
        for config in object_configs:
            object_meshes.append(trimesh.load(str(config.asset.value)))
        return mujoco_simulator, object_meshes

    def _get_xml_string(
        self,
        gripper: Asset | None,
        object_configs: Iterable[ObjectArgument],
        dt: int,
        enable_gravity: bool,
        enable_friction: bool,
        enable_damping: bool,
    ) -> str:
        # TODO: no use of config.k, config.nu, and no custom friction param
        mujoco_xml = ET.Element('mujoco', model='objects_scene')
        if gripper is not None:
            ET.SubElement(
                mujoco_xml,
                'include',
                file=str(gripper.value / "config.xml"),
            )
        gravity = "0 0 -98.1" if enable_gravity else "0 0 0"
        ET.SubElement(mujoco_xml, 'option', timestep=f"{dt}", gravity=gravity)

        default = ET.SubElement(mujoco_xml, 'default')
        damping = "1" if enable_damping else "0"
        ET.SubElement(
            default, 'joint', armature="0.1", damping=damping, limited="true"
        )
        ET.SubElement(
            default,
            'geom',
            conaffinity="1",
            condim="3",
            friction="1 0.1 0.1",
        )

        asset = ET.SubElement(mujoco_xml, 'asset')

        worldbody = ET.SubElement(mujoco_xml, 'worldbody')
        object_counter = {}
        for config in object_configs:
            position = config.position
            rotation = config.rotation

            if (name := config.asset.name.lower()) not in object_counter:
                object_counter[name] = 1
            else:
                object_counter[name] += 1
            obj_unique_id = f"{name}_{object_counter[name]}"

            mesh = trimesh.load(str(config.asset.value))
            keep_ratio = isinstance(config.size, (int, float))
            size = [config.size] * 3 if keep_ratio else config.size
            bbox_size = np.abs(mesh.bounds[1] - mesh.bounds[0])
            base_size = [max(bbox_size)] * 3 if keep_ratio else bbox_size
            scale = [i / j if i > 0 else -i for i, j in zip(size, base_size)]
            collision_dir: Path
            collision_dir = config.asset.value.parent / "collision"
            if collision_dir.exists():
                for num, collision_part in enumerate(collision_dir.iterdir()):
                    ET.SubElement(
                        asset,
                        'mesh',
                        name=f"{obj_unique_id}_mesh_{num}",
                        file=str(collision_part),
                        scale=f"{scale[0]} {scale[1]} {scale[2]}",
                    )
            else:
                ET.SubElement(
                    asset,
                    'mesh',
                    name=f"{obj_unique_id}_mesh",
                    file=str(config.asset.value),
                    scale=f"{scale[0]} {scale[1]} {scale[2]}",
                )
            quat = Rotation.from_euler('xyz', rotation, degrees=True).as_quat()
            obj_body = ET.SubElement(
                worldbody,
                'body',
                name=obj_unique_id,
                pos=f"{position[0]} {position[1]} {position[2]}",
                quat=f"{quat[3]} {quat[0]} {quat[1]} {quat[2]}"
            )
            if config.asset != Asset.TABLE:
                ET.SubElement(obj_body, 'joint', type="free")
            if collision_dir.exists():
                for num in range(len(list(collision_dir.iterdir()))):
                    ET.SubElement(
                        obj_body,
                        'geom',
                        name=f"{obj_unique_id}_geom_{num}",
                        type="mesh",
                        mesh=f"{obj_unique_id}_mesh_{num}",
                        density=f"{config.density}",
                        margin=f"{config.collision_tolerance}"
                    )
            else:
                ET.SubElement(
                    obj_body,
                    'geom',
                    name=f"{obj_unique_id}_geom",
                    type="mesh",
                    mesh=f"{obj_unique_id}_mesh",
                    density=f"{config.density}",
                    margin=f"{config.collision_tolerance}"
                )

        ET.SubElement(
            worldbody,
            'geom',
            name="floor",
            type="plane",
            size="5 5 0.1",
            rgba="0.9 0.9 0.9 1",
            condim="3",
            density="0",
            friction="1 0.1 0.1"
        )

        ET.SubElement(mujoco_xml, 'actuator')

        rough_xml = ET.tostring(mujoco_xml, 'utf-8')
        parsed_xml = minidom.parseString(rough_xml)
        pretty_xml = parsed_xml.toprettyxml(indent="  ")

        clean_xml = '\n'.join([
            line for line in pretty_xml.split('\n') if line.strip()
        ])
        return clean_xml

    def _compute_gripper_force_and_torque(
        self,
        tensile_stiffness: float = 0.1,
        rotational_stiffness: float = 10.0,
    ) -> npt.NDArray:
        gripper_pose = self._mujoco_simulator.gripper_joint_pose
        gripper_directions = wxyz_to_directions(gripper_pose[3:])

        tip_directions = self._softrobot.director_collection[..., -1]
        dot_products = np.sum(tip_directions * gripper_directions, axis=-1)
        dot_products = np.clip(dot_products, -1.0, 1.0)
        angles = np.arccos(dot_products)
        cross_products = np.cross(gripper_directions, tip_directions)
        cross_norm = np.linalg.norm(cross_products, axis=-1, keepdims=True)
        torque_axis = cross_products / (cross_norm + 1e-10)
        gripper_torques = rotational_stiffness * angles[:, None] * torque_axis
        gripper_torque = np.sum(gripper_torques, axis=0)
        gripper_local_torque = np.sum(
            gripper_directions * gripper_torque, axis=-1
        )
        tip_force = self._softrobot.internal_forces[..., -1]
        gripper_force = tip_force * tensile_stiffness
        return np.concatenate([gripper_force, gripper_local_torque])

    def step(self, torque: list[Vector3D]) -> None:
        gripper_force_and_torque = self._compute_gripper_force_and_torque()
        toruqe = np.array(torque).transpose(1, 0)
        self._softrobot.external_torques += toruqe
        self._elastica_simulator.step()
        self._mujoco_simulator.step(
            gripper_force_and_torque=gripper_force_and_torque
        )
        gripper_position = self._mujoco_simulator.gripper_joint_pose[:3]
        gripper_velocity = self._mujoco_simulator.gripper_joint_velocity[:3]
        self._softrobot.position_collection[..., -1] = gripper_position
        self._softrobot.velocity_collection[..., -1] = gripper_velocity

    @property
    def _tip_pose(self) -> npt.NDArray[np.float64]:
        quat_wxyz = directions_to_wxyz(
            self._softrobot.director_collection[..., -1]
        )
        return np.concatenate([
            self._softrobot.position_collection[..., -1], quat_wxyz
        ])

    @property
    def object_positions(self) -> list[tuple[float, float, float]]:
        positions = self._mujoco_simulator.body_positions[-self.num_objects:]
        return list(map(tuple, positions.tolist()))

    @property
    def object_rotations(self) -> list[tuple[float, float, float]]:
        rotations = self._mujoco_simulator.body_rotations[-self.num_objects:]
        return list(map(tuple, rotations.tolist()))

    @property
    def gripper_joint_pose(
        self
    ) -> tuple[float, float, float, float, float, float, float]:
        pose = self._mujoco_simulator.gripper_joint_pose
        return tuple(pose.tolist())

    @property
    def gripper_positions(self) -> list[tuple[float, float, float]]:
        positions = self._mujoco_simulator.body_positions[:-self.num_objects]
        return list(map(tuple, positions.tolist()))

    @property
    def gripper_rotations(self) -> list[tuple[float, float, float]]:
        rotations = self._mujoco_simulator.body_rotations[:-self.num_objects]
        return list(map(tuple, rotations.tolist()))

    @property
    def grasp_state(self) -> bool:
        return self._mujoco_simulator.grasp_state

    @property
    def softrobot_element_positions(self) -> list[tuple[float, float, float]]:
        """
        Get the positions of the soft robot elements.
        Returns
        -------
        list[tuple[float, float, float]]
            - List of positions of the soft robot elements.
        """
        element_positions = self._softrobot.position_collection
        return list(map(tuple, element_positions.transpose(1, 0).tolist()))

    @property
    def softrobot_element_lengths(self) -> np.ndarray:
        return self._softrobot.lengths

    @property
    def softrobot_state(self) -> SoftRobotState:
        """
        Get the state of the soft robot.
        Returns
        -------
        SoftRobotState
            - The state of the soft robot.
        """

        element_positions = list(
            map(tuple, self._softrobot.position_collection.transpose(1, 0))
        )
        element_directors = list(
            map(
                lambda elem: tuple(map(tuple, elem)),
                self._softrobot.director_collection.transpose(2, 0, 1)
            )
        )
        element_velocities = list(
            map(tuple, self._softrobot.velocity_collection.transpose(1, 0))
        )
        element_angular_velocities = list(
            map(tuple, self._softrobot.omega_collection.transpose(1, 0))
        )

        return SoftRobotState(
            num_elements=self._softrobot.n_elems,
            element_positions=element_positions,
            element_directors=element_directors,
            element_velocities=element_velocities,
            element_angular_velocities=element_angular_velocities,
            element_lengths=self._softrobot.lengths.tolist(),
        )

    @property
    def object_bboxes(
        self
    ) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float,
                                                                    float]]]:
        bboxes = self._mujoco_simulator.body_bboxes[-self.num_objects:
                                                    ].transpose(0, 2, 1)
        return bboxes.tolist()

    def pick(self, object_index: int = None, tolerance: float = 0.1) -> bool:
        self._mujoco_simulator.gripper_close()

    def place(self) -> None:
        self._mujoco_simulator.gripper_open()

    def has_collision(self, tolerance: float) -> bool:
        element_positions = self._softrobot.position_collection
        element_positions = element_positions.transpose(1, 0)
        bboxes = np.array(self.object_bboxes, dtype=np.float64)
        if len(bboxes) == 0:
            return False
        distances = softrobot_object_bbox_distances(element_positions, bboxes)
        distances -= self._softrobot.radius[0]
        softrobot_collision = np.any(distances < tolerance)
        gripper_collision = self._mujoco_simulator.is_gripper_collision()
        return softrobot_collision or gripper_collision

    def collision_matrix(self) -> list[list[bool]]:
        """
        0 for softrobot, 1 for gripper, 2..n for objects
        """
        # TODO: implement softrobot collision detection
        softrobot_collisions = [False] * (self.num_objects + 1)
        collision_matrix = np.zeros(
            (self.num_objects + 2, self.num_objects + 2), dtype=bool
        )
        for i in range(1, self.num_objects + 2):
            collision_matrix[0, i] = softrobot_collisions[i - 1]
            collision_matrix[i, 0] = softrobot_collisions[i - 1]
        collision_matrix[1:, 1:] = self._mujoco_simulator.collision_matrix()
        return collision_matrix.tolist()
