from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
from stable_baselines3 import SAC

from manisoft.backend.base import SoftRobotState
from manisoft.muscle import SplineMuscle

from ..arguments import Vector3D
from ..registry import ENVIRONMENTS
from ..utils import Rotation, save_pickle
from .base_envs import BaseEnvironment


@ENVIRONMENTS.register()
class VisionLanguageManipulationEnvironment(BaseEnvironment):

    def __init__(
        self,
        *args,
        target_object_id: int | None = None,
        target_position: Vector3D | None = None,
        target_orientation: Vector3D | None = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._target_object_id = target_object_id
        self._target_position = target_position
        self._target_orientation = target_orientation
        if target_orientation is None:
            target_orientation = (0, 0, 0)
            scale = (1, 1, 1)
        else:
            scale = (1, 2, 1)
        if target_position is not None:
            self._renderer.add_surface((
                target_position[0],
                target_position[1],
                target_position[2] + 0.005,
            ), target_orientation, scale)
        self._record_mode = False

    def record(self):
        self._record_mode = True
        self.history = {
            "object_positions": [],
            "object_rotations": [],
            "object_bboxes": [],
            "gripper_positions": [],
            "gripper_rotations": [],
            "gripper_states": [],
            "softrobot_positions": [],
            "softrobot_directions": [],
            "softrobot_velocities": [],
            "softrobot_angular_velocities": [],
            "softrobot_lengths": [],
            "collision_matrix": [],
        }

    def export_history(self, save_path: Path):
        assert self._record_mode, "Not in record mode."
        save_pickle(self.history, save_path)

    def step(self, torque: list[Vector3D]) -> None:
        """
        Perform a simulation step with the given action.
        """
        if self._record_mode:
            self.history["object_positions"].append(
                self._backend.object_positions.copy()
            )
            self.history["object_rotations"].append(
                self._backend.object_rotations.copy()
            )
            self.history["object_bboxes"].append(
                self._backend.object_bboxes.copy()
            )
            self.history["gripper_positions"].append(
                self._backend.gripper_positions.copy()
            )
            self.history["gripper_rotations"].append(
                self._backend.gripper_rotations.copy()
            )
            self.history["gripper_states"].append(self._backend.grasp_state)
            softrobot_state = self._backend.softrobot_state
            self.history["softrobot_positions"].append(
                softrobot_state.element_positions.copy()
            )
            self.history["softrobot_directions"].append(
                softrobot_state.element_directors.copy()
            )
            self.history["softrobot_velocities"].append(
                softrobot_state.element_velocities.copy()
            )
            self.history["softrobot_angular_velocities"].append(
                softrobot_state.element_angular_velocities.copy()
            )
            self.history["softrobot_lengths"].append(
                softrobot_state.element_lengths.copy()
            )
            self.history["collision_matrix"].append(
                self._backend.collision_matrix()
            )
        super().step(torque)

    def pick_place_step(
        self,
        torque: list[Vector3D],
        pick_place: Literal[0, 1],
    ) -> None:
        """
        Perform a simulation step with the given action.
        """
        self.step(torque)
        if pick_place == 1:
            self.pick()
        else:
            self.place()

    def is_finished(self, thresholds: tuple[float, ...] = (0.02, )) -> bool:
        """
        Check if the target object is close enough to the target position.
        """
        return np.linalg.norm(
            np.array(self._backend.object_positions[self._target_object_id])
            - np.array(self._target_position)
        ) < thresholds[0]

    def compute_metrics(
        self,
        thresholds: tuple[float, ...] = (0.05, ),
        history: dict | None = None
    ) -> dict:
        if history is None:
            assert self._record_mode, "None history only allowed in record mode."
            history = self.history
        else:
            print("History provided, using provided history for metrics.")
        target_object_positions = np.array(history["object_positions"]
                                           )[:, self._target_object_id]
        diff = np.linalg.norm(
            target_object_positions - np.array(self._target_position), axis=1
        )
        min_dist = min(diff)
        success = min_dist < thresholds[0]
        success_step = -1 if not success else np.where(diff < thresholds[0]
                                                       )[0][0]
        return {
            "success": bool(success),
            "success_step": int(success_step),
            "min_distance": float(min_dist)
        }

    def pick(self, tolerance: float = 0.01) -> bool:
        """
        Grab the target object if it is within the specified tolerance.
        """
        return self._backend.pick(tolerance=tolerance)

    def place(self) -> None:
        """
        Release the currently grabbed object.
        """
        self._backend.place()

    def is_pick(self) -> bool:
        return self._backend.grasp_state

    def info_current_state(self) -> None:
        """
        Get the task information, including target object ID and position.
        """
        tip_position = np.array(
            self._backend.softrobot_state.element_positions[-1]
        )
        object_position = np.array(
            self._backend.object_positions[self._target_object_id]
        )
        target_position = np.array(self._target_position)
        tip_object_distance = np.linalg.norm(tip_position - object_position)
        tip_target_distance = np.linalg.norm(tip_position - target_position)
        object_target_distance = np.linalg.norm(
            object_position - target_position
        )
        print(
            f"Tip-Object Distance: {tip_object_distance:.4f}, "
            f"Tip-Target Distance: {tip_target_distance:.4f}, "
            f"Object-Target Distance: {object_target_distance:.4f}"
        )


@ENVIRONMENTS.register()
class VLMEnvironmentForExecutorControl(VisionLanguageManipulationEnvironment):

    def __init__(
        self,
        *args,
        model_path: str | Path,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.model = SAC.load(str(model_path))
        self.muscle = SplineMuscle(
            robot_length=1.0,
            robot_num_elements=20,
            number_of_control_points=6,
            muscle_torque_scale=30,
        )
        self.historys = {
            "states": [],
            "torques": [],
            "softrobot_actions": [],
            "gripper_actions": [],
        }

    def switch_model(self, model_path: str | Path) -> None:
        self.model = SAC.load(str(model_path), seed=42)

    @property
    def object_positions(self):
        return self._backend.object_positions

    @property
    def object_rotations(self):
        return self._backend.object_rotations

    @property
    def object_bboxes(self):
        return self._backend.object_bboxes

    def _patch_state(
        self,
        target_position: npt.NDArray[np.float32],
        target_orientation: npt.NDArray[np.float32],
        softrobot_state: SoftRobotState,
    ) -> npt.NDArray[np.float32]:
        obs_state_points = 10
        rod_state = softrobot_state.element_positions
        rod_state = np.array(rod_state).transpose(1, 0)
        r_s_a = rod_state[0]
        r_s_b = rod_state[1]
        r_s_c = rod_state[2]
        num_points = int(20 / obs_state_points)
        rod_compact_state = np.concatenate((
            r_s_a[0:len(r_s_a) + 1:num_points],
            r_s_b[0:len(r_s_b) + 1:num_points],
            r_s_c[0:len(r_s_b) + 1:num_points],
        ))
        rod_compact_velocity = np.array(softrobot_state.element_velocities
                                        ).transpose(1, 0)[..., -1]
        rod_compact_velocity_norm = np.array([
            np.linalg.norm(rod_compact_velocity)
        ])
        with np.errstate(invalid='ignore'):
            rod_compact_velocity_dir = np.where(
                rod_compact_velocity_norm != 0,
                rod_compact_velocity / rod_compact_velocity_norm,
                0.0,
            )
        tip_orientation = np.array(
            Rotation.from_directions(softrobot_state.element_directors[-1]
                                     ).to_wxyz()
        )
        sphere_compact_state = target_position
        sphere_compact_velocity = np.zeros(3)
        sphere_compact_velocity_norm = np.array([
            np.linalg.norm(sphere_compact_velocity)
        ])
        with np.errstate(invalid='ignore'):
            sphere_compact_velocity_dir = np.where(
                sphere_compact_velocity_norm != 0,
                sphere_compact_velocity / sphere_compact_velocity_norm,
                0.0,
            )
        target_tip_orientation = np.array(
            Rotation.from_euler(target_orientation).to_wxyz()
        )
        state = np.concatenate((
            rod_compact_state,
            rod_compact_velocity_norm,
            rod_compact_velocity_dir,
            tip_orientation,
            sphere_compact_state,
            sphere_compact_velocity_norm,
            sphere_compact_velocity_dir,
            target_tip_orientation,
        ))
        return state

    def _check_arrive(
        self,
        current: npt.NDArray[np.float32],
        target: npt.NDArray[np.float32],
        threshold: float = 0.02,
    ) -> bool:
        return np.linalg.norm(current - target) < threshold

    def muscle_step(self, action: npt.NDArray):
        _, softrobot_state = self.get_state(False)

        softrobot_positions = softrobot_state.element_positions
        softrobot_directions = softrobot_state.element_directors
        softrobot_velocities = softrobot_state.element_velocities
        softrobot_angular_velocities = softrobot_state.element_angular_velocities
        softrobot_lengths = softrobot_state.element_lengths
        gripper_positions = self._backend.gripper_positions \
            if self.has_gripper else []
        gripper_rotations = self._backend.gripper_rotations \
            if self.has_gripper else []
        object_positions = self._backend.object_positions
        object_rotations = self._backend.object_rotations

        self.historys["states"].append((
            self.current_step, softrobot_positions, softrobot_directions,
            softrobot_velocities, softrobot_angular_velocities,
            softrobot_lengths, gripper_positions, gripper_rotations,
            object_positions, object_rotations
        ))

        torque = self.muscle.activate(action, softrobot_lengths)
        self.historys["torques"].append(torque.tolist())
        self.historys["softrobot_actions"].append(action.tolist())
        self.historys["gripper_actions"].append(int(self.is_pick()))
        super().step(torque)

    def move_to(
        self,
        position: npt.NDArray,
        orientation: npt.NDArray,
        max_steps: int = -1,
        threshold: float = 0.02,
        check_rotation: bool = False,
    ) -> bool:
        _, softrobot_state = self.get_state(False)
        start_step = self.current_step
        # TODO: softrobot_state of check is before step, must be after
        while (
            not self._check_arrive(
                np.array(softrobot_state.element_positions[-1]),
                position,
                threshold,
            )
        ) or (
            check_rotation and not self._check_arrive(
                np.array(
                    Rotation.from_directions(
                        softrobot_state.element_directors[-1]
                    ).to_euler()
                ), orientation, 10
            )
        ):
            _, softrobot_state = self.get_state(False)
            state = self._patch_state(
                position,
                orientation,
                softrobot_state,
            )
            action, _ = self.model.predict(state, deterministic=True)
            self.muscle_step(action.reshape((-1, 3)))
            if (
                max_steps > 0 and (self.current_step - start_step) >= max_steps
            ) or self.current_step > self.max_step:
                return False
        return True

    def keep_still(
        self,
        steps: int,
        position: npt.NDArray | None = None,
        orientation: npt.NDArray | None = None,
    ) -> bool:
        _, softrobot_state = self.get_state(False)
        if position is None:
            position = np.array(softrobot_state.element_positions[-1])
        if orientation is None:
            orientation = np.array(
                Rotation.from_directions(
                    softrobot_state.element_directors[-1]
                ).to_euler()
            )
        # assert self._check_arrive(
        #     np.array(softrobot_state.element_positions[-1]), position
        # ), "The robot tip is not at the target position."
        for _ in range(steps):
            _, softrobot_state = self.get_state(False)
            state = self._patch_state(
                position,
                orientation,
                softrobot_state,
            )
            action, _ = self.model.predict(state, deterministic=True)
            self.muscle_step(action.reshape((-1, 3)))
            if self.current_step > self.max_step:
                break
        return self._check_arrive(
            np.array(softrobot_state.element_positions[-1]), position
        )

    def relax(self, steps: int) -> bool:
        zero_action = np.array([[0.0, 0.0, 0.0]] * 6)
        for _ in range(steps):
            self.muscle_step(zero_action.reshape((-1, 3)))
            if self.current_step > self.max_step:
                break
        return True

    def reset_target_position(
        self,
        position: Vector3D,
        rotation: Vector3D | None = None,
    ) -> None:
        self._target_position = position
        import bpy
        if rotation is not None:
            bpy.data.objects["TargetPlane"
                             ].rotation_euler = Rotation.from_euler(
                                 rotation
                             ).to_euler(False)
        bpy.data.objects["TargetPlane"].location = (
            position[0], position[1], position[2] + 0.005
        )

    def render(self, output_dir: Path, render_interval: int) -> None:
        if self._renderer is None:
            return
        for i, history in enumerate(self.historys["states"]):
            if i % render_interval != 0:
                continue
            current_step, softrobot_positions, _, _, _, _, gripper_positions, gripper_rotations, object_positions, object_rotations = history
            image_name = f"step_{{:0{len(str(self.max_step))}d}}".format(
                int(current_step)
            )
            _ = self._renderer.render(
                softrobot_positions,
                gripper_positions + object_positions,
                gripper_rotations + object_rotations,
                output_dir,
                image_name,
            )
