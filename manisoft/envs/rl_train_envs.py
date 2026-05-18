from abc import ABC
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from elastica._calculus import _isnan_check
from liegroups import SE3
from matplotlib import animation
from tqdm import tqdm

from ..arguments import Vector3D
from ..muscle import SplineMuscle
from ..registry import ENVIRONMENTS
from ..utils import Rotation, compute_rotation_matrix
from .base_envs import BaseEnvironment, RLTrainProtocol


class RLTrainEvalEnvironment(BaseEnvironment, RLTrainProtocol, ABC):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._recording = False
        self.history = None

    @contextmanager
    def record_mode(self):
        self._recording = True
        if self.history is None:
            self.history = []
        try:
            yield
        finally:
            self._recording = False

    def compute_metrics(self) -> dict:
        pass

    def set_thresholds(self, thresholds: tuple[float]) -> None:
        self.thresholds = thresholds

    def visualize(self, output_path: Path) -> None:
        """
        Visualizes the current state of the environment.
        This method should be implemented by the subclass.
        """


@ENVIRONMENTS.register()
class TargetPoseTrainEnv(RLTrainEvalEnvironment):

    NAN_PENALTY: float = -10000
    CLOSE_BONUS_THRESHOLD: float = 0.1
    CLOSE_BONUS: float = 0.5
    PRECISE_BONUS_THRESHOLD: float = 0.05
    PRECISE_BONUS: float = 1.5

    rod_positions: npt.NDArray[np.float64]
    invalid_values_condition: bool
    state: npt.NDArray[np.float64]
    invalid_values_condition_state: bool

    def __init__(
        self,
        *args,
        boundary: list[float],
        muscle_scale: float = 75.0,
        target_pose=None,
        global_weight: float = 1.0,
        relative_weight: float = 1.0,
        reward_change_threshold: float = 0.02,
        reward_change_weight: float = 1.0,
        rng: np.random.Generator = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.number_of_control_points = 6
        self.obs_state_points = 10
        self.boundary = boundary
        self.global_weight = global_weight
        self.relative_weight = relative_weight
        self.reward_change_threshold = reward_change_threshold
        self.reward_change_weight = reward_change_weight
        self.thresholds = None
        self.metrics = {}
        self.history_residue = 1

        if target_pose is None:
            self.target_position, self.target_rotation = (
                self._sample_target_pose(boundary, rng)
            )
        self.target_tip_orientation = np.array(
            Rotation.from_euler(self.target_rotation).to_wxyz()
        )
        self.target_pose = np.zeros((4, 4))
        self.target_pose[:3, :3] = Rotation.from_euler(self.target_rotation
                                                       ).to_matrix()
        self.target_pose[:3, 3] = self.target_position.T
        self.target_pose[-1, -1] = 1

        self.muscle = SplineMuscle(
            robot_length=sum(self._backend.softrobot_state.element_lengths),
            robot_num_elements=self._backend.softrobot_state.num_elements,
            number_of_control_points=6,
            muscle_torque_scale=muscle_scale,
        )

    def _sample_target_pose(
        self,
        boundary: list[float],
        rng: np.random.Generator | None,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        if rng is None:
            rng = np.random
        if isinstance(self.boundary[0], list):
            if isinstance(rng, np.random.Generator):
                boundary = rng.choice(self.boundary)
            else:
                idx = np.random.randint(0, len(self.boundary))
                boundary = self.boundary[idx]
        else:
            boundary = self.boundary

        target_x = rng.uniform(boundary[0], boundary[1])
        target_y = rng.uniform(boundary[2], boundary[3])
        target_z = rng.uniform(boundary[4], boundary[5])
        print("Target position:", target_x, target_y, target_z)
        position = np.array([target_x, target_y, target_z])

        theta_x = rng.uniform(boundary[6], boundary[7])
        theta_y = rng.uniform(boundary[8], boundary[9])
        theta_z = rng.uniform(boundary[10], boundary[11])
        rotation = np.array([theta_x, theta_y, theta_z])
        print(rotation)

        return position, rotation

    def _get_state(self) -> npt.NDArray[np.float64]:
        rod_state = np.array(self._backend.softrobot_state.element_positions
                             ).transpose(1, 0)
        rod_x = rod_state[0]
        rod_y = rod_state[1]
        rod_z = rod_state[2]

        num_elements = self._backend.softrobot_state.num_elements
        sample_step = num_elements // self.obs_state_points
        rod_compact_state = np.concatenate((
            rod_x[0:len(rod_x) + 1:sample_step],
            rod_y[0:len(rod_y) + 1:sample_step],
            rod_z[0:len(rod_z) + 1:sample_step],
        ))

        rod_tip_velocity = np.array(
            self._backend.softrobot_state.element_velocities
        ).transpose(1, 0)[..., -1]
        rod_tip_velocity_norm = np.array([np.linalg.norm(rod_tip_velocity)])
        with np.errstate(invalid='ignore'):
            rod_tip_velocity_dir = np.where(
                rod_tip_velocity_norm != 0,
                rod_tip_velocity / rod_tip_velocity_norm,
                0.0,
            )

        self.tip_orientation = np.array(
            self._backend.softrobot_state.element_directors[-1]
        )
        if _isnan_check(self.tip_orientation):
            self.tip_orientation = np.full((4, ), np.nan)
            self.tip_pose = np.full((4, 4), np.nan)
        else:
            self.tip_orientation = np.array(
                Rotation.from_directions(
                    self._backend.softrobot_state.element_directors[-1]
                ).to_wxyz()
            )
            self.tip_pose = np.zeros((4, 4))
            self.tip_pose[:3, :3] = Rotation.from_wxyz(self.tip_orientation
                                                       ).to_matrix()
            self.tip_pose[:3, 3] = np.array(
                self._backend.softrobot_state.element_positions[-1]
            ).T
            self.tip_pose[-1, -1] = 1

        target_state = self.target_position
        target_velocity = np.zeros(3)
        target_velocity_norm = np.array([np.linalg.norm(target_velocity)])
        with np.errstate(invalid='ignore'):
            target_velocity_dir = np.where(
                target_velocity_norm != 0,
                target_velocity / target_velocity_norm,
                0.0,
            )

        state = np.concatenate((
            rod_compact_state,
            rod_tip_velocity_norm,
            rod_tip_velocity_dir,
            self.tip_orientation,
            target_state,
            target_velocity_norm,
            target_velocity_dir,
            self.target_tip_orientation,
        ))

        return state

    def get_patched_state(self) -> npt.NDArray[np.float64]:
        if not hasattr(self, "state") or self.state is None:
            self.state = self._get_state()
        return self.state

    def action_to_torque(
        self,
        action: npt.NDArray[np.float64],
    ) -> list[Vector3D]:
        self.previous_action = action
        torque = self.muscle.activate(
            action.reshape((-1, 3)),
            self._backend.softrobot_state.element_lengths,
        )
        torque = list(map(tuple, torque))
        return torque

    def step(self, torque: list[Vector3D]) -> None:
        super().step(torque)
        self.rod_positions = np.array(
            self._backend.softrobot_state.element_positions
        )
        self.invalid_values_condition = _isnan_check(self.rod_positions)
        self.state = self._get_state()
        self.invalid_values_condition_state = _isnan_check(self.state)
        if self.invalid_values_condition_state:
            self.state = np.zeros(self.state.shape)
        if self._recording:
            self.history.append((
                self._backend.softrobot_state.element_positions,
                self._backend.softrobot_state.element_directors[-1],
                self.tip_pose,
                self.target_position,
                self.target_rotation,
            ))

    def is_finished(self, tolerance: tuple[float]):
        target_pose_se3 = SE3.from_matrix(self.target_pose, normalize=True)
        tip_pose_se3 = SE3.from_matrix(self.tip_pose, normalize=True)
        lie_algo = target_pose_se3.inv().dot(tip_pose_se3).log()
        pos_diff = np.linalg.norm(lie_algo[:3])
        rot_diff = np.linalg.norm(lie_algo[3:])
        return pos_diff < tolerance[0] and rot_diff < tolerance[1]

    def _check_invalid_state(self) -> float | None:
        if self.invalid_values_condition:
            print(" Nan detected in the position, exiting simulation now")
            return self.NAN_PENALTY
        if self.invalid_values_condition_state:
            print(
                " Nan detected in the state other than position data, "
                "exiting simulation now"
            )
            return self.NAN_PENALTY
        return None

    def _compute_pose_reward(
        self,
    ) -> tuple[float, float, float]:
        target_pose_se3 = SE3.from_matrix(self.target_pose, normalize=True)
        tip_pose_se3 = SE3.from_matrix(self.tip_pose, normalize=True)
        lie_algo = target_pose_se3.inv().dot(tip_pose_se3).log()
        pos_diff = np.linalg.norm(lie_algo[:3])
        rot_diff = np.linalg.norm(lie_algo[3:])
        weighted_lie_algo = self.global_weight * np.concatenate(
            (lie_algo[:3], lie_algo[3:] * self.relative_weight), axis=-1
        )
        residue = np.linalg.norm(weighted_lie_algo)

        reward_dist = -residue
        if np.isclose(residue, 0.0, atol=self.CLOSE_BONUS_THRESHOLD).all():
            reward_dist += self.CLOSE_BONUS
        if np.isclose(residue, 0.0, atol=self.PRECISE_BONUS_THRESHOLD).all():
            reward_dist += self.PRECISE_BONUS

        if residue < self.reward_change_threshold:
            direction = 1 if residue < self.history_residue else -1
            reward_change = direction * self.reward_change_weight
        else:
            reward_change = 0
        self.history_residue = residue

        reward = reward_dist + reward_change
        if self.current_step >= self.max_step:
            if reward > 0:
                print(
                    f" Reward greater than 0! Reward: {reward:.3f}, "
                    f"pos_diff: {pos_diff:.3f}, rot_diff: {rot_diff:.3f}, "
                    f"Residue: {residue:.3f} -- {reward_dist:.3f} {reward_change:.3f}"
                )
            else:
                print(
                    f" Finished simulation. Reward: {reward:.3f}, "
                    f"pos_diff: {pos_diff:.3f}, rot_diff: {rot_diff:.3f}, "
                    f"Residue: {residue:.3f} -- {reward_dist:.3f} "
                )
        return reward, pos_diff, rot_diff

    @property
    def reward(self):
        penalty = self._check_invalid_state()
        if penalty is not None:
            return penalty
        reward, _, _ = self._compute_pose_reward()
        return reward

    @property
    def terminated(self, tolerance: float = 0.05) -> bool:
        return (
            self.invalid_values_condition
            or self.invalid_values_condition_state
            or self.current_step >= self.max_step
        )

    @property
    def truncated(self) -> bool:
        return False

    def _compute_pose_diffs(
        self,
        history: list,
    ) -> dict[str, npt.NDArray[np.float64]]:
        tip_poses_se3 = [
            SE3.from_matrix(record[2], normalize=True) for record in history
        ]
        target_pose_se3 = SE3.from_matrix(self.target_pose, normalize=True)
        pose_diff = np.array([
            target_pose_se3.inv().dot(pose).log() for pose in tip_poses_se3
        ])
        weighted_pose_diff = self.global_weight * np.concatenate(
            (pose_diff[:, :3], pose_diff[:, 3:] * self.relative_weight),
            axis=-1,
        )
        return {
            "pose_diff_norm": np.linalg.norm(pose_diff, axis=-1),
            "pos_diff_norm": np.linalg.norm(pose_diff[:, :3], axis=-1),
            "rot_diff_norm": np.linalg.norm(pose_diff[:, 3:], axis=-1),
            "weighted_pose_diff_norm": np.linalg.norm(
                weighted_pose_diff, axis=-1
            ),
        }

    def compute_metrics(self) -> dict[str, float]:
        diffs = self._compute_pose_diffs(self.history)
        pose_diff_norm = diffs["pose_diff_norm"]
        pos_diff_norm = diffs["pos_diff_norm"]
        rot_diff_norm = diffs["rot_diff_norm"]
        weighted_pose_diff_norm = diffs["weighted_pose_diff_norm"]

        min_pose_diff_index = np.argmin(pose_diff_norm)
        min_pos_diff_index = np.argmin(pos_diff_norm)
        min_rot_diff_index = np.argmin(rot_diff_norm)
        min_weighted_pose_diff_index = np.argmin(weighted_pose_diff_norm)

        convergence_threshold = 0.1
        converged_indices = np.where(pose_diff_norm <= convergence_threshold
                                     )[0]
        if len(converged_indices) == 0:
            converge_start = min_pos_diff_index
        else:
            converge_start = converged_indices[0]

        self.metrics = {
            "info": {
                "target_pos": list(
                    map(lambda x: round(x, 3), self.target_position)
                ),
                "target_rot": list(
                    map(lambda x: round(x, 3), self.target_rotation)
                ),
            },
            "min_pose_diff": round(
                float(pose_diff_norm[min_pose_diff_index]), 3
            ),
            "min_pose_diff_index": int(min_pose_diff_index),
            "pos_diff_at_min_pose": round(
                float(pos_diff_norm[min_pose_diff_index]), 3
            ),
            "rot_diff_at_min_pose": round(
                float(rot_diff_norm[min_pose_diff_index]), 3
            ),
            "min_pos_diff": round(float(pos_diff_norm[min_pos_diff_index]), 3),
            "min_pos_diff_index": int(min_pos_diff_index),
            "min_rot_diff": round(float(rot_diff_norm[min_rot_diff_index]), 3),
            "min_rot_diff_index": int(min_rot_diff_index),
            "min_weighted_pose_diff": round(
                float(weighted_pose_diff_norm[min_weighted_pose_diff_index]), 3
            ),
            "min_weighted_pose_diff_index": int(min_weighted_pose_diff_index),
            "last_pose_diff": round(float(pose_diff_norm[-1]), 3),
            "last_pos_diff": round(float(pos_diff_norm[-1]), 3),
            "last_rot_diff": round(float(rot_diff_norm[-1]), 3),
            "end_pose_mean": round(
                float(np.mean(pose_diff_norm[converge_start:])), 3
            ),
            "end_pose_std": round(
                float(np.std(pose_diff_norm[converge_start:])), 3
            ),
            "end_pos_mean": round(
                float(np.mean(pos_diff_norm[converge_start:])), 3
            ),
            "end_pos_std": round(
                float(np.std(pos_diff_norm[converge_start:])), 3
            ),
            "end_rot_mean": round(
                float(np.mean(rot_diff_norm[converge_start:])), 3
            ),
            "end_rot_std": round(
                float(np.std(rot_diff_norm[converge_start:])), 3
            ),
        }

        if self.thresholds is not None:
            pos_finished = pos_diff_norm < self.thresholds[0]
            rot_finished = rot_diff_norm < self.thresholds[1]
            good_indices = np.where(pos_finished & rot_finished)[0]
            finished_index = int(good_indices[0]
                                 ) if len(good_indices) > 0 else -1
            self.metrics["finished_index"] = finished_index
            self.metrics["info"]["is_finished"] = str(finished_index != -1)

        return self.metrics

    def _setup_visualization_axes(
        self,
        ax: plt.Axes,
        all_positions: npt.NDArray[np.float64],
    ) -> None:
        x_min, x_max = np.min(all_positions[:, 0]), np.max(all_positions[:, 0])
        y_min, y_max = np.min(all_positions[:, 1]), np.max(all_positions[:, 1])
        z_min, z_max = np.min(all_positions[:, 2]), np.max(all_positions[:, 2])
        max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
        x_extra = (max_range - (x_max - x_min)) / 2
        y_extra = (max_range - (y_max - y_min)) / 2
        z_extra = (max_range - (z_max - z_min)) / 2

        ax.set_xlim(x_min - x_extra, x_max + x_extra)
        ax.set_ylim(y_min - y_extra, y_max + y_extra)
        ax.set_zlim(z_min - z_extra, z_max + z_extra)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Rod Motion with Dynamic Target')

    def _create_animation_artists(
        self,
        ax: plt.Axes,
        rod_states: npt.NDArray[np.float64],
        rod_end_directions: npt.NDArray[np.float64],
        target_positions: npt.NDArray[np.float64],
        target_directions: npt.NDArray[np.float64],
        sphere_radius: float,
        arrow_length: float,
    ) -> dict:
        line, = ax.plot([], [], [], 'r-', lw=2, label='Rod')

        u = np.linspace(0, 2 * np.pi, 20)
        v = np.linspace(0, np.pi, 20)
        sphere_x_base = sphere_radius * np.outer(np.cos(u), np.sin(v))
        sphere_y_base = sphere_radius * np.outer(np.sin(u), np.sin(v))
        sphere_z_base = sphere_radius * np.outer(np.ones_like(u), np.cos(v))

        initial_target_pos = (
            target_positions[0] if len(target_positions) > 0 else [0, 0, 0]
        )
        sphere_surface = ax.plot_surface(
            sphere_x_base + initial_target_pos[0],
            sphere_y_base + initial_target_pos[1],
            sphere_z_base + initial_target_pos[2],
            color='b',
            alpha=0.6,
            label='Target',
        )

        rod_dir_colors = ['g', 'm', 'c']
        rod_dir_labels = ['Rod Normal', 'Rod Binormal', 'Rod Tangent']
        rod_quivers = []
        if len(rod_states) > 0 and len(rod_end_directions) > 0:
            rod_end_pos = rod_states[0, -1, :]
            for i in range(3):
                q = ax.quiver(
                    rod_end_pos[0],
                    rod_end_pos[1],
                    rod_end_pos[2],
                    rod_end_directions[0, i, 0],
                    rod_end_directions[0, i, 1],
                    rod_end_directions[0, i, 2],
                    length=arrow_length,
                    normalize=False,
                    color=rod_dir_colors[i],
                    label=rod_dir_labels[i],
                )
                rod_quivers.append(q)

        target_dir_colors = ['darkgreen', 'darkmagenta', 'darkcyan']
        target_dir_labels = [
            'Target Normal', 'Target Binormal', 'Target Tangent'
        ]
        target_quivers = []
        if len(target_positions) > 0 and len(target_directions) > 0:
            for i in range(3):
                q = ax.quiver(
                    initial_target_pos[0],
                    initial_target_pos[1],
                    initial_target_pos[2],
                    target_directions[0, i, 0],
                    target_directions[0, i, 1],
                    target_directions[0, i, 2],
                    length=arrow_length,
                    normalize=False,
                    color=target_dir_colors[i],
                    label=target_dir_labels[i],
                )
                target_quivers.append(q)

        time_text = ax.text2D(
            0.05, 0.95, '', transform=ax.transAxes, fontsize=12
        )
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))

        return {
            "line": line,
            "sphere_surface": sphere_surface,
            "sphere_x_base": sphere_x_base,
            "sphere_y_base": sphere_y_base,
            "sphere_z_base": sphere_z_base,
            "rod_quivers": rod_quivers,
            "rod_dir_colors": rod_dir_colors,
            "target_quivers": target_quivers,
            "target_dir_colors": target_dir_colors,
            "time_text": time_text,
        }

    def _make_update_frame(
        self,
        ax: plt.Axes,
        artists: dict,
        rod_states: npt.NDArray[np.float64],
        rod_end_directions: npt.NDArray[np.float64],
        target_positions: npt.NDArray[np.float64],
        target_directions: npt.NDArray[np.float64],
        arrow_length: float,
        fps: int,
    ):
        line = artists["line"]
        rod_quivers = artists["rod_quivers"]
        rod_dir_colors = artists["rod_dir_colors"]
        target_quivers = artists["target_quivers"]
        target_dir_colors = artists["target_dir_colors"]
        time_text = artists["time_text"]
        sphere_x_base = artists["sphere_x_base"]
        sphere_y_base = artists["sphere_y_base"]
        sphere_z_base = artists["sphere_z_base"]
        sphere_holder = {"surface": artists["sphere_surface"]}
        time_template = 'Time: %.3fs'

        def init():
            line.set_data([], [])
            line.set_3d_properties([])
            time_text.set_text('')
            return [
                line, sphere_holder["surface"], time_text
            ] + rod_quivers + target_quivers

        def update(frame: int):
            current_rod_pos = rod_states[frame, :, :]
            line.set_data(current_rod_pos[:, 0], current_rod_pos[:, 1])
            line.set_3d_properties(current_rod_pos[:, 2])

            sphere_holder["surface"].remove()
            current_target_pos = target_positions[frame]
            sphere_holder["surface"] = ax.plot_surface(
                sphere_x_base + current_target_pos[0],
                sphere_y_base + current_target_pos[1],
                sphere_z_base + current_target_pos[2],
                color='b',
                alpha=0.6,
            )

            for q in rod_quivers:
                q.remove()
            rod_quivers.clear()
            current_rod_end_pos = current_rod_pos[-1, :]
            current_rod_dirs = rod_end_directions[frame, :, :]
            for i in range(3):
                q = ax.quiver(
                    current_rod_end_pos[0],
                    current_rod_end_pos[1],
                    current_rod_end_pos[2],
                    current_rod_dirs[i, 0],
                    current_rod_dirs[i, 1],
                    current_rod_dirs[i, 2],
                    length=arrow_length,
                    normalize=False,
                    color=rod_dir_colors[i],
                )
                rod_quivers.append(q)

            for q in target_quivers:
                q.remove()
            target_quivers.clear()
            current_target_dirs = target_directions[frame, :, :]
            for i in range(3):
                q = ax.quiver(
                    current_target_pos[0],
                    current_target_pos[1],
                    current_target_pos[2],
                    current_target_dirs[i, 0],
                    current_target_dirs[i, 1],
                    current_target_dirs[i, 2],
                    length=arrow_length,
                    normalize=False,
                    color=target_dir_colors[i],
                )
                target_quivers.append(q)

            time_text.set_text(time_template % (frame / fps))

            return [
                line, sphere_holder["surface"], time_text
            ] + rod_quivers + target_quivers

        return init, update

    def visualize(self, output_path: Path) -> None:
        finished_index = -1
        rod_states = [h[0] for h in self.history[:finished_index]]
        rod_end_directions = [h[1] for h in self.history[:finished_index]]
        target_positions = [h[3] for h in self.history[:finished_index]]
        target_directions = [
            Rotation.from_euler(h[4]).to_directions()
            for h in self.history[:finished_index]
        ]

        fps = 30
        skip = 10
        arrow_length: float = 0.1
        sphere_radius = 0.05

        rod_states = np.array(rod_states)
        rod_end_directions = np.array(rod_end_directions)
        target_positions = np.array(target_positions)
        target_directions = np.array(target_directions)

        assert rod_states.shape[0] == rod_end_directions.shape[0] == target_positions.shape[0] == target_directions.shape[0], \
            f"Timestep mismatch! rod_states: {rod_states.shape[0]}, rod_directions: {rod_end_directions.shape[0]}, " \
            f"target_positions: {target_positions.shape[0]}, target_directions: {target_directions.shape[0]}"
        assert rod_end_directions.shape[-1] == 3 and target_directions.shape[-1] == 3, \
            "All direction vectors must be 3-dimensional!"

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        all_positions = rod_states.reshape(-1, 3)
        all_positions = np.concatenate([
            all_positions, target_positions.reshape(-1, 3)
        ])
        rod_dir_endpoints = (
            rod_states[:, -1, None, :] + rod_end_directions * arrow_length
        )
        target_dir_endpoints = (
            target_positions[:, None, :] + target_directions * arrow_length
        )
        all_positions = np.concatenate([
            all_positions,
            rod_dir_endpoints.reshape(-1, 3),
            target_dir_endpoints.reshape(-1, 3),
        ])

        self._setup_visualization_axes(ax, all_positions)

        artists = self._create_animation_artists(
            ax,
            rod_states,
            rod_end_directions,
            target_positions,
            target_directions,
            sphere_radius,
            arrow_length,
        )

        init_fn, update_fn = self._make_update_frame(
            ax,
            artists,
            rod_states,
            rod_end_directions,
            target_positions,
            target_directions,
            arrow_length,
            fps,
        )

        num_frames = rod_states.shape[0]
        progress_callback = tqdm(
            total=num_frames // skip, desc="Generating frames"
        )

        def update_with_progress(frame: int):
            result = update_fn(frame)
            progress_callback.update(1)
            return result

        anim = animation.FuncAnimation(
            fig,
            update_with_progress,
            frames=range(0, num_frames, skip),
            init_func=init_fn,
            blit=True,
            interval=1000 / fps,
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = animation.FFMpegWriter(
            fps=fps, metadata={'artist': 'DeepSeek'}, bitrate=5000
        )
        anim.save(str(output_path), writer=writer)

        plt.close(fig)
        progress_callback.close()
        return anim
