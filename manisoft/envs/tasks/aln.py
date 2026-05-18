import numpy as np

from ...registry import ENVIRONMENTS
from ..vlm_env import VisionLanguageManipulationEnvironment


@ENVIRONMENTS.register()
class ALNEnvironment(VisionLanguageManipulationEnvironment):
    """Environment for the 'adjust object' task."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._initial_rotation = self._backend.object_rotations[
            self._target_object_id]

    def is_finished(self, thresholds: tuple[float, ...] = (0.05, 30)) -> bool:
        pos_ok = np.linalg.norm(
            self._backend.object_positions[self._target_object_id]
            - self._target_position
        ) < thresholds[0]
        rotation = self._backend.object_rotations[
            self._target_object_id][2] - self._initial_rotation[2]
        rotation = (rotation + 180) % 360 - 180  # Normalize to [-180, 180]
        target_angle = self._target_orientation[2]
        target_angle = (target_angle + 180) % 360 - 180
        rot_ok = abs(rotation - target_angle) < thresholds[1]
        return pos_ok and rot_ok

    def compute_metrics(
        self,
        thresholds: tuple[float, ...] = (0.05, 30),
        history: dict | None = None,
    ):
        if history is None:
            history = self.history

        object_positions = np.array(history["object_positions"])
        target_object_positions = object_positions[:, self._target_object_id]
        object_rotations = np.array(history["object_rotations"])
        target_object_angles = object_rotations[:, self._target_object_id, 2]
        delta_angles = target_object_angles - self._initial_rotation[2]
        delta_angles = (delta_angles + 180) % 360 - 180
        target_angle = (self._target_orientation[2] + 180) % 360 - 180
        pos_diffs = np.linalg.norm(
            target_object_positions - self._target_position, axis=1
        )
        rot_diffs = np.abs(delta_angles - target_angle)
        state_list = (pos_diffs < thresholds[0]) & (rot_diffs < thresholds[1])
        success = np.any(state_list)
        success_step = np.where(state_list)[0][0] if success else -1
        return {
            "success": bool(success),
            "success_step": int(success_step),
            "min_pos_diff": float(np.min(pos_diffs)),
            "min_rot_diff": float(np.min(rot_diffs)),
        }
