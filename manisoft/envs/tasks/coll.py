import numpy as np

from ...registry import ENVIRONMENTS
from ..vlm_env import VisionLanguageManipulationEnvironment


@ENVIRONMENTS.register()
class COLLEnvironment(VisionLanguageManipulationEnvironment):
    """Environment for the 'put object in basket' task."""

    def __init__(self, *args, basket_id: int = 2, **kwargs):
        super().__init__(*args, **kwargs)
        self._basket_id = basket_id

    def is_finished(self, tolerance=None):
        target_object_position = self._backend.object_positions[
            self._target_object_id]
        basket_bbox = self._backend.object_bboxes[self._basket_id]
        gripper_open = not self._backend.grasp_state
        in_x = (target_object_position[0] > basket_bbox[0][0]
                ) and (target_object_position[0] < basket_bbox[0][1])
        in_y = (target_object_position[1] > basket_bbox[1][0]
                ) and (target_object_position[1] < basket_bbox[1][1])
        in_z = target_object_position[2] < basket_bbox[2][1]
        return in_x and in_y and in_z and gripper_open

    def compute_metrics(
        self,
        thresholds: tuple[float, ...] = None,
        history: dict | None = None,
    ):
        if history is None:
            history = self.history

        object_positions = np.array(history["object_positions"])
        target_object_postions = object_positions[:, self._target_object_id]
        gripper_states = np.array(history["gripper_states"])
        basket_bboxes = np.array(history["object_bboxes"])[:, self._basket_id]
        in_x = ((target_object_postions[:, 0] > basket_bboxes[:, 0, 0])
                & (target_object_postions[:, 0] < basket_bboxes[:, 0, 1]))
        in_y = ((target_object_postions[:, 1] > basket_bboxes[:, 1, 0])
                & (target_object_postions[:, 1] < basket_bboxes[:, 1, 1]))
        in_z = (target_object_postions[:, 2] < basket_bboxes[:, 2, 1])
        state_list = (in_x & in_y & in_z) & (~gripper_states)
        success = np.any(state_list)
        success_step = np.where(state_list)[0][0] if success else -1
        return {
            "success": bool(success),
            "success_step": int(success_step),
        }
