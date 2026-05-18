import numpy as np

from ...registry import ENVIRONMENTS
from ..vlm_env import VisionLanguageManipulationEnvironment


@ENVIRONMENTS.register()
class STKEnvironment(VisionLanguageManipulationEnvironment):

    def __init__(
        self,
        *args,
        bigger_bowl_id: int = 1,
        smaller_bowl_id: int = 2,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self._smaller_bowl_id = smaller_bowl_id
        self._bigger_bowl_id = bigger_bowl_id

    def is_finished(self, tolerance=None):
        smaller_bowl_position = self._backend.object_positions[
            self._smaller_bowl_id]
        bigger_bowl_bbox = self._backend.object_bboxes[self._bigger_bowl_id]
        gripper_open = not self._backend.grasp_state
        in_x = (smaller_bowl_position[0] > bigger_bowl_bbox[0][0]
                ) and (smaller_bowl_position[0] < bigger_bowl_bbox[0][1])
        in_y = (smaller_bowl_position[1] > bigger_bowl_bbox[1][0]
                ) and (smaller_bowl_position[1] < bigger_bowl_bbox[1][1])
        in_z = smaller_bowl_position[2] < bigger_bowl_bbox[2][1]
        return in_x and in_y and in_z and gripper_open

    def compute_metrics(
        self,
        thresholds: tuple[float, ...] = None,
        history: dict | None = None,
    ):
        if history is None:
            history = self.history

        object_positions = np.array(history["object_positions"])
        smaller_bowl_postions = object_positions[:, self._smaller_bowl_id]
        gripper_states = np.array(history["gripper_states"])
        bigger_bowl_bboxes = np.array(history["object_bboxes"]
                                      )[:, self._bigger_bowl_id]
        in_x = ((smaller_bowl_postions[:, 0] > bigger_bowl_bboxes[:, 0, 0])
                & (smaller_bowl_postions[:, 0] < bigger_bowl_bboxes[:, 0, 1]))
        in_y = ((smaller_bowl_postions[:, 1] > bigger_bowl_bboxes[:, 1, 0])
                & (smaller_bowl_postions[:, 1] < bigger_bowl_bboxes[:, 1, 1]))
        in_z = (smaller_bowl_postions[:, 2] < bigger_bowl_bboxes[:, 2, 1])
        state_list = (in_x & in_y & in_z) & (~gripper_states)
        success = np.any(state_list)
        success_step = np.where(state_list)[0][0] if success else -1
        return {
            "success": bool(success),
            "success_step": int(success_step),
        }
