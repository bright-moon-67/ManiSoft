import numpy as np

from ...registry import ENVIRONMENTS
from ..vlm_env import VisionLanguageManipulationEnvironment


@ENVIRONMENTS.register()
class ARREnvironment(VisionLanguageManipulationEnvironment):

    def __init__(self, *args, object_a_id: int, object_b_id: int, **kwargs):
        super().__init__(*args, **kwargs)
        self._object_a_id = object_a_id
        self._object_b_id = object_b_id
        self._table_height = self._backend.object_positions[self._object_a_id
                                                            ][2]
        self._object_b_original_pos = self._backend.object_positions[
            self._object_b_id]

    def is_finished(
        self, thresholds: tuple[float, ...] = (0.15, 0.05, 0.1)
    ) -> bool:
        object_a_positions = np.array(
            self._backend.object_positions[self._object_a_id]
        )
        object_b_positions = np.array(
            self._backend.object_positions[self._object_b_id]
        )
        object_a_bbox = np.array(
            self._backend.object_bboxes[self._object_a_id]
        )
        object_b_bbox = np.array(
            self._backend.object_bboxes[self._object_b_id]
        )
        gripper_state = np.array(self._backend.grasp_state)
        on_left = object_a_bbox[0, 1] < object_b_bbox[0, 0]
        in_line = ((object_a_bbox[1, 0] < object_b_bbox[1, 1]) &
                   (object_b_bbox[1, 0] < object_a_bbox[1, 1]))
        close_enough = abs(object_a_bbox[0, 1]
                           - object_b_bbox[0, 0]) < thresholds[0]
        on_table = abs(object_a_positions[2]
                       - self._table_height) < thresholds[1]
        object_b_still = np.linalg.norm(
            object_b_positions - np.array(self._object_b_original_pos)
        ) < thresholds[2]
        return on_left and in_line and close_enough and on_table and not gripper_state and object_b_still

    def compute_metrics(
        self,
        thresholds: tuple[float, ...] = (0.15, 0.05, 0.1),
        history: dict | None = None
    ) -> dict[str, float]:
        if history is None:
            assert self._record_mode, "None history only allowed in record mode."
            history = self.history
        else:
            print("History provided, using provided history for metrics.")

        object_a_positions = np.array(history["object_positions"]
                                      )[:, self._object_a_id]
        object_b_positions = np.array(history["object_positions"]
                                      )[:, self._object_b_id]
        object_a_bbox = np.array(history["object_bboxes"])[:,
                                                           self._object_a_id]
        object_b_bbox = np.array(history["object_bboxes"])[:,
                                                           self._object_b_id]
        gripper_state = np.array(history["gripper_states"])
        on_left = object_a_bbox[:, 0, 1] < object_b_bbox[:, 0, 0]
        in_line = ((object_a_bbox[:, 1, 0] < object_b_bbox[:, 1, 1]) &
                   (object_b_bbox[:, 1, 0] < object_a_bbox[:, 1, 1]))
        close_enough = np.abs(object_a_bbox[:, 0, 1]
                              - object_b_bbox[:, 0, 0]) < thresholds[0]
        on_table = np.abs(object_a_positions[:, 2]
                          - self._table_height) < thresholds[1]
        object_b_still = np.linalg.norm(
            object_b_positions[-1] - object_b_positions[0]
        ) < thresholds[2]
        success_array = (
            on_left & in_line & close_enough & on_table
            & (~gripper_state) & object_b_still
        )
        success = np.any(success_array)
        success_step = np.where(success_array)[0][0] if success else -1
        return {
            "success": bool(success),
            "success_step": int(success_step),
        }
