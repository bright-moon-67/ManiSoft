from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
import numpy.typing as npt


class PolicyAgent(ABC):

    def __init__(self, model_dir: Path, device: str):
        self.model_dir = model_dir
        self.device = device

    @abstractmethod
    def prepare_model(self):
        """
        Load the model weights and move the model to the target device.
        """
        pass

    @abstractmethod
    def predict_actions(
        self,
        image: npt.NDArray[np.uint8],
        instruction: str,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """
        Predict an action sequence from the current observation image and
        the language instruction.

        Returns:
            tuple[npt.NDArray, npt.NDArray]:
                - `actions`: Either a joint-torque sequence with shape
                  `[N, 60]` (`60 = 20 * 3`, representing torques for
                  20 segments), or a control-point sequence with shape
                  `[N, 18]` (`18 = 6 * 3`, representing torques for
                  6 control points).
                - `grippers`: A binary sequence of length `N`, where `1`
                  means `pick` and `0` means `place`.
        """
        pass
