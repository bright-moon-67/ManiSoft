from pathlib import Path

import numpy as np

from ..registry import POLICIES
from .base import PolicyAgent


@POLICIES.register()
class DummyPolicy(PolicyAgent):

    def __init__(self, model_dir: Path, device: str):
        self.model_dir = model_dir
        self.device = device

    def prepare_model(self):
        # Load your model from self.model_dir onto self.device here.
        pass

    def predict_actions(self, image, instruction):
        # Return either:
        # 1) joint torques with shape [N, 60], or
        # 2) muscle control points with shape [N, 18].
        # grippers should be a sequence of 0/1 flags with length N.
        actions = np.zeros((10, 18), dtype=np.float32)
        grippers = np.zeros((10, ), dtype=np.int64)
        return actions, grippers
