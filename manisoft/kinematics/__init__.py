"""Kinematic models and coordinate adapters for ManiSoft."""

from .manisoft import (
    ManiSoftBackboneTarget,
    manisoft_backbone_to_pcs_target,
    softrobot_state_to_pcs_target,
)
from .pcs import PCSConfig, PCSResult, PiecewiseConstantStrain
from .pcs_fitting import PCSFitResult, fit_pcs_to_positions

__all__ = [
    "ManiSoftBackboneTarget",
    "PCSConfig",
    "PCSFitResult",
    "PCSResult",
    "PiecewiseConstantStrain",
    "fit_pcs_to_positions",
    "manisoft_backbone_to_pcs_target",
    "softrobot_state_to_pcs_target",
]
