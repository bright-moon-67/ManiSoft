"""Differentiable model-based control components for ManiSoft."""

from .differentiable_dare import (
    DAREResult,
    dare_residual,
    detectability_diagnostic,
    solve_dare,
    stabilizability_diagnostic,
)
from .koopman_lqr import KoopmanLQRActor, KoopmanLQRActorOutput
from .koopman_lqr_policy import (
    Critic,
    HistoryKoopmanLQRPolicy,
    HistoryKoopmanLQRPolicyOutput,
    initialize_lqr_cost,
)
from .quadratic_cost import LiftedQuadraticCost, physical_to_lifted_cost
from .steady_state_lqr import AffineLQRResult, affine_lqr

__all__ = [
    "AffineLQRResult",
    "DAREResult",
    "KoopmanLQRActor",
    "KoopmanLQRActorOutput",
    "Critic",
    "HistoryKoopmanLQRPolicy",
    "HistoryKoopmanLQRPolicyOutput",
    "initialize_lqr_cost",
    "LiftedQuadraticCost",
    "affine_lqr",
    "dare_residual",
    "detectability_diagnostic",
    "physical_to_lifted_cost",
    "solve_dare",
    "stabilizability_diagnostic",
]
