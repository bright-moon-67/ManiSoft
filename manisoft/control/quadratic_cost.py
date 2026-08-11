"""Mappings between physical and Koopman-space quadratic costs."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LiftedQuadraticCost:
    """Quadratic and affine stage-cost terms in Koopman coordinates."""

    state_hessian: torch.Tensor
    control_hessian: torch.Tensor
    state_linear: torch.Tensor
    control_linear: torch.Tensor


def physical_to_lifted_cost(
    readout: torch.Tensor,
    stage_hessian_diag: torch.Tensor,
    stage_linear: torch.Tensor,
    state_dim: int,
) -> LiftedQuadraticCost:
    """Map a diagonal cost on ``[physical_state, control]`` to a lift.

    The readout follows ``x = C z``. Therefore a physical state cost
    ``x' diag(q_x) x + p_x' x`` becomes
    ``z' C' diag(q_x) C z + (p_x C)' z``.
    """

    if readout.ndim != 2:
        raise ValueError("readout must be a rank-2 matrix")
    if not 0 < state_dim <= stage_hessian_diag.shape[-1]:
        raise ValueError("state_dim does not match the stage cost")
    if stage_hessian_diag.shape != stage_linear.shape:
        raise ValueError("quadratic and linear stage terms must match")
    if readout.shape[0] != state_dim:
        raise ValueError("readout row count must equal state_dim")

    q_x = stage_hessian_diag[..., :state_dim]
    q_u = stage_hessian_diag[..., state_dim:]
    p_x = stage_linear[..., :state_dim]
    p_u = stage_linear[..., state_dim:]
    state_hessian = readout.mT @ torch.diag_embed(q_x) @ readout
    control_hessian = torch.diag_embed(q_u)
    state_linear = p_x @ readout
    return LiftedQuadraticCost(
        state_hessian=state_hessian,
        control_hessian=control_hessian,
        state_linear=state_linear,
        control_linear=p_u,
    )
