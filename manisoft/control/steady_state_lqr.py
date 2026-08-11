"""Infinite-horizon affine linear-quadratic regulation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .differentiable_dare import DAREResult, solve_dare


@dataclass
class AffineLQRResult:
    """Solution of an infinite-horizon affine LQR problem."""

    gain: torch.Tensor
    feedforward: torch.Tensor
    value_hessian: torch.Tensor
    value_linear_half: torch.Tensor
    dare: DAREResult


def affine_lqr(
    transition: torch.Tensor,
    control: torch.Tensor,
    state_hessian: torch.Tensor,
    control_hessian: torch.Tensor,
    state_linear: torch.Tensor,
    control_linear: torch.Tensor,
    **dare_kwargs,
) -> AffineLQRResult:
    """Solve infinite-horizon affine LQR.

    Dynamics are ``z+ = A z + B u`` and the stage cost is
    ``z' Q z + u' R u + q' z + r' u``. The returned controller is
    ``u = -K z - d`` and the value is ``z' P z + 2 s' z + c``.
    """

    dare = solve_dare(
        transition,
        control,
        state_hessian,
        control_hessian,
        **dare_kwargs,
    )
    single = dare.P.ndim == 2
    value_hessian = dare.P.unsqueeze(0) if single else dare.P
    gain = dare.gain.unsqueeze(0) if single else dare.gain
    batch = value_hessian.shape[0]

    def expand_matrix(value: torch.Tensor) -> torch.Tensor:
        value = value.unsqueeze(0) if value.ndim == 2 else value
        return value.to(value_hessian.dtype).expand(batch, -1, -1)

    transition_b, control_b, state_hessian_b, control_hessian_b = map(
        expand_matrix,
        (transition, control, state_hessian, control_hessian),
    )
    state_linear_b = (
        state_linear.unsqueeze(0)
        if state_linear.ndim == 1
        else state_linear
    ).to(value_hessian.dtype)
    control_linear_b = (
        control_linear.unsqueeze(0)
        if control_linear.ndim == 1
        else control_linear
    ).to(value_hessian.dtype)
    state_linear_b = state_linear_b.expand(batch, -1)
    control_linear_b = control_linear_b.expand(batch, -1)
    state_size = transition_b.shape[-1]
    action_size = control_b.shape[-1]
    if state_linear_b.shape != (batch, state_size):
        raise ValueError("state_linear must have shape [batch, state_dim]")
    if control_linear_b.shape != (batch, action_size):
        raise ValueError(
            "control_linear must have shape [batch, action_dim]"
        )

    closed_loop = transition_b - control_b @ gain
    identity = torch.eye(
        state_size,
        dtype=value_hessian.dtype,
        device=value_hessian.device,
    ).expand(batch, state_size, state_size)
    right_hand_side = 0.5 * (
        state_linear_b
        - (gain.mT @ control_linear_b.unsqueeze(-1)).squeeze(-1)
    )
    value_linear_half = torch.linalg.solve(
        identity - closed_loop.mT,
        right_hand_side.unsqueeze(-1),
    ).squeeze(-1)
    control_system = (
        control_hessian_b
        + control_b.mT @ value_hessian @ control_b
    )
    feedforward = torch.linalg.solve(
        control_system,
        control_b.mT @ value_linear_half.unsqueeze(-1)
        + 0.5 * control_linear_b.unsqueeze(-1),
    ).squeeze(-1)
    if not (
        torch.isfinite(value_linear_half).all()
        and torch.isfinite(feedforward).all()
    ):
        raise FloatingPointError("Affine LQR produced NaN or Inf")

    return AffineLQRResult(
        gain=gain[0] if single else gain,
        feedforward=feedforward[0] if single else feedforward,
        value_hessian=(
            value_hessian[0] if single else value_hessian
        ),
        value_linear_half=(
            value_linear_half[0] if single else value_linear_half
        ),
        dare=dare,
    )
