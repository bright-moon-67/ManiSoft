"""Neural cost-map actor with a differentiable Koopman LQR layer."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn

from .differentiable_dare import (
    detectability_diagnostic,
    stabilizability_diagnostic,
)
from .quadratic_cost import physical_to_lifted_cost
from .steady_state_lqr import affine_lqr


def _activation(name: str) -> type[nn.Module]:
    choices = {
        "gelu": nn.GELU,
        "relu": nn.ReLU,
        "silu": nn.SiLU,
        "tanh": nn.Tanh,
    }
    try:
        return choices[name.lower()]
    except KeyError as error:
        raise ValueError(
            f"Unsupported actor activation {name!r}"
        ) from error


def _mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int,
    activation: str,
) -> nn.Sequential:
    dimensions = [int(input_dim), *map(int, hidden_dims)]
    layers: list[nn.Module] = []
    activation_type = _activation(activation)
    for input_size, output_size in zip(
        dimensions[:-1],
        dimensions[1:],
    ):
        layers.extend(
            (
                nn.Linear(input_size, output_size),
                activation_type(),
            )
        )
    layers.append(nn.Linear(dimensions[-1], int(output_dim)))
    return nn.Sequential(*layers)


def _zero_final_layer(network: nn.Sequential) -> None:
    final = network[-1]
    if not isinstance(final, nn.Linear):
        raise TypeError("Expected the final network layer to be linear")
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)


def _smooth_action_bound(
    action: torch.Tensor,
    limit: float | None,
) -> torch.Tensor:
    if limit is None:
        return action
    return float(limit) * torch.tanh(action / float(limit))


@dataclass
class KoopmanLQRActorOutput:
    """Output and controller diagnostics for one actor evaluation."""

    action: torch.Tensor
    raw_action: torch.Tensor
    quadratic_diagonal: torch.Tensor
    linear_term: torch.Tensor
    state_hessian: torch.Tensor
    control_hessian: torch.Tensor
    gain: torch.Tensor
    feedforward: torch.Tensor
    value_hessian: torch.Tensor
    closed_loop_spectral_radius: torch.Tensor | None
    solver_retry_used: torch.Tensor
    solver_fallback_used: torch.Tensor


class KoopmanLQRActor(nn.Module):
    r"""Map a Koopman state and optional context to an affine LQR action.

    The frozen controlled Koopman dynamics and physical readout are
    ``z+ = A z + B u`` and ``x = C z``. A cost-map MLP emits positive
    diagonal quadratic weights and signed affine terms for ``[x, u]``:

    ``x' Q_x x + u' R u + q_x' x + r' u``.

    The physical cost is mapped into Koopman coordinates and passed through
    a differentiable infinite-horizon DARE/affine-LQR solve. The resulting
    action is ``u = -K z - d``. Since the cost map is evaluated at every
    state, the effective feedback controller is state-dependent.

    Quadratic log-weights are centered per sample, fixing their geometric
    mean to one. This removes the globally unidentifiable cost scale while
    retaining relative state/control weights.
    """

    def __init__(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        *,
        context_dim: int = 0,
        hidden_dims: Sequence[int] = (128,),
        activation: str = "gelu",
        quadratic_log_scale: float = 1.5,
        linear_scale: float = 10.0,
        dare_tolerance: float = 1e-7,
        dare_max_iterations: int = 200,
        dare_jitter: float = 1e-9,
        max_action: float | None = None,
        check_stabilizable: bool = True,
        check_detectable: bool = True,
    ) -> None:
        super().__init__()
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError("A must be a square matrix")
        lifted_dim = A.shape[0]
        if lifted_dim < 1:
            raise ValueError("A must have a positive state dimension")
        if B.ndim != 2 or B.shape[0] != lifted_dim:
            raise ValueError(
                "B must have shape [lifted_dim, action_dim]"
            )
        action_dim = B.shape[1]
        if action_dim < 1:
            raise ValueError("B must have a positive action dimension")
        if C.ndim != 2 or C.shape[1] != lifted_dim:
            raise ValueError(
                "C must have shape [physical_dim, lifted_dim]"
            )
        physical_dim = C.shape[0]
        if physical_dim < 1:
            raise ValueError("C must have a positive physical dimension")
        if not all(matrix.is_floating_point() for matrix in (A, B, C)):
            raise TypeError("A, B, and C must be floating-point tensors")
        if len({A.dtype, B.dtype, C.dtype}) != 1:
            raise TypeError("A, B, and C must use the same dtype")
        if len({A.device, B.device, C.device}) != 1:
            raise ValueError("A, B, and C must be on the same device")
        if context_dim < 0:
            raise ValueError("context_dim must be non-negative")
        if any(int(size) < 1 for size in hidden_dims):
            raise ValueError("hidden_dims must contain positive dimensions")
        if quadratic_log_scale <= 0 or linear_scale <= 0:
            raise ValueError("Cost-map scales must be positive")
        if dare_tolerance <= 0 or dare_max_iterations < 1 or dare_jitter < 0:
            raise ValueError("Invalid DARE tolerance or iteration count")
        if max_action is not None and max_action <= 0:
            raise ValueError("max_action must be positive when provided")
        if not all(
            torch.isfinite(matrix).all() for matrix in (A, B, C)
        ):
            raise FloatingPointError("A, B, or C contains NaN or Inf")
        if check_stabilizable:
            failures = stabilizability_diagnostic(A, B)
            if failures:
                raise RuntimeError(
                    "Frozen Koopman dynamics are not stabilizable: "
                    + "; ".join(failures)
                )
        if check_detectable:
            failures = detectability_diagnostic(A, C)
            if failures:
                raise RuntimeError(
                    "Frozen Koopman readout cannot detect unstable modes: "
                    + "; ".join(failures)
                )

        self.lifted_dim = int(lifted_dim)
        self.action_dim = int(action_dim)
        self.physical_dim = int(physical_dim)
        self.cost_dim = self.physical_dim + self.action_dim
        self.context_dim = int(context_dim)
        self.quadratic_log_scale = float(quadratic_log_scale)
        self.linear_scale = float(linear_scale)
        self.max_action = (
            None if max_action is None else float(max_action)
        )

        self.register_buffer("A", A.detach().clone())
        self.register_buffer("B", B.detach().clone())
        self.register_buffer("C", C.detach().clone())
        self.dare_kwargs = {
            "tolerance": float(dare_tolerance),
            "max_iterations": int(dare_max_iterations),
            "jitter": float(dare_jitter),
            "check_stabilizable": False,
            "check_detectable": False,
            "fail_on_nonconvergence": True,
            "compute_closed_loop_spectral_radius": False,
            "implicit_backward": True,
        }
        self.retry_dare_kwargs = {
            **self.dare_kwargs,
            "tolerance": max(float(dare_tolerance) * 0.1, 1e-10),
            "max_iterations": max(2 * int(dare_max_iterations), 1000),
            "jitter": max(float(dare_jitter) * 10.0, 1e-9),
        }
        self.network = _mlp(
            self.lifted_dim + self.context_dim,
            hidden_dims,
            2 * self.cost_dim,
            activation,
        ).to(dtype=A.dtype, device=A.device)
        _zero_final_layer(self.network)

    def cost_terms(
        self,
        lifted_state: torch.Tensor,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return positive quadratic and signed affine physical costs."""

        if lifted_state.shape[-1] != self.lifted_dim:
            raise ValueError("Wrong lifted-state dimension")
        network_input = lifted_state
        if self.context_dim:
            if context is None or context.shape[-1] != self.context_dim:
                raise ValueError("Wrong or missing context dimension")
            if context.shape[:-1] != lifted_state.shape[:-1]:
                raise ValueError(
                    "Context batch shape does not match lifted state"
                )
            network_input = torch.cat((lifted_state, context), dim=-1)
        elif context is not None:
            raise ValueError("This actor was constructed without context")

        raw = self.network(network_input)
        raw_quadratic = raw[..., :self.cost_dim]
        raw_linear = raw[..., self.cost_dim:]
        bounded_log_weights = torch.tanh(raw_quadratic)
        centered_log_weights = (
            bounded_log_weights
            - bounded_log_weights.mean(dim=-1, keepdim=True)
        )
        quadratic = torch.exp(
            self.quadratic_log_scale * centered_log_weights
        )
        linear = self.linear_scale * torch.tanh(raw_linear)
        return quadratic, linear

    def forward(
        self,
        lifted_state: torch.Tensor,
        context: torch.Tensor | None = None,
        *,
        spectral_radius: bool = False,
    ) -> KoopmanLQRActorOutput:
        quadratic, linear = self.cost_terms(lifted_state, context)
        batch_shape = lifted_state.shape[:-1]
        transition = self.A.expand(*batch_shape, -1, -1)
        control = self.B.expand(*batch_shape, -1, -1)
        lifted_cost = physical_to_lifted_cost(
            self.C,
            quadratic,
            linear,
            self.physical_dim,
        )
        dare_kwargs = {
            **self.dare_kwargs,
            "compute_closed_loop_spectral_radius": bool(spectral_radius),
        }
        retry_used = torch.zeros(
            batch_shape or torch.Size((1,)),
            dtype=torch.bool,
            device=lifted_state.device,
        )
        fallback_used = torch.zeros_like(retry_used)
        try:
            result = affine_lqr(
                transition,
                control,
                lifted_cost.state_hessian,
                lifted_cost.control_hessian,
                lifted_cost.state_linear,
                lifted_cost.control_linear,
                **dare_kwargs,
            )
        except (RuntimeError, FloatingPointError):
            retry_used.fill_(True)
            retry_kwargs = {
                **self.retry_dare_kwargs,
                "compute_closed_loop_spectral_radius": bool(spectral_radius),
            }
            try:
                result = affine_lqr(
                    transition,
                    control,
                    lifted_cost.state_hessian,
                    lifted_cost.control_hessian,
                    lifted_cost.state_linear,
                    lifted_cost.control_linear,
                    **retry_kwargs,
                )
            except (RuntimeError, FloatingPointError):
                # A fixed, reconstructable cost is safer than terminating a
                # long online run or reusing hidden controller state. Failed
                # samples still train the critic and exploration scale; the
                # actor receives no misleading gradient through this branch.
                fallback_used.fill_(True)
                safe_quadratic = torch.ones_like(quadratic)
                safe_linear = torch.zeros_like(linear)
                safe_cost = physical_to_lifted_cost(
                    self.C,
                    safe_quadratic,
                    safe_linear,
                    self.physical_dim,
                )
                result = affine_lqr(
                    transition,
                    control,
                    safe_cost.state_hessian,
                    safe_cost.control_hessian,
                    safe_cost.state_linear,
                    safe_cost.control_linear,
                    **retry_kwargs,
                )

        gain = result.gain.to(lifted_state.dtype)
        feedforward = result.feedforward.to(lifted_state.dtype)
        value_hessian = result.value_hessian.to(lifted_state.dtype)
        raw_action = -(
            (gain @ lifted_state.unsqueeze(-1)).squeeze(-1)
            + feedforward
        )
        action = _smooth_action_bound(raw_action, self.max_action)
        return KoopmanLQRActorOutput(
            action=action,
            raw_action=raw_action,
            quadratic_diagonal=quadratic,
            linear_term=linear,
            state_hessian=lifted_cost.state_hessian,
            control_hessian=lifted_cost.control_hessian,
            gain=gain,
            feedforward=feedforward,
            value_hessian=value_hessian,
            closed_loop_spectral_radius=(
                result.dare.closed_loop_spectral_radius
                if spectral_radius
                else None
            ),
            solver_retry_used=retry_used.squeeze(0) if not batch_shape else retry_used,
            solver_fallback_used=(
                fallback_used.squeeze(0) if not batch_shape else fallback_used
            ),
        )
