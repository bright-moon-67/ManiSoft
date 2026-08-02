"""Lightweight bounded optimization for fitting PCS backbones."""

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .pcs import PiecewiseConstantStrain


@dataclass(frozen=True)
class PCSFitResult:
    """Result and error metrics from a single-frame PCS fit."""

    fitted_strain: Tensor
    reconstructed_positions: Tensor
    total_loss: float
    position_loss: float
    smooth_loss: float
    regularization_loss: float
    extension_loss: float
    position_rmse: float
    mean_node_error: float
    tip_error: float
    gradient_norm: float
    converged: bool
    num_iterations: int


def _as_target_tensor(target_positions: Any) -> Tensor:
    if isinstance(target_positions, Tensor):
        target = target_positions
    else:
        target = torch.as_tensor(target_positions)
    if not target.is_floating_point():
        target = target.to(dtype=torch.get_default_dtype())
    if target.dtype not in (torch.float32, torch.float64):
        raise TypeError("target_positions must use float32 or float64")
    if target.ndim != 2 or target.shape[-1] != 3:
        raise ValueError("target_positions must have shape [K, 3]")
    if target.shape[0] < 2:
        raise ValueError("target_positions must contain at least two nodes")
    if not torch.isfinite(target).all():
        raise ValueError("target_positions must contain only finite values")
    return target


def _validate_positive_finite(name: str, value: float) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite")
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def _strain_limits(
    model: PiecewiseConstantStrain,
    target: Tensor,
    curvature_limit: float,
    twist_limit: float,
    extension_limit: float,
) -> Tensor:
    _validate_positive_finite("curvature_limit", curvature_limit)
    _validate_positive_finite("twist_limit", twist_limit)
    if model.config.include_extension:
        _validate_positive_finite("extension_limit", extension_limit)
        if extension_limit >= 0.9:
            raise ValueError(
                "extension_limit must be below 0.9 so epsilon remains above "
                "-0.9"
            )
    values = [curvature_limit, curvature_limit, twist_limit]
    if model.config.include_extension:
        values.append(extension_limit)
    return target.new_tensor(values)


def _initial_raw_parameter(
    model: PiecewiseConstantStrain,
    target: Tensor,
    initial_strain: Any | None,
    limits: Tensor,
) -> nn.Parameter:
    expected_shape = (
        model.config.num_sections,
        model.config.strain_dimension,
    )
    if initial_strain is None:
        initial = target.new_zeros(expected_shape)
    elif isinstance(initial_strain, Tensor):
        initial = initial_strain.to(
            dtype=target.dtype,
            device=target.device,
        )
    else:
        initial = torch.as_tensor(
            initial_strain,
            dtype=target.dtype,
            device=target.device,
        )
    if initial.shape != expected_shape:
        raise ValueError(
            f"initial_strain must have shape {expected_shape}, got "
            f"{tuple(initial.shape)}"
        )
    if not torch.isfinite(initial).all():
        raise ValueError("initial_strain must contain only finite values")
    scaled = initial / limits
    if bool((scaled.abs() >= 1.0).any()):
        raise ValueError(
            "initial_strain must lie strictly inside the configured limits"
        )
    return nn.Parameter(torch.atanh(scaled))


def _loss_terms(
    model: PiecewiseConstantStrain,
    raw_strain: Tensor,
    limits: Tensor,
    target: Tensor,
    sample_s: Tensor,
    base_transform: Tensor | None,
    smooth_weight: float,
    regularization_weight: float,
    extension_weight: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    strain = limits * torch.tanh(raw_strain)
    reconstruction = model(
        strain,
        sample_s=sample_s,
        base_transform=base_transform,
    ).positions
    residual = reconstruction - target
    position_loss = residual.square().sum(dim=-1).mean()
    if model.config.num_sections > 1:
        smooth_loss = (
            strain[1:] - strain[:-1]
        ).square().sum(dim=-1).mean()
    else:
        smooth_loss = position_loss.new_zeros(())
    regularization_loss = strain.square().sum(dim=-1).mean()
    if model.config.include_extension:
        extension_loss = strain[..., 3].square().mean()
    else:
        extension_loss = position_loss.new_zeros(())
    total_loss = (
        position_loss
        + smooth_weight * smooth_loss
        + regularization_weight * regularization_loss
        + extension_weight * extension_loss
    )
    return (
        total_loss,
        position_loss,
        smooth_loss,
        regularization_loss,
        extension_loss,
        strain,
        reconstruction,
    )


def fit_pcs_to_positions(
    model: PiecewiseConstantStrain,
    target_positions: Any,
    initial_strain: Any | None = None,
    base_transform: Tensor | None = None,
    sample_s: Tensor | None = None,
    *,
    adam_steps: int = 200,
    lbfgs_steps: int = 50,
    learning_rate: float = 5e-2,
    smooth_weight: float = 1e-5,
    regularization_weight: float = 1e-7,
    extension_weight: float = 1e-5,
    curvature_limit: float = 10.0,
    twist_limit: float = 10.0,
    extension_limit: float = 0.5,
    gradient_tolerance: float = 1e-6,
    loss_tolerance: float = 1e-10,
    rmse_tolerance: float = 1e-3,
) -> PCSFitResult:
    """Fit bounded PCS strain to one backbone frame.

    ``initial_strain`` can be the previous frame's fitted strain to provide a
    warm start for sequential trajectory fitting. All distances and losses use
    meters internally.
    """

    if not isinstance(model, PiecewiseConstantStrain):
        raise TypeError("model must be a PiecewiseConstantStrain instance")
    target = _as_target_tensor(target_positions)
    if (
        not isinstance(adam_steps, int)
        or isinstance(adam_steps, bool)
        or adam_steps < 0
    ):
        raise ValueError("adam_steps must be a nonnegative integer")
    if (
        not isinstance(lbfgs_steps, int)
        or isinstance(lbfgs_steps, bool)
        or lbfgs_steps < 0
    ):
        raise ValueError("lbfgs_steps must be a nonnegative integer")
    if adam_steps + lbfgs_steps <= 0:
        raise ValueError("at least one optimizer step must be requested")
    _validate_positive_finite("learning_rate", learning_rate)
    _validate_positive_finite("gradient_tolerance", gradient_tolerance)
    _validate_positive_finite("loss_tolerance", loss_tolerance)
    _validate_positive_finite("rmse_tolerance", rmse_tolerance)
    for name, weight in (
        ("smooth_weight", smooth_weight),
        ("regularization_weight", regularization_weight),
        ("extension_weight", extension_weight),
    ):
        if not isinstance(weight, (int, float)) or not math.isfinite(weight):
            raise ValueError(f"{name} must be finite")
        if weight < 0:
            raise ValueError(f"{name} must be nonnegative")

    limits = _strain_limits(
        model,
        target,
        curvature_limit,
        twist_limit,
        extension_limit,
    )
    raw_strain = _initial_raw_parameter(
        model,
        target,
        initial_strain,
        limits,
    )
    if sample_s is None:
        samples = torch.linspace(
            0.0,
            model.config.total_length,
            target.shape[0],
            dtype=target.dtype,
            device=target.device,
        )
    elif isinstance(sample_s, Tensor):
        samples = sample_s.to(dtype=target.dtype, device=target.device)
    else:
        samples = torch.as_tensor(
            sample_s,
            dtype=target.dtype,
            device=target.device,
        )
    if samples.shape != (target.shape[0],):
        raise ValueError("sample_s must have shape [K] matching the target")

    if base_transform is not None:
        if isinstance(base_transform, Tensor):
            base = base_transform.to(
                dtype=target.dtype,
                device=target.device,
            )
        else:
            base = torch.as_tensor(
                base_transform,
                dtype=target.dtype,
                device=target.device,
        )
        if base.shape != (4, 4):
            raise ValueError(
                "single-frame base_transform must have shape [4, 4]"
            )
    else:
        base = None

    def compute_loss():
        return _loss_terms(
            model,
            raw_strain,
            limits,
            target,
            samples,
            base,
            smooth_weight,
            regularization_weight,
            extension_weight,
        )

    completed_adam_steps = 0
    if adam_steps:
        adam = torch.optim.Adam([raw_strain], lr=learning_rate)
        for _ in range(adam_steps):
            adam.zero_grad(set_to_none=True)
            total_loss = compute_loss()[0]
            if not torch.isfinite(total_loss):
                raise RuntimeError("non-finite loss encountered during Adam")
            total_loss.backward()
            adam.step()
            completed_adam_steps += 1

    completed_lbfgs_steps = 0
    if lbfgs_steps:
        lbfgs = torch.optim.LBFGS(
            [raw_strain],
            lr=1.0,
            max_iter=lbfgs_steps,
            tolerance_grad=gradient_tolerance,
            tolerance_change=loss_tolerance,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            lbfgs.zero_grad(set_to_none=True)
            total_loss = compute_loss()[0]
            if not torch.isfinite(total_loss):
                raise RuntimeError("non-finite loss encountered during LBFGS")
            total_loss.backward()
            return total_loss

        lbfgs.step(closure)
        completed_lbfgs_steps = int(
            lbfgs.state[raw_strain].get("n_iter", 0)
        )

    final_terms = compute_loss()
    final_total = final_terms[0]
    final_gradient = torch.autograd.grad(final_total, raw_strain)[0]
    gradient_norm = float(torch.linalg.vector_norm(final_gradient).item())
    (
        _,
        position_loss,
        smooth_loss,
        regularization_loss,
        extension_loss,
        fitted_strain,
        reconstruction,
    ) = final_terms
    node_errors = torch.linalg.vector_norm(reconstruction - target, dim=-1)
    total_value = float(final_total.item())
    rmse_value = float(torch.sqrt(position_loss).item())
    converged = bool(
        math.isfinite(total_value)
        and math.isfinite(gradient_norm)
        and (
            total_value <= loss_tolerance
            or gradient_norm <= gradient_tolerance
            or rmse_value <= rmse_tolerance
        )
    )
    return PCSFitResult(
        fitted_strain=fitted_strain.detach().clone(),
        reconstructed_positions=reconstruction.detach().clone(),
        total_loss=total_value,
        position_loss=float(position_loss.item()),
        smooth_loss=float(smooth_loss.item()),
        regularization_loss=float(regularization_loss.item()),
        extension_loss=float(extension_loss.item()),
        position_rmse=rmse_value,
        mean_node_error=float(node_errors.mean().item()),
        tip_error=float(node_errors[-1].item()),
        gradient_norm=gradient_norm,
        converged=converged,
        num_iterations=completed_adam_steps + completed_lbfgs_steps,
    )
