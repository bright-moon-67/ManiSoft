"""Numerical and gradient tests for differentiable Koopman LQR."""

import numpy as np
import torch
from scipy.linalg import solve_discrete_are

from .differentiable_dare import solve_dare
from .koopman_lqr import KoopmanLQRActor
from .quadratic_cost import physical_to_lifted_cost
from .steady_state_lqr import affine_lqr


def _system(dtype=torch.float64):
    transition = torch.tensor(
        [[1.0, 0.1], [0.0, 0.95]],
        dtype=dtype,
    )
    control = torch.tensor([[0.0], [0.1]], dtype=dtype)
    state_hessian = torch.diag(
        torch.tensor([2.0, 0.5], dtype=dtype)
    )
    control_hessian = torch.tensor([[0.2]], dtype=dtype)
    return transition, control, state_hessian, control_hessian


def test_dare_matches_scipy_and_stabilizes() -> None:
    transition, control, state_hessian, control_hessian = _system()
    result = solve_dare(
        transition,
        control,
        state_hessian,
        control_hessian,
        tolerance=1e-11,
        max_iterations=5000,
        jitter=0.0,
    )
    scipy_value = solve_discrete_are(
        transition.numpy(),
        control.numpy(),
        state_hessian.numpy(),
        control_hessian.numpy(),
    )
    np.testing.assert_allclose(
        result.P.numpy(),
        scipy_value,
        rtol=1e-8,
        atol=1e-9,
    )
    assert result.relative_residual < 1e-9
    assert result.closed_loop_spectral_radius < 1.0


def test_implicit_and_explicit_dare_gradients_match() -> None:
    dtype = torch.float64
    base = (
        torch.tensor(
            [[0.78, 0.08], [-0.03, 0.72]],
            dtype=dtype,
        ),
        torch.tensor([[0.2], [0.35]], dtype=dtype),
        torch.tensor(
            [[1.2, 0.1], [0.1, 0.8]],
            dtype=dtype,
        ),
        torch.tensor([[0.65]], dtype=dtype),
    )
    gradients = []
    outputs = []
    for implicit_backward in (False, True):
        inputs = tuple(
            value.clone().requires_grad_() for value in base
        )
        result = solve_dare(
            *inputs,
            tolerance=1e-13,
            max_iterations=1000,
            jitter=0.0,
            check_stabilizable=False,
            check_detectable=False,
            implicit_backward=implicit_backward,
            compute_closed_loop_spectral_radius=False,
        )
        loss = (
            0.37 * result.P.square().sum()
            + 0.81 * result.gain.square().sum()
            + 0.13 * result.P.sum()
            + 0.21 * result.gain.sum()
        )
        outputs.append(result)
        gradients.append(torch.autograd.grad(loss, inputs))

    torch.testing.assert_close(outputs[0].P, outputs[1].P)
    torch.testing.assert_close(outputs[0].gain, outputs[1].gain)
    for explicit, implicit in zip(gradients[0], gradients[1]):
        torch.testing.assert_close(
            explicit,
            implicit,
            rtol=2e-9,
            atol=2e-10,
        )


def test_physical_cost_mapping_and_affine_lqr() -> None:
    dtype = torch.float64
    readout = torch.tensor(
        [[1.0, 0.0, 0.2], [0.0, 1.0, -0.1]],
        dtype=dtype,
    )
    quadratic = torch.tensor([2.0, 3.0, 0.4], dtype=dtype)
    linear = torch.tensor([0.5, -0.2, 0.1], dtype=dtype)
    lifted = physical_to_lifted_cost(
        readout,
        quadratic,
        linear,
        state_dim=2,
    )
    expected_state = (
        readout.mT @ torch.diag(quadratic[:2]) @ readout
    )
    torch.testing.assert_close(lifted.state_hessian, expected_state)
    torch.testing.assert_close(
        lifted.state_linear,
        linear[:2] @ readout,
    )

    transition = torch.eye(3, dtype=dtype) * 0.7
    control = torch.tensor([[0.2], [0.3], [0.1]], dtype=dtype)
    result = affine_lqr(
        transition,
        control,
        lifted.state_hessian + 0.1 * torch.eye(3, dtype=dtype),
        lifted.control_hessian,
        lifted.state_linear,
        lifted.control_linear,
        tolerance=1e-12,
        jitter=0.0,
    )
    assert torch.isfinite(result.feedforward).all()
    assert abs(float(result.feedforward)) > 1e-5


def test_koopman_lqr_actor_is_batched_bounded_and_differentiable() -> None:
    dtype = torch.float64
    transition = torch.tensor(
        [
            [0.82, 0.03, 0.0],
            [0.0, 0.76, 0.04],
            [0.02, 0.0, 0.71],
        ],
        dtype=dtype,
    )
    control = torch.tensor(
        [[0.2, 0.0], [0.1, 0.25], [0.0, 0.2]],
        dtype=dtype,
    )
    readout = torch.tensor(
        [[1.0, 0.0, 0.2], [0.0, 1.0, -0.1]],
        dtype=dtype,
    )
    actor = KoopmanLQRActor(
        transition,
        control,
        readout,
        context_dim=2,
        hidden_dims=(8,),
        max_action=0.3,
        dare_tolerance=1e-10,
    )
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.copy_(
                0.08
                * torch.randn(
                    parameter.shape,
                    generator=generator,
                    dtype=parameter.dtype,
                    device=parameter.device,
                )
            )

    lifted_state = torch.randn(
        4,
        3,
        dtype=dtype,
        requires_grad=True,
    )
    context = torch.randn(
        4,
        2,
        dtype=dtype,
        requires_grad=True,
    )
    output = actor(lifted_state, context, spectral_radius=True)

    assert output.action.shape == (4, 2)
    assert output.gain.shape == (4, 2, 3)
    assert torch.all(output.action.abs() < 0.3)
    assert torch.all(output.quadratic_diagonal > 0)
    geometric_mean = torch.exp(
        output.quadratic_diagonal.log().mean(dim=-1)
    )
    torch.testing.assert_close(
        geometric_mean,
        torch.ones_like(geometric_mean),
    )
    assert output.closed_loop_spectral_radius is not None
    assert torch.all(output.closed_loop_spectral_radius < 1.0)

    loss = output.action.square().mean() + 0.03 * output.raw_action.sum()
    gradients = torch.autograd.grad(
        loss,
        (lifted_state, context, *actor.parameters()),
    )
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0
