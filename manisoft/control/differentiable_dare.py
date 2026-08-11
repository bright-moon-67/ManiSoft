"""Differentiable discrete algebraic Riccati equation solver.

The forward pass uses the structured doubling algorithm (SDA), which is
well-suited to Koopman systems with modes close to the unit circle. The
optional implicit backward solves a discrete Lyapunov equation instead of
backpropagating through every SDA iteration.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DAREResult:
    """Numerical solution and diagnostics for a discrete Riccati equation."""

    P: torch.Tensor
    gain: torch.Tensor
    converged: torch.Tensor
    iterations: int
    residual: torch.Tensor
    relative_residual: torch.Tensor
    condition_number: torch.Tensor
    closed_loop_spectral_radius: torch.Tensor


def _batched(
    *matrices: torch.Tensor,
) -> tuple[list[torch.Tensor], bool]:
    """Broadcast rank-2 matrices and rank-3 matrix batches."""

    if not matrices:
        raise ValueError("at least one matrix is required")
    if any(matrix.ndim not in (2, 3) for matrix in matrices):
        raise ValueError("matrices must be rank 2 or 3")
    single = all(matrix.ndim == 2 for matrix in matrices)
    converted = [
        matrix.unsqueeze(0) if matrix.ndim == 2 else matrix
        for matrix in matrices
    ]
    batch_sizes = [matrix.shape[0] for matrix in converted]
    batch = max(batch_sizes)
    output = []
    for matrix in converted:
        if matrix.shape[0] not in (1, batch):
            raise ValueError(
                f"Incompatible batch dimensions {batch_sizes}"
            )
        output.append(matrix.expand(batch, -1, -1))
    return output, single


def stabilizability_diagnostic(
    transition: torch.Tensor,
    control: torch.Tensor,
    tolerance: float = 1e-7,
) -> list[str]:
    """Return PBH failures for uncontrollable unstable modes."""

    (transition_b, control_b), _ = _batched(transition, control)
    messages = []
    with torch.no_grad():
        for batch_index, (a, b) in enumerate(
            zip(transition_b, control_b)
        ):
            eigenvalues = torch.linalg.eigvals(a)
            failures = []
            identity = torch.eye(
                a.shape[-1],
                dtype=eigenvalues.dtype,
                device=a.device,
            )
            complex_a = a.to(eigenvalues.dtype)
            complex_b = b.to(eigenvalues.dtype)
            unstable = eigenvalues[
                torch.abs(eigenvalues) >= 1.0 - tolerance
            ]
            for eigenvalue in unstable:
                pbh = torch.cat(
                    (eigenvalue * identity - complex_a, complex_b),
                    dim=-1,
                )
                smallest = torch.linalg.svdvals(pbh)[-1]
                if smallest < tolerance:
                    failures.append(
                        f"{eigenvalue.item()} "
                        f"(PBH sigma_min={smallest.item():.2e})"
                    )
            if failures:
                messages.append(
                    f"batch {batch_index}: uncontrollable unstable "
                    f"mode(s): {', '.join(failures)}"
                )
    return messages


def detectability_diagnostic(
    transition: torch.Tensor,
    output_matrix: torch.Tensor,
    tolerance: float = 1e-7,
) -> list[str]:
    """Return PBH failures for unobservable unstable modes."""

    (transition_b, output_b), _ = _batched(
        transition,
        output_matrix,
    )
    messages = []
    with torch.no_grad():
        for batch_index, (a, output) in enumerate(
            zip(transition_b, output_b)
        ):
            eigenvalues = torch.linalg.eigvals(a)
            failures = []
            identity = torch.eye(
                a.shape[-1],
                dtype=eigenvalues.dtype,
                device=a.device,
            )
            complex_a = a.to(eigenvalues.dtype)
            complex_output = output.to(eigenvalues.dtype)
            unstable = eigenvalues[
                torch.abs(eigenvalues) >= 1.0 - tolerance
            ]
            for eigenvalue in unstable:
                pbh = torch.cat(
                    (
                        eigenvalue * identity - complex_a,
                        complex_output,
                    ),
                    dim=-2,
                )
                smallest = torch.linalg.svdvals(pbh)[-1]
                if smallest < tolerance:
                    failures.append(
                        f"{eigenvalue.item()} "
                        f"(PBH sigma_min={smallest.item():.2e})"
                    )
            if failures:
                messages.append(
                    f"batch {batch_index}: unobservable unstable "
                    f"mode(s): {', '.join(failures)}"
                )
    return messages


def _cost_detectability_diagnostic(
    transition: torch.Tensor,
    state_hessian: torch.Tensor,
    tolerance: float = 1e-7,
) -> list[str]:
    (transition_b, state_hessian_b), _ = _batched(
        transition,
        state_hessian,
    )
    symmetric = 0.5 * (state_hessian_b + state_hessian_b.mT)
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    if bool(torch.any(eigenvalues < -tolerance)):
        return ["stage state Hessian Q is not positive semidefinite"]
    output = (
        torch.diag_embed(eigenvalues.clamp_min(0).sqrt())
        @ eigenvectors.mT
    )
    return detectability_diagnostic(
        transition_b,
        output,
        tolerance,
    )


def dare_residual(
    transition: torch.Tensor,
    control: torch.Tensor,
    state_hessian: torch.Tensor,
    control_hessian: torch.Tensor,
    value_hessian: torch.Tensor,
) -> torch.Tensor:
    """Return the Frobenius norm of the DARE residual."""

    matrices, single = _batched(
        transition,
        control,
        state_hessian,
        control_hessian,
        value_hessian,
    )
    transition_b, control_b, state_hessian_b, control_hessian_b, value_b = (
        matrices
    )
    bt_p = control_b.mT @ value_b
    gain = torch.linalg.solve(
        control_hessian_b + bt_p @ control_b,
        bt_p @ transition_b,
    )
    equation = (
        transition_b.mT @ value_b @ transition_b
        - transition_b.mT @ value_b @ control_b @ gain
        + state_hessian_b
        - value_b
    )
    residual = torch.linalg.matrix_norm(
        equation,
        ord="fro",
        dim=(-2, -1),
    )
    return residual[0] if single else residual


def _structured_doubling_solution(
    transition: torch.Tensor,
    control: torch.Tensor,
    state_hessian: torch.Tensor,
    regularized_control_hessian: torch.Tensor,
    *,
    tolerance: float,
    max_iterations: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return the value Hessian using the structured doubling algorithm."""

    batch, state_size = transition.shape[0], transition.shape[-1]
    identity = torch.eye(
        state_size,
        dtype=transition.dtype,
        device=transition.device,
    ).expand(batch, state_size, state_size)
    doubling_a = transition
    doubling_g = control @ torch.linalg.solve(
        regularized_control_hessian,
        control.mT,
    )
    value_hessian = 0.5 * (state_hessian + state_hessian.mT)
    converged = torch.zeros(
        batch,
        dtype=torch.bool,
        device=transition.device,
    )
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        h_g_system = identity + value_hessian @ doubling_g
        g_h_system = identity + doubling_g @ value_hessian
        next_a = doubling_a @ torch.linalg.solve(
            g_h_system,
            doubling_a,
        )
        next_g = (
            doubling_g
            + doubling_a
            @ doubling_g
            @ torch.linalg.solve(h_g_system, doubling_a.mT)
        )
        next_value = (
            value_hessian
            + doubling_a.mT
            @ torch.linalg.solve(
                h_g_system,
                value_hessian @ doubling_a,
            )
        )
        next_g = 0.5 * (next_g + next_g.mT)
        next_value = 0.5 * (next_value + next_value.mT)
        difference = torch.linalg.matrix_norm(
            next_value - value_hessian,
            ord="fro",
            dim=(-2, -1),
        )
        scale = 1.0 + torch.linalg.matrix_norm(
            next_value,
            ord="fro",
            dim=(-2, -1),
        )
        converged = difference <= tolerance * scale
        doubling_a = next_a
        doubling_g = next_g
        value_hessian = next_value
        if bool(torch.all(converged)):
            break
    return value_hessian, converged, iterations


def _solve_discrete_lyapunov_doubling(
    closed_loop: torch.Tensor,
    forcing: torch.Tensor,
    *,
    tolerance: float = 1e-12,
    max_iterations: int = 100,
) -> torch.Tensor:
    """Solve ``X - A X A' = forcing`` by quadratic doubling."""

    transition = closed_loop
    solution = 0.5 * (forcing + forcing.mT)
    converged = torch.zeros(
        solution.shape[0],
        dtype=torch.bool,
        device=solution.device,
    )
    for _ in range(max_iterations):
        next_solution = (
            solution + transition @ solution @ transition.mT
        )
        next_solution = 0.5 * (next_solution + next_solution.mT)
        difference = torch.linalg.matrix_norm(
            next_solution - solution,
            ord="fro",
            dim=(-2, -1),
        )
        scale = 1.0 + torch.linalg.matrix_norm(
            next_solution,
            ord="fro",
            dim=(-2, -1),
        )
        converged = difference <= tolerance * scale
        solution = next_solution
        transition = transition @ transition
        if bool(torch.all(converged)):
            break
    if not bool(torch.all(converged)):
        failed = torch.nonzero(
            ~converged,
            as_tuple=False,
        ).flatten().tolist()
        raise RuntimeError(
            "Implicit DARE Lyapunov backward did not converge for batch "
            f"indices {failed}"
        )
    if not torch.isfinite(solution).all():
        raise FloatingPointError(
            "Implicit DARE Lyapunov backward produced NaN or Inf"
        )
    return solution


class _ImplicitDARE(torch.autograd.Function):
    """Implicit sensitivity of the stabilizing DARE solution."""

    @staticmethod
    def forward(
        ctx,
        transition: torch.Tensor,
        control: torch.Tensor,
        state_hessian: torch.Tensor,
        control_hessian: torch.Tensor,
        tolerance: float,
        max_iterations: int,
        jitter: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, action_size = transition.shape[0], control.shape[-1]
        identity = torch.eye(
            action_size,
            dtype=transition.dtype,
            device=transition.device,
        ).expand(batch, action_size, action_size)
        regularized = control_hessian + float(jitter) * identity
        value_hessian, converged, iterations = (
            _structured_doubling_solution(
                transition,
                control,
                state_hessian,
                regularized,
                tolerance=float(tolerance),
                max_iterations=int(max_iterations),
            )
        )
        bt_p = control.mT @ value_hessian
        gain = torch.linalg.solve(
            regularized + bt_p @ control,
            bt_p @ transition,
        )
        ctx.save_for_backward(
            transition,
            control,
            value_hessian,
            gain,
        )
        iteration_tensor = torch.tensor(
            iterations,
            dtype=torch.int64,
            device=transition.device,
        )
        ctx.mark_non_differentiable(converged, iteration_tensor)
        return value_hessian, converged, iteration_tensor

    @staticmethod
    def backward(
        ctx,
        value_gradient: torch.Tensor | None,
        _converged_gradient: torch.Tensor | None,
        _iteration_gradient: torch.Tensor | None,
    ):
        if value_gradient is None:
            return (None,) * 7
        transition, control, value_hessian, gain = ctx.saved_tensors
        closed_loop = transition - control @ gain
        symmetric_gradient = 0.5 * (
            value_gradient + value_gradient.mT
        )
        adjoint = _solve_discrete_lyapunov_doubling(
            closed_loop,
            symmetric_gradient,
        )
        symmetric_adjoint = adjoint + adjoint.mT
        transition_gradient = (
            value_hessian @ closed_loop @ symmetric_adjoint
        )
        control_gradient = -transition_gradient @ gain.mT
        state_hessian_gradient = 0.5 * (adjoint + adjoint.mT)
        control_hessian_gradient = (
            gain @ state_hessian_gradient @ gain.mT
        )
        return (
            transition_gradient,
            control_gradient,
            state_hessian_gradient,
            control_hessian_gradient,
            None,
            None,
            None,
        )


def solve_dare(
    transition: torch.Tensor,
    control: torch.Tensor,
    state_hessian: torch.Tensor,
    control_hessian: torch.Tensor,
    *,
    tolerance: float = 1e-7,
    max_iterations: int = 500,
    jitter: float = 1e-9,
    check_stabilizable: bool = True,
    check_detectable: bool = True,
    fail_on_nonconvergence: bool = True,
    compute_closed_loop_spectral_radius: bool = True,
    implicit_backward: bool = False,
) -> DAREResult:
    """Solve a possibly batched DARE with differentiable SDA.

    Float16, bfloat16 and float32 inputs are promoted to float64 internally.
    This is important for learned Koopman matrices with modes close to the
    unit circle. Returned numerical solutions therefore use the work dtype.
    """

    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    if jitter < 0:
        raise ValueError("jitter must be non-negative")
    if check_stabilizable:
        failures = stabilizability_diagnostic(transition, control)
        if failures:
            raise RuntimeError(
                "DARE stabilizability check failed: "
                + "; ".join(failures)
            )
    if check_detectable:
        failures = _cost_detectability_diagnostic(
            transition,
            state_hessian,
        )
        if failures:
            raise RuntimeError(
                "DARE detectability check failed: "
                + "; ".join(failures)
            )

    matrices, single = _batched(
        transition,
        control,
        state_hessian,
        control_hessian,
    )
    transition_b, control_b, state_hessian_b, control_hessian_b = (
        matrices
    )
    state_size = transition_b.shape[-1]
    action_size = control_b.shape[-1]
    valid_shapes = (
        transition_b.shape[-2:] == (state_size, state_size)
        and control_b.shape[-2] == state_size
        and state_hessian_b.shape[-2:] == (state_size, state_size)
        and control_hessian_b.shape[-2:]
        == (action_size, action_size)
    )
    if not valid_shapes:
        raise ValueError("Invalid transition, control, Q, or R shapes")
    if not all(
        torch.isfinite(matrix).all()
        for matrix in (
            transition_b,
            control_b,
            state_hessian_b,
            control_hessian_b,
        )
    ):
        raise FloatingPointError("DARE inputs contain NaN or Inf")

    input_dtype = transition_b.dtype
    work_dtype = (
        torch.float64
        if input_dtype
        in (torch.float16, torch.bfloat16, torch.float32)
        else input_dtype
    )
    transition_b = transition_b.to(work_dtype)
    control_b = control_b.to(work_dtype)
    state_hessian_b = state_hessian_b.to(work_dtype)
    control_hessian_b = control_hessian_b.to(work_dtype)
    batch = transition_b.shape[0]
    identity = torch.eye(
        action_size,
        dtype=work_dtype,
        device=transition_b.device,
    ).expand(batch, action_size, action_size)
    regularized = control_hessian_b + float(jitter) * identity

    use_implicit_backward = (
        implicit_backward
        and torch.is_grad_enabled()
        and any(
            matrix.requires_grad
            for matrix in (
                transition_b,
                control_b,
                state_hessian_b,
                control_hessian_b,
            )
        )
    )
    if use_implicit_backward:
        value_hessian, converged, iteration_tensor = (
            _ImplicitDARE.apply(
                transition_b,
                control_b,
                state_hessian_b,
                control_hessian_b,
                float(tolerance),
                int(max_iterations),
                float(jitter),
            )
        )
        iterations = int(iteration_tensor.item())
    else:
        value_hessian, converged, iterations = (
            _structured_doubling_solution(
                transition_b,
                control_b,
                state_hessian_b,
                regularized,
                tolerance=float(tolerance),
                max_iterations=int(max_iterations),
            )
        )

    bt_p = control_b.mT @ value_hessian
    system = regularized + bt_p @ control_b
    gain = torch.linalg.solve(system, bt_p @ transition_b)
    closed_loop = transition_b - control_b @ gain
    residual = dare_residual(
        transition_b,
        control_b,
        state_hessian_b,
        control_hessian_b,
        value_hessian,
    )
    relative_residual = residual / (
        1.0
        + torch.linalg.matrix_norm(
            value_hessian,
            ord="fro",
            dim=(-2, -1),
        )
    )
    condition = torch.linalg.cond(system)
    if compute_closed_loop_spectral_radius:
        spectral_radius = torch.max(
            torch.abs(torch.linalg.eigvals(closed_loop)),
            dim=-1,
        ).values.real
    else:
        spectral_radius = torch.full(
            (batch,),
            float("nan"),
            dtype=work_dtype,
            device=transition_b.device,
        )

    finite_values = (
        value_hessian,
        gain,
        residual,
        relative_residual,
        condition,
    )
    if compute_closed_loop_spectral_radius:
        finite_values = (*finite_values, spectral_radius)
    if not all(torch.isfinite(value).all() for value in finite_values):
        raise FloatingPointError("DARE produced NaN or Inf")
    if fail_on_nonconvergence and not bool(torch.all(converged)):
        failed = torch.nonzero(
            ~converged,
            as_tuple=False,
        ).flatten().tolist()
        raise RuntimeError(
            "DARE did not converge for batch indices "
            f"{failed} after {max_iterations} iterations; residuals="
            f"{residual.detach().cpu().tolist()}"
        )

    validation_tolerance = max(100.0 * float(tolerance), 1e-8)
    valid_solution = relative_residual <= validation_tolerance
    if compute_closed_loop_spectral_radius:
        valid_solution = valid_solution & (spectral_radius < 1.0)
    if fail_on_nonconvergence and not bool(torch.all(valid_solution)):
        failed = torch.nonzero(
            ~valid_solution,
            as_tuple=False,
        ).flatten().tolist()
        message = (
            "DARE returned a non-stabilizing or inaccurate solution for "
            f"batch indices {failed}; relative_residuals="
            f"{relative_residual.detach().cpu().tolist()}"
        )
        if compute_closed_loop_spectral_radius:
            message += (
                ", closed_loop_spectral_radius="
                f"{spectral_radius.detach().cpu().tolist()}"
            )
        raise RuntimeError(message)
    converged = converged & valid_solution

    def restore(value: torch.Tensor) -> torch.Tensor:
        return value[0] if single else value

    return DAREResult(
        P=restore(value_hessian),
        gain=restore(gain),
        converged=restore(converged),
        iterations=iterations,
        residual=restore(residual),
        relative_residual=restore(relative_residual),
        condition_number=restore(condition),
        closed_loop_spectral_radius=restore(spectral_radius),
    )
