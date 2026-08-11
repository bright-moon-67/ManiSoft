# Differentiable Koopman LQR

ManiSoft provides a differentiable infinite-horizon Koopman LQR controller in
`manisoft.control`. It is intended to consume the frozen matrices of an
identified controlled Koopman model:

```text
z[t+1] = A z[t] + B u[t]
x[t]   = C z[t]
```

The implementation is adapted from AC-MPC; see
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for source and license
details.

The actor predicts a positive diagonal physical cost and an affine term from
the current lift and optional task context. The physical cost is mapped to the
lifted coordinates, solved with a structured-doubling DARE, and converted to
the affine feedback law `u = -K z - d`. DARE gradients use an implicit
discrete-Lyapunov backward pass.

## Usage

```python
from manisoft.control import KoopmanLQRActor

# koopman must expose frozen 2-D tensors A, B and C. For the current ManiSoft
# dataset, C has 45 physical-state rows and B has 18 action columns.
actor = KoopmanLQRActor(
    A=koopman.A,
    B=koopman.B,
    C=koopman.C,
    context_dim=task_context_dim,
    hidden_dims=(128,),
    max_action=0.30,
)

normalized_state = (physical_state - state_center) / state_scale
lifted_state = koopman.lift(normalized_state)
output = actor(lifted_state, task_context)
action = output.action
```

`A`, `B`, and `C` are cloned into non-trainable module buffers. The cost-map
network remains trainable, so behavior cloning, PPO, or another policy loss
can backpropagate through the LQR action to the predicted cost parameters.

The constructor checks `(A, B)` stabilizability and `(A, C)` detectability.
Do not disable these checks for deployment. `max_action` applies a smooth
`tanh` bound; it does not represent a constrained finite-horizon MPC solve.

## Low-level API

- `solve_dare`: batched structured-doubling Riccati solver with diagnostics.
- `affine_lqr`: adds state/control linear cost terms and feedforward action.
- `physical_to_lifted_cost`: maps a physical diagonal cost through `C`.
- `KoopmanLQRActor`: learned cost map plus the complete differentiable solve.
