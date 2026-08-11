"""History-context controlled Koopman model used by AC-MPC checkpoints."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def _activation(name: str) -> type[nn.Module]:
    activations = {
        "silu": nn.SiLU,
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "tanh": nn.Tanh,
    }
    try:
        return activations[name.lower()]
    except KeyError as error:
        raise ValueError(f"Unsupported activation {name!r}") from error


class HistoryDeepKoopman(nn.Module):
    """Lift state/action histories into linear controlled dynamics.

    The checkpoint convention is ``z_next = A z + B u``.  The first
    ``state_dim`` lift coordinates are the normalized physical state and the
    nonlinear tail is encoded from
    ``[s[t-H+1:t+1], u[t-H:t]]``.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        lift_dim: int = 32,
        hidden_dims: Sequence[int] = (256, 256),
        activation: str = "silu",
        history_steps: int = 10,
    ) -> None:
        super().__init__()
        if min(state_dim, action_dim, lift_dim, history_steps) < 1:
            raise ValueError("Model dimensions and history_steps must be positive")
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.lift_dim = int(lift_dim)
        self.lifted_dim = self.state_dim + self.lift_dim
        self.history_steps = int(history_steps)
        self.context_dim = self.history_steps * (
            self.state_dim + self.action_dim
        )

        dimensions = [self.context_dim, *map(int, hidden_dims), self.lift_dim]
        layers: list[nn.Module] = []
        activation_type = _activation(activation)
        for index, (input_dim, output_dim) in enumerate(
            zip(dimensions[:-1], dimensions[1:])
        ):
            layers.append(nn.Linear(input_dim, output_dim))
            if index < len(dimensions) - 2:
                layers.append(activation_type())
        self.encoder = nn.Sequential(*layers)

        self.A = nn.Parameter(
            torch.eye(self.lifted_dim)
            + 0.001 * torch.randn(self.lifted_dim, self.lifted_dim)
        )
        self.B = nn.Parameter(torch.empty(self.lifted_dim, self.action_dim))
        nn.init.normal_(self.B, std=0.01)
        reading = torch.zeros(self.state_dim, self.lifted_dim)
        reading[:, :self.state_dim] = torch.eye(self.state_dim)
        self.register_buffer("C", reading)

    def lift(
        self,
        state: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if state.shape[-1] != self.state_dim:
            raise ValueError(
                f"Expected state dimension {self.state_dim}, got {state.shape[-1]}"
            )
        expected = (*state.shape[:-1], self.context_dim)
        if context.shape != expected:
            raise ValueError(
                f"Expected history context shape {expected}, got {tuple(context.shape)}"
            )
        return torch.cat((state, self.encoder(context)), dim=-1)

    def reconstruct(self, lifted_state: torch.Tensor) -> torch.Tensor:
        return lifted_state @ self.C.mT

    def linear_step(
        self,
        lifted_state: torch.Tensor,
        absolute_action: torch.Tensor,
    ) -> torch.Tensor:
        return lifted_state @ self.A.mT + absolute_action @ self.B.mT

    def forward(
        self,
        state: torch.Tensor,
        absolute_action: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        next_lift = self.linear_step(self.lift(state, context), absolute_action)
        return self.reconstruct(next_lift), next_lift

    def freeze_dynamics(self) -> "HistoryDeepKoopman":
        self.requires_grad_(False)
        self.eval()
        return self

    def architecture(self) -> dict[str, int | list[int] | str]:
        hidden_dims = [
            layer.out_features
            for layer in self.encoder
            if isinstance(layer, nn.Linear)
        ][:-1]
        activation = next(
            (
                layer.__class__.__name__.lower()
                for layer in self.encoder
                if not isinstance(layer, nn.Linear)
            ),
            "none",
        )
        return {
            "architecture": "fullA_history_context_v1",
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "lift_dim": self.lift_dim,
            "hidden_dims": hidden_dims,
            "activation": activation,
            "history_steps": self.history_steps,
        }
