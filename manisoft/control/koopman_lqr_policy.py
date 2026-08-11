"""PPO policy built around the differentiable Koopman-LQR actor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.distributions import Independent, Normal

from manisoft.koopman import HistoryDeepKoopman

from .koopman_lqr import KoopmanLQRActor, KoopmanLQRActorOutput


def _activation(name: str) -> type[nn.Module]:
    choices = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU}
    try:
        return choices[name.lower()]
    except KeyError as error:
        raise ValueError(f"Unsupported critic activation {name!r}") from error


class Critic(nn.Module):
    """Value network over lifted reference error and task context."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (512, 512),
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        dimensions = [int(input_dim), *map(int, hidden_dims), 1]
        layers: list[nn.Module] = []
        activation_type = _activation(activation)
        for index, (input_size, output_size) in enumerate(
            zip(dimensions[:-1], dimensions[1:])
        ):
            layers.append(nn.Linear(input_size, output_size))
            if index < len(dimensions) - 2:
                layers.append(activation_type())
        self.network = nn.Sequential(*layers)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@dataclass
class HistoryKoopmanLQRPolicyOutput:
    """Policy distribution and useful structured-controller diagnostics."""

    distribution: Independent
    mean: torch.Tensor
    value: torch.Tensor
    lifted_error: torch.Tensor
    task_context: torch.Tensor
    lqr: KoopmanLQRActorOutput


class HistoryKoopmanLQRPolicy(nn.Module):
    """Reference-error Koopman-LQR policy with reconstructable history.

    The frozen history encoder lifts both the current state and the fixed
    reference.  The neural actor produces a positive local quadratic cost;
    its differentiable DARE layer returns the feedback correction.  The
    reference action, validated feedback scale and smooth 2e-3 action-rate
    bound provide a stable initialization for PPO.
    """

    TASK_CONTEXT_DIM = 6

    def __init__(
        self,
        koopman: HistoryDeepKoopman,
        actor: KoopmanLQRActor,
        critic: Critic,
        state_mean: torch.Tensor,
        state_std: torch.Tensor,
        reference_state: torch.Tensor,
        reference_action: torch.Tensor,
        *,
        tip_indices: tuple[int, int, int] = (30, 31, 32),
        feedback_scale: float = 0.0045,
        max_delta: float = 0.002,
        rate_margin: float = 0.90,
        log_std_init: float = -9.21,
    ) -> None:
        super().__init__()
        if actor.lifted_dim != koopman.lifted_dim:
            raise ValueError("Actor and Koopman lift dimensions do not match")
        if actor.action_dim != koopman.action_dim:
            raise ValueError("Actor and Koopman action dimensions do not match")
        if actor.context_dim != self.TASK_CONTEXT_DIM:
            raise ValueError("Actor context dimension must be six")
        if min(feedback_scale, max_delta, rate_margin) <= 0 or rate_margin > 1:
            raise ValueError("Invalid feedback/rate-limit configuration")
        expected_state = (koopman.state_dim,)
        expected_action = (koopman.action_dim,)
        if any(
            tensor.shape != expected_state
            for tensor in (state_mean, state_std, reference_state)
        ):
            raise ValueError("State buffers do not match Koopman state dimension")
        if reference_action.shape != expected_action:
            raise ValueError("Reference action does not match Koopman action dimension")

        self.koopman = koopman.freeze_dynamics()
        self.actor = actor
        self.critic = critic
        self.log_std = nn.Parameter(
            torch.full(
                (koopman.action_dim,),
                float(log_std_init),
                dtype=state_mean.dtype,
                device=state_mean.device,
            )
        )
        self.register_buffer("state_mean", state_mean.detach().clone())
        self.register_buffer(
            "state_std",
            state_std.detach().clone().clamp_min(1e-6),
        )
        self.register_buffer(
            "reference_state",
            reference_state.detach().clone(),
        )
        self.register_buffer(
            "reference_action",
            reference_action.detach().clone(),
        )
        self.register_buffer(
            "tip_indices",
            torch.as_tensor(tip_indices, dtype=torch.long),
        )
        self.feedback_scale = float(feedback_scale)
        self.max_delta = float(max_delta)
        self.rate_margin = float(rate_margin)
        self.state_dim = int(koopman.state_dim)
        self.action_dim = int(koopman.action_dim)
        self.history_context_dim = int(koopman.context_dim)
        self.observation_dim = (
            self.state_dim + self.history_context_dim + 3
        )

        normalized_reference = (
            self.reference_state - self.state_mean
        ) / self.state_std
        reference_context = torch.cat(
            (
                normalized_reference.repeat(koopman.history_steps),
                self.reference_action.repeat(koopman.history_steps),
            )
        )
        # History contexts are ordered as all H states followed by all H
        # actions, exactly as in validate_koopman_mpc_reference_history.py.
        with torch.no_grad():
            reference_lift = self.koopman.lift(
                normalized_reference,
                reference_context,
            )
        self.register_buffer("reference_lift", reference_lift)

    def split_observation(
        self,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if observation.shape[-1] != self.observation_dim:
            raise ValueError(
                f"Expected observation dimension {self.observation_dim}, "
                f"got {observation.shape[-1]}"
            )
        context_start = self.state_dim
        context_stop = context_start + self.history_context_dim
        state = observation[..., :context_start]
        history = observation[..., context_start:context_stop]
        target_tip = observation[..., context_stop:]
        previous_action = history[..., -self.action_dim:]
        return state, history, target_tip, previous_action

    def features(
        self,
        observation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        state, history, target_tip, previous_action = self.split_observation(
            observation
        )
        normalized_state = (state - self.state_mean) / self.state_std
        lifted = self.koopman.lift(normalized_state, history)
        lifted_error = lifted - self.reference_lift
        tip_mean = self.state_mean[self.tip_indices]
        tip_std = self.state_std[self.tip_indices]
        normalized_target = (target_tip - tip_mean) / tip_std
        normalized_tip = normalized_state[..., self.tip_indices]
        task_context = torch.cat(
            (normalized_target, normalized_target - normalized_tip),
            dim=-1,
        )
        return lifted_error, task_context, previous_action

    def forward(
        self,
        observation: torch.Tensor,
    ) -> HistoryKoopmanLQRPolicyOutput:
        single = observation.ndim == 1
        observation_batch = observation.unsqueeze(0) if single else observation
        lifted_error, task_context, previous_action = self.features(
            observation_batch
        )
        lqr = self.actor(lifted_error, task_context)
        desired = self.reference_action + self.feedback_scale * lqr.action
        mean_delta = (
            self.rate_margin
            * self.max_delta
            * torch.tanh((desired - previous_action) / self.max_delta)
        )
        mean = previous_action + mean_delta
        standard_deviation = torch.exp(self.log_std.clamp(-12.0, -5.0))
        distribution = Independent(
            Normal(mean, standard_deviation.expand_as(mean)),
            1,
        )
        critic_features = torch.cat((lifted_error, task_context), dim=-1)
        value = self.critic(critic_features)
        if single:
            mean = mean[0]
            value = value[0]
            lifted_error = lifted_error[0]
            task_context = task_context[0]
            distribution = Independent(
                Normal(mean, standard_deviation),
                1,
            )
        return HistoryKoopmanLQRPolicyOutput(
            distribution=distribution,
            mean=mean,
            value=value,
            lifted_error=lifted_error,
            task_context=task_context,
            lqr=lqr,
        )

    @torch.no_grad()
    def act(
        self,
        observation: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output = self(observation)
        action = output.mean if deterministic else output.distribution.sample()
        return action, output.distribution.log_prob(action), output.value

    def evaluate_actions(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        output = self(observations)
        return (
            output.distribution.log_prob(actions),
            output.distribution.entropy(),
            output.value,
        )


@torch.no_grad()
def initialize_lqr_cost(
    actor: KoopmanLQRActor,
    *,
    state_weight: float = 0.001,
    tip_weight: float = 20.0,
    control_weight: float = 100000.0,
    tip_indices: tuple[int, int, int] = (30, 31, 32),
) -> None:
    """Initialize the cost map to the validated fixed-reference LQR cost."""

    if min(state_weight, tip_weight, control_weight) <= 0:
        raise ValueError("Initial LQR costs must be positive")
    desired = torch.full(
        (actor.cost_dim,),
        float(state_weight),
        dtype=actor.A.dtype,
        device=actor.A.device,
    )
    desired[list(tip_indices)] = float(tip_weight)
    desired[actor.physical_dim:] = float(control_weight)
    centered_log = torch.log(desired) - torch.log(desired).mean()
    normalized = centered_log / actor.quadratic_log_scale
    if bool(torch.any(torch.abs(normalized) >= 0.995)):
        raise ValueError(
            "quadratic_log_scale is too small for the requested LQR cost range"
        )
    raw = torch.atanh(normalized)
    final = actor.network[-1]
    if not isinstance(final, nn.Linear):
        raise TypeError("Actor final layer must be linear")
    final.weight.zero_()
    final.bias.zero_()
    final.bias[:actor.cost_dim].copy_(raw)
