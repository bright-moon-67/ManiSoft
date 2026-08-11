#!/usr/bin/env python3
"""Train differentiable history-Koopman LQR with PPO on ManiSoft."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from manisoft.control import (
    Critic,
    HistoryKoopmanLQRPolicy,
    KoopmanLQRActor,
    initialize_lqr_cost,
)
from manisoft.envs.koopman_tracking import (
    HistoryContextTrackingWrapper,
    KoopmanTipTrackingEnv,
)
from manisoft.koopman import load_checkpoint, sha256


DEFAULT_CHECKPOINT = Path(
    "/root/autodl-tmp/AC-MPC/work_dirs/"
    "manisoft_koopman_history_h10_abs_seed42_20260809/"
    "koopman_history/best_validation.pt"
)
DEFAULT_SCENARIO = Path(
    "/root/autodl-tmp/ManiSoft/configs/demo_elastica_fast.yaml"
)
DEFAULT_REFERENCE = Path(
    "/root/autodl-tmp/ManiSoft/work_dirs/"
    "random_reference_45d/reference.npz"
)


@dataclass
class Rollout:
    observations: torch.Tensor
    actions: torch.Tensor
    old_log_probabilities: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    rewards: np.ndarray
    distances: np.ndarray
    saturation: np.ndarray
    episode_returns: list[float]
    episode_lengths: list[int]
    episode_successes: list[bool]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "work_dirs/koopman_lqr_history_ppo_seed42_20260810"
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=1_000_000)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--update-epochs", type=int, default=10)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-6,
        help="Learning rate for the structured LQR actor and log standard deviation",
    )
    parser.add_argument(
        "--critic-learning-rate",
        type=float,
        default=3e-4,
    )
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=0.5)
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.02,
        help="Stop the current PPO update before exceeding this approximate KL",
    )
    parser.add_argument("--episode-steps", type=int, default=300)
    parser.add_argument("--success-threshold", type=float, default=0.0015)
    parser.add_argument("--success-streak", type=int, default=5)
    parser.add_argument("--absolute-action-limit", type=float, default=0.30)
    parser.add_argument("--max-delta", type=float, default=0.002)
    parser.add_argument("--feedback-scale", type=float, default=0.0045)
    parser.add_argument("--state-weight", type=float, default=0.001)
    parser.add_argument("--tip-weight", type=float, default=20.0)
    parser.add_argument("--control-weight", type=float, default=100000.0)
    parser.add_argument("--quadratic-log-scale", type=float, default=13.0)
    parser.add_argument(
        "--linear-scale",
        type=float,
        default=1e-8,
        help=(
            "Affine cost scale; near-zero is appropriate because this "
            "reference-error policy already has explicit feedforward"
        ),
    )
    parser.add_argument("--log-std-init", type=float, default=-9.21)
    parser.add_argument("--checkpoint-every-updates", type=int, default=1)
    parser.add_argument(
        "--resume",
        default="auto",
        help="auto, none, or a training checkpoint path",
    )
    parser.add_argument(
        "--reset-optimizer",
        action="store_true",
        help="Restore policy/RNG state but start with fresh Adam moments",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Override schedule with a short end-to-end gradient test",
    )
    args = parser.parse_args()
    if args.smoke:
        args.total_timesteps = 64
        args.rollout_steps = 64
        args.minibatch_size = 16
        args.update_epochs = 1
        args.episode_steps = 80
        args.resume = "none"
    positive = (
        args.total_timesteps,
        args.rollout_steps,
        args.minibatch_size,
        args.update_epochs,
        args.learning_rate,
        args.critic_learning_rate,
        args.gamma,
        args.gae_lambda,
        args.clip_range,
        args.max_grad_norm,
        args.target_kl,
        args.episode_steps,
        args.success_streak,
        args.absolute_action_limit,
        args.max_delta,
        args.feedback_scale,
        args.state_weight,
        args.tip_weight,
        args.control_weight,
        args.quadratic_log_scale,
        args.linear_scale,
        args.checkpoint_every_updates,
    )
    if min(positive) <= 0:
        raise ValueError("Training lengths, rates and controller scales must be positive")
    if not 0 < args.gamma <= 1 or not 0 < args.gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda must lie in (0, 1]")
    if args.minibatch_size > args.rollout_steps:
        raise ValueError("minibatch_size cannot exceed rollout_steps")
    return args


def select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_policy(
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[HistoryKoopmanLQRPolicy, dict[str, Any], np.ndarray, np.ndarray]:
    model, source_payload = load_checkpoint(
        args.checkpoint,
        map_location=device,
    )
    model = model.to(device).freeze_dynamics()
    if (model.state_dim, model.action_dim) != (45, 18):
        raise ValueError(
            "Training requires checkpoint dimensions (45, 18), got "
            f"({model.state_dim}, {model.action_dim})"
        )
    normalizers = source_payload.get("normalizers", {})
    if normalizers.get("action") != "absolute_physical_units":
        raise ValueError("Checkpoint must use absolute physical actions")
    state_statistics = normalizers["state"]
    state_mean_np = np.asarray(state_statistics["mean"], dtype=np.float32)
    state_std_np = np.asarray(state_statistics["std"], dtype=np.float32)
    if state_mean_np.shape != (45,) or state_std_np.shape != (45,):
        raise ValueError("Checkpoint state normalizer must be 45-D")
    state_mean = torch.as_tensor(state_mean_np, device=device)
    state_std = torch.as_tensor(state_std_np, device=device)

    with np.load(args.reference, allow_pickle=False) as reference:
        reference_state_np = np.asarray(
            reference["reference_state"], dtype=np.float32
        )
        reference_action_np = np.asarray(
            reference["reference_action"], dtype=np.float32
        ).reshape(-1)
    if reference_state_np.shape != (45,) or reference_action_np.shape != (18,):
        raise ValueError("Reference must contain 45-D state and 18-D action")
    reference_state = torch.as_tensor(reference_state_np, device=device)
    reference_action = torch.as_tensor(reference_action_np, device=device)

    control_config = source_payload.get("config", {}).get("control", {})
    actor_config = source_payload.get("config", {}).get("actor", {})
    actor = KoopmanLQRActor(
        model.A,
        model.B,
        model.C,
        context_dim=HistoryKoopmanLQRPolicy.TASK_CONTEXT_DIM,
        hidden_dims=tuple(actor_config.get("hidden_dims", (512, 512, 512))),
        activation=str(actor_config.get("activation", "gelu")),
        quadratic_log_scale=args.quadratic_log_scale,
        linear_scale=args.linear_scale,
        dare_tolerance=float(control_config.get("dare_tolerance", 1e-7)),
        dare_max_iterations=int(control_config.get("dare_max_iterations", 500)),
        dare_jitter=float(control_config.get("dare_jitter", 1e-6)),
        max_action=None,
    ).to(device)
    initialize_lqr_cost(
        actor,
        state_weight=args.state_weight,
        tip_weight=args.tip_weight,
        control_weight=args.control_weight,
    )
    critic = Critic(
        model.lifted_dim + HistoryKoopmanLQRPolicy.TASK_CONTEXT_DIM,
        hidden_dims=tuple(actor_config.get("critic_hidden_dims", (512, 512))),
        activation=str(actor_config.get("critic_activation", "gelu")),
    ).to(device)
    policy = HistoryKoopmanLQRPolicy(
        model,
        actor,
        critic,
        state_mean,
        state_std,
        reference_state,
        reference_action,
        feedback_scale=args.feedback_scale,
        max_delta=args.max_delta,
        log_std_init=args.log_std_init,
    ).to(device)
    return policy, source_payload, state_mean_np, state_std_np


def make_environment(
    args: argparse.Namespace,
    policy: HistoryKoopmanLQRPolicy,
    state_mean: np.ndarray,
    state_std: np.ndarray,
) -> HistoryContextTrackingWrapper:
    target_tip = policy.reference_state[
        policy.tip_indices
    ].detach().cpu().numpy()
    base = KoopmanTipTrackingEnv(
        args.scenario,
        target_tip=target_tip,
        episode_steps=args.episode_steps,
        success_threshold=args.success_threshold,
        success_streak=args.success_streak,
        absolute_action_limit=args.absolute_action_limit,
    )
    return HistoryContextTrackingWrapper(
        base,
        history_steps=policy.koopman.history_steps,
        state_mean=state_mean,
        state_std=state_std,
        max_delta=args.max_delta,
    )


@torch.no_grad()
def collect_rollout(
    env: HistoryContextTrackingWrapper,
    policy: HistoryKoopmanLQRPolicy,
    observation: np.ndarray,
    *,
    steps: int,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
    running_episode_return: float,
    running_episode_length: int,
) -> tuple[Rollout, np.ndarray, float, int]:
    observations: list[torch.Tensor] = []
    actions: list[torch.Tensor] = []
    log_probabilities: list[torch.Tensor] = []
    values: list[torch.Tensor] = []
    rewards: list[float] = []
    dones: list[float] = []
    distances: list[float] = []
    saturation: list[float] = []
    episode_returns: list[float] = []
    episode_lengths: list[int] = []
    episode_successes: list[bool] = []

    for _ in range(steps):
        observation_tensor = torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=device,
        )
        action, log_probability, value = policy.act(observation_tensor)
        next_observation, reward, terminated, truncated, info = env.step(
            action.detach().cpu().numpy()
        )
        done = bool(terminated or truncated)
        observations.append(observation_tensor)
        actions.append(action)
        log_probabilities.append(log_probability)
        values.append(value)
        rewards.append(float(reward))
        dones.append(float(done))
        distances.append(float(info["distance"]))
        saturation.append(float(info.get("action_saturation_ratio", 0.0)))
        running_episode_return += float(reward)
        running_episode_length += 1
        if done:
            episode_returns.append(running_episode_return)
            episode_lengths.append(running_episode_length)
            episode_successes.append(bool(info.get("is_success", False)))
            running_episode_return = 0.0
            running_episode_length = 0
            next_observation, _ = env.reset()
        observation = next_observation

    next_value = policy(
        torch.as_tensor(observation, dtype=torch.float32, device=device)
    ).value
    value_tensor = torch.stack(values)
    reward_tensor = torch.as_tensor(rewards, device=device)
    done_tensor = torch.as_tensor(dones, device=device)
    advantages = torch.zeros(steps, dtype=torch.float32, device=device)
    gae = torch.zeros((), dtype=torch.float32, device=device)
    for index in reversed(range(steps)):
        mask = 1.0 - done_tensor[index]
        following_value = (
            next_value if index == steps - 1 else value_tensor[index + 1]
        )
        temporal_difference = (
            reward_tensor[index]
            + gamma * following_value * mask
            - value_tensor[index]
        )
        gae = temporal_difference + gamma * gae_lambda * mask * gae
        advantages[index] = gae
    returns = advantages + value_tensor
    rollout = Rollout(
        observations=torch.stack(observations),
        actions=torch.stack(actions),
        old_log_probabilities=torch.stack(log_probabilities),
        returns=returns,
        advantages=advantages,
        rewards=np.asarray(rewards, dtype=np.float32),
        distances=np.asarray(distances, dtype=np.float32),
        saturation=np.asarray(saturation, dtype=np.float32),
        episode_returns=episode_returns,
        episode_lengths=episode_lengths,
        episode_successes=episode_successes,
    )
    return (
        rollout,
        np.asarray(observation, dtype=np.float32),
        running_episode_return,
        running_episode_length,
    )


def ppo_update(
    policy: HistoryKoopmanLQRPolicy,
    optimizer: torch.optim.Optimizer,
    rollout: Rollout,
    args: argparse.Namespace,
) -> dict[str, float]:
    metric_rows: dict[str, list[torch.Tensor]] = {
        "policy_loss": [],
        "value_loss": [],
        "entropy": [],
        "approx_kl": [],
        "clip_fraction": [],
        "gradient_norm": [],
    }
    sample_count = len(rollout.observations)
    minibatches_completed = 0
    actor_minibatches_completed = 0
    stopped_for_kl = False
    actor_updates_enabled = True
    for _ in range(args.update_epochs):
        permutation = torch.randperm(
            sample_count,
            device=rollout.observations.device,
        )
        for start in range(0, sample_count, args.minibatch_size):
            indices = permutation[start:start + args.minibatch_size]
            log_probability, entropy, values = policy.evaluate_actions(
                rollout.observations[indices],
                rollout.actions[indices],
            )
            advantages = rollout.advantages[indices]
            if len(advantages) > 1:
                advantages = (
                    advantages - advantages.mean()
                ) / (advantages.std() + 1e-8)
            log_ratio = (
                log_probability
                - rollout.old_log_probabilities[indices]
            )
            ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
            with torch.no_grad():
                approximate_kl = (
                    (ratio - 1.0) - log_ratio
                ).mean()
            if (
                actor_updates_enabled
                and actor_minibatches_completed > 0
                and float(approximate_kl.detach().cpu()) > args.target_kl
            ):
                stopped_for_kl = True
                actor_updates_enabled = False
            unclipped = ratio * advantages
            clipped = torch.clamp(
                ratio,
                1.0 - args.clip_range,
                1.0 + args.clip_range,
            ) * advantages
            policy_loss = (
                -torch.minimum(unclipped, clipped).mean()
                if actor_updates_enabled
                else torch.zeros((), device=values.device)
            )
            value_loss = (
                values - rollout.returns[indices]
            ).square().mean()
            entropy_mean = entropy.mean()
            loss = (
                policy_loss
                + args.value_coefficient * value_loss
                - (
                    args.entropy_coefficient * entropy_mean
                    if actor_updates_enabled
                    else 0.0
                )
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in policy.parameters() if parameter.requires_grad),
                args.max_grad_norm,
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("PPO gradient is NaN or Inf")
            optimizer.step()
            with torch.no_grad():
                clip_fraction = (
                    torch.abs(ratio - 1.0) > args.clip_range
                ).float().mean()
            for key, value in {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy_mean,
                "approx_kl": approximate_kl,
                "clip_fraction": clip_fraction,
                "gradient_norm": gradient_norm,
            }.items():
                metric_rows[key].append(value.detach())
            if actor_updates_enabled:
                actor_minibatches_completed += 1
            minibatches_completed += 1
    metrics = {
        key: float(torch.stack(values).mean().cpu())
        for key, values in metric_rows.items()
    }
    metrics.update(
        {
            "ppo_minibatches_completed": float(minibatches_completed),
            "ppo_actor_minibatches_completed": float(
                actor_minibatches_completed
            ),
            "ppo_stopped_for_kl": float(stopped_for_kl),
        }
    )
    return metrics


def checkpoint_payload(
    policy: HistoryKoopmanLQRPolicy,
    optimizer: torch.optim.Optimizer,
    args: argparse.Namespace,
    *,
    updates: int,
    timesteps: int,
    best_score: float,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "algorithm": "differentiable_history_koopman_lqr_ppo",
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "updates": updates,
        "timesteps": timesteps,
        "best_score": best_score,
        "elapsed_seconds": elapsed_seconds,
        "source_checkpoint": str(args.checkpoint.resolve()),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "scenario": str(args.scenario.resolve()),
        "reference": str(args.reference.resolve()),
        "args": vars(args),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }


def save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def maybe_resume(
    args: argparse.Namespace,
    policy: HistoryKoopmanLQRPolicy,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int, float, float, Path | None]:
    if args.resume.lower() == "none":
        return 0, 0, -math.inf, 0.0, None
    path = args.output / "last.pt" if args.resume.lower() == "auto" else Path(args.resume)
    if not path.is_file():
        if args.resume.lower() == "auto":
            return 0, 0, -math.inf, 0.0, None
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    policy.load_state_dict(payload["policy"])
    if not args.reset_optimizer:
        optimizer.load_state_dict(payload["optimizer"])
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = (
            args.critic_learning_rate
            if parameter_group.get("name") == "critic"
            else args.learning_rate
        )
    rng = payload.get("rng", {})
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if torch.cuda.is_available() and rng.get("cuda") is not None:
            torch.cuda.set_rng_state_all(
                [state.cpu() for state in rng["cuda"]]
            )
    return (
        int(payload["updates"]),
        int(payload["timesteps"]),
        float(payload.get("best_score", -math.inf)),
        float(payload.get("elapsed_seconds", 0.0)),
        path,
    )


def json_safe_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def main() -> None:
    args = parse_args()
    args.checkpoint = args.checkpoint.expanduser().resolve()
    args.scenario = args.scenario.expanduser().resolve()
    args.reference = args.reference.expanduser().resolve()
    args.output = args.output.expanduser().resolve()
    for required in (args.checkpoint, args.scenario, args.reference):
        if not required.is_file():
            raise FileNotFoundError(required)
    args.output.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = select_device(args.device)
    policy, source_payload, state_mean, state_std = build_policy(args, device)
    actor_parameters = [
        parameter for parameter in policy.actor.parameters()
        if parameter.requires_grad
    ]
    critic_parameters = [
        parameter for parameter in policy.critic.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.Adam(
        [
            {
                "params": actor_parameters,
                "lr": args.learning_rate,
                "name": "actor",
            },
            {
                "params": critic_parameters,
                "lr": args.critic_learning_rate,
                "name": "critic",
            },
            {
                "params": [policy.log_std],
                "lr": args.learning_rate,
                "name": "log_std",
            },
        ]
    )
    trainable = [*actor_parameters, *critic_parameters, policy.log_std]
    updates, timesteps, best_score, elapsed_before, resumed_from = maybe_resume(
        args,
        policy,
        optimizer,
        device,
    )
    metadata = {
        "algorithm": "differentiable_history_koopman_lqr_ppo",
        "device": str(device),
        "source_checkpoint": str(args.checkpoint),
        "source_checkpoint_sha256": sha256(args.checkpoint),
        "source_epoch": int(source_payload.get("epoch", -1)),
        "source_validation": float(source_payload.get("best_validation", math.nan)),
        "history_steps": int(policy.koopman.history_steps),
        "state_dim": policy.state_dim,
        "lifted_dim": policy.koopman.lifted_dim,
        "action_dim": policy.action_dim,
        "observation_dim": policy.observation_dim,
        "trainable_parameters": sum(parameter.numel() for parameter in trainable),
        "resumed_from": None if resumed_from is None else str(resumed_from),
        "args": json_safe_args(args),
    }
    (args.output / "config.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    (args.output / "status.json").write_text(
        json.dumps(
            {
                "event": "running",
                "updates": updates,
                "timesteps": timesteps,
                "resumed_from": (
                    None if resumed_from is None else str(resumed_from)
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"event": "initialized", **metadata}), flush=True)

    env = make_environment(args, policy, state_mean, state_std)
    observation, reset_info = env.reset(seed=args.seed)
    print(
        json.dumps(
            {
                "event": "environment_ready",
                "initial_distance": float(reset_info["distance"]),
                "target_tip": np.asarray(reset_info["target_tip"]).tolist(),
            }
        ),
        flush=True,
    )
    running_episode_return = 0.0
    running_episode_length = 0
    started = time.monotonic()
    metrics_path = args.output / "metrics.jsonl"
    try:
        while timesteps < args.total_timesteps:
            current_steps = min(
                args.rollout_steps,
                args.total_timesteps - timesteps,
            )
            rollout_started = time.monotonic()
            (
                rollout,
                observation,
                running_episode_return,
                running_episode_length,
            ) = collect_rollout(
                env,
                policy,
                observation,
                steps=current_steps,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                device=device,
                running_episode_return=running_episode_return,
                running_episode_length=running_episode_length,
            )
            rollout_seconds = time.monotonic() - rollout_started
            update_started = time.monotonic()
            update_metrics = ppo_update(policy, optimizer, rollout, args)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            update_seconds = time.monotonic() - update_started
            timesteps += current_steps
            updates += 1
            elapsed = elapsed_before + time.monotonic() - started
            completed_score = (
                float(np.mean(rollout.episode_returns))
                if rollout.episode_returns
                else float(np.mean(rollout.rewards))
            )
            row = {
                "update": updates,
                "timesteps": timesteps,
                "elapsed_seconds": elapsed,
                "rollout_seconds": rollout_seconds,
                "update_seconds": update_seconds,
                "steps_per_second": current_steps / max(
                    rollout_seconds + update_seconds, 1e-9
                ),
                "reward_mean": float(np.mean(rollout.rewards)),
                "reward_std": float(np.std(rollout.rewards)),
                "distance_mean": float(np.mean(rollout.distances)),
                "distance_final": float(rollout.distances[-1]),
                "distance_min": float(np.min(rollout.distances)),
                "saturation_mean": float(np.mean(rollout.saturation)),
                "completed_episodes": len(rollout.episode_returns),
                "episode_return_mean": (
                    float(np.mean(rollout.episode_returns))
                    if rollout.episode_returns
                    else None
                ),
                "episode_length_mean": (
                    float(np.mean(rollout.episode_lengths))
                    if rollout.episode_lengths
                    else None
                ),
                "success_rate": (
                    float(np.mean(rollout.episode_successes))
                    if rollout.episode_successes
                    else None
                ),
                "log_std_mean": float(policy.log_std.detach().mean().cpu()),
                **update_metrics,
            }
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps({"event": "update", **row}), flush=True)
            payload = checkpoint_payload(
                policy,
                optimizer,
                args,
                updates=updates,
                timesteps=timesteps,
                best_score=max(best_score, completed_score),
                elapsed_seconds=elapsed,
            )
            if updates % args.checkpoint_every_updates == 0:
                save_checkpoint(args.output / "last.pt", payload)
            if completed_score > best_score:
                best_score = completed_score
                payload["best_score"] = best_score
                save_checkpoint(args.output / "best.pt", payload)
        final_status = {
            "event": "complete",
            "updates": updates,
            "timesteps": timesteps,
            "elapsed_seconds": elapsed_before + time.monotonic() - started,
            "best_score": best_score,
        }
        (args.output / "status.json").write_text(
            json.dumps(final_status, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(final_status), flush=True)
    except BaseException as error:
        elapsed = elapsed_before + time.monotonic() - started
        emergency = checkpoint_payload(
            policy,
            optimizer,
            args,
            updates=updates,
            timesteps=timesteps,
            best_score=best_score,
            elapsed_seconds=elapsed,
        )
        emergency["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        save_checkpoint(args.output / "emergency.pt", emergency)
        failure = {
            "event": "failed",
            "updates": updates,
            "timesteps": timesteps,
            "elapsed_seconds": elapsed,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        (args.output / "status.json").write_text(
            json.dumps(failure, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(failure), flush=True)
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
