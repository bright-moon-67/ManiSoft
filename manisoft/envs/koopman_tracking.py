"""Online tip tracking environment for history-context Koopman control."""

from __future__ import annotations

from collections import deque
import gc
from pathlib import Path
from typing import Any, Sequence

import gymnasium as gym
import numpy as np

from manisoft.envs.vlm_env import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.utils import (
    KOOPMAN_PHYSICAL_STATE_DIM,
    KOOPMAN_TIP_POSITION_SLICE,
    koopman_section_state,
    load_yaml,
)


class KoopmanTipTrackingEnv(gym.Env):
    """45-D physical state and 18-D absolute muscle-action environment."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        scenario_path: str | Path,
        *,
        target_tip: Sequence[float],
        episode_steps: int = 300,
        success_threshold: float = 0.0015,
        success_streak: int = 5,
        absolute_action_limit: float = 0.30,
        settle_steps: int = 50,
    ) -> None:
        super().__init__()
        self.scenario_path = Path(scenario_path).expanduser().resolve()
        self.target_tip = np.asarray(target_tip, dtype=np.float32).reshape(-1)
        if not self.scenario_path.is_file():
            raise FileNotFoundError(self.scenario_path)
        if self.target_tip.shape != (3,) or not np.isfinite(self.target_tip).all():
            raise ValueError("target_tip must be a finite three-vector")
        if min(episode_steps, success_streak, settle_steps) < 1:
            raise ValueError("Episode, streak and settling lengths must be positive")
        if min(success_threshold, absolute_action_limit) <= 0:
            raise ValueError("Tracking threshold and action limit must be positive")

        self.episode_steps = int(episode_steps)
        self.success_threshold = float(success_threshold)
        self.required_success_streak = int(success_streak)
        self.absolute_action_limit = float(absolute_action_limit)
        self.settle_steps = int(settle_steps)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(KOOPMAN_PHYSICAL_STATE_DIM,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-self.absolute_action_limit,
            high=self.absolute_action_limit,
            shape=(18,),
            dtype=np.float32,
        )
        self.sim = None
        self.muscle = None
        self.previous_distance = 0.0
        self.target_scale = 1.0
        self.step_count = 0
        self.success_count = 0

    def _physical_state(self) -> np.ndarray:
        state = koopman_section_state(self.sim._backend.softrobot_state)
        if state.shape != self.observation_space.shape:
            raise RuntimeError(f"Unexpected Koopman state shape {state.shape}")
        return state

    @staticmethod
    def _tip(state: np.ndarray) -> np.ndarray:
        return state[KOOPMAN_TIP_POSITION_SLICE]

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        self.close()
        config = load_yaml(self.scenario_path)
        config.pop("renderer", None)
        self.sim = VisionLanguageManipulationEnvironment.from_dict(config)
        soft = self.sim._backend.softrobot_state
        self.muscle = SplineMuscle(
            robot_length=float(np.sum(soft.element_lengths)),
            robot_num_elements=int(soft.num_elements),
            number_of_control_points=6,
            muscle_torque_scale=30,
        )
        self.muscle.set_activation(np.zeros((6, 3), dtype=np.float64))

        def zero_torque(element_lengths: np.ndarray) -> np.ndarray:
            return self.muscle.evaluate(element_lengths)

        for _ in range(self.settle_steps):
            self.sim.step_with_torque_callback(zero_torque)
        state = self._physical_state()
        distance = float(np.linalg.norm(self._tip(state) - self.target_tip))
        self.previous_distance = distance
        self.target_scale = max(distance, 1e-6)
        self.step_count = 0
        self.success_count = 0
        return state, {
            "target_tip": self.target_tip.copy(),
            "distance": distance,
            "is_success": False,
        }

    def step(
        self,
        absolute_action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(absolute_action, dtype=np.float32).reshape(-1)
        if action.shape != (18,) or not np.isfinite(action).all():
            raise ValueError("Action must be a finite 18-vector")
        action = np.clip(
            action,
            self.action_space.low,
            self.action_space.high,
        )
        self.muscle.set_activation(action.reshape(6, 3))

        def current_torque(element_lengths: np.ndarray) -> np.ndarray:
            return self.muscle.evaluate(element_lengths)

        self.sim.step_with_torque_callback(current_torque)
        state = self._physical_state()
        distance = float(np.linalg.norm(self._tip(state) - self.target_tip))
        progress = (self.previous_distance - distance) / self.target_scale
        distance_ratio = distance / self.target_scale
        normalized_action = action / self.absolute_action_limit
        reward = (
            float(np.exp(-distance_ratio) - np.exp(-1.0))
            + 2.0 * float(np.clip(progress, -0.2, 0.2))
            - 0.01 * float(np.mean(normalized_action**2))
        )
        self.step_count += 1
        self.success_count = (
            self.success_count + 1
            if distance <= self.success_threshold
            else 0
        )
        terminated = self.success_count >= self.required_success_streak
        truncated = self.step_count >= self.episode_steps and not terminated
        if terminated:
            reward += 5.0
        self.previous_distance = distance
        return state, float(reward), terminated, truncated, {
            "distance": distance,
            "target_tip": self.target_tip.copy(),
            "is_success": bool(terminated),
            "success_streak": self.success_count,
            "applied_action": action.copy(),
        }

    def close(self) -> None:
        self.sim = None
        self.muscle = None
        gc.collect()


class HistoryContextTrackingWrapper(gym.Wrapper):
    """Expose ``[state, normalized-state/action history, target_tip]``."""

    def __init__(
        self,
        env: gym.Env,
        *,
        history_steps: int,
        state_mean: Sequence[float] | np.ndarray,
        state_std: Sequence[float] | np.ndarray,
        max_delta: float = 0.002,
    ) -> None:
        super().__init__(env)
        if history_steps < 1 or max_delta <= 0:
            raise ValueError("history_steps and max_delta must be positive")
        self.history_steps = int(history_steps)
        self.state_dim = int(env.observation_space.shape[0])
        self.action_dim = int(env.action_space.shape[0])
        self.context_dim = self.history_steps * (
            self.state_dim + self.action_dim
        )
        self.state_mean = np.asarray(state_mean, dtype=np.float32).reshape(-1)
        self.state_std = np.asarray(state_std, dtype=np.float32).reshape(-1)
        if self.state_mean.shape != (self.state_dim,) or self.state_std.shape != (
            self.state_dim,
        ):
            raise ValueError("State normalizer does not match the environment")
        if not np.isfinite(self.state_mean).all() or not np.isfinite(
            self.state_std
        ).all():
            raise ValueError("State normalizer contains NaN or Inf")
        self.state_std = np.maximum(self.state_std, 1e-6)
        self.max_delta = np.full(self.action_dim, max_delta, dtype=np.float32)
        self.state_history: deque[np.ndarray] = deque(maxlen=self.history_steps)
        self.action_history: deque[np.ndarray] = deque(maxlen=self.history_steps)
        self.previous_action = np.zeros(self.action_dim, dtype=np.float32)
        observation_dim = self.state_dim + self.context_dim + 3
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_dim,),
            dtype=np.float32,
        )
        self.action_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.action_dim,),
            dtype=np.float32,
        )

    def _context(self) -> np.ndarray:
        states = np.asarray(self.state_history, dtype=np.float32)
        actions = np.asarray(self.action_history, dtype=np.float32)
        normalized_states = (states - self.state_mean) / self.state_std
        return np.concatenate(
            (normalized_states.reshape(-1), actions.reshape(-1))
        ).astype(np.float32, copy=False)

    def _observation(self, state: np.ndarray) -> np.ndarray:
        return np.concatenate(
            (
                np.asarray(state, dtype=np.float32),
                self._context(),
                np.asarray(self.env.target_tip, dtype=np.float32),
            )
        ).astype(np.float32, copy=False)

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        state, info = self.env.reset(**kwargs)
        self.state_history.clear()
        self.action_history.clear()
        for _ in range(self.history_steps):
            self.state_history.append(state.copy())
            self.action_history.append(
                np.zeros(self.action_dim, dtype=np.float32)
            )
        self.previous_action.fill(0.0)
        return self._observation(state), info

    def step(self, requested_action: np.ndarray):
        requested = np.asarray(requested_action, dtype=np.float32).reshape(-1)
        if requested.shape != (self.action_dim,) or not np.isfinite(requested).all():
            raise ValueError("Requested action must be a finite action vector")
        low = np.maximum(
            np.asarray(self.env.action_space.low, dtype=np.float32),
            self.previous_action - self.max_delta,
        )
        high = np.minimum(
            np.asarray(self.env.action_space.high, dtype=np.float32),
            self.previous_action + self.max_delta,
        )
        applied = np.clip(requested, low, high).astype(np.float32)
        previous = self.previous_action.copy()
        state, reward, terminated, truncated, info = self.env.step(applied)
        self.previous_action[:] = applied
        self.state_history.append(state.copy())
        self.action_history.append(applied.copy())
        saturated = np.abs(applied - requested) > 8 * np.finfo(np.float32).eps
        info = dict(info)
        info.update(
            {
                "requested_absolute_action": requested.copy(),
                "applied_action": applied.copy(),
                "applied_delta_action": applied - previous,
                "action_saturation_ratio": float(np.mean(saturated)),
            }
        )
        return (
            self._observation(state),
            reward,
            terminated,
            truncated,
            info,
        )
