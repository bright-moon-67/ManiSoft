from multiprocessing import Pipe, Process
from pathlib import Path
from typing import Callable, Iterable, Protocol, Self, Sequence

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces
from PIL import Image

from ..arguments import (
    CameraArgument,
    ObjectArgument,
    SoftRobotArgument,
    Vector3D,
)
from ..asset import Asset
from ..backend import BaseBackend
from ..backend.base import SoftRobotState
from ..registry import BACKENDS, ENVIRONMENTS
from ..utils import get_all_init_params, load_yaml
from ..visualize.renderer import Renderer


class ParallelEnvManager:

    def __init__(self, env_creator: Callable, num_envs: int, env_args: list):

        self.num_envs = num_envs
        self.pipes = []
        self.processes = []

        for i in range(num_envs):
            parent_conn, child_conn = Pipe()
            self.pipes.append(parent_conn)

            p = Process(
                target=self._env_worker,
                args=(env_creator, env_args[i], child_conn),
                daemon=True
            )
            p.start()
            self.processes.append(p)

    @staticmethod
    def _env_worker(env_creator: Callable, env_arg, conn):
        env: object
        env = env_creator(env_arg)

        while True:
            func_name, arg, kwarg = conn.recv()

            if func_name is None:
                break
            func = env.__getattribute__(func_name)
            result = func(*arg, **kwarg)

            conn.send(result)

        conn.close()

    def call(
        self,
        func_name: str,
        args: list[Iterable] | None = None,
        kwargs: list[dict] | None = None,
    ):
        if args is None:
            args = [()] * self.num_envs
        if kwargs is None:
            kwargs = [dict()] * self.num_envs
        assert len(args) == self.num_envs and len(kwargs) == self.num_envs

        for pipe, arg, kwarg in zip(self.pipes, args, kwargs):
            pipe.send((func_name, arg, kwarg))

        results = []
        for pipe in self.pipes:
            result = pipe.recv()
            results.append(result)

        return results

    def close(self):

        for pipe in self.pipes:
            pipe.send((None, None, None))

        for p in self.processes:
            p.join()


class BaseEnvironment:

    def __init__(
        self,
        *args,
        has_gripper: bool,
        backend: BaseBackend,
        renderer: Renderer | None,
        update_interval: int,
        max_step: int,
        **kwargs,
    ):
        all_params = get_all_init_params(self.__class__)
        for key in list(kwargs.keys()):
            if key != "type" and key not in all_params:
                kwargs.pop(key)

        super().__init__(*args, **kwargs)
        self.has_gripper = has_gripper
        self._backend = backend
        self._renderer = renderer
        self.current_step = 0
        self.max_step = max_step
        self.update_interval = update_interval

    @property
    def backend(self) -> BaseBackend:
        """Return the physics backend used by this environment."""
        return self._backend

    @classmethod
    def from_dict(cls, configs: dict) -> Self:
        if (name := configs["softrobot"].get("asset")) is not None:
            configs["softrobot"]["asset"] = Asset[name.upper()]
        if (gripper := configs["softrobot"].get("gripper")) is not None:
            configs["softrobot"]["gripper"] = Asset[gripper.upper()]
        softrobot_argument = SoftRobotArgument(**configs["softrobot"])
        has_gripper = softrobot_argument.gripper is not None
        gripper_configs = load_yaml(
            softrobot_argument.gripper.value / "config.yaml"
        ) if has_gripper else []
        gripper_arguments = []
        for config in gripper_configs:
            config["asset"] = Asset[config["asset"].upper()]
            gripper_arguments.append(ObjectArgument(**config))
        object_arguments = []
        for config in configs.get("objects", []):
            config["asset"] = Asset[config["asset"].upper()]
            object_arguments.append(ObjectArgument(**config))
        backend = BACKENDS.build(
            configs["backend"],
            softrobot_config=softrobot_argument,
            object_configs=object_arguments,
        )

        renderer = Renderer(
            softrobot_argument,
            gripper_arguments + object_arguments,
            [CameraArgument(**c) for c in configs["renderer"].pop("cameras")],
            **configs["renderer"],
        ) if configs.get("renderer", None) else None

        if "type" in configs["environment"]:
            return ENVIRONMENTS.build(
                configs["environment"],
                has_gripper=has_gripper,
                backend=backend,
                renderer=renderer,
            )
        return cls(
            has_gripper=has_gripper,
            backend=backend,
            renderer=renderer,
            **configs["environment"],
        )

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        configs = load_yaml(path)
        return cls.from_dict(configs)

    def step(self, torque: list[Vector3D]) -> None:
        """
        torque: (n_elements, 3)
            - The torque to be applied to the soft robot.
        """
        for _ in range(self.update_interval):
            self._backend.step(torque)
            self.current_step += 1

    def step_with_torque_callback(
        self,
        torque_callback: Callable[
            [Sequence[float]], npt.NDArray[np.float64]
        ],
    ) -> None:
        """Advance one control period while refreshing torque every substep.

        The control command represented by ``torque_callback`` is held for
        ``update_interval`` physics steps. The callback receives the current
        element lengths before every physics step, so the distributed torque
        can be refreshed without materializing the complete robot state.
        """
        for _ in range(self.update_interval):
            torque = torque_callback(
                self._backend.softrobot_element_lengths
            )
            self._backend.step(torque)
            self.current_step += 1

    def get_state(
        self,
        has_image: bool = True,
        image_folder: Path | None = None,
        save_image: bool = True,
    ) -> tuple[npt.NDArray[np.uint8] | None, SoftRobotState]:
        softrobot_state = self._backend.softrobot_state
        if not has_image or self._renderer is None:
            return None, softrobot_state

        image_name = f"step_{{:0{len(str(self.max_step))}d}}".format(
            int(self.current_step)
        ) if save_image else "temp"

        gripper_positions = self._backend.gripper_positions \
            if self.has_gripper else []
        gripper_rotations = self._backend.gripper_rotations \
            if self.has_gripper else []
        object_positions = self._backend.object_positions
        object_rotations = self._backend.object_rotations
        image_paths = self._renderer.render(
            softrobot_state.element_positions,
            gripper_positions + object_positions,
            gripper_rotations + object_rotations,
            image_folder,
            image_name,
        )
        img_arrays = {}
        for c, p in image_paths.items():
            with Image.open(p) as img:
                img_arrays[c] = np.array(img)
        return img_arrays, softrobot_state


class RLTrainProtocol(Protocol):

    def get_patched_state(self) -> npt.NDArray[np.float64]:
        """
        Returns the state of the environment in a format suitable for training.
        This method should be implemented by the subclass.
        """

    def action_to_torque(
        self,
        action: npt.NDArray[np.float64],
    ) -> list[Vector3D]:
        """
        Converts the action from the RL agent to a torque vector.
        This method should be implemented by the subclass.
        """

    @property
    def reward(self) -> float:
        """
        Returns the reward for the current state.
        This method should be implemented by the subclass.
        """

    @property
    def terminated(self) -> bool:
        """
        Returns True if the episode is finished, False otherwise.
        This method should be implemented by the subclass.
        """

    @property
    def truncated(self) -> bool:
        """
        Returns True if the episode is truncated, False otherwise.
        This method should be implemented by the subclass.
        """


class SB3TrainWrappedEnvironment(gym.Env):

    env: RLTrainProtocol

    def __init__(
        self,
        configs: dict,
        action_space_range: tuple[float | str, float | str],
        action_space_shape: tuple[int, ...],
        observation_space_range: tuple[float | str, float | str],
        observation_space_shape: tuple[int, ...],
    ) -> None:
        super().__init__()

        self.configs = configs
        self.action_space = spaces.Box(
            low=action_space_range[0]
            if isinstance(action_space_range[0], float) else -np.inf,
            high=action_space_range[1]
            if isinstance(action_space_range[1], float) else np.inf,
            shape=action_space_shape,
            dtype=np.float64,
        )
        self.action = np.zeros(action_space_shape)
        self.observation_space = spaces.Box(
            low=observation_space_range[0]
            if isinstance(observation_space_range[0], float) else -np.inf,
            high=observation_space_range[1]
            if isinstance(observation_space_range[1], float) else np.inf,
            shape=observation_space_shape,
            dtype=np.float64,
        )

    def reset(
        self,
        *,
        seed=None,
        options=None,
    ) -> tuple[npt.NDArray[np.float64], dict]:
        for _, sub_config in self.configs.items():
            for k, v in sub_config.items():
                if isinstance(v, Asset):
                    sub_config[k] = v.name
        super().reset(seed=seed)
        self.configs["environment"]["rng"] = self.np_random
        self.env = BaseEnvironment.from_dict(self.configs)
        return self.get_state(), {}

    @classmethod
    def from_yaml(cls, path: Path) -> Self:
        configs = load_yaml(path)
        gym_config = configs["environment"].pop("gym")
        return cls(
            configs=configs,
            **gym_config,
        )

    def get_state(self) -> npt.NDArray[np.float64]:
        return self.env.get_patched_state()

    def step(
        self,
        action: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], float, bool, bool, dict]:

        torque = self.env.action_to_torque(action)
        self.env.step(torque)
        state = self.get_state()
        reward = self.env.reward
        terminated = self.env.terminated
        truncated = self.env.truncated

        return state, reward, terminated, truncated, {}

    def render(self, mode: str = "human") -> None:
        """
        This method does nothing, it is here for interfacing with OpenAI Gym.

        Parameters
        ----------
        mode

        Returns
        -------

        """
        return
