__all__ = ["BaseBackend"]

from abc import ABC, abstractmethod
from typing import NamedTuple, Sequence

from ..arguments import Vector3D


class SoftRobotState(NamedTuple):
    """
    Represents the state of the soft robot in the simulation.
    Contains positions of the soft robot's elements and distances to objects.

    Attributes:
        element_positions: List of positions of each element in the soft robot.
        element_directors: (n_elem, directions, dim),
                            directions: normal, binormal, tangent
        element_lengths: List of lengths of each element in the soft robot.
    """
    num_elements: int
    element_positions: list[Vector3D]
    element_velocities: list[Vector3D]
    element_angular_velocities: list[Vector3D]
    element_directors: list[tuple[Vector3D, Vector3D, Vector3D]]
    element_lengths: list[float]


class BaseBackend(ABC):

    softrobot_state: SoftRobotState
    softrobot_object_distances: list[float]
    object_positions: list[Vector3D]
    object_rotations: list[Vector3D]
    gripper_positions: list[Vector3D]
    gripper_rotations: list[Vector3D]
    gripper_joint_pose: tuple[float, float, float, float, float, float, float]
    grasp_state: bool
    object_bboxes: list[tuple[tuple[float, float], tuple[float, float],
                              tuple[float, float]]]

    @abstractmethod
    def step(self, torque: list[Vector3D]) -> None:
        """Performs a simulation step with the given torque."""
        raise NotImplementedError("Subclasses must implement this method.")

    @property
    @abstractmethod
    def softrobot_element_lengths(self) -> Sequence[float]:
        """Return the current soft-robot element lengths."""
        raise NotImplementedError

    @abstractmethod
    def pick(self, object_index: int, tolerance: float) -> bool:
        """
        Grab an object by its index in the list of objects.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def place(self) -> None:
        """
        Release the currently grabbed object.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    @abstractmethod
    def has_collision(self, tolerance: float) -> bool:
        """
        Check if the soft robot has collided with any object.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def collision_matrix(self) -> list[list[bool]]:
        """
        Returns a matrix indicating collisions between the soft robot's elements
        and objects in the environment.
        """
        raise NotImplementedError("Subclasses must implement this method.")
