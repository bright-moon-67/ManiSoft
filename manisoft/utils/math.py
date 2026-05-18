from typing import Iterable, Self

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation as SciRotation

from ..arguments import Vector3D


class Rotation:

    def __init__(self, rotation: SciRotation) -> None:
        self.rotation = rotation

    @classmethod
    def from_matrix(cls, matrix: npt.NDArray[np.float_]) -> Self:
        rotation = SciRotation.from_matrix(matrix)
        return cls(rotation)

    @classmethod
    def from_directions(
        cls,
        directions: tuple[Vector3D, Vector3D, Vector3D],
    ) -> Self:
        normal = directions[0] / np.linalg.norm(directions[0])
        binormal = directions[1] / np.linalg.norm(directions[1])
        tangent = directions[2] / np.linalg.norm(directions[2])
        rot_matrix = np.column_stack([normal, binormal, tangent])
        if np.linalg.det(rot_matrix) < 0:
            rot_matrix[:, 0] *= -1

        rotation = SciRotation.from_matrix(rot_matrix)
        return cls(rotation)

    @classmethod
    def from_wxyz(cls, wxyz: tuple[float, float, float, float]) -> Self:
        quat_xyzw = np.array([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])
        rotation = SciRotation.from_quat(quat_xyzw)
        return cls(rotation)

    @classmethod
    def from_euler(
        cls,
        euler: tuple[float, float, float],
        degree=True,
        seq="xyz",
    ) -> Self:
        rotation = SciRotation.from_euler(seq, euler, degrees=degree)
        return cls(rotation)

    def to_matrix(self) -> npt.NDArray[np.float_]:
        return self.rotation.as_matrix()

    def to_directions(self) -> tuple[Vector3D, Vector3D, Vector3D]:
        rot_matrix = self.rotation.as_matrix()
        directions = [rot_matrix[:, 0], rot_matrix[:, 1], rot_matrix[:, 2]]
        return tuple(tuple(i) for i in directions)

    def to_wxyz(self) -> tuple[float, float, float, float]:
        quat_xyzw = self.rotation.as_quat()
        wxyz = (quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2])
        return wxyz

    def to_euler(self, degree=True, seq="xyz") -> tuple[float, float, float]:
        euler = self.rotation.as_euler(seq, degrees=degree)
        return tuple(euler)


def get_l2_dist(
    pos1: Iterable | npt.NDArray,
    pos2: Iterable | npt.NDArray,
) -> float:
    return np.linalg.norm(np.array(pos1) - np.array(pos2))


def softrobot_object_bbox_distances(
    element_positions: npt.NDArray[np.float_],
    bboxes: npt.NDArray[np.float_],
) -> npt.NDArray[np.float_]:
    """Calculate the distances between the soft robot elements center
    and the bounding boxes of the objects.
    Parameters
    ----------
    element_position : npt.NDArray[np.float_] (n_elements, 3)
        The positions of the soft robot elements.
    bboxes : npt.NDArray[np.float_]
        The bounding boxes of the objects, with shape (n_objects, 3, 2)
    """
    element_positions = element_positions[:, np.newaxis, :].repeat(
        bboxes.shape[0], axis=1
    )
    bboxes = bboxes[np.newaxis, ...].repeat(element_positions.shape[0], axis=0)
    left_distances = element_positions - bboxes[..., 0]
    right_distances = element_positions - bboxes[..., 1]
    abs_distances = np.minimum(np.abs(left_distances), np.abs(right_distances))
    signs = np.sign(left_distances) * np.sign(right_distances)
    xyz_distances = abs_distances * signs
    distances = np.max(xyz_distances, axis=-1)
    return distances


def interpolate_3d(
    start: Vector3D,
    direction: Vector3D,
    base_length: float,
    num_points: int = 20,
) -> npt.NDArray[np.float_]:
    """
    Uniformly interpolate and generate points from the start point along the specified direction in 3D space

    Parameters:
    start (array-like): Start point coordinates [x, y, z]
    direction (array-like): Direction vector [dx, dy, dz]
    base_length (float): Total length of the interpolation path
    num_points (int): Number of points to generate, default is 20

    Returns:
    numpy.ndarray: Array with shape (num_points, 3) containing coordinates of all interpolated points
    """
    start = np.array(start, dtype=float)
    direction = np.array(direction, dtype=float)

    direction_norm = np.linalg.norm(direction)
    if direction_norm == 0:
        raise ValueError("Direction vector cannot be a zero vector")

    unit_direction = direction / direction_norm

    t_values = np.linspace(0, base_length, num_points)

    points = start + t_values.reshape(-1, 1) * unit_direction

    return points


def compute_rotation_matrix(theta: npt.NDArray) -> npt.NDArray:

    Rx = np.array([[1, 0, 0], [0, np.cos(theta[0]), -np.sin(theta[0])],
                   [0, np.sin(theta[0]), np.cos(theta[0])]])

    Ry = np.array([[np.cos(theta[1]), 0, np.sin(theta[1])], [0, 1, 0],
                   [-np.sin(theta[1]), 0,
                    np.cos(theta[1])]])

    Rz = np.array([[np.cos(theta[2]), -np.sin(theta[2]), 0],
                   [np.sin(theta[2]), np.cos(theta[2]), 0], [0, 0, 1]])

    return Rz @ Ry @ Rx
