from typing import NamedTuple

from .asset import Asset

BBOX = list[list[float]]
Vector3D = tuple[float, float, float]


class ObjectArgument(NamedTuple):
    position: Vector3D
    size: float | Vector3D
    rotation: Vector3D
    asset: Asset
    color: Vector3D | None = None
    texture: str | None = None
    density: float = 100
    k: float = 50
    nu: float = 10
    collision_tolerance: float = 1e-6


class SoftRobotArgument(NamedTuple):
    start: Vector3D
    direction: Vector3D
    normal: Vector3D
    length: float
    radius: float
    num_elements: int
    density: float
    youngs_modulus: float
    poisson_ratio: float
    damping_constant: float = 4
    asset: Asset | None = None
    size: tuple[float, float] = [-1, -1]
    head_tapered: bool = False
    gripper: Asset | None = None


class CameraArgument(NamedTuple):
    name: str
    position: Vector3D
    look_at_position: Vector3D
    fov: float
