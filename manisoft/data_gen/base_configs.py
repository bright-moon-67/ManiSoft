from dataclasses import dataclass, field
from typing import Any


@dataclass
class BackendConfig:
    dt: float = 0.0002
    enable_damping: bool = True
    enable_friction: bool = True
    enable_gravity: bool = True
    fix_robot_end: bool = True
    type: str = "ElasticaMujocoForceExchangeBackend"


@dataclass
class CameraConfig:
    name: str = "third"
    fov: float = 60
    look_at_position: list[float] = field(default_factory=lambda: [0, 0, 0.3])
    position: list[float] = field(default_factory=lambda: [0, 1.6, 1.6])


@dataclass
class ObjectConfig:
    asset: str
    position: list[float]
    rotation: list[float]
    size: float | list[float]
    density: float = 100
    k: float = 10000
    nu: float = 30
    collision_tolerance: float = 0.002


@dataclass
class RenderConfig:
    cameras: list[dict[str, Any]]
    resolution: list[float] = field(default_factory=lambda: [960, 640])
    render_border: list[float] = field(
        default_factory=lambda: [0.2, 0.8, 0.1, 1.0]
    )
    has_wall: bool = True
    light_energy: int = 500
    light_position: list[float] = field(default_factory=lambda: [0, 0, 2])
    light_rotation: list[float] = field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )
    plane_rotation: list[float] = field(
        default_factory=lambda: [0.0, 0.0, 0.0]
    )
    plane_texture: str = "assets/textures/rustic_floor.png"
    wall_texture: str = "assets/textures/gray_wall.png"


@dataclass
class SoftRobotConfig:
    asset: str = "softrobot"
    size: list[float] = field(default_factory=lambda: [-1, -0.8])
    damping_constant: float = 7
    density: float = 1000
    direction: list[float] = field(default_factory=lambda: [0, 0, 1])
    length: float = 1
    normal: list[float] = field(default_factory=lambda: [1, 0, 0])
    num_elements: int = 20
    poisson_ratio: float = 0.5
    radius: float = 0.05
    start: list[float] = field(default_factory=lambda: [0, 0, 0])
    youngs_modulus: float = 10000000.0
    gripper: str = "ARX_X5"
