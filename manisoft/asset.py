from enum import Enum, EnumMeta
from pathlib import Path
from typing import NamedTuple


class _Asset(NamedTuple):
    name: str
    value: Path


class CustomEnumMeta(EnumMeta):

    def __getitem__(cls, name: str):
        if name in cls._member_map_:
            return cls._member_map_[name]
        return _Asset(
            name,
            Path("assets/objects") / f"{name.lower()}" / "model.obj"
        )


class Asset(Enum, metaclass=CustomEnumMeta):

    TABLE = Path("assets/objects/table/table.obj")
    SOFTROBOT = Path("./assets/robot/softrobot.obj")
    ROBOTIQ_2F85 = Path("assets/grippers/robotiq_2f85")
    ROBOTIQ_2F85_BASE_MOUNT = Path(
        "./assets/grippers/robotiq_2f85/assets/base_mount.stl"
    )
    ROBOTIQ_2F85_BASE = Path("./assets/grippers/robotiq_2f85/assets/base.stl")
    ROBOTIQ_2F85_DRIVER = Path(
        "./assets/grippers/robotiq_2f85/assets/driver.stl"
    )
    ROBOTIQ_2F85_COUPLER = Path(
        "./assets/grippers/robotiq_2f85/assets/coupler.stl"
    )
    ROBOTIQ_2F85_SPRING_LINK = Path(
        "./assets/grippers/robotiq_2f85/assets/spring_link.stl"
    )
    ROBOTIQ_2F85_FOLLOWER = Path(
        "./assets/grippers/robotiq_2f85/assets/follower.stl"
    )
    ROBOTIQ_2F85_PAD = Path("./assets/grippers/robotiq_2f85/assets/pad.stl")
    ROBOTIQ_2F85_SILICONE_PAD = Path(
        "./assets/grippers/robotiq_2f85/assets/silicone_pad.stl"
    )
    ARX_X5 = Path("./assets/grippers/arx_x5")
    ARX_X5_LINK1 = Path("./assets/grippers/arx_x5/meshes/link1.stl")
    ARX_X5_LINK2 = Path("./assets/grippers/arx_x5/meshes/link2.stl")
    ARX_X5_LINK3 = Path("./assets/grippers/arx_x5/meshes/link3.stl")
