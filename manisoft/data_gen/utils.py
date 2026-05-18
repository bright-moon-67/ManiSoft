import re
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..utils import Rotation


def pose_matrix_to_pos_euler(
    pose_matrix: npt.NDArray,
    degree: bool = False,
) -> tuple[npt.NDArray, npt.NDArray]:
    position = (pose_matrix[0, 3], pose_matrix[1, 3], pose_matrix[2, 3])
    rot = Rotation.from_matrix(pose_matrix[:3, :3]).to_euler(degree=degree)
    rot = np.array(rot)
    rot = np.where(rot < 0, rot + 360, rot)
    return np.array(position), rot


def get_assets_with_annotation(category: str, info_dir: Path):
    assets = []
    for asset in info_dir.iterdir():
        asset_class = re.match(r'(.*?)\d+', asset.name).group(1)
        if asset_class == category:
            assets.append(asset.name.split(".")[0])
    assets.sort()
    return assets
