"""Live MuJoCo visualization for the coupled ManiSoft simulator."""

from collections.abc import Sequence

import mujoco
import mujoco.viewer
import numpy as np
import numpy.typing as npt


_DEFAULT_RGBA = np.array([0.45, 0.39, 1.0, 1.0], dtype=np.float32)
_IDENTITY = np.eye(3, dtype=np.float64).reshape(-1)
_ZERO_VECTOR = np.zeros(3, dtype=np.float64)


def create_display_model(
    floor_size: float = 2.0,
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Create a minimal read-only MuJoCo model for pure-Elastica display.

    The coupled ManiSoft backend owns a real MuJoCo model (gripper + objects),
    but the decoupled ``ElasticaBackend`` deliberately creates none.  This
    helper builds a tiny scene containing only a ground plane so that
    ``SoftRobotMujocoViewer`` can open a window for the pure soft rod; the rod
    capsules are drawn into the viewer scene via ``update_softrobot_geoms``
    and never touch the physics here.
    """
    xml = (
        f'<mujoco model="elastica_display">\n'
        f'  <option timestep="0.0002"/>\n'
        f'  <worldbody>\n'
        f'    <geom name="floor" type="plane" '
        f'size="{floor_size} {floor_size} 0.1" '
        f'rgba="0.9 0.9 0.9 1" condim="3"/>\n'
        f'  </worldbody>\n'
        f'</mujoco>\n'
    )
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return model, data


def update_softrobot_geoms(
    scene: mujoco.MjvScene,
    element_positions: Sequence[Sequence[float]] | npt.NDArray[np.float64],
    radius: float,
    rgba: Sequence[float] | npt.NDArray[np.float32] = _DEFAULT_RGBA,
) -> None:
    """Draw consecutive PyElastica nodes as MuJoCo capsule geoms."""
    positions = np.asarray(element_positions, dtype=np.float64)
    color = np.asarray(rgba, dtype=np.float32)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(
            "element_positions must have shape (num_nodes, 3), "
            f"got {positions.shape}."
        )
    if positions.shape[0] < 2:
        raise ValueError("At least two soft-robot nodes are required.")
    if not np.all(np.isfinite(positions)):
        raise ValueError("element_positions must contain only finite values.")
    if radius <= 0:
        raise ValueError(f"radius must be positive, got {radius}.")
    if color.shape != (4, ):
        raise ValueError(f"rgba must have shape (4,), got {color.shape}.")

    num_segments = positions.shape[0] - 1
    if num_segments > len(scene.geoms):
        raise ValueError(
            f"Viewer scene supports {len(scene.geoms)} custom geoms, "
            f"but {num_segments} are required."
        )

    scene.ngeom = 0
    for index, (start, end) in enumerate(zip(positions[:-1], positions[1:])):
        geom = scene.geoms[index]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            _ZERO_VECTOR,
            _ZERO_VECTOR,
            _IDENTITY,
            color,
        )
        mujoco.mjv_connector(
            geom,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            radius,
            start,
            end,
        )
    scene.ngeom = num_segments


class SoftRobotMujocoViewer:
    """Passive MuJoCo viewer with PyElastica rod overlays."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        softrobot_radius: float,
        rgba: Sequence[float] = _DEFAULT_RGBA,
    ) -> None:
        self._model = model
        self._data = data
        self._softrobot_radius = softrobot_radius
        self._rgba = np.asarray(rgba, dtype=np.float32)
        self._viewer = None

    def launch(self) -> "SoftRobotMujocoViewer":
        """Launch a non-blocking native MuJoCo window."""
        if self._viewer is not None and self._viewer.is_running():
            return self

        self._viewer = mujoco.viewer.launch_passive(
            self._model,
            self._data,
        )
        with self._viewer.lock():
            self._viewer.cam.lookat[:] = (0.0, 0.0, 0.3)
            self._viewer.cam.distance = 2.5
            self._viewer.cam.azimuth = 90.0
            self._viewer.cam.elevation = -20.0
        return self

    def is_running(self) -> bool:
        """Return whether the viewer window is still open."""
        return self._viewer is not None and self._viewer.is_running()

    def sync(
        self,
        element_positions: (
            Sequence[Sequence[float]] | npt.NDArray[np.float64]
        ),
    ) -> bool:
        """Refresh rigid MuJoCo bodies and the soft-robot capsules."""
        if self._viewer is None:
            raise RuntimeError("Viewer has not been launched.")
        if not self._viewer.is_running():
            return False

        with self._viewer.lock():
            update_softrobot_geoms(
                self._viewer.user_scn,
                element_positions,
                self._softrobot_radius,
                self._rgba,
            )
        self._viewer.sync()
        return True

    def close(self) -> None:
        """Close the viewer window."""
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None

    def __enter__(self) -> "SoftRobotMujocoViewer":
        return self.launch()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


__all__ = [
    "SoftRobotMujocoViewer",
    "create_display_model",
    "update_softrobot_geoms",
]
