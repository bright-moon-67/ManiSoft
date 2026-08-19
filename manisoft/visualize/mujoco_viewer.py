"""Live MuJoCo visualization for the coupled ManiSoft simulator."""

from collections.abc import Sequence

import mujoco
import mujoco.viewer
import numpy as np
import numpy.typing as npt


_DEFAULT_RGBA = np.array([0.45, 0.39, 1.0, 1.0], dtype=np.float32)
_IDENTITY = np.eye(3, dtype=np.float64).reshape(-1)
_ZERO_VECTOR = np.zeros(3, dtype=np.float64)


def _append_connector(
    scene: mujoco.MjvScene,
    geom_index: int,
    geom_type: mujoco.mjtGeom,
    radius: float,
    start: npt.NDArray[np.float64],
    end: npt.NDArray[np.float64],
    rgba: npt.NDArray[np.float32],
) -> None:
    """Append one connector geom to an already sized MuJoCo scene."""
    geom = scene.geoms[geom_index]
    mujoco.mjv_initGeom(
        geom,
        geom_type,
        _ZERO_VECTOR,
        _ZERO_VECTOR,
        _IDENTITY,
        rgba,
    )
    mujoco.mjv_connector(geom, geom_type, radius, start, end)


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
    clear_existing: bool = True,
) -> None:
    """Draw consecutive PyElastica nodes as MuJoCo capsule geoms.

    Args:
        scene: MuJoCo scene that receives the capsule geoms.
        element_positions: Consecutive soft-robot node positions.
        radius: Capsule radius in metres.
        rgba: Capsule color.
        clear_existing: Clear the scene before drawing. Set this to ``False``
            for offscreen rendering after ``Renderer.update_scene`` so the
            table and task objects remain visible.
    """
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
    start_index = 0 if clear_existing else scene.ngeom
    if start_index + num_segments > len(scene.geoms):
        raise ValueError(
            f"Viewer scene has room for {len(scene.geoms) - start_index} "
            f"additional geoms, but {num_segments} are required."
        )

    if clear_existing:
        scene.ngeom = 0
    for index, (start, end) in enumerate(zip(positions[:-1], positions[1:])):
        geom = scene.geoms[start_index + index]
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
    scene.ngeom = start_index + num_segments


def update_manisoft_softrobot_geoms(
    scene: mujoco.MjvScene,
    element_positions: Sequence[Sequence[float]] | npt.NDArray[np.float64],
    element_directors: npt.NDArray[np.float64],
    body_radius: float = 0.024,
    band_radius: float = 0.028,
    band_length: float = 0.013,
    pipe_offset: float = 0.027,
    pipe_radius: float = 0.0035,
    body_rgba: Sequence[float] = (0.5, 0.5, 0.5, 1.0),
    detail_rgba: Sequence[float] = (0.025, 0.025, 0.025, 1.0),
    clear_existing: bool = True,
) -> None:
    """Draw a fast approximation of ManiSoft's original textured arm mesh.

    The original ``softrobot.obj`` contains a grey rod, black rings, and three
    black longitudinal pipes.  Its rendered body radius is about 0.024 m after
    the standard ``size: [-1, -0.8]`` visual scaling, which is substantially
    smaller than the 0.05 m Elastica collision radius.  This function recreates
    that appearance using lightweight MuJoCo connector geoms.
    """
    positions = np.asarray(element_positions, dtype=np.float64)
    directors = np.asarray(element_directors, dtype=np.float64)
    body_color = np.asarray(body_rgba, dtype=np.float32)
    detail_color = np.asarray(detail_rgba, dtype=np.float32)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(
            "element_positions must have shape (num_nodes, 3), "
            f"got {positions.shape}."
        )
    num_segments = positions.shape[0] - 1
    if num_segments < 1:
        raise ValueError("At least two soft-robot nodes are required.")
    if directors.shape != (num_segments, 3, 3):
        raise ValueError(
            "element_directors must have shape (num_segments, 3, 3), "
            f"got {directors.shape}."
        )
    if not np.all(np.isfinite(positions)) or not np.all(np.isfinite(directors)):
        raise ValueError("Soft-robot positions and directors must be finite.")
    if min(body_radius, band_radius, band_length, pipe_offset, pipe_radius) <= 0:
        raise ValueError("All soft-robot visual dimensions must be positive.")
    if body_color.shape != (4, ) or detail_color.shape != (4, ):
        raise ValueError("Soft-robot RGBA colors must have shape (4,).")

    num_nodes = positions.shape[0]
    num_pipes = 3
    required_geoms = num_segments + num_pipes * num_segments + num_nodes
    start_index = 0 if clear_existing else scene.ngeom
    if start_index + required_geoms > len(scene.geoms):
        raise ValueError(
            f"Viewer scene has room for {len(scene.geoms) - start_index} "
            f"additional geoms, but {required_geoms} are required."
        )
    if clear_existing:
        scene.ngeom = 0

    geom_index = start_index
    for start, end in zip(positions[:-1], positions[1:]):
        _append_connector(
            scene,
            geom_index,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            body_radius,
            start,
            end,
            body_color,
        )
        geom_index += 1

    # PyElastica directors store the local cross-section axes in the first
    # two rows. Associate each node with the next element (and the tip with
    # the final element) to create three continuous pipe paths.
    node_directors = np.concatenate((directors, directors[-1:]), axis=0)
    for angle in np.linspace(0.0, 2.0 * np.pi, num_pipes, endpoint=False):
        offsets = pipe_offset * (
            np.cos(angle) * node_directors[:, 0, :]
            + np.sin(angle) * node_directors[:, 1, :]
        )
        pipe_positions = positions + offsets
        for start, end in zip(pipe_positions[:-1], pipe_positions[1:]):
            _append_connector(
                scene,
                geom_index,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
                pipe_radius,
                start,
                end,
                detail_color,
            )
            geom_index += 1

    for node_index, position in enumerate(positions):
        if node_index == 0:
            tangent = positions[1] - positions[0]
            start = position
            length = min(band_length, np.linalg.norm(tangent))
            end = position + tangent / np.linalg.norm(tangent) * length
        elif node_index == num_nodes - 1:
            tangent = positions[-1] - positions[-2]
            length = min(band_length, np.linalg.norm(tangent))
            start = position - tangent / np.linalg.norm(tangent) * length
            end = position
        else:
            tangent = positions[node_index + 1] - positions[node_index - 1]
            tangent_norm = np.linalg.norm(tangent)
            half_length = min(band_length * 0.5, tangent_norm * 0.25)
            start = position - tangent / tangent_norm * half_length
            end = position + tangent / tangent_norm * half_length
        _append_connector(
            scene,
            geom_index,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
            band_radius,
            start,
            end,
            detail_color,
        )
        geom_index += 1

    scene.ngeom = geom_index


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
    "update_manisoft_softrobot_geoms",
    "update_softrobot_geoms",
]
