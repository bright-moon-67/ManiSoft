from typing import Iterable

import elastica as ea
import numba
import numpy as np
import numpy.typing as npt
from elastica import (
    AllowedContactType,
    BaseSystemCollection,
    CallBacks,
    Connections,
    Constraints,
    Contact,
    DamperBase,
    Damping,
    Forcing,
    NoContact,
    OneEndFixedRod,
    PositionVerlet,
    RodType,
    SystemType,
)
from elastica._linalg import _batch_dot, _batch_norm, _batch_product_k_ik_to_ik
from elastica.mesh.mesh_initializer import Mesh
from elastica.rigidbody.rigid_body import RigidBodyBase
from elastica.rod import RodBase
from elastica.surface.surface_base import SurfaceBase
from elastica.timestepper import extend_stepper_interface

from ..arguments import ObjectArgument, SoftRobotArgument, Vector3D

# Environment variant selector (was never defined upstream).
# 0: gravity along -z (vertical rod, demo scene), 1: gravity along -y.
ENVIRONMENT_VARIANCE = 0
from ..asset import Asset
from ..registry import BACKENDS
from ..utils import softrobot_object_bbox_distances
from .base import BaseBackend, SoftRobotState


def find_contact_faces_idx_xyz(
    faces_grid, x_min, y_min, z_min, grid_size, position_collection
):
    # Convert node coordinates to element center coordinates
    element_position = ea.contact_utils._node_to_element_position(
        position_collection
    )
    n_element = element_position.shape[-1]

    # Pre-allocate lists to improve performance
    position_idx_list = []
    face_idx_list = []

    # 3D grid coordinate calculation (vectorized)
    grid_coords = (
        element_position[:3, :] - np.array([[x_min], [y_min], [z_min]])
    ) / grid_size
    grid_x, grid_y, grid_z = np.round(grid_coords[0]
                                      ), np.round(grid_coords[1]
                                                  ), np.round(grid_coords[2])

    # Safe query function (3D version)
    def safe_get_3d(x, y, z):
        return faces_grid.get((int(x), int(y), int(z)), np.array([],
                                                                 dtype=int))

    # Define 3D neighborhood offsets (3x3x3 neighborhood)
    neighbor_offsets = [
        (0, 0, 0),  # Current grid
        (-1, 0, 0),  # x-1
        (1, 0, 0),  # x+1
        (0, -1, 0),  # y-1
        (0, 1, 0),  # y+1
        (0, 0, -1),  # z-1
        (0, 0, 1),  # z+1
        # More neighborhood offsets can be added as needed
    ]

    for i in range(n_element):
        queries = []
        # Iterate through all neighborhood offsets
        for dx, dy, dz in neighbor_offsets:
            x = grid_x[i] + dx
            y = grid_y[i] + dy
            z = grid_z[i] + dz
            queries.append(safe_get_3d(x, y, z))

        # Merge and deduplicate
        face_idx_element = np.unique(np.concatenate(queries))

        if face_idx_element.size > 0:
            position_idx_list.extend([i] * len(face_idx_element))
            face_idx_list.extend(face_idx_element.tolist())

    return (
        np.array(position_idx_list,
                 dtype=int), np.array(face_idx_list,
                                      dtype=int), element_position
    )


@numba.njit(cache=True)
def surface_grid_numba_xyz(
    faces, grid_size, face_x_left, face_x_right, face_y_down, face_y_up,
    face_z_bottom, face_z_top
):
    """
    3D grid division version
    faces shape should be (3, m, n), where m is the number of faces, n is the number of vertices
    """
    # Calculate 3D space range
    x_min = np.min(faces[0, :, :])
    y_min = np.min(faces[1, :, :])
    z_min = np.min(faces[2, :, :])

    # Calculate number of grids in each direction
    n_x = int(np.ceil((np.max(faces[0, :, :]) - x_min) / grid_size))
    n_y = int(np.ceil((np.max(faces[1, :, :]) - y_min) / grid_size))
    n_z = int(np.ceil((np.max(faces[2, :, :]) - z_min) / grid_size))

    faces_grid = dict()

    # 3D grid traversal
    for i in range(n_x):
        x_l = x_min + i * grid_size
        x_r = x_min + (i + 1) * grid_size

        for j in range(n_y):
            y_d = y_min + j * grid_size
            y_u = y_min + (j + 1) * grid_size

            for k in range(n_z):
                z_b = z_min + k * grid_size
                z_t = z_min + (k + 1) * grid_size

                # Six-direction non-overlap check
                mask = ((face_x_left > x_r) |  # Face on right
                        (face_x_right < x_l) |  # Face on left
                        (face_y_down > y_u) |  # Face on top
                        (face_y_up < y_d) |  # Face on bottom
                        (face_z_bottom > z_t) |  # Face in front
                        (face_z_top < z_b)  # Face behind
                        ) == 0  # Invert to get intersecting faces

                if np.any(mask):
                    faces_grid[(i, j, k)] = np.where(mask)[0]

    return faces_grid


def surface_grid_xyz(faces, grid_size):
    """
    Returns the faces_grid dictionary for rod-meshsurface contact
    This function only creates the faces_grid dict;
    the user must store the data in a binary file using pickle.dump
    """
    face_x_left = np.min(faces[0, :, :], axis=0)
    face_y_down = np.min(faces[1, :, :], axis=0)
    face_x_right = np.max(faces[0, :, :], axis=0)
    face_y_up = np.max(faces[1, :, :], axis=0)
    face_z_bottom = np.min(faces[2, :, :], axis=0)
    face_z_top = np.max(faces[2, :, :], axis=0)

    return dict(
        surface_grid_numba_xyz(
            faces,
            grid_size,
            face_x_left,
            face_x_right,
            face_y_down,
            face_y_up,
            face_z_bottom,
            face_z_top,
        )
    )


@numba.njit(cache=True)
def _calculate_contact_forces_rod_mesh_surface(
    faces_normals: np.ndarray,
    faces_centers: np.ndarray,
    element_position: np.ndarray,
    position_idx_array: np.ndarray,
    face_idx_array,
    surface_tol: float,
    k: float,
    nu: float,
    radius: np.array,
    mass: np.array,
    velocity_collection: np.ndarray,
    external_forces: np.ndarray,
) -> tuple:
    """
    This function computes the plane force response on the element, in the
    case of contact. Contact model given in Eqn 4.8 Gazzola et. al. RSoS 2018
    paper is used.

    Parameters
    ----------
    faces_normals: np.ndarray
        mesh cell's normal vectors
    faces_centers: np.ndarray
        mesh cell's center points
    element_position: np.ndarray
        rod element's center points
    position_idx_array: np.ndarray
        rod element's index array
    face_idx_array: np.ndarray
        mesh cell's index array
    surface_tol: float
        Penetration tolerance between the surface and the rod-like object
    k: float
        Contact spring constant
    nu: float
        Contact damping constant
    radius: np.array
        rod element's radius
    mass: np.array
        rod element's mass
    velocity_collection: np.ndarray
        rod element's velocity
    external_forces: np.ndarray
        rod element's external forces

    Returns
    -------
    magnitude of the plane response
    """

    # Damping force response due to velocity towards the plane
    element_velocity = ea.contact_utils._node_to_element_velocity(
        mass=mass, node_velocity_collection=velocity_collection
    )

    if len(face_idx_array) > 0:
        element_position_contacts = element_position[:, position_idx_array]
        contact_face_centers = faces_centers[:, face_idx_array]
        normals_on_elements = faces_normals[:, face_idx_array]
        radius_contacts = radius[position_idx_array]
        element_velocity_contacts = element_velocity[:, position_idx_array]

    else:
        element_position_contacts = element_position
        contact_face_centers = np.zeros_like(element_position)
        normals_on_elements = np.zeros_like(element_position)
        radius_contacts = radius
        element_velocity_contacts = element_velocity

    # Elastic force response due to penetration

    distance_from_plane = _batch_dot(
        normals_on_elements,
        (element_position_contacts - contact_face_centers)
    )
    plane_penetration = (
        -np.abs(np.minimum(distance_from_plane - radius_contacts, 0.0))**1.5
    )
    elastic_force = -k * _batch_product_k_ik_to_ik(
        plane_penetration, normals_on_elements
    )

    normal_component_of_element_velocity = _batch_dot(
        normals_on_elements, element_velocity_contacts
    )
    damping_force = -nu * _batch_product_k_ik_to_ik(
        normal_component_of_element_velocity, normals_on_elements
    )

    # Compute total plane response force
    plane_response_force_contacts = elastic_force + damping_force

    # Check if the rod elements are in contact with plane.
    no_contact_point_idx = np.where((distance_from_plane
                                     - radius_contacts) > surface_tol)[0]
    # If rod element does not have any contact with plane, plane cannot apply
    # response
    # force on the element. Thus lets set plane response force to 0.0 for
    # the no contact points.
    plane_response_force_contacts[..., no_contact_point_idx] = 0.0

    plane_response_forces = np.zeros_like(external_forces)
    for i in range(len(position_idx_array)):
        plane_response_forces[:, position_idx_array[i]
                              ] += plane_response_force_contacts[:, i]

    # Update the external forces
    ea.contact_utils._elements_to_nodes_inplace(
        plane_response_forces, external_forces
    )
    return (
        _batch_norm(plane_response_force_contacts),
        no_contact_point_idx,
        normals_on_elements,
    )


class RigidBodyAnalyticalLinearDamper(DamperBase):

    def __init__(self, damping_constant, time_step, **kwargs):
        """
        Analytical linear damper initializer

        Parameters
        ----------
        damping_constant : float
            Damping constant for the analytical linear damper.
        time_step : float
            Time-step of simulation
        """
        super().__init__(**kwargs)
        # Compute the damping coefficient for translational velocity
        mass = self._system.mass
        self.translational_damping_coefficient = np.exp(
            -damping_constant * time_step
        )

        # Compute the damping coefficient for exponential velocity
        self.rotational_damping_coefficient = np.exp(
            -damping_constant * time_step * mass
            * np.diagonal(self._system.inv_mass_second_moment_of_inertia).T
        )

    def dampen_rates(self, system: RigidBodyBase, time: float):
        system.velocity_collection[:] = (
            system.velocity_collection * self.translational_damping_coefficient
        )

        system.omega_collection[:] = system.omega_collection * np.power(
            self.rotational_damping_coefficient, 1.0
        )


class MeshSurface(SurfaceBase, Mesh):

    def __init__(self, filepath: str) -> None:
        """
        Mesh surface initializer.

        Parameters
        ----------
        mesh file path (stl): str
            - path to the mesh file

        Attributes:
        -----------

        mesh_surface.faces:
            - Stores the coordinates of the 3 vertices of each of the n faces
                of the imported mesh.
            - Dimension: (3 spatial coordinates, 3 vertices, n faces)

        mesh_surface.face_normals:
            - Stores the coordinates of the unit normal vector of
                each of the n faces.
            - Dimension: (3 spatial coordinates, n faces)

        mesh_surface.face_centers:
            - Stores the coordinates of the position vector of each of
                the n face centers.
            - Dimension: (3 spatial coordinates, n faces)

        mesh_surface.mesh_scale:
            - Stores the 3 dimensions of the smallest box that could
                fit the mesh.
            - Dimension: (3 spatial lengths)

        mesh_surface.mesh_center:
            - Stores the coordinates of the position vector of the center of
                the smallest box that could fit the mesh.
            - Dimension: (3 spatial coordinates)

        mesh_surface.mesh_orientation:
            - store the 3 orthonormal basis vectors that define the
                mesh orientation.
            - Dimension: (3 spatial coordinates, 3 orthonormal basis vectors)
            - Initial value: [[1,0,0],[0,1,0],[0,0,1]]

        mesh_surface.model_path:
            - Stores the path to the mesh file.

        Methods:
        --------

        mesh_surface.mesh_update():
        Parameters: None
            - This method updates/refreshes the mesh attributes in
                pyelastica geometry.
            - By default this method is called at initialization and after
                every method that might change the mesh attributes.

        mesh_surface.visualize():
        Parameters: None
            - This method visualizes the mesh using pyvista.

        mesh_surface.translate():
        Parameters: {numpy.ndarray-(3 spatial coordinates)}
        ex : mesh.translate(np.array([1,1,1]))
            - This method translates the mesh by a given vector.
            - By default, the mesh's center is at the origin;
            by calling this method, the mesh's center is translated to
                the given vector.

        mesh_surface.scale():
        Parameters: {numpy.ndarray-(3 spatial constants)}
        ex : mesh.scale(np.array([1,1,1]))
            - This method scales the mesh by a given factor in respective axes.

        mesh_surface.rotate():
        Parameters: {rotation_axis: unit vector[numpy.ndarray-(3 spatial
            coordinates)], angle: in degrees[float]}
        ex : mesh.rotate(np.array([1,0,0]), 90)
            - This method rotates the mesh by a given angle about a given axis.
        """
        SurfaceBase.__init__(
            self
        )  # inhereting the parent class attributes, methods
        Mesh.__init__(self, filepath)

        self.model_path = filepath
        mesh_surface = Mesh(filepath)
        # using a mesh method so flake doesn't throw the error of unused variable
        mesh_surface.mesh_update()

    @property
    def position_collection(self) -> npt.NDArray[np.float_]:
        """
        Returns the position collection of the mesh surface.
        """
        return np.array(self.mesh_center)


class RodMeshSurfaceContactWithGridMethod(NoContact):
    """
    This class is for applying contact forces between rod-mesh_surface.
    First system is always rod and second system is always mesh_surface.

    Examples
    --------
    How to define contact between rod and mesh_surface.

    >>> simulator.detect_contact_between(rod, mesh_surface).using(
    ...    RodMeshSurfaceContactWithGridMethod,
    ...    k=1e4,
    ...    nu=10,
    ...    surface_tol=1e-2,
    ... )
    """

    def __init__(
        self,
        k: float,
        nu: float,
        faces_grid: dict,
        grid_size: float,
        surface_tol=1e-4
    ):
        """

        Parameters
        ----------
        k: float
            Stiffness coefficient between the plane and the rod-like object.
        nu: float
            Dissipation coefficient between the plane and the rod-like object.
        faces_grid: dict
            Dictionary containing the grid information of the mesh surface.
        grid_size: float
            Grid size of the mesh surface.
        surface_tol: float
            Penetration tolerance between the surface and the rod-like object.

        """
        super(RodMeshSurfaceContactWithGridMethod, self).__init__()
        # n_faces = faces.shape[-1]
        self.k = k
        self.nu = nu
        self.faces_grid = faces_grid
        self.grid_size = grid_size
        self.surface_tol = surface_tol

    def _check_systems_validity(
        self,
        system_one: SystemType,
        system_two: AllowedContactType,
        faces_grid: dict,
        grid_size: float,
    ) -> None:
        """
        This checks the contact order and type of a SystemType object and an AllowedContactType object.
        For the RodMeshSurfaceContact class first_system should be a rod and second_system should be a mesh_surface;
        morever, the imported grid's attributes should match imported rod-mesh_surface(in contact) grid's attributes.

        Parameters
        ----------
        system_one
            SystemType
        system_two
            AllowedContactType
        """
        if not issubclass(system_one.__class__, RodBase) or not issubclass(
            system_two.__class__, MeshSurface
        ):
            raise TypeError(
                "Systems provided to the contact class have incorrect order/type. \n"
                " First system is {0} and second system is {1}. \n"
                " First system should be a rod, second should be a mesh surface"
                .format(system_one.__class__, system_two.__class__)
            )

        elif not faces_grid["grid_size"] == grid_size:
            raise TypeError(
                "Imported grid size does not match with the current rod-mesh_surface grid size. "
            )

        elif not faces_grid["model_path"] == system_two.model_path:
            raise TypeError(
                "Imported grid's model path does not match with the current mesh_surface model path. "
            )

        elif not np.all(
            faces_grid["surface_reorient"] == system_two.mesh_orientation
        ):
            raise TypeError(
                "Imported grid's surface orientation does not match with the current mesh_surface rientation. "
            )

    def apply_contact(
        self, system_one: RodType, system_two: AllowedContactType
    ) -> tuple:
        """
        In the case of contact with the plane, this function computes the plane reaction force on the element.

        Parameters
        ----------
        system_one: object
            Rod-like object.
        system_two: Surface
            Mesh surface.

        Returns
        -------
        plane_response_force_mag : numpy.ndarray
            1D (blocksize) array containing data with 'float' type.
            Magnitude of plane response force acting on rod-like object.
        no_contact_point_idx : numpy.ndarray
            1D (blocksize) array containing data with 'int' type.
            Index of rod-like object elements that are not in contact with the plane.
        """

        self.mesh_surface_faces = system_two.faces
        self.mesh_surface_x_min = np.min(self.mesh_surface_faces[0, :, :])
        self.mesh_surface_y_min = np.min(self.mesh_surface_faces[1, :, :])
        self.mesh_surface_z_min = np.min(self.mesh_surface_faces[2, :, :])
        self.mesh_surface_face_normals = system_two.face_normals
        self.mesh_surface_face_centers = system_two.face_centers
        (
            self.position_idx_array,
            self.face_idx_array,
            self.element_position,
        ) = find_contact_faces_idx_xyz(
            self.faces_grid,
            self.mesh_surface_x_min,
            self.mesh_surface_y_min,
            self.mesh_surface_z_min,
            self.grid_size,
            system_one.position_collection,
        )

        return _calculate_contact_forces_rod_mesh_surface(
            self.mesh_surface_face_normals,
            self.mesh_surface_face_centers,
            self.element_position,
            self.position_idx_array,
            self.face_idx_array,
            self.surface_tol,
            self.k,
            self.nu,
            system_one.radius,
            system_one.mass,
            system_one.velocity_collection,
            system_one.external_forces,
        )


class SoftRobotSphereActionableContact(ea.RodSphereContact):

    def __init__(
        self,
        k: float,
        nu: float,
        velocity_damping_coefficient=0.0,
        friction_coefficient=0.0,
        action_flag: list[bool] = None,
    ):
        """
        Parameters
        ----------
        k : float
            Contact spring constant.
        nu : float
            Contact damping constant.
        velocity_damping_coefficient : float
            Velocity damping coefficient between rigid-body and rod contact is used to apply friction force in the
            slip direction.
        friction_coefficient : float
            For Coulombic friction coefficient for rigid-body and rod contact.
        """
        super().__init__(
            k,
            nu,
            velocity_damping_coefficient,
            friction_coefficient,
        )

        if action_flag is None:
            action_flag = [False]

        self._action_flag = action_flag
        self._relative_distance = None
        self._relative_direction = None

    def _check_systems_validity(
        self,
        system_one,
        system_two,
    ) -> None:
        pass

    def apply_contact(
        self, system_one: RodType, system_two: AllowedContactType
    ) -> None:
        """
        Apply contact forces and torques between RodType object and
        Sphere object.

        Parameters
        ----------
        system_one: object
            Rod object.
        system_two: object
            Sphere object.

        """

        if not self._action_flag[0]:
            self._relative_distance = None
            self._relative_direction = None
            super().apply_contact(system_one, system_two)
        else:
            if self._relative_distance is None:

                self._relative_distance = np.linalg.norm(
                    system_two.position_collection[..., 0]
                    - system_one.position_collection[..., -1]
                )

                system_one_direction = (
                    system_one.position_collection[..., -1]
                    - system_one.position_collection[..., -1 - 1]
                )
                system_one_direction = system_one_direction / np.linalg.norm(
                    system_one_direction
                )
                system_two_direction = (
                    system_two.position_collection[..., 0]
                    - system_one.position_collection[..., -1]
                )
                system_two_direction = system_two_direction / np.linalg.norm(
                    system_two_direction
                )

                self._relative_direction = (
                    system_two_direction - system_one_direction
                )

            else:
                system_one_direction = (
                    system_one.position_collection[..., -1]
                    - system_one.position_collection[..., -2]
                )
                system_one_direction = system_one_direction / np.linalg.norm(
                    system_one_direction
                )
                system_two_direction = (
                    system_one_direction + self._relative_direction
                )
                system_two_direction = system_two_direction / np.linalg.norm(
                    system_two_direction
                )
                relative_position = (
                    system_two_direction * self._relative_distance
                )
                system_two.position_collection[..., 0] = (
                    system_one.position_collection[..., -1] + relative_position
                )

            system_two.velocity_collection[
                ..., 0] = system_one.velocity_collection[..., -1]


class SoftRobotMeshActionableContact(RodMeshSurfaceContactWithGridMethod):

    def __init__(
        self,
        k: float,
        nu: float,
        faces_grid: dict,
        grid_size: float,
        surface_tol=1e-4,
        action_flag: list[bool] | None = None,
    ):
        super().__init__(
            k,
            nu,
            faces_grid,
            grid_size,
            surface_tol=surface_tol,
        )
        if action_flag is None:
            action_flag = [False]
        self._action_flag = action_flag
        self.relative_distance = None
        self.relative_direction = None

    def apply_contact(
        self,
        system_one: RodType,
        system_two: MeshSurface,
    ) -> None:
        """
        Apply contact forces and torques between RodType object and
        Mesh Object.

        Parameters
        ----------
        system_one: object
            Rod object.
        system_two: object
            Sphere object.

        """
        if not self._action_flag[0]:
            self.relative_distance = None
            self.relative_direction = None
            super().apply_contact(system_one, system_two)
        else:
            mesh_center = np.array(system_two.mesh_center)
            if self.relative_distance is None:

                self.relative_distance = np.linalg.norm(
                    mesh_center - system_one.position_collection[..., -1]
                )

                system_one_direction = (
                    system_one.position_collection[..., -1]
                    - system_one.position_collection[..., -1 - 1]
                )
                system_one_direction = system_one_direction / np.linalg.norm(
                    system_one_direction
                )
                system_two_direction = (
                    mesh_center - system_one.position_collection[..., -1]
                )
                system_two_direction = system_two_direction / np.linalg.norm(
                    system_two_direction
                )

                self.relative_direction = (
                    system_two_direction - system_one_direction
                )

            else:
                system_one_direction = (
                    system_one.position_collection[..., -1]
                    - system_one.position_collection[..., -2]
                )
                system_one_direction = system_one_direction / np.linalg.norm(
                    system_one_direction
                )
                system_two_direction = (
                    system_one_direction + self.relative_direction
                )
                system_two_direction = system_two_direction / np.linalg.norm(
                    system_two_direction
                )
                relative_position = (
                    system_two_direction * self.relative_distance
                )
                dx = system_one.position_collection[
                    ..., -1] + relative_position - mesh_center
                system_two.translate(dx)


@BACKENDS.register()
class ElasticaBackend(
    BaseBackend,
    BaseSystemCollection,
    Constraints,
    Connections,
    Forcing,
    Damping,
    Contact,
    CallBacks,
):

    def __init__(
        self,
        *args,
        softrobot_config: SoftRobotArgument,
        object_configs: Iterable[ObjectArgument],
        dt: int,
        enable_gravity: bool = False,
        enable_friction: bool = False,
        enable_damping: bool = False,
        fix_robot_end: bool = False,
        **kwargs
    ) -> None:
        super().__init__(*args, **kwargs)
        self.dt = dt
        self.stateful_stepper = PositionVerlet()
        self.time_tracker = np.float64(0.0)

        self._softrobot = self._setup_softrobot(softrobot_config)
        self._objects = [self._setup_object(i) for i in object_configs]
        self._action_flags = [[False] for _ in range(len(self._objects))]
        self._softrobot_object_distances = np.zeros(
            (self._softrobot.position_collection.shape[1], len(self._objects)),
            dtype=np.float64,
        )
        self._update_distances()

        gravitational_acc = 9.80665
        if enable_gravity:
            if ENVIRONMENT_VARIANCE == 1:
                acc_gravity = np.array([0.0, -gravitational_acc, 0.0])
            else:
                acc_gravity = np.array([0.0, 0.0, -gravitational_acc])
            self.add_forcing_to(self._softrobot).using(
                ea.GravityForces,
                acc_gravity=acc_gravity,
            )

        if enable_friction:
            assert enable_gravity, "Friction requires gravity to be enabled."
            period = 0.5
            if ENVIRONMENT_VARIANCE == 1:
                origin_plane = np.array([0.0, -softrobot_config.radius, 0.0])
            else:
                origin_plane = np.array([0.0, 0.0, -softrobot_config.radius])
            normal_plane = np.array(softrobot_config.normal)
            slip_velocity_tol = 1e-8
            froude = 0.1
            mu = softrobot_config.length / (
                period * period * np.abs(gravitational_acc) * froude
            )
            # [forward, backward, sideways]
            kinetic_mu_array = np.array([mu, 8 * mu, 20.0 * mu])
            static_mu_array = 2 * kinetic_mu_array
            self.add_forcing_to(self._softrobot).using(
                ea.AnisotropicFrictionalPlane,
                k=1,
                nu=1e-6,
                plane_origin=origin_plane,
                plane_normal=normal_plane,
                slip_velocity_tol=slip_velocity_tol,
                static_mu_array=static_mu_array,
                kinetic_mu_array=kinetic_mu_array,
            )

        if enable_damping:
            self.dampen(self._softrobot).using(
                ea.AnalyticalLinearDamper,
                damping_constant=softrobot_config.damping_constant,
                time_step=self.dt,
            )
            damping_constant = 1e8
            for object_ in self._objects:
                if isinstance(object_, ea.RigidBodyBase):
                    self.dampen(object_).using(
                        RigidBodyAnalyticalLinearDamper,
                        damping_constant=damping_constant,
                        time_step=self.dt,
                    )
        if fix_robot_end:
            self.constrain(self._softrobot).using(
                OneEndFixedRod,
                constrained_position_idx=(0, ),
                constrained_director_idx=(0, )
            )
        for object_config, object_, flag in zip(
            object_configs,
            self._objects,
            self._action_flags,
        ):
            if isinstance(object_, ea.Sphere):
                self.detect_contact_between(self._softrobot, object_).using(
                    SoftRobotSphereActionableContact,
                    k=object_config.k,
                    nu=object_config.nu,
                    velocity_damping_coefficient=1e3,
                    friction_coefficient=10,
                    action_flag=flag,
                )
            else:
                grid_size = np.min(object_.mesh_scale) / 10
                # faces: (dim, n_faces, n_points)
                faces_grid = surface_grid_xyz(object_.faces, grid_size)
                faces_grid["model_path"] = object_.model_path
                faces_grid["grid_size"] = grid_size
                faces_grid["surface_reorient"] = object_.mesh_orientation
                self.detect_contact_between(self._softrobot, object_).using(
                    SoftRobotMeshActionableContact,
                    k=object_config.k,
                    nu=object_config.nu,
                    faces_grid=faces_grid,
                    grid_size=grid_size,
                    surface_tol=object_config.collision_tolerance,
                    action_flag=flag,
                )

        self.finalize()
        self.do_step, self.stages_and_updates = extend_stepper_interface(
            self.stateful_stepper, self
        )

    def _update_distances(self) -> None:
        element_positions = self._softrobot.position_collection
        element_positions = element_positions.transpose(1, 0)
        bboxes = np.array(self.object_bboxes, dtype=np.float64)
        if bboxes.shape[0] == 0:
            # No objects: keep the (num_nodes, 0) empty distance array.
            return
        distances = softrobot_object_bbox_distances(element_positions, bboxes)
        distances -= self._softrobot.radius[0]
        self._softrobot_object_distances[:] = distances[:]

    def _setup_softrobot(self, config: SoftRobotArgument) -> ea.CosseratRod:
        shear_modulus = config.youngs_modulus / (config.poisson_ratio + 1.0)
        softrobot = ea.CosseratRod.straight_rod(
            config.num_elements,
            np.array(config.start, dtype=np.float64),
            np.array(config.direction, dtype=np.float64),
            np.array(config.normal, dtype=np.float64),
            config.length,
            config.radius,
            config.density,
            youngs_modulus=config.youngs_modulus,
            shear_modulus=shear_modulus,
        )
        self.append(softrobot)
        return softrobot

    def _setup_object(self, config: ObjectArgument) -> ea.Sphere | MeshSurface:
        keep_ratio = isinstance(config.size, (int, float))
        size = np.array([config.size] * 3 if keep_ratio else config.size)
        if (
            config.asset in [Asset.BASKETBALL, Asset.FOOTBALL]
            and size[0] == size[1] == size[2]
        ):
            object_ = ea.Sphere(
                config.position,
                size[0] / 2,  # size should be diameter
                config.density,
            )

        else:
            origin_mesh = MeshSurface(config.asset.value)
            object_ = MeshSurface("assets/base_assets/cube.stl")
            scale = origin_mesh.mesh_scale / object_.mesh_scale
            # if config.size is a digit, keep the mesh scale the same
            # otherwise, scale the mesh to the given size
            scale *= size / (
                np.max(origin_mesh.mesh_scale)
                if keep_ratio else origin_mesh.mesh_scale
            )
            object_.scale(scale)
            object_.rotate(np.array([1, 0, 0]), config.rotation[0])
            object_.rotate(np.array([0, 1, 0]), config.rotation[1])
            object_.rotate(np.array([0, 0, 1]), config.rotation[2])
            translate = np.array(config.position) - object_.mesh_center
            object_.translate(translate)
        self.append(object_)
        return object_

    def step(self, torque: list[Vector3D]) -> None:
        """
        torque: np.ndarray (n_elements, 3)
            - The torque to be applied to the soft robot.
        """
        self._softrobot.external_torques += np.array(torque).transpose(1, 0)
        self.time_tracker = self.do_step(
            self.stateful_stepper,
            self.stages_and_updates,
            self,
            self.time_tracker,
            self.dt,
        )
        self._update_distances()

    @property
    def softrobot_element_positions(self) -> list[tuple[float, float, float]]:
        """
        Get the positions of the soft robot elements.
        Returns
        -------
        list[tuple[float, float, float]]
            - List of positions of the soft robot elements.
        """
        element_positions = self._softrobot.position_collection
        return list(map(tuple, element_positions.transpose(1, 0).tolist()))

    @property
    def softrobot_element_lengths(self) -> np.ndarray:
        return self._softrobot.lengths

    @property
    def softrobot_radius(self) -> float:
        """Return the mean PyElastica rod radius for visualization."""
        return float(np.mean(self._softrobot.radius))

    @property
    def softrobot_state(self) -> SoftRobotState:
        """
        Get the state of the soft robot.
        Returns
        -------
        SoftRobotState
            - The state of the soft robot.
        """

        element_positions = list(
            map(tuple, self._softrobot.position_collection.transpose(1, 0))
        )
        element_directors = list(
            map(
                lambda elem: tuple(map(tuple, elem)),
                self._softrobot.director_collection.transpose(2, 0, 1)
            )
        )
        element_velocities = list(
            map(tuple, self._softrobot.velocity_collection.transpose(1, 0))
        )
        element_angular_velocities = list(
            map(tuple, self._softrobot.omega_collection.transpose(1, 0))
        )

        return SoftRobotState(
            num_elements=self._softrobot.n_elems,
            element_positions=element_positions,
            element_directors=element_directors,
            element_velocities=element_velocities,
            element_angular_velocities=element_angular_velocities,
            element_lengths=self._softrobot.lengths.tolist(),
        )

    @property
    def object_positions(self) -> list[tuple[float, float, float]]:
        """
        Get the positions of the objects.
        Returns
        -------
        list[tuple[float, float, float]]
            - List of positions of the objects.
        """
        return [
            tuple(obj.position_collection.squeeze().tolist())
            for obj in self._objects
        ]

    @property
    def object_bboxes(
        self
    ) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float,
                                                                    float]]]:
        """
        Get the bounding boxes of the objects.
        Returns
        -------
        list[tuple[tuple[float, float], tuple[float, float], tuple[float,
                                                                    float]]]
            - List of bounding boxes of the objects.
        """
        bboxes = []
        for obj in self._objects:
            if isinstance(obj, ea.Sphere):
                bbox = (
                    tuple(obj.position_collection[..., 0] - obj.radius),
                    tuple(obj.position_collection[..., 0] + obj.radius),
                )
            elif isinstance(obj, MeshSurface):
                bbox = (
                    tuple(obj.mesh_center - obj.mesh_scale / 2),
                    tuple(obj.mesh_center + obj.mesh_scale / 2),
                )
            else:
                raise TypeError("Unsupported object type.")
            bbox = tuple(zip(*bbox))
            bboxes.append(bbox)
        return bboxes

    def pick(self, object_index: int = None, tolerance: float = 0.0) -> bool:
        """
        Grab an object by its index in the list of objects.
        """
        if any([i[0] for i in self._action_flags]):
            return False
        robot_tip_object_distance = self._softrobot_object_distances[-1]
        if object_index is None:
            object_index = np.argmin(robot_tip_object_distance)
        if object_index < 0 or object_index >= len(self._objects):
            raise IndexError("Object index out of range.")
        if robot_tip_object_distance[object_index] < tolerance:
            self._action_flags[object_index][0] = True
        return self._action_flags[object_index][0]

    def place(self) -> None:
        """
        Release the currently grabbed object.
        """
        for flag in self._action_flags:
            flag[0] = False

    @property
    def softrobot_object_distances(self) -> list[float]:
        """
        Get the distances between the soft robot tip and the objects.
        Returns
        -------
        list[float]
            - List of distances between the soft robot tip and the objects.
        """
        return self._softrobot_object_distances.tolist()

    def has_collision(self, tolerance: float = 0.1) -> bool:
        """
        Check if the soft robot has collided with any object.
        Parameters
        ----------
        tolerance: float
            - The tolerance for collision detection.
        Returns
        -------
        bool
            - True if the soft robot has collided with any object,
              False otherwise.
        """
        return np.any(self._softrobot_object_distances < tolerance)
