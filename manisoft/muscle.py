import numba
import numpy as np
import numpy.typing as npt
from scipy.interpolate import make_interp_spline


class SplineMuscle:

    def __init__(
        self,
        robot_length: float,
        robot_num_elements: int,
        number_of_control_points: float,
        muscle_torque_scale: float,
        max_rate_of_change_of_activation: float = np.inf,
        **kwargs,
    ):
        """
        Parameters
        ----------
        base_length : float
            Initial length of the arm.
        number_of_control_points : int
            Number of control points used in beta spline. Note that these are the control points in the middle and there
            are two more control points at the start and end of the rod, which are 0.
        points_func_array  : numpy.ndarray
            2D (2, number_of_control_points+2) array containing data with 'float' type.
            This array stores the location of control points in first row and in the second row it stores the values of
            control points selected at previous step. If control points are changed, points_cached updated.
        muscle_torque_scale : float
            Scaling factor for beta spline muscle torques. Beta spline is non-dimensional and muscle_torque_scale
            scales it.
        direction  : str
            Depending on the user input direction, computed torques are applied in the "normal", "binormal", "tangent".
        step_skip  : int
            Determines the data collection step.
        max_rate_of_change_of_control_points : float
            This limits the maximum change that can happen for control points in between two calls of this object.
        **kwargs
            Arbitrary keyword arguments.
        """

        self.robot_length = robot_length
        self.muscle_torque_scale = muscle_torque_scale

        self.torque_profile_recorder = kwargs.get(
            "torque_profile_recorder", None
        )
        self.number_of_control_points = number_of_control_points
        # This caches the control points. Note that first and last control
        # points are zero.
        self.points_cached = np.zeros((2, self.number_of_control_points + 2))
        self.points_cached[0, :] = np.linspace(
            0, self.robot_length, self.number_of_control_points + 2
        )  # position of control points along the rod.
        self.points_cached[1, 1:-1] = np.zeros(
            self.number_of_control_points
        )  # initalize at a value that RL can not match

        # Max rate of change of activation determines, maximum change in
        # activation signal in one time-step.
        self.max_rate_of_change_of_activation = \
            max_rate_of_change_of_activation

        # Purpose of this flag is to just generate spline even the control
        # points are zero
        # so that code wont crash.
        self.initial_call_flag = 0

    def activate(
        self,
        activation: npt.NDArray[np.float64],
        element_lengths: npt.NDArray[np.float64],
    ):
        """
        Activate the muscle with the given activation signal.
        Parameters
        ----------
        activation : numpy.ndarray
            2D array of shape (number_of_control_points, 3) containing the
            activation signal for the muscle.
        """
        torques = []
        for i in range(3):
            torques.append(
                self._activate_one(activation[:, i], element_lengths)
            )
        return np.stack(torques, axis=1)

    def _activate_one(
        self,
        activation: npt.NDArray[np.float64],
        element_lengths: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        if np.all(activation == 0):
            return np.zeros_like(element_lengths)
        lengths = element_lengths.copy()
        if (
            not np.array_equal(self.points_cached[1, 1:-1], activation)
            or self.initial_call_flag == 0
        ):
            self.initial_call_flag = 1

            self.filter_activation(
                self.points_cached[1, 1:-1],
                np.array(activation),
                self.max_rate_of_change_of_activation,
            )

            self.my_spline = make_interp_spline(
                self.points_cached[0], self.points_cached[1]
            )
        cumulative_lengths = np.cumsum(lengths)

        # Reuse the cached spline when the activation does not change.
        torque = self.muscle_torque_scale * self.my_spline(cumulative_lengths)

        return torque

    @staticmethod
    @numba.njit()
    def filter_activation(signal, input_signal, max_signal_rate_of_change):

        signal_difference = input_signal - signal
        signal += np.sign(signal_difference) * np.minimum(
            max_signal_rate_of_change, np.abs(signal_difference)
        )
