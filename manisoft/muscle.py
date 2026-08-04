import numba
import numpy as np
import numpy.typing as npt
from scipy.interpolate import make_interp_spline


class SplineMuscle:

    def __init__(
        self,
        robot_length: float,
        robot_num_elements: int,
        number_of_control_points: int,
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
            Number of internal spline control points. Two zero-valued endpoint
            controls are added at the start and end of the rod.
        muscle_torque_scale : float
            Scaling factor for beta spline muscle torques. Beta spline is non-dimensional and muscle_torque_scale
            scales it.
        direction  : str
            Depending on the user input direction, computed torques are applied in the "normal", "binormal", "tangent".
        step_skip  : int
            Determines the data collection step.
        max_rate_of_change_of_activation : float
            Maximum activation change between two calls of this object.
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
        self.control_point_positions = np.linspace(
            0, self.robot_length, self.number_of_control_points + 2
        )
        self.activation_cached = np.zeros(
            (self.number_of_control_points, 3), dtype=np.float64
        )
        self._splines = [None, None, None]

        # Max rate of change of activation determines, maximum change in
        # activation signal in one time-step.
        self.max_rate_of_change_of_activation = \
            max_rate_of_change_of_activation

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
        self.set_activation(activation)
        return self.evaluate(element_lengths)

    def set_activation(
        self,
        activation: npt.NDArray[np.float64],
    ) -> None:
        """Update and cache the three activation splines."""
        activation = np.asarray(activation, dtype=np.float64)
        expected_shape = (self.number_of_control_points, 3)
        if activation.shape != expected_shape:
            raise ValueError(
                f"activation must have shape {expected_shape}, "
                f"got {activation.shape}"
            )

        for axis in range(3):
            target = activation[:, axis]
            if (
                self._splines[axis] is not None
                and np.array_equal(self.activation_cached[:, axis], target)
            ):
                continue

            self.filter_activation(
                self.activation_cached[:, axis],
                target,
                self.max_rate_of_change_of_activation,
            )
            values = np.zeros(
                self.number_of_control_points + 2, dtype=np.float64
            )
            values[1:-1] = self.activation_cached[:, axis]
            self._splines[axis] = make_interp_spline(
                self.control_point_positions, values
            )

    def evaluate(
        self,
        element_lengths: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Evaluate cached activation splines at current element lengths."""
        lengths = np.asarray(element_lengths, dtype=np.float64)
        cumulative_lengths = np.cumsum(lengths)
        torques = []
        for spline in self._splines:
            if spline is None:
                torques.append(np.zeros_like(cumulative_lengths))
            else:
                torques.append(
                    self.muscle_torque_scale * spline(cumulative_lengths)
                )
        return np.stack(torques, axis=1)

    @staticmethod
    @numba.njit()
    def filter_activation(signal, input_signal, max_signal_rate_of_change):

        signal_difference = input_signal - signal
        signal += np.sign(signal_difference) * np.minimum(
            max_signal_rate_of_change, np.abs(signal_difference)
        )
