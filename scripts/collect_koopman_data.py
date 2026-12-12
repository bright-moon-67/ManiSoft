"""Collect free-motion transitions for Koopman dynamics training."""

import argparse
import gc
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from manisoft.backend.base import SoftRobotState
from manisoft.envs import VisionLanguageManipulationEnvironment
from manisoft.muscle import SplineMuscle
from manisoft.utils import (
    KOOPMAN_PHYSICAL_STATE_DIM,
    KOOPMAN_SECTION_ELEMENT_INDICES,
    KOOPMAN_SECTION_NODE_INDICES,
    KOOPMAN_TIP_POSITION_SLICE,
    koopman_section_state,
    load_yaml,
)


# Collect the requested absolute action range.  The current run intentionally
# extends beyond the historical MPC limit so the boundary behavior is present
# in the raw dataset.
ACTION_LIMIT = 1.0
AMPLITUDE_LEVELS = np.array(
    [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
     0.60, 0.70, 0.80, 0.90, ACTION_LIMIT]
)
AMPLITUDE_PROBABILITIES = np.array(
    [0.064, 0.080, 0.096, 0.120, 0.120, 0.120, 0.080, 0.064, 0.040,
     0.016, 0.060, 0.050, 0.040, 0.030, 0.020]
)
MODE_WEIGHTS = np.array([1.0, 0.8, 0.6, 0.35, 0.2, 0.12])
AXIS_WEIGHTS = np.array([1.0, 1.0, 0.65])

# Action-rate coverage matched to successful no-max-delta MPC trajectories.
# Most episodes remain in the low-rate working region; a minority probe the
# observed expert tail up to 0.08 and a small 0.10 margin.
ACTION_RATE_LEVELS = np.array(
    [0.002, 0.005, 0.010, 0.020, 0.040, 0.060, 0.080, 0.100]
)
ACTION_RATE_PROBABILITIES = np.array(
    [0.15, 0.20, 0.20, 0.20, 0.12, 0.08, 0.04, 0.01]
)
ACTION_RATE_CEILINGS = np.array([0.020, 0.060, 0.100])
ACTION_RATE_CEILING_PROBABILITIES = np.array([0.60, 0.30, 0.10])
ACTION_RATE_HISTOGRAM_EDGES = np.array(
    [0.0, 0.002, 0.005, 0.010, 0.020, 0.040, 0.060, 0.080, 0.100001]
)
ACTION_MAGNITUDE_HISTOGRAM_EDGES = np.array(
    [0.0, 0.025, 0.050, 0.100, 0.150, 0.200, 0.250, 0.300,
     0.350, 0.400, 0.450, 0.500, 0.60, 0.70, 0.80, 0.90,
     ACTION_LIMIT + 1e-6]
)

# Supplemental coverage for the failure region observed with unconstrained
# BC-KMPC: the absolute action is already substantial when its next-step
# component change is large.  The old ``rate_coverage`` profile deliberately
# applies its fast reversals around zero, so it does not identify this joint
# action-magnitude/action-rate region.
TARGETED_ACTION_MAGNITUDE_LEVELS = np.array(
    [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
     0.60, 0.70, 0.80, 0.90, ACTION_LIMIT]
)
TARGETED_ACTION_MAGNITUDE_PROBABILITIES = np.array(
    [0.0325, 0.052, 0.078, 0.0975, 0.117, 0.0975, 0.078, 0.065, 0.0325,
     0.09, 0.08, 0.07, 0.06, 0.05]
)
TARGETED_ACTION_RATE_LEVELS = np.array(
    [0.010, 0.020, 0.040, 0.060, 0.080, 0.100]
)
TARGETED_ACTION_RATE_PROBABILITIES = np.array(
    [0.05, 0.10, 0.15, 0.25, 0.30, 0.15]
)

# Workspace collection deliberately spans a wider but still controlled range
# of per-frame action changes than the original smooth ``coverage`` profile.
# Slow ramps and constant holds supply near-equilibrium/low-speed transitions;
# the sparse 0.02--0.04 tail excites faster dynamics.
WORKSPACE_ACTION_RATE_LEVELS = np.array([0.002, 0.005, 0.010, 0.020, 0.040])
WORKSPACE_ACTION_RATE_PROBABILITIES = np.array([0.15, 0.25, 0.30, 0.20, 0.10])
WORKSPACE_TRANSFER_SPEED_LEVELS = np.array([0.05, 0.10, 0.20, 0.35])
WORKSPACE_TRANSFER_SPEED_PROBABILITIES = np.array([0.20, 0.35, 0.30, 0.15])

# Task-directed supplement for manipulation above the table.  These are
# desired horizontal tip-speed bands, not hard commanded Cartesian speeds;
# the anchor-to-anchor duration is chosen conservatively from the empirical
# equilibrium displacement and is also limited by the requested action rate.
TABLE_PLANE_SPEED_LEVELS = np.array([0.015, 0.030, 0.060, 0.120, 0.180])
TABLE_PLANE_SPEED_PROBABILITIES = np.array([0.15, 0.30, 0.30, 0.20, 0.05])
TABLE_PLANE_ACTION_RATE_LEVELS = np.array(
    [0.001, 0.002, 0.005, 0.010, 0.020, 0.040]
)
TABLE_PLANE_ACTION_RATE_PROBABILITIES = np.array(
    [0.20, 0.25, 0.25, 0.15, 0.10, 0.05]
)


def compact_state(
    state: SoftRobotState,
) -> np.ndarray:
    """Build the 45-D three-section ManiSoft Koopman observation."""
    return koopman_section_state(state)


def state_layout() -> dict:
    """Describe the slices stored in the 45-D three-section observation."""
    layout = {}
    point_numbers = (4, 8, 11)
    for section_index, (point_number, node_index, element_index) in enumerate(
        zip(
            point_numbers,
            KOOPMAN_SECTION_NODE_INDICES,
            KOOPMAN_SECTION_ELEMENT_INDICES,
        )
    ):
        start = 15 * section_index
        layout[f"section_{point_number}"] = {
            "slice": [start, start + 15],
            "node_index": node_index,
            "element_index": element_index,
            "position": [start, start + 3],
            "rotation_6d": [start + 3, start + 9],
            "linear_velocity": [start + 9, start + 12],
            "angular_velocity": [start + 12, start + 15],
        }
    return layout


def has_ground_clearance(
    state: SoftRobotState,
    min_tip_height: float,
    check_tip_height: bool = True,
) -> bool:
    """Return whether the robot remains in the above-ground workspace.

    With ``check_tip_height=False`` only genuine ground penetration
    (any node below z=0) aborts; a low but above-ground tip no longer
    terminates/skips the episode.
    """
    positions = np.asarray(state.element_positions, dtype=np.float64)
    if np.min(positions[1:, 2]) < 0.0:
        return False
    if check_tip_height and positions[-1, 2] < min_tip_height:
        return False
    return True


def minimum_jerk(alpha: np.ndarray) -> np.ndarray:
    """Quintic interpolation with zero endpoint velocity and acceleration."""
    return 10 * alpha**3 - 15 * alpha**4 + 6 * alpha**5


def spatial_basis(num_control_points: int = 6) -> np.ndarray:
    """Return an orthonormal discrete-sine basis over internal points."""
    point = np.arange(1, num_control_points + 1)[:, None]
    mode = np.arange(1, num_control_points + 1)[None, :]
    return np.sqrt(2.0 / (num_control_points + 1)) * np.sin(
        np.pi * point * mode / (num_control_points + 1)
    )


def smooth_random_coefficients(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
    knot_range: tuple[float, float] = (0.75, 2.5),
) -> np.ndarray:
    """Generate smooth random waypoints in six spatial modes."""
    coefficients = np.zeros((num_steps, 6, 3), dtype=np.float64)
    targets = [np.zeros((6, 3), dtype=np.float64)]
    knots = [0]

    while knots[-1] < num_steps - 1:
        duration = rng.uniform(*knot_range)
        next_knot = min(
            num_steps - 1,
            knots[-1] + max(2, round(duration / control_dt)),
        )
        knots.append(next_knot)
        if next_knot == num_steps - 1:
            targets.append(np.zeros((6, 3), dtype=np.float64))
        else:
            target = rng.uniform(-1.0, 1.0, size=(6, 3))
            target *= MODE_WEIGHTS[:, None]
            target *= AXIS_WEIGHTS[None, :]
            targets.append(target)

    for segment in range(len(knots) - 1):
        start = knots[segment]
        stop = knots[segment + 1]
        alpha = np.linspace(0.0, 1.0, stop - start + 1)
        blend = minimum_jerk(alpha)[:, None, None]
        coefficients[start:stop + 1] = (
            (1.0 - blend) * targets[segment]
            + blend * targets[segment + 1]
        )
    return coefficients


def multisine_coefficients(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
    freq_low: float = 0.1,
    freq_high: tuple[float, float] = (0.8, 1.5),
) -> np.ndarray:
    """Generate low-bandwidth persistent excitation in every input mode."""
    time = np.arange(num_steps, dtype=np.float64) * control_dt
    duration = max(control_dt, num_steps * control_dt)
    envelope = np.sin(np.pi * time / duration)**2
    coefficients = np.zeros((num_steps, 6, 3), dtype=np.float64)

    for mode in range(6):
        frequency_high = freq_high[0] if mode < 3 else freq_high[1]
        for axis in range(3):
            frequencies = rng.uniform(freq_low, frequency_high, size=2)
            phases = rng.uniform(0.0, 2.0 * np.pi, size=2)
            weights = rng.uniform(0.5, 1.0, size=2)
            wave = sum(
                weight * np.sin(2.0 * np.pi * frequency * time + phase)
                for frequency, phase, weight in zip(
                    frequencies, phases, weights
                )
            )
            wave /= np.sum(weights)
            coefficients[:, mode, axis] = (
                envelope
                * MODE_WEIGHTS[mode]
                * AXIS_WEIGHTS[axis]
                * wave
            )
    return coefficients


def random_spatial_action(
    rng: np.random.Generator,
    peak_amplitude: float,
) -> np.ndarray:
    """Sample one smooth full-rank action anchor with a prescribed peak."""

    coefficients = rng.normal(size=(6, 3))
    coefficients *= MODE_WEIGHTS[:, None]
    coefficients *= AXIS_WEIGHTS[None, :]
    action = spatial_basis() @ coefficients
    raw_peak = float(np.max(np.abs(action)))
    if raw_peak <= 0:
        raise RuntimeError("sampled an identically zero action anchor")
    action *= peak_amplitude / raw_peak
    return np.clip(action, -ACTION_LIMIT, ACTION_LIMIT)


def coverage_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
) -> np.ndarray:
    """Generate non-repeating transfer/dwell/local-excitation macro segments.

    Each episode visits several independently sampled non-zero action anchors.
    Minimum-jerk transfers cover large motions, constant dwells provide true
    near-equilibrium data, and low-bandwidth local multisines identify the
    dynamics MPC uses near those equilibria.  Durations and frequencies are
    randomized continuously, so an episode cannot lock into one repeated
    periodic behavior.
    """

    actions = np.zeros((num_steps, 6, 3), dtype=np.float64)
    current = np.zeros((6, 3), dtype=np.float64)
    cursor = 0

    def segment_stop(duration_range: tuple[float, float]) -> int:
        duration = rng.uniform(*duration_range)
        return min(
            num_steps - 1,
            cursor + max(2, round(duration / control_dt)),
        )

    while cursor < num_steps - 1:
        # Periodic returns to zero sample recovery and the unactuated
        # equilibrium; all other anchors span the MPC's complete action box.
        if rng.random() < 0.12:
            target = np.zeros((6, 3), dtype=np.float64)
        else:
            peak = float(
                rng.choice(AMPLITUDE_LEVELS, p=AMPLITUDE_PROBABILITIES)
            )
            target = random_spatial_action(rng, peak)

        planned_steps = max(2, round(rng.uniform(6.0, 20.0) / control_dt))
        stop = min(num_steps - 1, cursor + planned_steps)
        alpha = np.arange(stop - cursor + 1) / planned_steps
        blend = minimum_jerk(alpha)[:, None, None]
        actions[cursor:stop + 1] = (
            (1.0 - blend) * current + blend * target
        )
        cursor = stop
        current = target
        if cursor >= num_steps - 1:
            break

        stop = segment_stop((3.0, 8.0))
        actions[cursor:stop + 1] = current
        cursor = stop
        if cursor >= num_steps - 1:
            break

        stop = segment_stop((10.0, 30.0))
        local_steps = stop - cursor + 1
        coefficients = multisine_coefficients(
            rng,
            local_steps,
            control_dt,
            freq_low=0.08,
            freq_high=(0.8, 1.5),
        )
        perturbation = np.einsum(
            "im,tma->tia", spatial_basis(), coefficients
        )
        perturbation_peak = float(np.max(np.abs(perturbation)))
        if perturbation_peak > 0:
            local_peak = float(rng.uniform(0.005, 0.030))
            perturbation *= local_peak / perturbation_peak
        perturbation[0] = 0.0
        perturbation[-1] = 0.0
        actions[cursor:stop + 1] = np.clip(
            current + perturbation,
            -ACTION_LIMIT,
            ACTION_LIMIT,
        )
        cursor = stop
        if cursor >= num_steps - 1:
            break

        stop = segment_stop((3.0, 8.0))
        actions[cursor:stop + 1] = current
        cursor = stop

    actions[0] = 0.0
    return actions.astype(np.float32)


def rate_coverage_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
) -> np.ndarray:
    """Generate isolated rate pulses followed by slow recovery and rest.

    A per-episode ceiling prevents every long episode from eventually seeing
    the most aggressive pulse: 60% stop at 0.02, 30% at 0.06, and only 10%
    cover the 0.08--0.10 expert-tail margin.  Each macro segment contains one
    rate event rather than repeated sign reversals, then ramps to zero and
    rests so mechanical energy cannot accumulate across events.
    """

    actions = np.zeros((num_steps, 6, 3), dtype=np.float64)
    current = np.zeros((6, 3), dtype=np.float64)
    cursor = 0
    episode_rate_ceiling = float(
        rng.choice(
            ACTION_RATE_CEILINGS,
            p=ACTION_RATE_CEILING_PROBABILITIES,
        )
    )
    eligible = ACTION_RATE_LEVELS <= episode_rate_ceiling + 1e-12
    episode_rate_probabilities = ACTION_RATE_PROBABILITIES * eligible
    episode_rate_probabilities /= episode_rate_probabilities.sum()

    def append_linear(target: np.ndarray, component_step: float) -> None:
        nonlocal cursor, current
        if cursor >= num_steps - 1:
            return
        difference = target - current
        requested_steps = max(
            1,
            int(np.ceil(np.max(np.abs(difference)) / component_step)),
        )
        steps = min(requested_steps, num_steps - 1 - cursor)
        for offset in range(1, steps + 1):
            actions[cursor + offset] = (
                current + difference * (offset / requested_steps)
            )
        cursor += steps
        current = actions[cursor].copy()

    def append_hold(steps_low: int, steps_high: int) -> None:
        nonlocal cursor
        if cursor >= num_steps - 1:
            return
        steps = min(
            int(rng.integers(steps_low, steps_high + 1)),
            num_steps - 1 - cursor,
        )
        actions[cursor + 1:cursor + steps + 1] = current
        cursor += steps

    while cursor < num_steps - 1:
        target_rate = float(
            rng.choice(
                ACTION_RATE_LEVELS,
                p=episode_rate_probabilities,
            )
        )
        anchor = random_spatial_action(rng, target_rate / 2.0)

        # Enter a low-amplitude anchor gradually and let the robot respond
        # before applying exactly one requested-rate sign reversal.
        append_linear(
            anchor,
            component_step=min(0.002, max(0.0005, target_rate / 4)),
        )
        append_hold(
            max(2, round(0.5 / control_dt)),
            max(3, round(1.5 / control_dt)),
        )
        append_linear(-current, component_step=target_rate)

        # The reversal is a one-control-step pulse.  Slow recovery and a zero
        # dwell prevent repeated forcing from building unsafe tip velocity.
        append_linear(
            np.zeros((6, 3), dtype=np.float64), component_step=0.005
        )
        append_hold(
            max(2, round(0.5 / control_dt)),
            max(3, round(2.0 / control_dt)),
        )

    actions[0] = 0.0
    return np.clip(actions, -ACTION_LIMIT, ACTION_LIMIT).astype(np.float32)


def targeted_rate_coverage_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
) -> np.ndarray:
    """Cover high action magnitudes jointly with controlled action rates.

    Each macro segment slowly reaches a non-zero action anchor, lets the
    system settle, applies several isolated one-step rate probes around that
    anchor, and then slowly recovers to zero.  Convex interpolation between
    valid spatial actions makes every requested probe obey
    ``|u| <= ACTION_LIMIT``
    without clipping away its requested ``max |delta u|``.

    This profile is intended as a supplemental dataset for the observed
    no-max-delta BC-KMPC failure region; it is not a replacement for the broad
    low-rate state coverage in ``coverage`` data.
    """

    actions = np.zeros((num_steps, 6, 3), dtype=np.float64)
    current = np.zeros((6, 3), dtype=np.float64)
    cursor = 0

    def append_linear(target: np.ndarray, component_step: float) -> None:
        nonlocal cursor, current
        if cursor >= num_steps - 1:
            return
        difference = target - current
        requested_steps = max(
            1,
            int(np.ceil(np.max(np.abs(difference)) / component_step)),
        )
        steps = min(requested_steps, num_steps - 1 - cursor)
        for offset in range(1, steps + 1):
            actions[cursor + offset] = (
                current + difference * (offset / requested_steps)
            )
        cursor += steps
        current = actions[cursor].copy()

    def append_hold(duration_low: float, duration_high: float) -> None:
        nonlocal cursor
        if cursor >= num_steps - 1:
            return
        steps_low = max(1, round(duration_low / control_dt))
        steps_high = max(steps_low, round(duration_high / control_dt))
        steps = min(
            int(rng.integers(steps_low, steps_high + 1)),
            num_steps - 1 - cursor,
        )
        actions[cursor + 1:cursor + steps + 1] = current
        cursor += steps

    def sample_probe_target(
        anchor: np.ndarray,
        anchor_magnitude: float,
        target_rate: float,
    ) -> np.ndarray:
        """Return an in-box target exactly ``target_rate`` from ``anchor``."""

        best_target = None
        best_magnitude = -np.inf
        for _ in range(128):
            candidate = random_spatial_action(rng, anchor_magnitude)
            direction = candidate - anchor
            direction_peak = float(np.max(np.abs(direction)))
            if direction_peak + 1e-12 < target_rate:
                continue
            target = anchor + direction * (target_rate / direction_peak)
            target_magnitude = float(np.max(np.abs(target)))
            if target_magnitude > best_magnitude:
                best_target = target
                best_magnitude = target_magnitude
            # Keep the probe in the requested high-magnitude neighbourhood,
            # rather than accidentally interpolating close to zero.
            if target_magnitude >= 0.80 * anchor_magnitude:
                return target

        if best_target is None:
            raise RuntimeError(
                "could not construct targeted action-rate probe: "
                f"magnitude={anchor_magnitude}, rate={target_rate}"
            )
        return best_target

    while cursor < num_steps - 1:
        anchor_magnitude = float(
            rng.choice(
                TARGETED_ACTION_MAGNITUDE_LEVELS,
                p=TARGETED_ACTION_MAGNITUDE_PROBABILITIES,
            )
        )
        anchor = random_spatial_action(rng, anchor_magnitude)

        # Enter and leave the high-action neighbourhood at a rate already
        # represented well by the broad smooth dataset.
        append_linear(anchor, component_step=0.005)
        append_hold(0.30, 0.80)

        probe_count = int(rng.integers(2, 5))
        for _ in range(probe_count):
            if cursor >= num_steps - 1:
                break
            target_rate = float(
                rng.choice(
                    TARGETED_ACTION_RATE_LEVELS,
                    p=TARGETED_ACTION_RATE_PROBABILITIES,
                )
            )
            probe_target = sample_probe_target(
                anchor,
                anchor_magnitude,
                target_rate,
            )
            append_linear(probe_target, component_step=target_rate)
            append_hold(0.08, 0.20)
            append_linear(anchor, component_step=0.005)
            append_hold(0.15, 0.40)

        append_linear(np.zeros((6, 3), dtype=np.float64), component_step=0.005)
        append_hold(0.50, 1.50)

    actions[0] = 0.0
    return np.clip(actions, -ACTION_LIMIT, ACTION_LIMIT).astype(np.float32)


def load_workspace_anchor_library(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one safe, near-equilibrium action per reachable workspace voxel."""
    with np.load(path) as data:
        actions = np.asarray(data["actions"], dtype=np.float64)
        positions = np.asarray(data["tip_positions"], dtype=np.float64)
        voxel_indices = np.asarray(data["voxel_indices"], dtype=np.int64)
    if actions.ndim == 2 and actions.shape[1] == 18:
        actions = actions.reshape(-1, 6, 3)
    if actions.ndim != 3 or actions.shape[1:] != (6, 3):
        raise ValueError(
            f"workspace anchor actions must have shape (N, 18) or "
            f"(N, 6, 3), got {actions.shape}"
        )
    if positions.shape != (actions.shape[0], 3):
        raise ValueError(
            "workspace anchor tip_positions must have shape "
            f"({actions.shape[0]}, 3), got {positions.shape}"
        )
    if voxel_indices.shape != (actions.shape[0], 3):
        raise ValueError(
            "workspace anchor voxel_indices must have shape "
            f"({actions.shape[0]}, 3), got {voxel_indices.shape}"
        )
    if actions.shape[0] == 0:
        raise ValueError("workspace anchor library is empty")
    if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(positions)):
        raise ValueError("workspace anchor library contains NaN or Inf")
    if np.max(np.abs(actions)) > ACTION_LIMIT + 1e-6:
        raise ValueError(
            f"workspace anchor library violates |u| <= {ACTION_LIMIT:.2f}"
        )
    return actions, positions, voxel_indices


def workspace_coverage_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
    anchor_actions: np.ndarray,
    anchor_positions: np.ndarray,
    voxel_indices: np.ndarray,
) -> np.ndarray:
    """Visit reachable Cartesian voxels with a broad velocity spectrum.

    The anchor library contains safe, low-speed actions mined one per occupied
    3-D tip-position voxel.  Uniform sampling over unique voxels prevents the
    upright equilibrium and other easy regions from dominating.  Each anchor
    is approached from zero and left toward zero, making the route reproducible
    and avoiding unverified direct transfers between distant configurations.
    """
    actions = np.zeros((num_steps, 6, 3), dtype=np.float64)
    current = np.zeros((6, 3), dtype=np.float64)
    cursor = 0

    z_levels = np.unique(voxel_indices[:, 2])
    z_order = rng.permutation(z_levels)
    z_cursor = 0
    z_members = {
        int(level): np.flatnonzero(voxel_indices[:, 2] == level)
        for level in z_levels
    }
    z_member_orders = {
        int(level): rng.permutation(indices)
        for level, indices in z_members.items()
    }
    z_member_cursors = {int(level): 0 for level in z_levels}

    def next_anchor() -> tuple[np.ndarray, np.ndarray]:
        nonlocal z_order, z_cursor
        if z_cursor >= len(z_order):
            z_order = rng.permutation(z_levels)
            z_cursor = 0
        level = int(z_order[z_cursor])
        z_cursor += 1
        member_cursor = z_member_cursors[level]
        member_order = z_member_orders[level]
        if member_cursor >= len(member_order):
            member_order = rng.permutation(z_members[level])
            z_member_orders[level] = member_order
            member_cursor = 0
        anchor_index = int(member_order[member_cursor])
        z_member_cursors[level] = member_cursor + 1
        return anchor_actions[anchor_index], anchor_positions[anchor_index]

    def append_minimum_jerk(target: np.ndarray, target_delta: float) -> None:
        nonlocal cursor, current
        if cursor >= num_steps - 1:
            return
        difference = target - current
        difference_peak = float(np.max(np.abs(difference)))
        if difference_peak <= 0:
            return
        # The maximum derivative of minimum jerk is 1.875.  Size the segment
        # so its discrete per-frame component change is approximately the
        # requested level, then validate the generated trajectory explicitly.
        requested_steps = max(
            2,
            int(np.ceil(1.875 * difference_peak / target_delta)),
        )
        steps = min(requested_steps, num_steps - 1 - cursor)
        alpha = np.arange(1, steps + 1, dtype=np.float64) / requested_steps
        blend = minimum_jerk(alpha)[:, None, None]
        actions[cursor + 1:cursor + steps + 1] = current + blend * difference
        cursor += steps
        current = actions[cursor].copy()

    def append_hold(duration_low: float, duration_high: float) -> None:
        nonlocal cursor
        if cursor >= num_steps - 1:
            return
        steps = min(
            max(1, round(rng.uniform(duration_low, duration_high) / control_dt)),
            num_steps - 1 - cursor,
        )
        actions[cursor + 1:cursor + steps + 1] = current
        cursor += steps

    def append_one_step(target: np.ndarray) -> None:
        """Apply one bounded local probe at the 50 Hz control rate."""
        nonlocal cursor, current
        if cursor >= num_steps - 1:
            return
        cursor += 1
        actions[cursor] = target
        current = target.copy()

    while cursor < num_steps - 1:
        anchor, anchor_position = next_anchor()
        transfer_distance = float(
            np.linalg.norm(anchor_position - np.array([0.0, 0.0, 1.0]))
        )
        desired_tip_speed = float(
            rng.choice(
                WORKSPACE_TRANSFER_SPEED_LEVELS,
                p=WORKSPACE_TRANSFER_SPEED_PROBABILITIES,
            )
        )
        # 2.5 is deliberately more conservative than the theoretical 1.875
        # minimum-jerk peak/mean ratio because the flexible arm can ring.
        transfer_seconds = np.clip(
            2.5 * transfer_distance / desired_tip_speed,
            1.5,
            12.0,
        )
        action_difference = float(np.max(np.abs(anchor - current)))
        outbound_rate = max(
            0.0005,
            1.875 * action_difference
            / max(2, round(transfer_seconds / control_dt)),
        )
        append_minimum_jerk(anchor, outbound_rate)
        append_hold(0.4, 1.5)

        # A small local excursion adds velocity and local linearization data
        # around the spatial anchor, rather than only along zero-anchor rays.
        if cursor < num_steps - 1 and rng.random() < 0.75:
            local_anchor, _ = next_anchor()
            direction = local_anchor - anchor
            direction_peak = float(np.max(np.abs(direction)))
            if direction_peak > 0:
                local_amplitude = float(
                    rng.choice(
                        np.array([0.005, 0.010, 0.020, 0.030, 0.040]),
                        p=np.array([0.10, 0.20, 0.30, 0.25, 0.15]),
                    )
                )
                local_target = np.clip(
                    anchor + direction * (local_amplitude / direction_peak),
                    -ACTION_LIMIT,
                    ACTION_LIMIT,
                )
                append_one_step(local_target)
                append_hold(0.10, 0.35)
                local_rate = float(
                    rng.choice(
                        WORKSPACE_ACTION_RATE_LEVELS[1:],
                        p=(
                            WORKSPACE_ACTION_RATE_PROBABILITIES[1:]
                            / WORKSPACE_ACTION_RATE_PROBABILITIES[1:].sum()
                        ),
                    )
                )
                append_minimum_jerk(anchor, local_rate)
                append_hold(0.15, 0.60)

        inbound_rate = outbound_rate
        append_minimum_jerk(np.zeros((6, 3), dtype=np.float64), inbound_rate)
        append_hold(0.2, 0.8)

    actions[0] = 0.0
    actions = np.clip(actions, -ACTION_LIMIT, ACTION_LIMIT)
    generated_rates = np.max(
        np.abs(np.diff(actions.reshape(num_steps, -1), axis=0)), axis=1
    )
    if generated_rates.size and np.max(generated_rates) > 0.045:
        raise RuntimeError(
            "workspace excitation exceeded its 0.04 action-rate design "
            f"margin: {np.max(generated_rates):.6f}"
        )
    return actions.astype(np.float32)


def table_plane_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
    anchor_actions: np.ndarray,
    anchor_positions: np.ndarray,
    *,
    z_min: float,
    z_max: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    neighbor_xy_min: float,
    neighbor_xy_max: float,
    neighbor_z_max: float,
    x_direction_repeats: int,
    y_direction_repeats: int,
    speed_scale: float,
    hold_seconds_min: float,
    hold_seconds_max: float,
) -> np.ndarray:
    """Generate sustained near-table lateral motion between safe anchors.

    Unlike :func:`workspace_coverage_actions`, this profile enters the task
    band once and then remains there. Subsequent targets are empirical
    near-equilibrium anchors with similar height, selected in a balanced
    +x/-x/+y/-y order. Long minimum-jerk transfers provide complete H=10,
    K=20 windows whose history and rollout both remain near the table.
    """

    if not (
        z_min < z_max
        and x_min < x_max
        and y_min < y_max
        and 0 < neighbor_xy_min < neighbor_xy_max
        and neighbor_z_max > 0
        and x_direction_repeats > 0
        and y_direction_repeats > 0
        and speed_scale > 0
        and 0 <= hold_seconds_min <= hold_seconds_max
    ):
        raise ValueError("invalid table-plane workspace bounds")

    eligible = np.flatnonzero(
        (anchor_positions[:, 2] > z_min)
        & (anchor_positions[:, 2] <= z_max)
        & (anchor_positions[:, 0] >= x_min)
        & (anchor_positions[:, 0] <= x_max)
        & (anchor_positions[:, 1] >= y_min)
        & (anchor_positions[:, 1] <= y_max)
    )
    if eligible.size < 8:
        raise ValueError(
            "table-plane bounds leave too few safe anchors: "
            f"{eligible.size}; need at least 8"
        )

    positions = anchor_positions[eligible]
    targets = anchor_actions[eligible]
    actions = np.zeros((num_steps, 6, 3), dtype=np.float64)
    current_action = np.zeros((6, 3), dtype=np.float64)
    cursor = 0

    def append_minimum_jerk(target: np.ndarray, requested_steps: int) -> None:
        nonlocal cursor, current_action
        if cursor >= num_steps - 1:
            return
        difference = target - current_action
        if not np.any(difference):
            return
        requested_steps = max(2, int(requested_steps))
        steps = min(requested_steps, num_steps - 1 - cursor)
        alpha = np.arange(1, steps + 1, dtype=np.float64) / requested_steps
        blend = minimum_jerk(alpha)[:, None, None]
        actions[cursor + 1:cursor + steps + 1] = (
            current_action + blend * difference
        )
        cursor += steps
        current_action = actions[cursor].copy()

    def append_hold(duration_low: float, duration_high: float) -> None:
        nonlocal cursor
        if cursor >= num_steps - 1:
            return
        steps = min(
            max(1, round(rng.uniform(duration_low, duration_high) / control_dt)),
            num_steps - 1 - cursor,
        )
        actions[cursor + 1:cursor + steps + 1] = current_action
        cursor += steps

    def sector_mask(delta_xy: np.ndarray, sector: int) -> np.ndarray:
        dx = delta_xy[:, 0]
        dy = delta_xy[:, 1]
        x_dominant = np.abs(dx) >= np.abs(dy)
        if sector == 0:
            return x_dominant & (dx > 0)
        if sector == 1:
            return x_dominant & (dx < 0)
        if sector == 2:
            return (~x_dominant) & (dy > 0)
        return (~x_dominant) & (dy < 0)

    def directional_candidates(
        current_index: int,
        sector: int,
        *,
        distance_min: float,
        distance_max: float,
        z_distance_max: float,
    ) -> np.ndarray:
        delta = positions - positions[current_index]
        xy_distance = np.linalg.norm(delta[:, :2], axis=1)
        z_distance = np.abs(delta[:, 2])
        directional = sector_mask(delta[:, :2], sector)
        return np.flatnonzero(
            directional
            & (xy_distance >= distance_min)
            & (xy_distance <= distance_max)
            & (z_distance <= z_distance_max)
        )

    def select_neighbor(current_index: int, sector: int) -> int:
        delta = positions - positions[current_index]
        xy_distance = np.linalg.norm(delta[:, :2], axis=1)
        candidates = directional_candidates(
            current_index,
            sector,
            distance_min=neighbor_xy_min,
            distance_max=neighbor_xy_max,
            z_distance_max=neighbor_z_max,
        )
        if not candidates.size:
            candidates = directional_candidates(
                current_index,
                sector,
                distance_min=0.75 * neighbor_xy_min,
                distance_max=1.75 * neighbor_xy_max,
                z_distance_max=1.5 * neighbor_z_max,
            )
        if not candidates.size:
            # At a workspace boundary the requested sign may be impossible.
            # Reverse the sign but keep the requested x/y axis, so sparse
            # fore/aft geometry does not silently degrade into lateral motion.
            opposite_sector = sector ^ 1
            candidates = directional_candidates(
                current_index,
                opposite_sector,
                distance_min=neighbor_xy_min,
                distance_max=neighbor_xy_max,
                z_distance_max=neighbor_z_max,
            )
        if not candidates.size:
            candidates = directional_candidates(
                current_index,
                sector ^ 1,
                distance_min=0.75 * neighbor_xy_min,
                distance_max=1.75 * neighbor_xy_max,
                z_distance_max=1.5 * neighbor_z_max,
            )
        if not candidates.size:
            z_distance = np.abs(delta[:, 2])
            candidates = np.flatnonzero(
                (xy_distance >= neighbor_xy_min)
                & (xy_distance <= neighbor_xy_max)
                & (z_distance <= neighbor_z_max)
            )
        if not candidates.size:
            raise RuntimeError(
                "table-plane anchor has no usable near-height neighbor: "
                f"position={positions[current_index].tolist()}"
            )
        # Prefer useful displacements without always selecting the most remote
        # pair; independent episode seeds provide spatial diversity.
        weights = xy_distance[candidates]
        weights = weights / weights.sum()
        return int(rng.choice(candidates, p=weights))

    current_index = int(rng.integers(eligible.size))
    entry_target = targets[current_index]
    entry_distance = float(
        np.linalg.norm(positions[current_index] - np.array([0.0, 0.0, 1.0]))
    )
    entry_seconds = float(np.clip(2.5 * entry_distance / 0.10, 6.0, 14.0))
    entry_action_difference = float(
        np.max(np.abs(entry_target - current_action))
    )
    entry_steps = max(
        round(entry_seconds / control_dt),
        int(np.ceil(1.875 * entry_action_difference / 0.002)),
    )
    append_minimum_jerk(entry_target, entry_steps)
    append_hold(0.8, 1.5)

    sector_template = np.asarray(
        [0, 1] * x_direction_repeats
        + [2, 3] * y_direction_repeats,
        dtype=np.int64,
    )
    sector_order = rng.permutation(sector_template)
    sector_cursor = 0
    while cursor < num_steps - 1:
        if sector_cursor >= len(sector_order):
            sector_order = rng.permutation(sector_template)
            sector_cursor = 0
        sector = int(sector_order[sector_cursor])
        sector_cursor += 1
        next_index = select_neighbor(current_index, sector)
        displacement = positions[next_index] - positions[current_index]
        horizontal_distance = float(np.linalg.norm(displacement[:2]))
        vertical_distance = float(abs(displacement[2]))
        desired_horizontal_speed = speed_scale * float(
            rng.choice(
                TABLE_PLANE_SPEED_LEVELS,
                p=TABLE_PLANE_SPEED_PROBABILITIES,
            )
        )
        desired_action_rate = float(
            rng.choice(
                TABLE_PLANE_ACTION_RATE_LEVELS,
                p=TABLE_PLANE_ACTION_RATE_PROBABILITIES,
            )
        )
        target = targets[next_index]
        action_difference = float(np.max(np.abs(target - current_action)))
        spatial_steps = int(
            np.ceil(
                2.2
                * horizontal_distance
                / desired_horizontal_speed
                / control_dt
            )
        )
        vertical_steps = int(
            np.ceil(2.2 * vertical_distance / 0.04 / control_dt)
        )
        action_steps = int(
            np.ceil(1.875 * action_difference / desired_action_rate)
        )
        append_minimum_jerk(
            target,
            max(
                round(0.8 / control_dt),
                spatial_steps,
                vertical_steps,
                action_steps,
            ),
        )
        current_index = next_index
        append_hold(hold_seconds_min, hold_seconds_max)

    actions[0] = 0.0
    actions = np.clip(actions, -ACTION_LIMIT, ACTION_LIMIT)
    generated_rates = np.max(
        np.abs(np.diff(actions.reshape(num_steps, -1), axis=0)), axis=1
    )
    if generated_rates.size and np.max(generated_rates) > 0.040001:
        raise RuntimeError(
            "table-plane excitation exceeded max |delta u|=0.04: "
            f"{np.max(generated_rates):.6f}"
        )
    return actions.astype(np.float32)


def generate_actions(
    rng: np.random.Generator,
    num_steps: int,
    control_dt: float,
    peak_amplitude: float,
    excitation: str = "balanced",
    workspace_anchor_actions: np.ndarray | None = None,
    workspace_anchor_positions: np.ndarray | None = None,
    workspace_voxel_indices: np.ndarray | None = None,
    table_plane_bounds: dict[str, float] | None = None,
) -> np.ndarray:
    """Generate smooth, spatially coherent and full-rank 18-D actions.

    ``excitation`` selects the input bandwidth (all frequencies are 2x the
    original reference so the excitation is doubled overall):
    - "coverage": randomized transfer/dwell/local-excitation macro segments.
    - "rate_coverage": isolated pulses and recovery segments spanning
      max |delta u| from 0.002 to 0.10 around the successful MPC range.
    - "targeted_rate_coverage": isolated 0.01--0.10 rate probes around
      non-zero 0.10--1.0 action anchors for targeted OOD supplementation.
    - "workspace": z-stratified safe anchors, speed-aware global transfers,
      and local one-step probes spanning max |delta u|=0.005--0.04.
    - "table_plane": enter a low task band once, then traverse near-height
      anchor neighbors in balanced lateral/fore-aft directions.
    - "balanced": waypoints (0.375-1.25 s) + multisine (0.2-3.0 Hz).
    - "fast": waypoints (0.1-0.3 s) + multisine (2-10 Hz).
    - "reference": 2x the physical LuMo pressure collector in
      reference/collect_koopman_pressure_data.py (cycles of 2.5-10 s,
      equivalent to ~0.1-0.4 Hz); waypoints spaced 1.5-5 s.
    """
    if excitation == "coverage":
        return coverage_actions(rng, num_steps, control_dt)
    if excitation == "rate_coverage":
        return rate_coverage_actions(rng, num_steps, control_dt)
    if excitation == "targeted_rate_coverage":
        return targeted_rate_coverage_actions(rng, num_steps, control_dt)
    if excitation in {"workspace", "table_plane"}:
        if (
            workspace_anchor_actions is None
            or workspace_anchor_positions is None
            or workspace_voxel_indices is None
        ):
            raise ValueError(
                f"{excitation} excitation requires a workspace anchor library"
            )
        if excitation == "table_plane":
            if table_plane_bounds is None:
                raise ValueError("table_plane excitation requires task bounds")
            return table_plane_actions(
                rng,
                num_steps,
                control_dt,
                workspace_anchor_actions,
                workspace_anchor_positions,
                **table_plane_bounds,
            )
        return workspace_coverage_actions(
            rng,
            num_steps,
            control_dt,
            workspace_anchor_actions,
            workspace_anchor_positions,
            workspace_voxel_indices,
        )
    if excitation == "fast":
        knot_range = (0.1, 0.3)
        freq_low, freq_high = 2.0, (6.0, 10.0)
    elif excitation == "reference":
        knot_range = (1.5, 5.0)
        freq_low, freq_high = 0.1, (0.2, 0.4)
    elif excitation == "control":
        # Wide-spatial-coverage excitation: pure minimum-jerk waypoints spaced
        # 12-20 s make the tip crawl out to 0-1000 mm at < 0.2 m/s (jerk peak
        # speed ~1.875x the average; 1.2 m over 12 s -> ~0.19 m/s).  No
        # multisine: even a 10% multisine at 0.04 Hz would push the 1 m-range
        # tip to ~0.23 m/s.  Waypoints start/end at rest, so every segment is
        # speed-bounded by construction.
        knot_range = (12.0, 20.0)
        freq_low, freq_high = 0.01, (0.02, 0.04)
    else:
        knot_range = (0.375, 1.25)
        freq_low, freq_high = 0.2, (1.6, 3.0)
    waypoint = smooth_random_coefficients(
        rng, num_steps, control_dt, knot_range
    )
    multisine = multisine_coefficients(
        rng, num_steps, control_dt, freq_low, freq_high
    )
    multisine_weight = 0.0 if excitation == "control" else 0.2
    coefficients = (
        (1.0 - multisine_weight) * waypoint
        + multisine_weight * multisine
    )
    actions = np.einsum(
        "im,tma->tia", spatial_basis(), coefficients
    )

    raw_peak = np.max(np.abs(actions))
    if raw_peak <= 0:
        raise ValueError("generated action trajectory is identically zero")
    actions *= peak_amplitude / raw_peak
    actions = np.clip(actions, -peak_amplitude, peak_amplitude)
    actions[0] = 0.0
    actions[-1] = 0.0
    return actions.astype(np.float32)


TIP_ROTATION = slice(33, 39)
TIP_VELOCITY = slice(39, 42)
TIP_ANGULAR_VELOCITY = slice(42, 45)
SPEED_EDGES = np.array([0.025, 0.10, 0.25])
ANGULAR_SPEED_EDGES = np.array([0.10, 0.50, 1.0])
MAGNITUDE_EDGES = np.array([0.10, 0.30, 0.40, 0.50, 0.75, 0.90])
RATE_EDGES = np.array([0.005, 0.02, 0.04, 0.06, 0.08, 0.10])
BIN_TOLERANCE = 1e-7


def position_voxels(positions: np.ndarray, size: float) -> np.ndarray:
    return np.floor(positions / size).astype(np.int64)


def tip_pose_bins(states: np.ndarray) -> np.ndarray:
    columns = states[..., TIP_ROTATION].reshape(-1, 2, 3)
    first, second = columns[:, 0], columns[:, 1]
    matrices = np.stack((first, second, np.cross(first, second)), axis=-1)
    angles = Rotation.from_matrix(matrices).as_rotvec()
    return np.floor(angles / (np.pi / 4) + 0.5).astype(np.int64)


def velocity_bins(velocities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    speed = np.linalg.norm(velocities, axis=1)
    axes = np.abs(velocities).argmax(axis=1)
    negative = velocities[np.arange(len(velocities)), axes] < 0.0
    directions = np.where(speed < SPEED_EDGES[0], 0, 1 + 2 * axes + negative)
    return np.searchsorted(SPEED_EDGES, speed, side="right"), directions


def disjoint_window_keys(keys: list[tuple], history: int, rollout: int):
    """Count well-separated windows within each bin, including isolated probes."""
    last_center = {}
    span = history + rollout - 1
    for index in range(history - 1, len(keys) - rollout + 1):
        key = keys[index]
        if index - last_center.get(key, -span) >= span:
            last_center[key] = index
            yield key


class CoverageStatistics:
    def __init__(self, args: argparse.Namespace) -> None:
        self.voxel_size = args.coverage_voxel_size
        self.history = args.coverage_history_steps
        self.rollout = args.coverage_rollout_steps
        self.min_episodes = args.coverage_min_episodes
        self.min_windows = args.coverage_min_windows
        self.collection_conditions = {
            "scenario_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "control_hz": args.control_hz,
            "absolute_action_limit": ACTION_LIMIT,
            "muscle_torque_scale": args.muscle_torque_scale,
            "min_tip_height": args.min_tip_height,
            "no_tip_height_check": args.no_tip_height_check,
            "max_tip_speed": args.max_tip_speed,
            "max_tip_displacement": args.max_tip_displacement,
        }
        self.reference = set()
        if args.coverage_reference is not None:
            reference = json.loads(args.coverage_reference.read_text(encoding="utf-8"))
            if reference["voxel_size_m"] != self.voxel_size:
                raise ValueError("coverage reference uses a different voxel size")
            if reference["collection_conditions"] != self.collection_conditions:
                raise ValueError("coverage reference uses different simulation or filtering settings")
            self.reference = {tuple(row["voxel"]) for row in reference["voxels"]}
        self.frames = Counter()
        self.episodes = Counter()
        self.windows = Counter()
        self.poses = Counter()
        self.velocities = Counter()
        self.joint = Counter()
        self.joint_windows = Counter()
        self.joint_episodes = Counter()
        self.high_fast = Counter()
        self.attempted_steps = 0

    def add_episode(self, states: np.ndarray, actions: np.ndarray) -> None:
        voxels = position_voxels(states[:, KOOPMAN_TIP_POSITION_SLICE], self.voxel_size)
        regions = np.floor_divide(voxels, 2)
        poses = tip_pose_bins(states)
        speed_bins, directions = velocity_bins(states[:, TIP_VELOCITY])
        angular_speed = np.linalg.norm(states[:, TIP_ANGULAR_VELOCITY], axis=1)
        angular_bins = np.searchsorted(ANGULAR_SPEED_EDGES, angular_speed, side="right")
        previous = np.vstack((np.zeros_like(actions[:1]), actions[:-1]))
        previous_abs = np.abs(previous)
        delta_abs = np.abs(actions - previous)
        magnitude = previous_abs.max(axis=1)
        rates = delta_abs.max(axis=1)
        mag_bins = np.searchsorted(MAGNITUDE_EDGES, magnitude + BIN_TOLERANCE, side="right")
        rate_bins = np.searchsorted(RATE_EDGES, rates + BIN_TOLERANCE, side="right")
        high = magnitude >= MAGNITUDE_EDGES[1] - BIN_TOLERANCE
        fast = rates >= RATE_EDGES[1] - BIN_TOLERANCE
        same_channel = (
            (previous_abs >= MAGNITUDE_EDGES[1] - BIN_TOLERANCE)
            & (delta_abs >= RATE_EDGES[1] - BIN_TOLERANCE)
        ).any(axis=1)
        voxel_keys = [tuple(row) for row in voxels.tolist()]
        joint = np.column_stack((regions, poses, speed_bins, directions,
                                 angular_bins, mag_bins, rate_bins))
        joint_keys = [tuple(row) for row in joint.tolist()]
        self.frames.update(voxel_keys)
        self.episodes.update(set(voxel_keys))
        self.windows.update(disjoint_window_keys(voxel_keys, self.history, self.rollout))
        self.poses.update(map(tuple, np.column_stack((voxels, poses)).tolist()))
        self.velocities.update(map(tuple, np.column_stack((voxels, speed_bins,
                                                          directions, angular_bins)).tolist()))
        self.joint.update(joint_keys)
        self.joint_episodes.update(set(joint_keys))
        self.joint_windows.update(disjoint_window_keys(joint_keys, self.history, self.rollout))
        self.high_fast["transitions"] += int(np.count_nonzero(high & fast))
        self.high_fast["same_channel_transitions"] += int(np.count_nonzero(same_channel))
        self.high_fast["moving_transitions"] += int(np.count_nonzero(high & fast & (speed_bins > 0)))
        self.high_fast["above_previous_limit_transitions"] += int(
            np.count_nonzero((magnitude > 0.50 + BIN_TOLERANCE) & fast)
        )
        self.high_fast["episodes"] += int(np.any(high & fast))

    def report(self) -> dict:
        adequate = {voxel for voxel in self.frames
                    if self.episodes[voxel] >= self.min_episodes
                    and self.windows[voxel] >= self.min_windows}
        reference_counts = [self.episodes[voxel] for voxel in self.reference or self.frames]
        percentiles = (np.percentile(reference_counts, [10, 50, 90]).tolist()
                       if reference_counts else [])
        high_fast_bins = sum(key[-2] >= 2 and key[-1] >= 2 for key in self.joint)
        return {
            "voxel_size_m": self.voxel_size,
            "coarse_region_size_m": 2 * self.voxel_size,
            "collection_conditions": self.collection_conditions,
            "attempted_control_steps": self.attempted_steps,
            "saved_transitions": self.frames.total(),
            "occupied_voxels": len(self.frames),
            "adequate_voxels": len(adequate),
            "voxel_episode_count_p10_p50_p90": percentiles,
            "reference_voxels": len(self.reference),
            "reference_visited_fraction": (len(self.frames.keys() & self.reference) / len(self.reference)
                                           if self.reference else None),
            "reference_adequate_fraction": (len(adequate & self.reference) / len(self.reference)
                                            if self.reference else None),
            "new_voxels_outside_reference": (len(self.frames.keys() - self.reference)
                                             if self.reference else None),
            "voxel_pose_bins": len(self.poses),
            "voxel_velocity_bins": len(self.velocities),
            "joint_bins": len(self.joint),
            "joint_bins_with_disjoint_windows": len(self.joint_windows),
            "adequate_joint_bins": sum(
                count >= self.min_windows and self.joint_episodes[key] >= self.min_episodes
                for key, count in self.joint_windows.items()
            ),
            "high_fast_joint_bins": high_fast_bins,
            "high_fast_joint_bins_with_disjoint_windows": sum(
                key[-2] >= 2 and key[-1] >= 2 for key in self.joint_windows
            ),
            "high_fast": dict(self.high_fast),
            "history_steps": self.history,
            "rollout_steps": self.rollout,
            "min_episodes": self.min_episodes,
            "min_disjoint_windows": self.min_windows,
            "voxels": [{"voxel": key, "frames": count, "episodes": self.episodes[key],
                        "disjoint_windows": self.windows[key]}
                       for key, count in sorted(self.frames.items())],
            "joint_bin_edges": {"speed_m_s": SPEED_EDGES.tolist(),
                                "angular_speed_rad_s": ANGULAR_SPEED_EDGES.tolist(),
                                "previous_action_max_abs": MAGNITUDE_EDGES.tolist(),
                                "action_rate_max_abs": RATE_EDGES.tolist(),
                                "pose_rotvec_bin_degrees": 45},
            "joint_bin_columns": ["region_x", "region_y", "region_z", "pose_x", "pose_y",
                                  "pose_z", "speed", "direction", "angular_speed",
                                  "previous_magnitude", "action_rate"],
            "joint_count_columns": ["frames", "episodes", "disjoint_windows"],
            "velocity_direction_bins": ["stationary", "+x", "-x", "+y", "-y", "+z", "-z"],
            "joint_occupancy": [[*key, count, self.joint_episodes[key], self.joint_windows[key]]
                                for key, count in sorted(self.joint.items())],
        }


class AdaptiveCoverage:
    """Choose the next action segment from the latest measured arm state."""

    def __init__(self, rng: np.random.Generator, dt: float,
                 statistics: CoverageStatistics) -> None:
        self.rng = rng
        self.dt = dt
        self.stats = statistics
        self.anchors = defaultdict(list)
        self.attempts = Counter()
        self.segment_counts = Counter()
        self.rate_attempts = Counter()
        self.pending_rate = None
        self.pending_moving_probe = False

    def register_anchor(self, position: np.ndarray, action: np.ndarray,
                        state: np.ndarray | None = None) -> None:
        voxel = tuple(position_voxels(position, self.stats.voxel_size).tolist())
        anchors = self.anchors[voxel]
        if state is None:
            if len(anchors) < 6:
                anchors.append((position.copy(), action.copy(), None))
            return
        # One exemplar per measured pose and mid-body position bin.
        pose = tuple(tip_pose_bins(state[None, :])[0])
        mid = tuple(position_voxels(state[15:18], self.stats.voxel_size))
        signature = (pose, mid)
        if any(signature == item[2] for item in anchors):
            return
        if len(anchors) == 6:
            unknown = next((i for i, item in enumerate(anchors) if item[2] is None), None)
            if unknown is None:
                return
            anchors.pop(unknown)
        anchors.append((position.copy(), action.copy(), signature))

    def add_episode(self, states: np.ndarray, actions: np.ndarray) -> None:
        speeds = np.linalg.norm(states[:, TIP_VELOCITY], axis=1)
        angular = np.linalg.norm(states[:, TIP_ANGULAR_VELOCITY], axis=1)
        rates = np.abs(np.diff(actions, axis=0, prepend=np.zeros_like(actions[:1]))).max(axis=1)
        anchor_mask = (speeds < 0.025) & (angular < 0.10) & (rates < 0.005)
        indices = np.flatnonzero(anchor_mask)
        for index in indices[::max(1, round(0.20 / self.dt))]:
            state = states[index]
            self.register_anchor(state[KOOPMAN_TIP_POSITION_SLICE],
                                 actions[index].reshape(6, 3), state)

    def transition(self, previous: np.ndarray, target: np.ndarray,
                   seconds: float, remaining: int, max_delta: float = 0.008,
                   fraction: float = 1.0) -> np.ndarray:
        difference = target - previous
        length = max(1, round(seconds / self.dt),
                     int(np.ceil(1.875 * np.abs(difference).max() / max_delta)))
        executed_steps = min(max(1, round(length * fraction)), remaining)
        progress = np.arange(1, executed_steps + 1) / length
        return previous + minimum_jerk(progress)[:, None, None] * difference

    def sample_anchor(self, peak: float) -> np.ndarray:
        # Vary the spatial frequency and twist independently of the tilt axes.
        modes = self.rng.normal(size=(6, 3)) * np.sqrt(MODE_WEIGHTS[:, None])
        if self.rng.random() < 0.35:
            mode, axis = self.rng.integers(6), self.rng.integers(3)
            modes[mode, axis] += self.rng.choice([-1.0, 1.0]) * 2.0
        action = spatial_basis() @ modes
        return action * (peak / np.abs(action).max())

    def probe(self, action: np.ndarray, rate: float, remaining: int) -> np.ndarray:
        flat = action.ravel()
        strong_channel = int(np.argmax(np.abs(flat)))
        if self.rng.random() < 0.5:
            direction = np.zeros(18)
        else:
            direction = random_spatial_action(self.rng, ACTION_LIMIT).ravel()
            direction *= 0.5 / np.max(np.abs(direction))
        sign = np.sign(flat[strong_channel])
        outward = abs(flat[strong_channel]) + rate <= ACTION_LIMIT
        direction[strong_channel] = sign if outward and self.rng.random() < 0.5 else -sign
        headroom = np.where(direction >= 0.0, ACTION_LIMIT - flat, ACTION_LIMIT + flat)
        # Preserve the chosen channel's requested change; bound the other directions.
        delta = np.sign(direction) * np.minimum(rate * np.abs(direction), headroom)
        target = (flat + delta).reshape(6, 3)
        hold = np.repeat(target[None, :, :], min(remaining, max(2, round(0.16 / self.dt))), axis=0)
        recover = self.transition(target, action, 0.30, remaining - len(hold))
        return np.concatenate((hold, recover))

    def finish_probe(self, previous: np.ndarray, speed: float, remaining: int) -> np.ndarray:
        if self.pending_moving_probe and speed < SPEED_EDGES[0]:
            # Keep a loaded channel while using the other channels to build
            # velocity. Observe the resulting speed before firing the probe.
            self.pending_moving_probe = False
            direction = self.sample_anchor(0.15)
            direction.ravel()[np.abs(previous).argmax()] = 0.0
            target = np.clip(previous + direction, -ACTION_LIMIT, ACTION_LIMIT)
            self.segment_counts["probe_moving_lead_in"] += 1
            return self.transition(previous, target, 0.65, remaining, fraction=0.65)

        rate, self.pending_rate = self.pending_rate, None
        self.pending_moving_probe = False
        self.rate_attempts[rate] += 1
        self.segment_counts["probe"] += 1
        if speed >= SPEED_EDGES[0]:
            self.segment_counts["probe_while_moving"] += 1
        return self.probe(previous, rate, remaining)

    def plan(self, state: np.ndarray, previous: np.ndarray, remaining: int) -> np.ndarray:
        tip = state[KOOPMAN_TIP_POSITION_SLICE]
        speed = np.linalg.norm(state[TIP_VELOCITY])
        if self.pending_rate is not None:
            return self.finish_probe(previous, speed, remaining)

        phase = str(self.rng.choice(("explore", "settle", "transit", "probe"),
                                    p=(0.20, 0.30, 0.30, 0.20)))
        if phase == "probe":
            rates = TARGETED_ACTION_RATE_LEVELS[1:]
            weights = np.array([1.0 / (1 + self.rate_attempts[value]) for value in rates])
            self.pending_rate = float(self.rng.choice(rates, p=weights / weights.sum()))
            self.pending_moving_probe = self.rng.random() < 0.65
            if np.abs(previous).max() >= 0.32:
                return self.finish_probe(previous, speed, remaining)
            peak = float(self.rng.choice([0.40, 0.45, 0.50, 0.60, 0.75, 0.90, ACTION_LIMIT]))
            fraction = 0.80 if self.pending_moving_probe else 1.0
            self.segment_counts["probe_entry"] += 1
            return self.transition(previous, self.sample_anchor(peak),
                                   2.0, remaining, max_delta=0.006, fraction=fraction)

        target = None
        desired_speed = float(self.rng.choice([0.045, 0.10, 0.18]))
        if self.anchors and phase != "explore":
            # Search a bounded candidate set even when the anchor library is large.
            keys = list(self.anchors)
            candidates = self.rng.choice(len(keys), size=min(32, len(keys)), replace=False)
            ranked = []
            for index in candidates:
                voxel = keys[index]
                anchors = self.anchors[voxel]
                position, action, pose = anchors[int(self.rng.integers(len(anchors)))]
                distance = float(np.linalg.norm(position - tip))
                if phase == "transit" and distance < self.stats.voxel_size:
                    continue
                direction = velocity_bins((position - tip)[None, :] * 10)[1][0]
                observed = sum(self.stats.velocities[(*voxel, band, direction, angular)]
                               for band in range(1, 4) for angular in range(4))
                score = (1 + self.stats.episodes[voxel]
                         + self.stats.windows[voxel] / self.stats.min_windows
                         + self.attempts[voxel] + np.log1p(observed))
                if phase == "settle" and pose is not None:
                    score += np.log1p(self.stats.poses[(*voxel, *pose[0])])
                ranked.append((score, distance, voxel, action))
            if ranked:
                weights = 1.0 / np.array([item[0] for item in ranked])
                _, distance, voxel, target = ranked[int(self.rng.choice(
                    len(ranked), p=weights / weights.sum()))]
                self.attempts[voxel] += 1
        if target is None:
            peak = float(self.rng.choice(
                [0.15, 0.25, 0.35, 0.45, 0.50, 0.60, 0.75, 0.90, ACTION_LIMIT],
                p=[0.08, 0.11, 0.13, 0.13, 0.13, 0.13, 0.12, 0.10, 0.07],
            ))
            target = self.sample_anchor(peak)
            distance = 0.30
        duration = float(np.clip(1.875 * distance / desired_speed, 1.5, 4.0))
        if speed > 0.20:
            duration = max(duration, 3.0)
        transfer = self.transition(previous, target, duration, remaining)
        self.segment_counts[phase] += 1
        if phase == "settle" and len(transfer) < remaining:
            hold = min(remaining - len(transfer), round(0.65 / self.dt))
            return np.concatenate((transfer, np.repeat(transfer[-1:], hold, axis=0)))
        return transfer


def create_environment(config_path: Path):
    """Create a non-rendering environment from the collection config."""
    configs = load_yaml(config_path)
    configs["renderer"] = None
    env = VisionLanguageManipulationEnvironment.from_dict(configs)
    return env, configs


def write_metadata(path: Path, metadata: dict) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)


def update_live_viewer(
    viewer,
    state: SoftRobotState,
    frame_start: float,
    control_dt: float,
    refresh: bool,
) -> None:
    """Refresh the VNC viewer and keep live collection near real time."""
    if refresh and not viewer.sync(state.element_positions):
        raise RuntimeError("live viewer was closed")
    remaining = control_dt - (time.perf_counter() - frame_start)
    if remaining > 0:
        time.sleep(remaining)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect 50 Hz free-motion Koopman transitions."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/demo_elastica_fast.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("work_dirs/koopman_free_motion"),
    )
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument(
        "--episode-seconds",
        type=float,
        default=180.0,
        help=(
            "Episode length in seconds. The 180 s default contains several "
            "random transfer/dwell/local-excitation macro segments."
        ),
    )
    parser.add_argument("--settle-seconds", type=float, default=1.0)
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--muscle-torque-scale", type=float, default=30.0)
    parser.add_argument("--min-tip-height", type=float, default=0.15)
    parser.add_argument(
        "--max-tip-speed",
        type=float,
        default=0.5,
        help=(
            "Skip any episode where the tip speed exceeds this many m/s. "
            "Keeps the collected data inside the low-speed MPC working region "
            "(default 0.5 m/s)."
        ),
    )
    parser.add_argument(
        "--no-tip-height-check",
        action="store_true",
        help=(
            "Keep collecting even when the tip drops below min-tip-height; "
            "only ground penetration (any node z < 0) aborts the episode."
        ),
    )
    parser.add_argument(
        "--excitation",
        type=str,
        choices=[
            "coverage",
            "rate_coverage",
            "targeted_rate_coverage",
            "workspace",
            "table_plane",
            "adaptive_coverage",
            "balanced",
            "fast",
            "reference",
            "control",
        ],
        default="coverage",
        help=(
            "Input profile: 'coverage' (random 6-20 s transfers, 3-8 s "
            "dwells and 10-30 s local excitation), 'rate_coverage' (ramps, "
            "isolated pulses followed by recovery, covering "
            "max |delta u|=0.002...0.10 for unconstrained BC-KMPC), "
            "'targeted_rate_coverage' (isolated max |delta u|=0.01...0.10 "
            "probes around non-zero |u|=0.10...1.0 anchors for targeted "
            "OOD supplementation), 'workspace' (uniform reachable-voxel "
            "anchors with max |delta u|=0.002...0.04), "
            "'table_plane' (sustained low-height lateral motion between "
            "nearby safe anchors), "
            "'adaptive_coverage' (select segments from measured pose and "
            "coverage; optionally seed it with a workspace anchor library), "
            "'balanced' (slow waypoints + 0.1-1.5 Hz multisine), 'fast' "
            "(fast waypoints + 1-5 Hz multisine), 'reference' "
            "(5-20 s cycles matching the physical pressure collector), or "
            "'control' (very slow waypoints + near-DC multisine matched to "
            "the closed-loop MPC operating region)."
        ),
    )
    parser.add_argument(
        "--workspace-anchor-file",
        type=Path,
        help=(
            "NPZ library produced by build_workspace_action_library.py; "
            "required when --excitation workspace or table_plane is selected."
        ),
    )
    parser.add_argument("--coverage-voxel-size", type=float, default=0.05)
    parser.add_argument("--coverage-history-steps", type=int, default=10)
    parser.add_argument("--coverage-rollout-steps", type=int, default=20)
    parser.add_argument("--coverage-min-episodes", type=int, default=5)
    parser.add_argument("--coverage-min-windows", type=int, default=20)
    parser.add_argument("--coverage-reference", type=Path,
                        help="Use the voxels of an independent coverage_report.json as the denominator.")
    parser.add_argument("--table-plane-z-min", type=float, default=0.44)
    parser.add_argument("--table-plane-z-max", type=float, default=0.60)
    parser.add_argument("--table-plane-x-min", type=float, default=-0.50)
    parser.add_argument("--table-plane-x-max", type=float, default=0.50)
    parser.add_argument("--table-plane-y-min", type=float, default=0.15)
    parser.add_argument("--table-plane-y-max", type=float, default=0.82)
    parser.add_argument(
        "--table-plane-neighbor-xy-min", type=float, default=0.04
    )
    parser.add_argument(
        "--table-plane-neighbor-xy-max", type=float, default=0.20
    )
    parser.add_argument(
        "--table-plane-neighbor-z-max", type=float, default=0.04
    )
    parser.add_argument("--table-plane-x-direction-repeats", type=int, default=1)
    parser.add_argument("--table-plane-y-direction-repeats", type=int, default=1)
    parser.add_argument(
        "--table-plane-speed-scale",
        type=float,
        default=1.0,
        help="Multiply table-plane target horizontal speed levels.",
    )
    parser.add_argument("--table-plane-hold-seconds-min", type=float, default=0.35)
    parser.add_argument("--table-plane-hold-seconds-max", type=float, default=1.0)
    parser.add_argument(
        "--max-tip-displacement",
        type=float,
        default=1.0,
        help=(
            "Abort an episode if the tip ever leaves this many metres from "
            "the settled equilibrium (default 1.0 m -> covers 0-1000 mm "
            "spatial exploration)."
        ),
    )
    parser.add_argument(
        "--min-valid-prefix-steps",
        type=int,
        default=32,
        help=(
            "For rate/workspace profiles, retain the safe prefix of an "
            "episode that later violates a safety check when it has at least "
            "this many transitions (default 32, enough for H=10 and K=20)."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Show a live MuJoCo window and collect near real time.",
    )
    parser.add_argument(
        "--viewer-fps",
        type=float,
        default=50.0,
        help="Maximum live-view refresh rate; control remains at 50 Hz.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if not np.isfinite(args.coverage_voxel_size) or args.coverage_voxel_size <= 0:
        raise ValueError("coverage-voxel-size must be finite and positive")
    if min(args.coverage_history_steps, args.coverage_rollout_steps,
           args.coverage_min_episodes, args.coverage_min_windows) < 1:
        raise ValueError("coverage window lengths and minimum counts must be positive")
    if (
        args.episode_seconds <= 0
        or args.settle_seconds < 0
        or args.control_hz <= 0
        or args.viewer_fps <= 0
        or args.min_valid_prefix_steps < 2
    ):
        raise ValueError(
            "episode-seconds/control-hz/viewer-fps must be positive and "
            "settle-seconds must be non-negative; min-valid-prefix-steps "
            "must be at least two"
        )

    existing_episodes = list(args.output_dir.glob("episode_*.npz"))
    if existing_episodes:
        raise FileExistsError(
            f"{args.output_dir} already contains collected episodes; "
            "choose a new output directory"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    workspace_anchor_actions = None
    workspace_anchor_positions = None
    workspace_voxel_indices = None
    table_plane_bounds = {
        "z_min": args.table_plane_z_min,
        "z_max": args.table_plane_z_max,
        "x_min": args.table_plane_x_min,
        "x_max": args.table_plane_x_max,
        "y_min": args.table_plane_y_min,
        "y_max": args.table_plane_y_max,
        "neighbor_xy_min": args.table_plane_neighbor_xy_min,
        "neighbor_xy_max": args.table_plane_neighbor_xy_max,
        "neighbor_z_max": args.table_plane_neighbor_z_max,
        "x_direction_repeats": args.table_plane_x_direction_repeats,
        "y_direction_repeats": args.table_plane_y_direction_repeats,
        "speed_scale": args.table_plane_speed_scale,
        "hold_seconds_min": args.table_plane_hold_seconds_min,
        "hold_seconds_max": args.table_plane_hold_seconds_max,
    }
    if not (
        args.table_plane_z_min < args.table_plane_z_max
        and args.table_plane_x_min < args.table_plane_x_max
        and args.table_plane_y_min < args.table_plane_y_max
        and 0
        < args.table_plane_neighbor_xy_min
        < args.table_plane_neighbor_xy_max
        and args.table_plane_neighbor_z_max > 0
        and args.table_plane_x_direction_repeats > 0
        and args.table_plane_y_direction_repeats > 0
        and args.table_plane_speed_scale > 0
        and 0
        <= args.table_plane_hold_seconds_min
        <= args.table_plane_hold_seconds_max
    ):
        raise ValueError("invalid table-plane bounds")
    needs_anchors = args.excitation in {"workspace", "table_plane"}
    if needs_anchors or (
        args.excitation == "adaptive_coverage" and args.workspace_anchor_file is not None
    ):
        if args.workspace_anchor_file is None:
            raise ValueError(
                "--workspace-anchor-file is required for "
                "workspace/table_plane excitation"
            )
        (
            workspace_anchor_actions,
            workspace_anchor_positions,
            workspace_voxel_indices,
        ) = load_workspace_anchor_library(args.workspace_anchor_file)
        if np.min(workspace_anchor_positions[:, 2]) <= args.min_tip_height:
            raise ValueError(
                "workspace anchor library contains a tip at or below "
                f"--min-tip-height={args.min_tip_height}"
            )
    check_tip_height = not args.no_tip_height_check
    num_steps = round(args.episode_seconds * args.control_hz)
    if num_steps < 2:
        raise ValueError("each episode must contain at least two transitions")
    control_dt = 1.0 / args.control_hz
    coverage = CoverageStatistics(args)
    adaptive = None
    if args.excitation == "adaptive_coverage":
        adaptive = AdaptiveCoverage(rng, control_dt, coverage)
        if workspace_anchor_actions is not None:
            for position, action in zip(workspace_anchor_positions, workspace_anchor_actions):
                adaptive.register_anchor(position, action)
    viewer_interval = max(1, round(args.control_hz / args.viewer_fps))
    metadata = None
    episode_amplitudes = []
    episode_peak_action_rates = []
    saved_episode_count = 0
    full_episode_count = 0
    truncated_prefix_count = 0
    discarded_episode_count = 0
    saved_transition_count = 0
    action_rate_histogram = np.zeros(
        ACTION_RATE_HISTOGRAM_EDGES.size - 1, dtype=np.int64
    )
    action_magnitude_histogram = np.zeros(
        ACTION_MAGNITUDE_HISTOGRAM_EDGES.size - 1, dtype=np.int64
    )
    joint_action_magnitude_rate_histogram = np.zeros(
        (
            ACTION_MAGNITUDE_HISTOGRAM_EDGES.size - 1,
            ACTION_RATE_HISTOGRAM_EDGES.size - 1,
        ),
        dtype=np.int64,
    )
    maximum_action_rate = 0.0
    termination_reason_counts = {
        "ground_clearance": 0,
        "tip_speed": 0,
        "tip_displacement": 0,
    }

    for episode_id in range(args.episodes):
        env, configs = create_environment(args.config)
        physics_dt = float(configs["backend"]["dt"])
        actual_control_dt = physics_dt * env.update_interval
        if not np.isclose(actual_control_dt, control_dt, rtol=0, atol=1e-12):
            expected_interval = round(control_dt / physics_dt)
            raise ValueError(
                f"config gives control period {actual_control_dt:.8f} s, "
                f"but {args.control_hz:g} Hz requires {control_dt:.8f} s; "
                f"set environment.update_interval to {expected_interval}"
            )

        env.place()
        _, initial_soft_state = env.get_state(has_image=False)
        if not has_ground_clearance(
            initial_soft_state, args.min_tip_height
        ):
            del env
            gc.collect()
            continue
        layout = state_layout()

        viewer = None
        if args.live:
            from manisoft.backend import ElasticaBackend, ManiSoftSimBackend
            from manisoft.visualize.mujoco_viewer import (
                SoftRobotMujocoViewer,
                create_display_model,
            )

            backend = env.backend
            if isinstance(backend, ManiSoftSimBackend):
                viewer = SoftRobotMujocoViewer(
                    backend.mujoco_model,
                    backend.mujoco_data,
                    backend.softrobot_radius,
                ).launch()
            elif isinstance(backend, ElasticaBackend):
                # Decoupled pure-Elastica backend: open a read-only MuJoCo
                # window that only displays the soft-rod capsules.
                model, data = create_display_model()
                viewer = SoftRobotMujocoViewer(
                    model,
                    data,
                    backend.softrobot_radius,
                ).launch()
            else:
                raise TypeError(
                    "--live requires backend.type=ManiSoftSimBackend or "
                    "ElasticaBackend"
                )
            viewer.sync(initial_soft_state.element_positions)

        muscle = SplineMuscle(
            robot_length=float(configs["softrobot"]["length"]),
            robot_num_elements=int(configs["softrobot"]["num_elements"]),
            number_of_control_points=6,
            muscle_torque_scale=args.muscle_torque_scale,
        )
        muscle.set_activation(np.zeros((6, 3), dtype=np.float64))

        def current_torque(element_lengths) -> np.ndarray:
            return muscle.evaluate(element_lengths)

        settle_steps = round(args.settle_seconds * args.control_hz)
        episode_valid = True
        for settle_index in range(settle_steps):
            frame_start = time.perf_counter()
            env.step_with_torque_callback(current_torque)
            if viewer is not None:
                _, live_state = env.get_state(has_image=False)
                if not has_ground_clearance(
                    live_state,
                    args.min_tip_height,
                    check_tip_height=check_tip_height,
                ):
                    episode_valid = False
                    break
                update_live_viewer(
                    viewer,
                    live_state,
                    frame_start,
                    control_dt,
                    settle_index % viewer_interval == 0,
                )

        _, initial_soft_state = env.get_state(has_image=False)
        episode_valid = episode_valid and has_ground_clearance(
            initial_soft_state,
            args.min_tip_height,
            check_tip_height=check_tip_height,
        )
        if not episode_valid:
            if viewer is not None:
                viewer.close()
            del muscle, env
            gc.collect()
            continue
        initial_state = compact_state(initial_soft_state)
        if initial_state.shape != (KOOPMAN_PHYSICAL_STATE_DIM,):
            raise RuntimeError(
                f"collector expected a {KOOPMAN_PHYSICAL_STATE_DIM}-D state, "
                f"got {initial_state.shape}"
            )
        initial_tip = initial_state[KOOPMAN_TIP_POSITION_SLICE].astype(
            np.float64
        )

        if metadata is None:
            metadata = {
                "schema_version": 4,
                "scenario_path": str(args.config.resolve()),
                "scenario_sha256": coverage.collection_conditions["scenario_sha256"],
                "backend_type": configs["backend"]["type"],
                "softrobot_parameters": {
                    key: configs["softrobot"][key]
                    for key in (
                        "length",
                        "num_elements",
                        "radius",
                        "density",
                        "youngs_modulus",
                        "poisson_ratio",
                        "damping_constant",
                    )
                },
                "transition_fields": [
                    "state", "action", "next_state"
                ],
                "state_dim": int(initial_state.size),
                "state_layout": layout,
                "state_description": (
                    "45-D ManiSoft three-section observation: sections at "
                    "legacy points 4, 8 and 11; each stores position(3), "
                    "rotation-6D(6), linear velocity(3), and angular "
                    "velocity(3)"
                ),
                "action_shape": [6, 3],
                "action_dim": 18,
                "absolute_action_limit": ACTION_LIMIT,
                "muscle_torque_scale": args.muscle_torque_scale,
                "physics_dt": physics_dt,
                "physics_hz": 1.0 / physics_dt,
                "control_dt": control_dt,
                "control_hz": args.control_hz,
                "physics_substeps_per_control": env.update_interval,
                "episode_seconds": args.episode_seconds,
                "settle_seconds": args.settle_seconds,
                "steps_per_episode": num_steps,
                "requested_episodes": args.episodes,
                "completed_episodes": 0,
                "full_length_episodes": 0,
                "truncated_prefix_episodes": 0,
                "discarded_episodes": 0,
                "termination_reason_counts": termination_reason_counts,
                "saved_transitions": 0,
                "coverage_report": "coverage_report.json",
                "seed": args.seed,
                "min_tip_height": args.min_tip_height,
                "max_tip_speed": args.max_tip_speed,
                "no_tip_height_check": args.no_tip_height_check,
                "max_tip_displacement": args.max_tip_displacement,
                "live_view": args.live,
                "viewer_fps": args.viewer_fps if args.live else None,
                "amplitude_levels": AMPLITUDE_LEVELS.tolist(),
                "episode_peak_amplitudes": episode_amplitudes,
                "episode_peak_action_rates": episode_peak_action_rates,
                "excitation": args.excitation,
                "workspace_anchor_file": (
                    str(args.workspace_anchor_file.resolve())
                    if args.workspace_anchor_file is not None
                    else None
                ),
                "workspace_anchor_count": (
                    int(workspace_anchor_actions.shape[0])
                    if workspace_anchor_actions is not None
                    else None
                ),
                "workspace_unique_voxel_count": (
                    int(np.unique(workspace_voxel_indices, axis=0).shape[0])
                    if workspace_voxel_indices is not None
                    else None
                ),
                "table_plane_profile": {
                    **table_plane_bounds,
                    "horizontal_speed_levels": (
                        TABLE_PLANE_SPEED_LEVELS.tolist()
                    ),
                    "horizontal_speed_probabilities": (
                        TABLE_PLANE_SPEED_PROBABILITIES.tolist()
                    ),
                    "action_rate_levels": (
                        TABLE_PLANE_ACTION_RATE_LEVELS.tolist()
                    ),
                    "action_rate_probabilities": (
                        TABLE_PLANE_ACTION_RATE_PROBABILITIES.tolist()
                    ),
                    "direction_schedule": (
                        "balanced_permutation_of_+x_-x_+y_-y"
                    ),
                },
                "action_description": (
                    "coverage uses randomized minimum-jerk transfers, dwells "
                    "and local multisines; rate_coverage uses controlled "
                    "isolated low-amplitude pulses; targeted_rate_coverage "
                    "uses isolated rate probes around non-zero 0.10...1.0 "
                    "anchors; workspace uses z-stratified reachable-voxel "
                    "anchors, speed-aware transfers, and local 0.005...0.04 "
                    "rate probes; table_plane stays near the table and moves "
                    "between near-height lateral neighbors; adaptive_coverage "
                    "chooses segments using measured state and saved-episode coverage. "
                    "All actions obey "
                    f"|u|<={ACTION_LIMIT:.2f}"
                ),
                "valid_prefix_policy": {
                    "enabled_for": [
                        "rate_coverage",
                        "targeted_rate_coverage",
                        "workspace",
                        "table_plane",
                        "adaptive_coverage",
                    ],
                    "minimum_transitions": args.min_valid_prefix_steps,
                    "invalid_transition_included": False,
                },
                "targeted_rate_profile": {
                    "action_magnitude_levels": (
                        TARGETED_ACTION_MAGNITUDE_LEVELS.tolist()
                    ),
                    "action_magnitude_probabilities": (
                        TARGETED_ACTION_MAGNITUDE_PROBABILITIES.tolist()
                    ),
                    "action_rate_levels": TARGETED_ACTION_RATE_LEVELS.tolist(),
                    "action_rate_probabilities": (
                        TARGETED_ACTION_RATE_PROBABILITIES.tolist()
                    ),
                    "probe_count_per_anchor": [2, 4],
                    "slow_entry_and_recovery_rate": 0.005,
                },
                "action_rate_coverage": {
                    "definition": (
                        "per-transition max absolute component change from "
                        "the previous applied action; previous action is zero "
                        "at each episode boundary"
                    ),
                    "histogram_edges": (
                        ACTION_RATE_HISTOGRAM_EDGES.tolist()
                    ),
                    "histogram_counts": action_rate_histogram.tolist(),
                    "maximum": 0.0,
                },
                "action_magnitude_coverage": {
                    "definition": "per-transition max absolute action component",
                    "histogram_edges": (
                        ACTION_MAGNITUDE_HISTOGRAM_EDGES.tolist()
                    ),
                    "histogram_counts": action_magnitude_histogram.tolist(),
                    "maximum": 0.0,
                },
                "joint_action_magnitude_rate_coverage": {
                    "definition": (
                        "2-D transition counts indexed first by applied "
                        "action magnitude and second by action rate"
                    ),
                    "action_magnitude_edges": (
                        ACTION_MAGNITUDE_HISTOGRAM_EDGES.tolist()
                    ),
                    "action_rate_edges": ACTION_RATE_HISTOGRAM_EDGES.tolist(),
                    "histogram_counts": (
                        joint_action_magnitude_rate_histogram.tolist()
                    ),
                },
            }
            write_metadata(args.output_dir / "metadata.json", metadata)
        elif initial_state.size != metadata["state_dim"]:
            raise ValueError("state dimension changed between episodes")

        if adaptive is None:
            peak_amplitude = float(
                rng.choice(AMPLITUDE_LEVELS, p=AMPLITUDE_PROBABILITIES)
            )
            actions = generate_actions(
                rng, num_steps, control_dt, peak_amplitude, args.excitation,
                workspace_anchor_actions=workspace_anchor_actions,
                workspace_anchor_positions=workspace_anchor_positions,
                workspace_voxel_indices=workspace_voxel_indices,
                table_plane_bounds=table_plane_bounds,
            )
            if not np.isfinite(actions).all() or np.abs(actions).max() > ACTION_LIMIT + 1e-6:
                raise RuntimeError("generated actions are non-finite or outside the collection limit")
        else:
            adaptive.pending_rate = None
            adaptive.pending_moving_probe = False
            actions = np.empty((num_steps, 6, 3), dtype=np.float32)
            actions[0] = 0.0
        segment_stop = 1
        states = np.empty(
            (num_steps, initial_state.size), dtype=np.float32
        )
        next_states = np.empty_like(states)
        current_state = initial_state
        valid_steps = 0
        termination_reason = None

        for step_index in range(num_steps):
            frame_start = time.perf_counter()
            if adaptive is not None and step_index == segment_stop:
                segment = adaptive.plan(current_state, actions[step_index - 1].astype(np.float64),
                                        num_steps - step_index)
                if (not np.isfinite(segment).all() or len(segment) == 0
                        or np.abs(segment).max() > ACTION_LIMIT + 1e-6):
                    raise RuntimeError("invalid adaptive action segment")
                segment_stop += len(segment)
                actions[step_index:segment_stop] = segment
            action = actions[step_index].reshape(6, 3)
            muscle.set_activation(action)
            states[step_index] = current_state
            env.step_with_torque_callback(current_torque)
            coverage.attempted_steps += 1
            _, soft_state = env.get_state(has_image=False)
            if not has_ground_clearance(
                soft_state,
                args.min_tip_height,
                check_tip_height=check_tip_height,
            ):
                episode_valid = False
                termination_reason = "ground_clearance"
                break
            tip_speed = float(
                np.linalg.norm(
                    np.asarray(
                        soft_state.element_velocities[-1], dtype=np.float64
                    )
                )
            )
            if tip_speed > args.max_tip_speed:
                episode_valid = False
                termination_reason = "tip_speed"
                break
            current_state = compact_state(soft_state)
            if (
                np.linalg.norm(
                    current_state[KOOPMAN_TIP_POSITION_SLICE] - initial_tip
                )
                > args.max_tip_displacement
            ):
                episode_valid = False
                termination_reason = "tip_displacement"
                break
            next_states[step_index] = current_state
            valid_steps = step_index + 1
            if viewer is not None:
                update_live_viewer(
                    viewer,
                    soft_state,
                    frame_start,
                    control_dt,
                    step_index % viewer_interval == 0,
                )

        retain_prefix = (
            not episode_valid
            and args.excitation in {
                "rate_coverage",
                "targeted_rate_coverage",
                "workspace",
                "table_plane",
                "adaptive_coverage",
            }
            and valid_steps >= args.min_valid_prefix_steps
        )
        if termination_reason is not None:
            termination_reason_counts[termination_reason] += 1
        if not episode_valid and not retain_prefix:
            discarded_episode_count += 1
            if metadata is not None:
                metadata["discarded_episodes"] = discarded_episode_count
                metadata["termination_reason_counts"] = (
                    termination_reason_counts
                )
                write_metadata(args.output_dir / "metadata.json", metadata)
            if viewer is not None:
                viewer.close()
            del muscle, env
            gc.collect()
            continue

        saved_steps = valid_steps if retain_prefix else num_steps
        if saved_steps < 2:
            raise RuntimeError("attempted to save fewer than two transitions")
        saved_states = states[:saved_steps]
        saved_actions = actions[:saved_steps].reshape(saved_steps, 18)
        saved_next_states = next_states[:saved_steps]

        if (
            not np.isfinite(saved_states).all()
            or not np.isfinite(saved_actions).all()
            or not np.isfinite(saved_next_states).all()
        ):
            raise ValueError(f"episode {episode_id} contains NaN or Inf")

        episode_path = (
            args.output_dir / f"episode_{saved_episode_count:04d}.npz"
        )
        np.savez_compressed(
            episode_path,
            state=saved_states,
            action=saved_actions,
            next_state=saved_next_states,
        )
        coverage.add_episode(saved_states, saved_actions)
        if adaptive is not None:
            adaptive.add_episode(saved_states, saved_actions)

        previous_actions = np.vstack(
            [np.zeros((1, 18), dtype=np.float32), saved_actions[:-1]]
        )
        action_rates = np.max(
            np.abs(saved_actions - previous_actions), axis=1
        )
        action_magnitudes = np.max(np.abs(saved_actions), axis=1)
        action_rate_histogram += np.histogram(
            action_rates, bins=ACTION_RATE_HISTOGRAM_EDGES
        )[0]
        action_magnitude_histogram += np.histogram(
            action_magnitudes, bins=ACTION_MAGNITUDE_HISTOGRAM_EDGES
        )[0]
        joint_action_magnitude_rate_histogram += np.histogram2d(
            action_magnitudes,
            action_rates,
            bins=(
                ACTION_MAGNITUDE_HISTOGRAM_EDGES,
                ACTION_RATE_HISTOGRAM_EDGES,
            ),
        )[0].astype(np.int64)
        episode_peak_amplitude = float(np.max(action_magnitudes))
        episode_peak_action_rate = float(np.max(action_rates))
        maximum_action_rate = max(maximum_action_rate, episode_peak_action_rate)
        episode_amplitudes.append(episode_peak_amplitude)
        episode_peak_action_rates.append(episode_peak_action_rate)
        saved_episode_count += 1
        saved_transition_count += saved_steps
        if retain_prefix:
            truncated_prefix_count += 1
        else:
            full_episode_count += 1
        metadata["completed_episodes"] = saved_episode_count
        metadata["full_length_episodes"] = full_episode_count
        metadata["truncated_prefix_episodes"] = truncated_prefix_count
        metadata["discarded_episodes"] = discarded_episode_count
        metadata["termination_reason_counts"] = termination_reason_counts
        metadata["saved_transitions"] = saved_transition_count
        metadata["action_rate_coverage"]["histogram_counts"] = (
            action_rate_histogram.tolist()
        )
        metadata["action_rate_coverage"]["maximum"] = maximum_action_rate
        metadata["action_magnitude_coverage"]["histogram_counts"] = (
            action_magnitude_histogram.tolist()
        )
        metadata["action_magnitude_coverage"]["maximum"] = max(
            episode_amplitudes
        )
        metadata["joint_action_magnitude_rate_coverage"][
            "histogram_counts"
        ] = joint_action_magnitude_rate_histogram.tolist()
        write_metadata(args.output_dir / "metadata.json", metadata)
        suffix = (
            f" | truncated={termination_reason}" if retain_prefix else ""
        )
        print(
            f"[{episode_id + 1}/{args.episodes}] {episode_path} | "
            f"transitions={saved_steps} | peak={episode_peak_amplitude:.3f} | "
            f"peak_delta={episode_peak_action_rate:.3f}{suffix}"
        )

        if viewer is not None:
            viewer.close()
        del muscle, env
        gc.collect()

    report = coverage.report()
    report["excitation"] = args.excitation
    report["seed"] = args.seed
    report["requested_control_steps"] = num_steps * args.episodes
    report["termination_reason_counts"] = termination_reason_counts
    report["action_rate_histogram_overflow"] = int(saved_transition_count - action_rate_histogram.sum())
    if adaptive is not None:
        report["adaptive"] = {
            "anchor_voxels": len(adaptive.anchors),
            "segment_counts": dict(adaptive.segment_counts),
            "probe_rate_attempts": dict(adaptive.rate_attempts),
            "target_attempts": [[*key, count] for key, count in sorted(adaptive.attempts.items())],
        }
    report_path = args.output_dir / "coverage_report.json"
    pending_report_path = report_path.with_suffix(".json.tmp")
    write_metadata(pending_report_path, report)
    pending_report_path.replace(report_path)
    print(
        f"Done: {saved_transition_count} transitions in "
        f"{saved_episode_count} episodes ({full_episode_count} full, "
        f"{truncated_prefix_count} safe prefixes) saved to {args.output_dir}"
    )


if __name__ == "__main__":
    main()
