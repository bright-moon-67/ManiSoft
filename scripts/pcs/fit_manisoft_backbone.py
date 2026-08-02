"""Fit PCS geometry to one or more frames in a ManiSoft trajectory."""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from manisoft.kinematics import (
    PCSConfig,
    PiecewiseConstantStrain,
    fit_pcs_to_positions,
    manisoft_backbone_to_pcs_target,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit a PCS backbone to ManiSoft soft-robot positions."
    )
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--frame",
        type=int,
        default=None,
        help="Fit only this zero-based frame index.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Fit every Nth frame when --frame is omitted.",
    )
    parser.add_argument("--num-sections", type=int, default=4)
    parser.add_argument(
        "--include-extension",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--total-length", type=float, default=1.0)
    parser.add_argument("--adam-steps", type=int, default=200)
    parser.add_argument("--lbfgs-steps", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=5e-2)
    parser.add_argument("--curvature-limit", type=float, default=10.0)
    parser.add_argument("--twist-limit", type=float, default=10.0)
    parser.add_argument("--extension-limit", type=float, default=0.5)
    parser.add_argument("--smooth-weight", type=float, default=1e-5)
    parser.add_argument("--regularization-weight", type=float, default=1e-7)
    parser.add_argument("--extension-weight", type=float, default=1e-5)
    parser.add_argument(
        "--coordinate-frame",
        choices=("base", "world"),
        default="base",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float64",
    )
    return parser.parse_args()


def _load_trajectory(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    if not path.is_file():
        raise FileNotFoundError(f"trajectory does not exist: {path}")
    with path.open("rb") as file:
        trajectory = pickle.load(file)
    if not isinstance(trajectory, dict):
        raise ValueError("trajectory.pkl must contain a dict")
    if "softrobot_positions" not in trajectory:
        raise KeyError("trajectory is missing softrobot_positions")
    positions = np.asarray(trajectory["softrobot_positions"])
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError(
            "softrobot_positions must have shape [T, K, 3]"
        )
    if positions.shape[0] == 0 or positions.shape[1] < 2:
        raise ValueError(
            "trajectory must contain frames with at least two nodes"
        )
    directions = None
    if "softrobot_directions" in trajectory:
        directions = np.asarray(trajectory["softrobot_directions"])
        expected = (positions.shape[0], positions.shape[1] - 1, 3, 3)
        if directions.shape != expected:
            raise ValueError(
                f"softrobot_directions must have shape {expected}, got "
                f"{directions.shape}"
            )
    return positions, directions


def _select_frame_indices(
    trajectory_length: int,
    frame: int | None,
    stride: int,
) -> np.ndarray:
    if stride <= 0:
        raise ValueError("stride must be positive")
    if frame is not None:
        if frame < 0 or frame >= trajectory_length:
            raise IndexError(
                f"frame {frame} is outside [0, {trajectory_length - 1}]"
            )
        return np.asarray([frame], dtype=np.int64)
    return np.arange(0, trajectory_length, stride, dtype=np.int64)


def _local_positions_to_world(
    local_positions: torch.Tensor,
    world_from_base: torch.Tensor,
) -> torch.Tensor:
    rotation = world_from_base[:3, :3]
    translation = world_from_base[:3, 3]
    return local_positions @ rotation.transpose(-1, -2) + translation


def _set_equal_3d_axes(axis, points: np.ndarray) -> None:
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    center = 0.5 * (minimum + maximum)
    radius = max(0.5 * float((maximum - minimum).max()), 1e-3)
    axis.set_xlim(center[0] - radius, center[0] + radius)
    axis.set_ylim(center[1] - radius, center[1] + radius)
    axis.set_zlim(center[2] - radius, center[2] + radius)


def _plot_comparison(
    target: np.ndarray,
    reconstruction: np.ndarray,
    output_path: Path,
    frame_index: int,
    num_sections: int,
    rmse: float,
    tip_error: float,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(7, 6))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(
        target[:, 0],
        target[:, 1],
        target[:, 2],
        "o-",
        label="ManiSoft",
        linewidth=2,
        markersize=4,
    )
    axis.plot(
        reconstruction[:, 0],
        reconstruction[:, 1],
        reconstruction[:, 2],
        "s--",
        label="PCS",
        linewidth=2,
        markersize=3,
    )
    axis.scatter(*target[0], marker="^", s=80, label="Base")
    axis.scatter(*target[-1], marker="*", s=120, label="ManiSoft tip")
    axis.scatter(
        *reconstruction[-1],
        marker="x",
        s=80,
        label="PCS tip",
    )
    axis.set_xlabel("x [m]")
    axis.set_ylabel("y [m]")
    axis.set_zlabel("z [m]")
    axis.set_title(
        f"Frame {frame_index}, M={num_sections}\n"
        f"RMSE={rmse * 1000:.3f} mm, "
        f"tip={tip_error * 1000:.3f} mm"
    )
    _set_equal_3d_axes(axis, np.concatenate((target, reconstruction), axis=0))
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def run(args: argparse.Namespace) -> Path:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    device = torch.device(args.device)
    positions, directions = _load_trajectory(args.trajectory)
    frame_indices = _select_frame_indices(
        positions.shape[0],
        args.frame,
        args.stride,
    )
    model = PiecewiseConstantStrain(
        PCSConfig(
            num_sections=args.num_sections,
            total_length=args.total_length,
            include_extension=args.include_extension,
            num_points=positions.shape[1],
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    fitted_strains = []
    reconstructed_world = []
    targets_world = []
    base_transforms_world = []
    total_losses = []
    rmses = []
    mean_errors = []
    tip_errors = []
    converged = []
    iterations = []
    warm_start = None

    for output_index, frame_index in enumerate(frame_indices.tolist()):
        frame_directions = (
            None if directions is None else directions[frame_index]
        )
        target = manisoft_backbone_to_pcs_target(
            positions[frame_index],
            frame_directions,
            frame=args.coordinate_frame,
            total_length=args.total_length,
            dtype=dtype,
            device=device,
        )
        fit = fit_pcs_to_positions(
            model,
            target.target_positions,
            initial_strain=warm_start,
            base_transform=target.base_transform,
            sample_s=target.sample_s,
            adam_steps=args.adam_steps,
            lbfgs_steps=args.lbfgs_steps,
            learning_rate=args.learning_rate,
            smooth_weight=args.smooth_weight,
            regularization_weight=args.regularization_weight,
            extension_weight=args.extension_weight,
            curvature_limit=args.curvature_limit,
            twist_limit=args.twist_limit,
            extension_limit=args.extension_limit,
        )
        warm_start = fit.fitted_strain
        reconstruction = fit.reconstructed_positions
        if args.coordinate_frame == "base":
            reconstruction = _local_positions_to_world(
                reconstruction,
                target.world_from_base,
            )
        target_world = torch.as_tensor(
            positions[frame_index],
            dtype=dtype,
            device=device,
        )

        fitted_strains.append(fit.fitted_strain.cpu().numpy())
        reconstructed_world.append(reconstruction.cpu().numpy())
        targets_world.append(target_world.cpu().numpy())
        base_transforms_world.append(target.world_from_base.cpu().numpy())
        total_losses.append(fit.total_loss)
        rmses.append(fit.position_rmse)
        mean_errors.append(fit.mean_node_error)
        tip_errors.append(fit.tip_error)
        converged.append(fit.converged)
        iterations.append(fit.num_iterations)
        print(
            f"frame={frame_index} "
            f"rmse={fit.position_rmse * 1000:.3f} mm "
            f"mean={fit.mean_node_error * 1000:.3f} mm "
            f"tip={fit.tip_error * 1000:.3f} mm "
            f"converged={fit.converged} "
            f"iterations={fit.num_iterations}"
        )

        if output_index == 0:
            plot_path = (
                args.output_dir / f"frame_{frame_index:03d}_pcs_fit.png"
            )
            _plot_comparison(
                targets_world[-1],
                reconstructed_world[-1],
                plot_path,
                frame_index,
                args.num_sections,
                fit.position_rmse,
                fit.tip_error,
            )

    result_path = args.output_dir / "pcs_fit.npz"
    np.savez_compressed(
        result_path,
        fitted_strain=np.stack(fitted_strains),
        reconstructed_positions=np.stack(reconstructed_world),
        target_positions=np.stack(targets_world),
        base_transforms_world=np.stack(base_transforms_world),
        total_loss=np.asarray(total_losses),
        rmse=np.asarray(rmses),
        mean_node_error=np.asarray(mean_errors),
        tip_error=np.asarray(tip_errors),
        converged=np.asarray(converged, dtype=np.bool_),
        num_iterations=np.asarray(iterations, dtype=np.int64),
        frame_indices=frame_indices,
        coordinate_frame=np.asarray(args.coordinate_frame),
    )
    print(
        f"summary frames={len(frame_indices)} "
        f"rmse_mean={np.mean(rmses) * 1000:.3f} mm "
        f"rmse_max={np.max(rmses) * 1000:.3f} mm "
        f"tip_mean={np.mean(tip_errors) * 1000:.3f} mm"
    )
    print(f"saved={result_path}")
    return result_path


def main() -> None:
    run(_parse_args())


if __name__ == "__main__":
    main()
