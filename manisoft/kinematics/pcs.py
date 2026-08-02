"""Differentiable Piecewise Constant Strain backbone kinematics."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class PCSConfig:
    """Configuration of a Piecewise Constant Strain backbone.

    Section lengths and ``total_length`` are reference-configuration lengths.
    """

    num_sections: int = 4
    total_length: float = 1.0
    section_lengths: tuple[float, ...] | None = None
    include_extension: bool = True
    num_points: int = 21

    def __post_init__(self) -> None:
        if (
            not isinstance(self.num_sections, int)
            or isinstance(self.num_sections, bool)
            or self.num_sections <= 0
        ):
            raise ValueError("num_sections must be a positive integer")
        if (
            not isinstance(self.total_length, (int, float))
            or isinstance(self.total_length, bool)
            or not math.isfinite(self.total_length)
            or self.total_length <= 0
        ):
            raise ValueError("total_length must be finite and positive")
        if (
            not isinstance(self.num_points, int)
            or isinstance(self.num_points, bool)
            or self.num_points <= 0
        ):
            raise ValueError("num_points must be a positive integer")
        if not isinstance(self.include_extension, bool):
            raise ValueError("include_extension must be a bool")

        if self.section_lengths is None:
            section_length = self.total_length / self.num_sections
            lengths = (section_length,) * self.num_sections
        else:
            lengths = tuple(float(length) for length in self.section_lengths)
            if len(lengths) != self.num_sections:
                raise ValueError(
                    "section_lengths must contain exactly num_sections values"
                )
            if any(
                not math.isfinite(length) or length <= 0 for length in lengths
            ):
                raise ValueError(
                    "every section length must be finite and positive"
                )
            if not math.isclose(
                sum(lengths),
                self.total_length,
                rel_tol=1e-6,
                abs_tol=1e-9,
            ):
                raise ValueError(
                    "section_lengths must sum to total_length within tolerance"
                )

        object.__setattr__(self, "section_lengths", lengths)

    @property
    def strain_dimension(self) -> int:
        """Number of strain variables per PCS section."""

        return 4 if self.include_extension else 3


@dataclass(frozen=True)
class PCSResult:
    """Backbone samples reconstructed by the PCS model."""

    positions: Tensor
    rotations: Tensor
    transforms: Tensor
    sample_s: Tensor


def _skew(vector: Tensor) -> Tensor:
    """Return the skew-symmetric matrix of vectors shaped ``[..., 3]``."""

    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            zero,
            -z,
            y,
            z,
            zero,
            -x,
            -y,
            x,
            zero,
        ),
        dim=-1,
    ).reshape(vector.shape[:-1] + (3, 3))


def _strain_hat(strain: Tensor, include_extension: bool) -> Tensor:
    """Convert simplified PCS strain into matrices in se(3)."""

    omega = strain[..., :3]
    if include_extension:
        axial = 1.0 + strain[..., 3]
    else:
        axial = torch.ones_like(strain[..., 0])

    translation_strain = torch.stack(
        (
            torch.zeros_like(axial),
            torch.zeros_like(axial),
            axial,
        ),
        dim=-1,
    )
    result = torch.zeros(
        strain.shape[:-1] + (4, 4),
        dtype=strain.dtype,
        device=strain.device,
    )
    result[..., :3, :3] = _skew(omega)
    result[..., :3, 3] = translation_strain
    return result


class PiecewiseConstantStrain(nn.Module):
    """Reconstruct a soft-robot backbone using SE(3) exponential integration.

    The strain convention is ``[kappa_x, kappa_y, tau, epsilon]`` when
    extension is enabled and ``[kappa_x, kappa_y, tau]`` otherwise. Strain is
    expressed in the local/body frame, whose local z axis follows the backbone.
    """

    def __init__(self, config: PCSConfig | None = None) -> None:
        super().__init__()
        self.config = PCSConfig() if config is None else config

    def forward(
        self,
        strain: Tensor,
        sample_s: Tensor | None = None,
        num_points: int | None = None,
        base_transform: Tensor | None = None,
    ) -> PCSResult:
        """Integrate section strains and sample backbone poses.

        Args:
            strain: Tensor shaped ``[..., M, D]``.
            sample_s: Optional one-dimensional reference arc-length samples.
            num_points: Uniform sample count used only when ``sample_s`` is
                None.
            base_transform: Optional transform(s) shaped ``[..., 4, 4]``.

        Returns:
            Positions, rotations, transforms, and the reference samples.
        """

        if not isinstance(strain, Tensor):
            raise TypeError("strain must be a torch.Tensor")
        if not strain.is_floating_point():
            raise TypeError("strain must have a floating-point dtype")
        expected_shape = (
            self.config.num_sections,
            self.config.strain_dimension,
        )
        if strain.ndim < 2 or strain.shape[-2:] != expected_shape:
            raise ValueError(
                "strain must have shape [..., "
                f"{expected_shape[0]}, {expected_shape[1]}], got "
                f"{tuple(strain.shape)}"
            )
        if not torch.isfinite(strain).all():
            raise ValueError("strain must contain only finite values")

        samples = self._prepare_samples(strain, sample_s, num_points)
        transform, strain = self._prepare_base_transform(
            strain, base_transform
        )

        section_lengths = strain.new_tensor(self.config.section_lengths)
        section_ends = torch.cumsum(section_lengths, dim=0)
        section_starts = torch.cat(
            (section_ends.new_zeros(1), section_ends[:-1])
        )

        strain_hat = _strain_hat(strain, self.config.include_extension)
        section_steps = torch.matrix_exp(
            strain_hat * section_lengths[..., None, None]
        )

        prefix_transforms = []
        running_transform = transform
        for section_index in range(self.config.num_sections):
            prefix_transforms.append(running_transform)
            running_transform = (
                running_transform @ section_steps[..., section_index, :, :]
            )
        section_start_transforms = torch.stack(prefix_transforms, dim=-3)

        if self.config.num_sections == 1:
            section_indices = torch.zeros_like(samples, dtype=torch.long)
        else:
            section_indices = torch.bucketize(
                samples.contiguous(),
                section_ends[:-1].contiguous(),
                right=False,
            )
        local_s = samples - section_starts.index_select(0, section_indices)

        sample_start_transforms = section_start_transforms.index_select(
            -3, section_indices
        )
        sample_strain_hat = strain_hat.index_select(-3, section_indices)
        partial_steps = torch.matrix_exp(
            sample_strain_hat * local_s[..., None, None]
        )
        transforms = sample_start_transforms @ partial_steps

        return PCSResult(
            positions=transforms[..., :3, 3],
            rotations=transforms[..., :3, :3],
            transforms=transforms,
            sample_s=samples,
        )

    def _prepare_samples(
        self,
        strain: Tensor,
        sample_s: Tensor | None,
        num_points: int | None,
    ) -> Tensor:
        if sample_s is not None:
            if num_points is not None:
                raise ValueError(
                    "num_points cannot be provided together with sample_s"
                )
            if isinstance(sample_s, Tensor):
                samples = sample_s.to(device=strain.device, dtype=strain.dtype)
            else:
                samples = torch.as_tensor(
                    sample_s,
                    dtype=strain.dtype,
                    device=strain.device,
                )
            if samples.ndim != 1 or samples.numel() == 0:
                raise ValueError("sample_s must be a non-empty 1D tensor")
        else:
            point_count = (
                self.config.num_points if num_points is None else num_points
            )
            if (
                not isinstance(point_count, int)
                or isinstance(point_count, bool)
                or point_count <= 0
            ):
                raise ValueError("num_points must be a positive integer")
            samples = torch.linspace(
                0.0,
                self.config.total_length,
                point_count,
                dtype=strain.dtype,
                device=strain.device,
            )

        if not torch.isfinite(samples).all():
            raise ValueError("sample_s must contain only finite values")
        tolerance = max(1e-7 * self.config.total_length, 1e-9)
        if bool((samples < -tolerance).any()) or bool(
            (samples > self.config.total_length + tolerance).any()
        ):
            raise ValueError("sample_s must lie in [0, total_length]")
        if samples.numel() > 1 and bool((samples[1:] < samples[:-1]).any()):
            raise ValueError("sample_s must be sorted in nondecreasing order")
        return samples.clamp(0.0, self.config.total_length)

    @staticmethod
    def _prepare_base_transform(
        strain: Tensor,
        base_transform: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        strain_batch_shape = strain.shape[:-2]
        if base_transform is None:
            transform = torch.eye(
                4,
                dtype=strain.dtype,
                device=strain.device,
            )
            base_batch_shape = torch.Size()
        else:
            if isinstance(base_transform, Tensor):
                transform = base_transform.to(
                    dtype=strain.dtype,
                    device=strain.device,
                )
            else:
                transform = torch.as_tensor(
                    base_transform,
                    dtype=strain.dtype,
                    device=strain.device,
                )
            if transform.ndim < 2 or transform.shape[-2:] != (4, 4):
                raise ValueError("base_transform must have shape [..., 4, 4]")
            if not torch.isfinite(transform).all():
                raise ValueError(
                    "base_transform must contain only finite values"
                )
            base_batch_shape = transform.shape[:-2]

        try:
            batch_shape = torch.broadcast_shapes(
                strain_batch_shape, base_batch_shape
            )
        except RuntimeError as error:
            raise ValueError(
                "strain and base_transform batch dimensions are not "
                "broadcastable"
            ) from error

        strain = strain.expand(batch_shape + strain.shape[-2:])
        transform = transform.expand(batch_shape + (4, 4))
        return transform, strain
