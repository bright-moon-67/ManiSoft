"""Coordinate adapters between ManiSoft rod states and PCS backbones."""

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor


@dataclass(frozen=True)
class ManiSoftBackboneTarget:
    """A ManiSoft backbone expressed in the requested PCS fitting frame.

    ``base_transform`` is the transform to pass to the PCS model in the chosen
    frame. ``world_from_base`` always stores the physical base pose in the
    ManiSoft world frame.
    """

    target_positions: Tensor
    base_transform: Tensor
    world_from_base: Tensor
    sample_s: Tensor
    frame: Literal["world", "base"]
    used_directors: bool


def _floating_tensor(
    value: Any,
    *,
    dtype: torch.dtype | None,
    device: torch.device | str | None,
) -> Tensor:
    if isinstance(value, Tensor):
        tensor = value.to(dtype=dtype, device=device)
    else:
        tensor = torch.as_tensor(value, dtype=dtype, device=device)
    if not tensor.is_floating_point():
        tensor = tensor.to(dtype=torch.get_default_dtype())
    return tensor


def manisoft_backbone_to_pcs_target(
    element_positions: Any,
    element_directors: Any | None = None,
    *,
    frame: Literal["world", "base"] = "base",
    total_length: float = 1.0,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> ManiSoftBackboneTarget:
    """Convert exported ManiSoft backbone arrays into a PCS target.

    ManiSoft exports positions as ``[..., K, 3]`` and PyElastica directors as
    ``[..., M, 3, 3]``. Each director matrix stores ``d1, d2, d3`` as rows, so
    its transpose is the local-to-world rotation required by the PCS model.

    If directors are unavailable, the base orientation is assumed to be the
    identity while the measured first node is still used as base position.
    """

    if frame not in ("world", "base"):
        raise ValueError("frame must be either 'world' or 'base'")
    if (
        not isinstance(total_length, (int, float))
        or isinstance(total_length, bool)
        or not math.isfinite(total_length)
        or total_length <= 0
    ):
        raise ValueError("total_length must be finite and positive")

    positions = _floating_tensor(
        element_positions,
        dtype=dtype,
        device=device,
    )
    if positions.ndim < 2 or positions.shape[-1] != 3:
        raise ValueError("element_positions must have shape [..., K, 3]")
    if positions.shape[-2] < 1:
        raise ValueError("element_positions must contain at least one node")
    if not torch.isfinite(positions).all():
        raise ValueError("element_positions must contain only finite values")

    batch_shape = positions.shape[:-2]
    base_position = positions[..., 0, :]
    used_directors = element_directors is not None
    if used_directors:
        directors = _floating_tensor(
            element_directors,
            dtype=positions.dtype,
            device=positions.device,
        )
        if directors.ndim < 3 or directors.shape[-2:] != (3, 3):
            raise ValueError(
                "element_directors must have shape [..., M, 3, 3]"
            )
        if directors.shape[-3] < 1:
            raise ValueError(
                "element_directors must contain at least one element"
            )
        if directors.shape[-3] != positions.shape[-2] - 1:
            raise ValueError(
                "an open rod must have exactly one fewer director than nodes"
            )
        if directors.shape[:-3] != batch_shape:
            raise ValueError(
                "positions and directors must have identical batch dimensions"
            )
        if not torch.isfinite(directors).all():
            raise ValueError(
                "element_directors must contain only finite values"
            )
        world_rotation_from_base = directors[..., 0, :, :].transpose(-1, -2)
    else:
        world_rotation_from_base = torch.eye(
            3,
            dtype=positions.dtype,
            device=positions.device,
        ).expand(batch_shape + (3, 3))

    world_from_base = torch.eye(
        4,
        dtype=positions.dtype,
        device=positions.device,
    ).expand(batch_shape + (4, 4)).clone()
    world_from_base[..., :3, :3] = world_rotation_from_base
    world_from_base[..., :3, 3] = base_position

    if frame == "world":
        target_positions = positions
        base_transform = world_from_base
    else:
        centered_positions = positions - base_position.unsqueeze(-2)
        target_positions = centered_positions @ world_rotation_from_base
        base_transform = torch.eye(
            4,
            dtype=positions.dtype,
            device=positions.device,
        ).expand(batch_shape + (4, 4))

    sample_s = torch.linspace(
        0.0,
        float(total_length),
        positions.shape[-2],
        dtype=positions.dtype,
        device=positions.device,
    )
    return ManiSoftBackboneTarget(
        target_positions=target_positions,
        base_transform=base_transform,
        world_from_base=world_from_base,
        sample_s=sample_s,
        frame=frame,
        used_directors=used_directors,
    )


def softrobot_state_to_pcs_target(
    softrobot_state: Any,
    *,
    frame: Literal["world", "base"] = "base",
    total_length: float = 1.0,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> ManiSoftBackboneTarget:
    """Convert a ``SoftRobotState``-compatible object into a PCS target."""

    if not hasattr(softrobot_state, "element_positions"):
        raise TypeError("softrobot_state must provide element_positions")
    return manisoft_backbone_to_pcs_target(
        softrobot_state.element_positions,
        getattr(softrobot_state, "element_directors", None),
        frame=frame,
        total_length=total_length,
        dtype=dtype,
        device=device,
    )
