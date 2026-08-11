"""Load AC-MPC Koopman checkpoints without depending on that repository."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from .history_model import HistoryDeepKoopman


def load_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[HistoryDeepKoopman, dict[str, Any]]:
    """Load a ``fullA_history_context_v1`` checkpoint."""

    payload = torch.load(path, map_location=map_location, weights_only=False)
    architecture = dict(payload["architecture"])
    architecture_name = architecture.pop("architecture", None)
    if architecture_name != "fullA_history_context_v1":
        raise ValueError(
            "Expected fullA_history_context_v1 checkpoint, got "
            f"{architecture_name!r}"
        )
    model = HistoryDeepKoopman(**architecture)
    model.load_state_dict(payload["model"])
    return model, payload


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
