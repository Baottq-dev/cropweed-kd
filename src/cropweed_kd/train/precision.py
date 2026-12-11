"""Precision settings (ADR-0008): training follows the recipe, evaluation is true fp32."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


class PrecisionError(RuntimeError):
    """Evaluation was asked to run under autocast."""


def precision_flags() -> dict[str, Any]:
    """The settings that decide how float32 matmuls and convolutions are computed."""
    return {
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "autocast_cuda": torch.is_autocast_enabled("cuda"),
        "autocast_cpu": torch.is_autocast_enabled("cpu"),
    }


@contextmanager
def strict_fp32() -> Iterator[dict[str, Any]]:
    """Run the block in true fp32: no autocast, no TF32. Restores the previous settings."""
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise PrecisionError("evaluation must not run under autocast (ADR-0008)")
    before = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield precision_flags()
    finally:
        torch.set_float32_matmul_precision(before[0])
        torch.backends.cuda.matmul.allow_tf32 = before[1]
        torch.backends.cudnn.allow_tf32 = before[2]
