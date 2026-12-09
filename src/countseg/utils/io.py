"""PNG reading and writing with explicit bit depth."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image

# Pillow picks these modes from the dtype; passing ``mode=`` explicitly is rejected by Pillow 13.
_PIL_MODE = {np.dtype(np.uint8): "L", np.dtype(np.uint16): "I;16"}


def read_png(path: str | os.PathLike) -> np.ndarray:
    """Read a PNG as a numpy array, keeping its bit depth."""
    with Image.open(path) as img:
        return np.array(img)


def write_png(path: str | os.PathLike, array: np.ndarray) -> None:
    """Write a single-channel uint8 or uint16 array as a PNG with the matching bit depth.

    The file is written to a temporary name and renamed, so an interrupted run never
    leaves a truncated PNG under the final name.
    """
    array = np.ascontiguousarray(array)
    if array.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {array.shape}")
    mode = _PIL_MODE.get(array.dtype)
    if mode is None:
        raise ValueError(f"unsupported dtype {array.dtype}; use uint8 or uint16")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    img = Image.fromarray(array)
    if img.mode != mode:
        raise RuntimeError(f"Pillow produced mode {img.mode} for {array.dtype}, expected {mode}")
    img.save(tmp, format="PNG")
    os.replace(tmp, path)
