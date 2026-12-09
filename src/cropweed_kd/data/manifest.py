"""Content-hash manifests for converted datasets.

A manifest row identifies one file of the canonical layout by its pixel content, not by
the bytes of the PNG. PNG bytes depend on the zlib build and compression settings, so the
same conversion run on the laptop and on molab can produce different files with identical
pixels. Hashing ``dtype | shape | raw pixels`` makes the manifest portable across machines.
"""

from __future__ import annotations

import csv
import hashlib
import os
from collections.abc import Iterable
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np

from cropweed_kd.utils.io import read_png


@dataclass(frozen=True, order=True)
class ManifestRow:
    split: str
    folder: str
    name: str
    dtype: str
    height: int
    width: int
    channels: int
    sha256: str


def array_digest(array: np.ndarray) -> str:
    """sha256 over dtype, shape and the raw C-ordered pixel bytes."""
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(f"{array.dtype.str}|{array.shape}|".encode())
    h.update(array.tobytes())
    return h.hexdigest()


def row_for_array(split: str, folder: str, name: str, array: np.ndarray) -> ManifestRow:
    channels = 1 if array.ndim == 2 else int(array.shape[2])
    return ManifestRow(
        split=split,
        folder=folder,
        name=name,
        dtype=array.dtype.name,
        height=int(array.shape[0]),
        width=int(array.shape[1]),
        channels=channels,
        sha256=array_digest(array),
    )


def row_for_file(root: str | os.PathLike, split: str, folder: str, name: str) -> ManifestRow:
    return row_for_array(split, folder, name, read_png(Path(root) / split / folder / name))


_HEADER = [f.name for f in fields(ManifestRow)]


def write_manifest(rows: Iterable[ManifestRow], path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(_HEADER)
        for row in sorted(rows):
            writer.writerow(astuple(row))
    os.replace(tmp, path)


def read_manifest(path: str | os.PathLike) -> list[ManifestRow]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != _HEADER:
            raise ValueError(f"{path}: unexpected header {reader.fieldnames}, expected {_HEADER}")
        return [
            ManifestRow(
                split=r["split"],
                folder=r["folder"],
                name=r["name"],
                dtype=r["dtype"],
                height=int(r["height"]),
                width=int(r["width"]),
                channels=int(r["channels"]),
                sha256=r["sha256"],
            )
            for r in reader
        ]


@dataclass
class ManifestDiff:
    missing: list[tuple[str, str, str]]  # in the expected manifest, not produced
    unexpected: list[tuple[str, str, str]]  # produced, not in the expected manifest
    changed: list[tuple[str, str, str]]  # same file, different content

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.changed)

    def summary(self, limit: int = 5) -> str:
        parts = []
        for label, items in (
            ("missing", self.missing),
            ("unexpected", self.unexpected),
            ("changed", self.changed),
        ):
            if items:
                shown = ", ".join("/".join(k) for k in items[:limit])
                more = f" (+{len(items) - limit} more)" if len(items) > limit else ""
                parts.append(f"{len(items)} {label}: {shown}{more}")
        return "; ".join(parts) if parts else "manifest matches"


def compare(expected: Iterable[ManifestRow], actual: Iterable[ManifestRow]) -> ManifestDiff:
    exp = {(r.split, r.folder, r.name): r for r in expected}
    act = {(r.split, r.folder, r.name): r for r in actual}
    return ManifestDiff(
        missing=sorted(exp.keys() - act.keys()),
        unexpected=sorted(act.keys() - exp.keys()),
        changed=sorted(k for k in exp.keys() & act.keys() if exp[k] != act[k]),
    )
