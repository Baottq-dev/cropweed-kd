"""Prediction archives in the layout of a PhenoBench Codabench submission.

A panoptic submission is a zip holding the folders ``semantics/`` and ``plant_instances/``, one
16-bit PNG per test image in each, named like the image. ``write_zip`` packs a prediction
folder that way (the same layout ``phenobench-eval`` reads) with fixed timestamps, so the same
PNGs always give the same bytes. ``validate`` runs the official checker
``phenobench.tools.validator`` on the archive.

The same archive format keeps the val predictions of a run, which later analyses read without
running the model again.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

from cropweed_kd.data import schema
from cropweed_kd.runtime.wheels import sha256_file

PANOPTIC_FOLDERS = (schema.SEMANTICS, schema.PLANT_INSTANCES)
_EPOCH = (1980, 1, 1, 0, 0, 0)  # earliest zip timestamp: entries do not depend on file times
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


class SubmissionError(RuntimeError):
    """The prediction folder does not match the images it should cover."""


def _entry(name: str, is_dir: bool = False) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, date_time=_EPOCH)
    info.compress_type = zipfile.ZIP_STORED  # PNGs are already compressed
    info.external_attr = ((0o40755 << 16) | 0x10) if is_dir else (0o644 << 16)
    return info


def write_zip(
    pred_dir: Path, zip_path: Path, names: list[str], folders: tuple[str, ...] = PANOPTIC_FOLDERS
) -> dict[str, Any]:
    """Pack ``<pred_dir>/<folder>/<name>`` for every folder and name into ``zip_path``.

    ``names`` are the images the archive must cover, e.g. the files of ``<split>/images``. Each
    folder must hold exactly those PNGs, no more and no fewer.
    """
    names = sorted(names)
    for folder in folders:
        found = sorted(p.name for p in (pred_dir / folder).glob("*.png"))
        if found != names:
            missing = sorted(set(names) - set(found))[:5]
            extra = sorted(set(found) - set(names))[:5]
            raise SubmissionError(
                f"{pred_dir / folder}: {len(found)} PNGs for {len(names)} images; "
                f"missing {missing}, unexpected {extra}"
            )
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as archive:
        for folder in folders:
            archive.writestr(_entry(f"{folder}/", is_dir=True), b"")
            for name in names:
                archive.writestr(_entry(f"{folder}/{name}"), (pred_dir / folder / name).read_bytes())
    tmp.replace(zip_path)
    return {
        "file": zip_path.name,
        "folders": list(folders),
        "images": len(names),
        "bytes": zip_path.stat().st_size,
        "sha256": sha256_file(zip_path),
    }


def validate(zip_path: Path, phenobench_root: Path, task: str = "panoptic") -> dict[str, Any]:
    """Run the official submission checker on ``zip_path`` against ``<root>/test/images``."""
    cmd = [sys.executable, "-m", "phenobench.tools.validator", "--task", task]
    cmd += ["--zipfile", str(zip_path), "--phenobench_dir", str(phenobench_root)]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}  # the checker prints check marks
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    output = _ANSI.sub("", proc.stdout + proc.stderr).strip()
    return {
        "ok": proc.returncode == 0,
        "checker": "phenobench.tools.validator",
        "task": task,
        "output": output[-2000:],
    }
