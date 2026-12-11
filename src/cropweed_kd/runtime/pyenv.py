"""Helpers for the Python environment the package runs in."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_NAME = "cropweed-kd"


class InstallError(RuntimeError):
    """pip (or uv) could not install the requested packages."""


def pip_install(args: list[str]) -> None:
    """Install into the running interpreter's environment, with uv when it is available."""
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, *args]
    else:
        cmd = [sys.executable, "-m", "pip", "install", *args]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode:
        raise InstallError(
            f"{' '.join(cmd)} failed ({result.returncode}):\n{result.stdout[-2000:]}{result.stderr[-2000:]}"
        )


def find_repo_root(start: Path | None = None) -> Path | None:
    """The source checkout this package was installed from (editable install), if any."""
    here = (start or Path(__file__)).resolve()
    for folder in [here, *here.parents]:
        pyproject = folder / "pyproject.toml"
        if pyproject.is_file() and f'name = "{PROJECT_NAME}"' in pyproject.read_text(encoding="utf-8"):
            return folder
    return None
