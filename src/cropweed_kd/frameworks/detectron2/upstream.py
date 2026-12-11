"""The Mask2Former source: the submodule ``third_party/Mask2Former`` at the pinned commit.

Mask2Former is not an installable package: its authors run ``train_net.py`` from the repository
root. The adapter does the same thing in-process: it puts the checkout on ``sys.path`` and loads
``train_net.py`` as a module, so the model, the dataset mapper, the optimizer (AdamW with the
backbone multiplier and full-model gradient clipping) and the LR schedule are the authors' code.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from cropweed_kd.runtime.pyenv import find_repo_root
from cropweed_kd.runtime.wheels import MASK2FORMER

SUBMODULE = Path("third_party") / "Mask2Former"
R50_PANOPTIC_CONFIG = Path("configs/coco/panoptic-segmentation/maskformer2_R50_bs16_50ep.yaml")


class SourceError(RuntimeError):
    """The Mask2Former checkout is missing or not at the pinned commit."""


def _git(args: list[str], cwd: Path) -> str:
    done = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise SourceError(f"git {' '.join(args)} failed in {cwd}: {done.stderr.strip()}")
    return done.stdout.strip()


def pinned_in_repo(root: Path) -> str:
    """The commit the repository records for the submodule (its gitlink in the index)."""
    out = _git(["ls-files", "--stage", "--", SUBMODULE.as_posix()], root)
    if not out.startswith("160000 "):
        raise SourceError(f"{SUBMODULE.as_posix()} is not a submodule of {root}")
    return out.split()[1]


def mask2former_dir(root: Path | None = None, init: bool = True) -> Path:
    """Path of the checkout, initialised from the submodule if needed and checked against the pin."""
    root = root or find_repo_root()
    if root is None:
        raise SourceError("the Mask2Former submodule lives in the source checkout: pip install -e <repo>")
    path = root / SUBMODULE
    if init and not (path / "train_net.py").exists():
        _git(["submodule", "update", "--init", "--depth", "1", "--", SUBMODULE.as_posix()], root)
    if not (path / "train_net.py").exists():
        raise SourceError(f"{path} is empty: git submodule update --init {SUBMODULE.as_posix()}")
    head = _git(["rev-parse", "HEAD"], path)
    if head != MASK2FORMER.commit:
        raise SourceError(f"{path} is at {head}, expected {MASK2FORMER.commit}")
    if _git(["status", "--porcelain", "--untracked-files=no"], path):
        raise SourceError(f"{path} has local changes; the authors' code must run unmodified")
    return path


def load_train_net(path: Path | None = None) -> ModuleType:
    """Import ``mask2former`` and the authors' ``train_net.py`` from the checkout."""
    path = path or mask2former_dir()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    name = "mask2former_train_net"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path / "train_net.py")
    if spec is None or spec.loader is None:
        raise SourceError(f"cannot load {path / 'train_net.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
