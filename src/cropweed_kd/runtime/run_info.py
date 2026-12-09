"""Facts about the machine and code a run executed on, saved with every result."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES = (
    "cropweed-kd",
    "torch",
    "torchvision",
    "numpy",
    "pillow",
    "huggingface_hub",
    "phenobench",
    "torchmetrics",
    "detectron2",
    "ultralytics",
)


def _run(cmd: list[str], cwd: str | os.PathLike | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_info(repo: str | os.PathLike | None = None) -> dict[str, Any]:
    repo = Path(repo) if repo else Path(__file__).resolve().parents[3]
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo)
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def cpu_count() -> int | None:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count()


def memory_gb() -> float | None:
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 2**20, 1)
    except OSError:
        pass
    return None


def nvidia_smi() -> dict[str, str] | None:
    line = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if not line:
        return None
    name, driver, mem = (x.strip() for x in line.splitlines()[0].split(","))
    return {"name": name, "driver": driver, "memory": mem}


def torch_info() -> dict[str, Any] | None:
    try:
        import torch
    except ImportError:
        return None
    info: dict[str, Any] = {
        "version": torch.__version__,
        "cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            device=props.name,
            capability=".".join(map(str, torch.cuda.get_device_capability(0))),
            memory_gb=round(props.total_memory / 2**30, 1),
            cudnn=torch.backends.cudnn.version(),
            arch_list=torch.cuda.get_arch_list(),
        )
    return info


def collect(work_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    work = Path(work_dir) if work_dir else Path.cwd()
    usage = shutil.disk_usage(work if work.exists() else Path.cwd())
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": cpu_count(),
        "memory_gb": memory_gb(),
        "disk_free_gb": round(usage.free / 2**30, 1),
        "nvidia_smi": nvidia_smi(),
        "torch": torch_info(),
        "packages": package_versions(),
        "git": git_info(),
    }
