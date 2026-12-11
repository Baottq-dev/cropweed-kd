"""Build, store, install and check the compiled third-party extensions.

Two extensions must be compiled against the exact torch build in use:

- ``detectron2`` (its ``detectron2._C`` holds rotated NMS / IoU / ROIAlign, deformable
  convolution and the fast COCO evaluator);
- ``MultiScaleDeformableAttention``, the deformable-attention op of Mask2Former. OneFormer and
  MaskDINO ship byte-identical copies of its compiled sources, so one wheel serves all three.
  ``build`` verifies this on the pinned commits before relying on it.

Compiling takes a long time, so it is done once per (torch, CUDA, GPU architecture). The wheels
and a ``build_info.json`` are stored, and later sessions only install them and re-run the
checks::

    cropweed-kd wheels build --out wheels/          # fetch pinned sources, build, check
    cropweed-kd wheels push wheels/ --repo USER/cropweed-kd-data
    cropweed-kd wheels pull --repo USER/cropweed-kd-data --out wheels/
    cropweed-kd wheels install wheels/              # verify sha256, install, check
    cropweed-kd wheels check                        # checks only, on what is installed

Sources are built as published. One exception was decided in advance. If the original
MSDeformAttn CUDA file fails to compile, and every error sits on one of its two
``AT_DISPATCH_FLOATING_TYPES(value.type(), ...)`` lines, those two lines become
``value.scalar_type()`` and the build is repeated. The change keeps the behaviour and uses the
current PyTorch API. Any other compile error stops the build. Applied patches are recorded in
``build_info.json``.

Requirements: Linux, a CUDA GPU, the CUDA toolkit matching ``torch.version.cuda`` (for torch
cu130: ``pip install cropweed-kd[build,cuda13]``) and g++ <= 15.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from cropweed_kd.runtime.pyenv import InstallError, pip_install

BUILD_INFO = "build_info.json"
MAX_GXX_MAJOR = 15


@dataclass(frozen=True)
class Source:
    """A third-party repository pinned to one commit."""

    name: str
    url: str
    commit: str


DETECTRON2 = Source(
    "detectron2",
    "https://github.com/facebookresearch/detectron2.git",
    "120de07ce38535a4ad7de8b0d88112a6d4f693c5",
)
MASK2FORMER = Source(
    "Mask2Former",
    "https://github.com/facebookresearch/Mask2Former.git",
    "9b0651c6c1d5b3af2e6da0589b719c514ec0d69a",
)
ONEFORMER = Source(
    "OneFormer", "https://github.com/SHI-Labs/OneFormer.git", "4962ef6a96ffb76a76771bfa3e8b3587f209752b"
)
MASKDINO = Source(
    "MaskDINO", "https://github.com/IDEA-Research/MaskDINO.git", "3831d8514a3728535ace8d4ecc7d28044c42dd14"
)
SOURCES = (DETECTRON2, MASK2FORMER, ONEFORMER, MASKDINO)

# Where each repository keeps its copy of the MSDeformAttn op.
MSDA_OPS_DIR = {
    "Mask2Former": "mask2former/modeling/pixel_decoder/ops",
    "OneFormer": "oneformer/modeling/pixel_decoder/ops",
    "MaskDINO": "maskdino/modeling/pixel_decoder/ops",
}
MSDA_CUDA_FILE = "src/cuda/ms_deform_attn_cuda.cu"
DISPATCH_OLD = "AT_DISPATCH_FLOATING_TYPES(value.type(),"
DISPATCH_NEW = "AT_DISPATCH_FLOATING_TYPES(value.scalar_type(),"
DISPATCH_LINES = (69, 139)  # 1-based lines of the two calls in the pinned Mask2Former commit
# What ops/test.py of the pinned Mask2Former commit checks, in order.
UPSTREAM_CHECKS = (
    "check_forward_equal_with_pytorch_double",
    "check_forward_equal_with_pytorch_float",
    *(f"check_gradient_numerical(D={d})" for d in (30, 32, 64, 71, 1025, 2048, 3096)),
)
UPSTREAM_TEST_LINES = len(UPSTREAM_CHECKS)

# Decided on 2026-12-11 (ADR-0009). On the RTX PRO 6000 Blackwell (sm_120) the gradient check at
# D=2048 fails because one backward kernel cannot be launched; the original code only prints the
# CUDA error and carries on, so the gradient stays zero. That kernel is chosen only when the
# channels per head are a multiple of 1024 above 1024. Mask2Former, OneFormer and MaskDINO use
# d_model 256 with 8 heads, 32 channels per head, which ops/test.py checks at D=32 and which the
# op checks cover in fp32. The failure is accepted and recorded, the source is not changed, and
# the checks test.py never reaches after it are run one by one with test.py's own function.
ACCEPTED_UPSTREAM_FAILURE = {
    "check": "check_gradient_numerical(D=2048)",
    "cuda_error": "error in ms_deformable_col2im_cuda: too many resources requested for launch",
    "kernel": "ms_deformable_col2im_gpu_kernel_shm_reduce_v2_multi_blocks",
    "used_when": "channels per head > 1024 and a multiple of 1024",
    "models_use": "256 / 8 heads = 32 channels per head (Mask2Former, OneFormer, MaskDINO)",
    "decided": "2026-12-11, ADR-0009",
}
# Decided on 2026-12-11 (ADR-0009). Checks of ops/test.py that cannot run on a 95 GiB GPU. gradcheck
# builds dense float64 Jacobians: at D=3096 each one for the value input is 185760 x 12384 values,
# 17.14 GiB, and the check needs about 103 GiB in all. A check listed here counts as not runnable,
# not as passed, and only when it stops with this exception and reports nothing else.
NOT_RUNNABLE_UPSTREAM_CHECKS = {
    "check_gradient_numerical(D=3096)": {
        "exception": "OutOfMemoryError",
        "reason": "gradcheck needs dense float64 Jacobians of 17.14 GiB each, about 103 GiB in all",
        "same_kernels_as": "check_gradient_numerical(D=1025), which passed",
        "decided": "2026-12-11, ADR-0009",
    },
}
# Runs one gradient check with test.py's own function (test.py stops at its first failure).
RUN_ONE_UPSTREAM_CHECK = (
    "import importlib.util; "
    "spec = importlib.util.spec_from_file_location('msda_upstream_test', 'test.py'); "
    "test = importlib.util.module_from_spec(spec); spec.loader.exec_module(test); "
    "test.check_gradient_numerical({channels}, True, True, True)"
)


class WheelError(RuntimeError):
    """A build, install or check step failed; the message says which and why."""


# ---------------------------------------------------------------- small helpers


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def wheel_tag(torch_version: str, torch_cuda: str, capability: tuple[int, int]) -> str:
    """Folder name for one build target, e.g. ``torch2.11.0-cu130-sm120``."""
    return (
        f"torch{torch_version.split('+')[0]}-cu{torch_cuda.replace('.', '')}-sm{capability[0]}{capability[1]}"
    )


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode:
        raise WheelError(
            f"{' '.join(cmd)} failed ({result.returncode}):\n{result.stdout[-2000:]}{result.stderr[-2000:]}"
        )
    return result.stdout.strip()


def _tail(path: Path, lines: int = 60) -> str:
    if not path.exists():
        return ""
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _log(message: str) -> None:
    print(f"[wheels] {message}", flush=True)


# ---------------------------------------------------------------- sources


def fetch_source(source: Source, dest: Path) -> Path:
    """Check out ``source.commit`` in ``dest`` with no local changes and no untracked files."""
    if not (dest / ".git").is_dir():
        dest.mkdir(parents=True, exist_ok=True)
        _run(["git", "init", "-q"], cwd=dest)
        _run(["git", "remote", "add", "origin", source.url], cwd=dest)
    _run(["git", "fetch", "-q", "--depth", "1", "origin", source.commit], cwd=dest)
    _run(["git", "checkout", "-q", "--force", "FETCH_HEAD"], cwd=dest)
    _run(["git", "clean", "-q", "-fdx"], cwd=dest)
    head = _run(["git", "rev-parse", "HEAD"], cwd=dest)
    if head != source.commit:
        raise WheelError(f"{source.name}: checked out {head}, expected {source.commit}")
    return dest


def compiled_sources_digest(ops_dir: Path) -> str:
    """Digest of what gets compiled: ``setup.py`` and everything under ``src/``."""
    files = [ops_dir / "setup.py", *sorted(p for p in (ops_dir / "src").rglob("*") if p.is_file())]
    digest = hashlib.sha256()
    for path in files:
        digest.update(f"{path.relative_to(ops_dir).as_posix()}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


# ---------------------------------------------------------------- the one allowed patch

_NVCC_ERROR = re.compile(r"^\s*(?P<file>[^\s(]+)\((?P<line>\d+)\): (?:catastrophic )?error", re.MULTILINE)
_GCC_ERROR = re.compile(r"^\s*(?P<file>[^\s:]+):(?P<line>\d+):(?:\d+:)? (?:fatal )?error", re.MULTILINE)


def compile_errors(log_text: str) -> list[tuple[str, int]]:
    """``(file, line)`` of every nvcc or gcc error in a build log."""
    found = [(m["file"], int(m["line"])) for m in _NVCC_ERROR.finditer(log_text)]
    found += [(m["file"], int(m["line"])) for m in _GCC_ERROR.finditer(log_text)]
    return found


def only_dispatch_errors(errors: list[tuple[str, int]]) -> bool:
    """True when the build failed only on the two ``AT_DISPATCH(value.type(), ...)`` lines."""
    return bool(errors) and all(
        Path(name).name == Path(MSDA_CUDA_FILE).name and line in DISPATCH_LINES for name, line in errors
    )


def patch_dispatch(cuda_file: Path) -> dict[str, Any]:
    """Apply the pre-approved two-line change and describe it for build_info.json."""
    text = cuda_file.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    hits = [i + 1 for i, line in enumerate(lines) if DISPATCH_OLD in line]
    if tuple(hits) != DISPATCH_LINES:
        raise WheelError(
            f"{cuda_file.name}: expected {DISPATCH_OLD!r} on lines {DISPATCH_LINES}, found {hits}"
        )
    cuda_file.write_text(text.replace(DISPATCH_OLD, DISPATCH_NEW), encoding="utf-8")
    return {"file": MSDA_CUDA_FILE, "lines": list(DISPATCH_LINES), "old": DISPATCH_OLD, "new": DISPATCH_NEW}


# ---------------------------------------------------------------- toolchain


@dataclass
class Toolchain:
    torch: str
    torch_cuda: str
    capability: tuple[int, int]
    gpu: str
    driver: str
    cuda_home: Path
    nvcc: str
    gxx: str
    arch_list: str
    jobs: int
    notes: list[str]

    @property
    def tag(self) -> str:
        return wheel_tag(self.torch, self.torch_cuda, self.capability)

    def env(self) -> dict[str, str]:
        env = os.environ.copy()
        lib_dirs = [str(d) for d in (self.cuda_home / "lib", self.cuda_home / "lib64") if d.is_dir()]
        env.update(
            CUDA_HOME=str(self.cuda_home),
            CUDA_PATH=str(self.cuda_home),
            TORCH_CUDA_ARCH_LIST=self.arch_list,
            FORCE_CUDA="1",
            MAX_JOBS=str(self.jobs),
            PATH=os.pathsep.join(
                [str(self.cuda_home / "bin"), str(Path(sys.executable).parent), env.get("PATH", "")]
            ),
            LD_LIBRARY_PATH=os.pathsep.join([*lib_dirs, env.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep),
        )
        return env


def _pip_cuda_home() -> Path:
    """Toolkit installed from PyPI (``cuda-toolkit``) lands in site-packages/nvidia/cu<major>."""
    import torch

    major = (torch.version.cuda or "").split(".")[0]
    return Path(sysconfig.get_paths()["purelib"]) / "nvidia" / f"cu{major}"


def resolve_cuda_home(explicit: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    candidates.append(_pip_cuda_home())
    if os.environ.get("CUDA_HOME"):
        candidates.append(Path(os.environ["CUDA_HOME"]))
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME:
        candidates.append(Path(CUDA_HOME))
    for path in candidates:
        if (path / "bin" / "nvcc").exists():
            return path
    raise WheelError(
        "nvcc not found. Install the CUDA toolkit that matches torch "
        "(for torch cu130: pip install 'cropweed-kd[build,cuda13]') or pass --cuda-home. "
        f"Looked in: {', '.join(map(str, candidates))}"
    )


def ensure_cudart_symlink(cuda_home: Path) -> str | None:
    """The PyPI toolkit ships only ``libcudart.so.<major>``; the linker wants ``libcudart.so``."""
    lib = cuda_home / "lib"
    if not lib.is_dir() or (lib / "libcudart.so").exists():
        return None
    versions = sorted(lib.glob("libcudart.so.*"))
    if not versions:
        return None
    (lib / "libcudart.so").symlink_to(versions[0].name)
    return f"created {lib / 'libcudart.so'} -> {versions[0].name}"


def detect_toolchain(cuda_home: str | None, arch: str | None, jobs: int | None) -> Toolchain:
    import torch

    if not torch.cuda.is_available():
        raise WheelError("torch sees no CUDA device")
    if not torch.version.cuda:
        raise WheelError(f"torch {torch.__version__} is a CPU build")
    capability = torch.cuda.get_device_capability(0)
    home = resolve_cuda_home(cuda_home)
    notes = [n for n in [ensure_cudart_symlink(home)] if n]
    nvcc_text = _run([str(home / "bin" / "nvcc"), "--version"])
    nvcc = nvcc_text.splitlines()[-1]
    release = re.search(r"release (\d+)\.(\d+)", nvcc_text)
    if not release or release.group(1) != torch.version.cuda.split(".")[0]:
        raise WheelError(f"nvcc ({nvcc}) does not match torch CUDA {torch.version.cuda}")
    gxx = _run(["g++", "-dumpfullversion", "-dumpversion"])
    if int(gxx.split(".")[0]) > MAX_GXX_MAJOR:
        raise WheelError(f"g++ {gxx} is newer than {MAX_GXX_MAJOR}, which CUDA {torch.version.cuda} supports")
    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True
    ).stdout.strip()
    arch = arch or f"{capability[0]}.{capability[1]}"
    return Toolchain(
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        capability=(capability[0], capability[1]),
        gpu=torch.cuda.get_device_name(0),
        driver=driver,
        cuda_home=home,
        nvcc=nvcc,
        gxx=gxx,
        arch_list=f"{arch}+PTX",
        jobs=jobs or os.cpu_count() or 1,
        notes=notes,
    )


# ---------------------------------------------------------------- build


def build_one(src_dir: Path, wheelhouse: Path, env: dict[str, str], log: Path) -> tuple[Path | None, float]:
    """``pip wheel`` one source tree into an empty folder; returns the wheel and seconds."""
    shutil.rmtree(wheelhouse, ignore_errors=True)
    wheelhouse.mkdir(parents=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pip", "wheel", "-v", "--no-build-isolation", "--no-deps"]
    cmd += ["--wheel-dir", str(wheelhouse), str(src_dir)]
    start = time.time()
    with log.open("w", encoding="utf-8") as fh:
        fh.write(f"$ {' '.join(cmd)}\n")
        fh.flush()
        result = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
    seconds = round(time.time() - start, 1)
    wheels = sorted(wheelhouse.glob("*.whl"))
    if result.returncode or len(wheels) != 1:
        return None, seconds
    return wheels[0], seconds


def _wheel_entry(
    wheel: Path, source: Source, subdir: str, seconds: float, patches: list[Any]
) -> dict[str, Any]:
    return {
        "file": wheel.name,
        "sha256": sha256_file(wheel),
        "bytes": wheel.stat().st_size,
        "source": source.url,
        "commit": source.commit,
        "subdir": subdir,
        "patches": patches,
        "build_seconds": seconds,
    }


def _run_checks(msda_ops: Path, report: Path) -> dict[str, Any]:
    """Op checks in a fresh interpreter, so freshly installed wheels are the ones imported."""
    cmd = [
        sys.executable,
        "-m",
        "cropweed_kd.runtime.op_checks",
        "--msda-ops",
        str(msda_ops),
        "--json",
        str(report),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if not report.exists():
        return {"ok": False, "error": (result.stderr or result.stdout)[-3000:]}
    checks: dict[str, Any] = json.loads(report.read_text(encoding="utf-8"))
    return checks


def _upstream_run(msda_ops: Path, cmd: list[str], timeout: int) -> dict[str, Any]:
    """Run test.py (or one of its checks) and keep its output.

    The CUDA code reports a failed kernel launch only with ``printf("error in ...")`` on stdout
    and carries on, so those lines are collected as ``cuda_errors``.
    """
    result = subprocess.run(cmd, cwd=msda_ops, capture_output=True, text=True, timeout=timeout)
    lines = re.findall(r"^\* (True|False) (.+)$", result.stdout, re.MULTILINE)
    exceptions = re.findall(r"^([\w.]+(?:Error|Exception)): ", result.stderr, re.MULTILINE)
    return {
        "command": " ".join(cmd[1:]) if cmd[1] == "test.py" else cmd[-1],
        "returncode": result.returncode,
        "lines": [f"* {flag} {name}" for flag, name in lines],
        "cuda_errors": sorted(
            set(re.findall(r"^error in ms_deformable_\w+: .*$", result.stdout, re.MULTILINE))
        ),
        "exception": exceptions[-1] if exceptions else None,
        "stdout_tail": result.stdout[-6000:],
        "stderr_tail": result.stderr[-3000:],
    }


def _names(run: dict[str, Any]) -> list[str]:
    """Check names of the ``* True name: details`` lines."""
    return [line.split(" ", 2)[2].split(":")[0] for line in run["lines"]]


def _out_of_memory(run: dict[str, Any], exception: str) -> bool:
    """The check stopped with a CUDA out-of-memory error before reporting anything."""
    return (
        run["returncode"] != 0
        and not run["lines"]
        and not run["cuda_errors"]
        and str(run["exception"]).endswith(exception)
        and "CUDA out of memory" in run["stderr_tail"]
    )


def _clean(run: dict[str, Any]) -> bool:
    return (
        run["returncode"] == 0
        and not run["cuda_errors"]
        and all(line.startswith("* True ") for line in run["lines"])
    )


def run_upstream_test(msda_ops: Path, timeout: int = 3600) -> dict[str, Any]:
    """Run Mask2Former's own ``ops/test.py``; passes when all its checks pass.

    The one accepted exception is ``ACCEPTED_UPSTREAM_FAILURE``: test.py passes every check
    before it, fails there with exactly that CUDA error, and every check after it, run on its
    own, either passes or is in ``NOT_RUNNABLE_UPSTREAM_CHECKS`` and runs out of GPU memory.
    """
    run = _upstream_run(msda_ops, [sys.executable, "test.py"], timeout)
    if _clean(run) and _names(run) == list(UPSTREAM_CHECKS):
        return {**run, "ok": True}
    accepted = ACCEPTED_UPSTREAM_FAILURE
    stop = UPSTREAM_CHECKS.index(accepted["check"])
    matches = (
        run["returncode"] != 0
        and _names(run) == list(UPSTREAM_CHECKS[:stop])
        and all(line.startswith("* True ") for line in run["lines"])
        and run["cuda_errors"] == [accepted["cuda_error"]]
        and str(run["exception"]).endswith("GradcheckError")
    )
    if not matches:
        return {**run, "ok": False}
    separate = []
    for check in UPSTREAM_CHECKS[stop + 1 :]:
        channels = int(check.split("D=")[1].rstrip(")"))
        one = _upstream_run(
            msda_ops, [sys.executable, "-c", RUN_ONE_UPSTREAM_CHECK.format(channels=channels)], timeout
        )
        one["ok"] = _clean(one) and _names(one) == [check]
        known = NOT_RUNNABLE_UPSTREAM_CHECKS.get(check)
        if not one["ok"] and known is not None and _out_of_memory(one, known["exception"]):
            one["not_runnable"] = known
            one["ok"] = True
        separate.append(one)
    return {
        **run,
        "ok": all(one["ok"] for one in separate),
        "accepted_failure": accepted,
        "separate_runs": separate,
        "not_runnable": [
            UPSTREAM_CHECKS[stop + 1 + i] for i, one in enumerate(separate) if "not_runnable" in one
        ],
    }


def build(
    out: Path, work: Path, cuda_home: str | None = None, arch: str | None = None, jobs: int | None = None
) -> dict[str, Any]:
    """Fetch the pinned sources, build both wheels into ``out``, install them and check them."""
    started = time.time()
    tool = detect_toolchain(cuda_home, arch, jobs)
    env = tool.env()
    logs = out / "logs"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.whl"):
        old.unlink()
    _log(f"target {tool.tag}: {tool.gpu}, torch {tool.torch}, {tool.nvcc}, g++ {tool.gxx}, {tool.jobs} jobs")

    src = {s.name: fetch_source(s, work / "src" / s.name) for s in SOURCES}
    _log("sources checked out: " + ", ".join(f"{s.name}@{s.commit[:7]}" for s in SOURCES))

    digests = {name: compiled_sources_digest(src[name] / sub) for name, sub in MSDA_OPS_DIR.items()}
    if len(set(digests.values())) != 1:
        raise WheelError(f"MSDeformAttn compiled sources differ between repositories: {digests}")

    info: dict[str, Any] = {
        "tag": tool.tag,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "torch": tool.torch,
        "torch_cuda": tool.torch_cuda,
        "gpu": tool.gpu,
        "capability": f"{tool.capability[0]}.{tool.capability[1]}",
        "driver": tool.driver,
        "cuda_home": str(tool.cuda_home),
        "nvcc": tool.nvcc,
        "gxx": tool.gxx,
        "arch_list": tool.arch_list,
        "max_jobs": tool.jobs,
        "notes": tool.notes,
        "sources": [asdict(s) for s in SOURCES],
        "msdeformattn_shared": {"compiled_sources_sha256": digests, "identical": True},
        "wheels": [],
        "ok": False,
    }

    _log("building detectron2 ...")
    wheel, seconds = build_one(
        src["detectron2"], work / "wheelhouse" / "detectron2", env, logs / "detectron2.log"
    )
    if wheel is None:
        raise WheelError(
            f"detectron2 failed to build ({seconds} s). Last lines of {logs / 'detectron2.log'}:\n"
            f"{_tail(logs / 'detectron2.log')}"
        )
    shutil.copy2(wheel, out / wheel.name)
    info["wheels"].append(_wheel_entry(out / wheel.name, DETECTRON2, ".", seconds, []))
    _log(f"detectron2 built in {seconds} s")

    msda_ops = src["Mask2Former"] / MSDA_OPS_DIR["Mask2Former"]
    msda_log = logs / "msdeformattn.log"
    patches: list[Any] = []
    _log("building MultiScaleDeformableAttention from the original source ...")
    wheel, seconds = build_one(msda_ops, work / "wheelhouse" / "msda", env, msda_log)
    if wheel is None:
        log_text = msda_log.read_text(encoding="utf-8", errors="replace")
        errors = compile_errors(log_text)
        if not only_dispatch_errors(errors):
            raise WheelError(
                f"MultiScaleDeformableAttention failed to build; errors at {errors[:10]}.\n{_tail(msda_log)}"
            )
        first = next(
            (ln.strip() for ln in log_text.splitlines() if "error" in ln and Path(MSDA_CUDA_FILE).name in ln),
            "",
        )
        patch = patch_dispatch(msda_ops / MSDA_CUDA_FILE)
        patch["reason"] = (
            f"original failed to compile only at lines {sorted({ln for _, ln in errors})}: {first}"
        )
        patches.append(patch)
        shutil.copy2(msda_log, logs / "msdeformattn.original.log")
        _log("original failed only at the two AT_DISPATCH lines; applied the approved patch, rebuilding ...")
        wheel, seconds = build_one(msda_ops, work / "wheelhouse" / "msda", env, msda_log)
        if wheel is None:
            raise WheelError(
                f"MultiScaleDeformableAttention failed after the approved patch.\n{_tail(msda_log)}"
            )
    shutil.copy2(wheel, out / wheel.name)
    info["wheels"].append(
        _wheel_entry(out / wheel.name, MASK2FORMER, MSDA_OPS_DIR["Mask2Former"], seconds, patches)
    )
    _log(f"MultiScaleDeformableAttention built in {seconds} s, patches: {len(patches)}")

    pip_install(["--no-deps", "--force-reinstall", *[str(out / w["file"]) for w in info["wheels"]]])
    _log("wheels installed; running checks ...")
    info["checks"] = _run_checks(msda_ops, work / "op_checks.json")
    _log("running Mask2Former ops/test.py ...")
    info["upstream_test"] = run_upstream_test(msda_ops)
    info["ok"] = bool(info["checks"].get("ok")) and bool(info["upstream_test"]["ok"])
    info["seconds"] = round(time.time() - started, 1)
    (out / BUILD_INFO).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    _log(f"done in {info['seconds']} s, ok={info['ok']}")
    return info


# ---------------------------------------------------------------- install / check


def read_build_info(wheel_dir: Path) -> dict[str, Any]:
    path = wheel_dir / BUILD_INFO
    if not path.exists():
        raise WheelError(f"{path} not found")
    info: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return info


def verify_wheels(wheel_dir: Path, info: dict[str, Any]) -> list[Path]:
    """Every wheel listed in build_info.json is present with the recorded sha256."""
    files = []
    for entry in info["wheels"]:
        path = wheel_dir / entry["file"]
        if not path.exists():
            raise WheelError(f"{entry['file']} is listed in {BUILD_INFO} but missing")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise WheelError(f"{entry['file']}: sha256 {actual} != recorded {entry['sha256']}")
        files.append(path)
    return files


def check_compatible(
    info: dict[str, Any], torch_version: str, torch_cuda: str, capability: tuple[int, int]
) -> list[str]:
    """Raise if the wheels cannot work here; return warnings for cases that work but are slow."""
    if info["torch"] != torch_version or info["torch_cuda"] != torch_cuda:
        raise WheelError(
            f"wheels are for torch {info['torch']} / CUDA {info['torch_cuda']}, "
            f"found {torch_version} / {torch_cuda}"
        )
    built = tuple(int(x) for x in info["arch_list"].split("+")[0].split("."))
    if capability == built:
        return []
    if capability > built and info["arch_list"].endswith("+PTX"):
        return [
            f"GPU sm{capability[0]}{capability[1]} is newer than the build target; "
            "kernels are JIT-compiled from PTX on first use"
        ]
    raise WheelError(f"wheels target sm{built[0]}{built[1]}, this GPU is sm{capability[0]}{capability[1]}")


def check(work: Path, msda_ops: Path | None = None) -> dict[str, Any]:
    """Run the op checks against the installed extensions (fetches the Mask2Former source if needed)."""
    if msda_ops is None:
        msda_ops = fetch_source(MASK2FORMER, work / "src" / MASK2FORMER.name) / MSDA_OPS_DIR["Mask2Former"]
    return _run_checks(msda_ops, work / "op_checks.json")


def install(wheel_dir: Path, work: Path) -> dict[str, Any]:
    import torch

    info = read_build_info(wheel_dir)
    capability = torch.cuda.get_device_capability(0)
    warnings = check_compatible(
        info, torch.__version__, torch.version.cuda or "", (capability[0], capability[1])
    )
    files = verify_wheels(wheel_dir, info)
    pip_install(["--no-deps", "--force-reinstall", *map(str, files)])
    checks = check(work)
    return {
        "tag": info["tag"],
        "wheels": [p.name for p in files],
        "warnings": warnings,
        "checks": checks,
        "ok": bool(checks.get("ok")),
    }


# ---------------------------------------------------------------- Hugging Face storage


def current_tag() -> str:
    import torch

    capability = torch.cuda.get_device_capability(0)
    return wheel_tag(torch.__version__, torch.version.cuda or "", (capability[0], capability[1]))


def push(wheel_dir: Path, repo_id: str) -> dict[str, Any]:
    """Upload the wheels and build_info.json to ``wheels/<tag>/`` of a dataset repo."""
    from huggingface_hub import HfApi

    info = read_build_info(wheel_dir)
    if not info.get("ok"):
        raise WheelError(f"refusing to push: {BUILD_INFO} says the checks did not pass")
    verify_wheels(wheel_dir, info)
    path_in_repo = f"wheels/{info['tag']}"
    HfApi().upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(wheel_dir),
        path_in_repo=path_in_repo,
        allow_patterns=["*.whl", BUILD_INFO],
        commit_message=f"wheels: {info['tag']} ({len(info['wheels'])} wheels)",
    )
    return {"repo": repo_id, "path": path_in_repo, "wheels": [w["file"] for w in info["wheels"]], "ok": True}


def pull(repo_id: str, out: Path, tag: str | None = None) -> dict[str, Any]:
    """Download ``wheels/<tag>/`` of a dataset repo into ``out`` (flat)."""
    from huggingface_hub import snapshot_download

    tag = tag or current_tag()
    staging = out / ".download"
    shutil.rmtree(staging, ignore_errors=True)
    snapshot_download(
        repo_id=repo_id, repo_type="dataset", allow_patterns=[f"wheels/{tag}/*"], local_dir=staging
    )
    found = staging / "wheels" / tag
    if not (found / BUILD_INFO).exists():
        raise WheelError(f"no wheels for {tag} in {repo_id} (expected wheels/{tag}/{BUILD_INFO})")
    out.mkdir(parents=True, exist_ok=True)
    for path in found.iterdir():
        shutil.move(str(path), out / path.name)
    shutil.rmtree(staging, ignore_errors=True)
    return {
        "repo": repo_id,
        "tag": tag,
        "files": sorted(p.name for p in out.iterdir() if p.is_file()),
        "ok": True,
    }


# ---------------------------------------------------------------- CLI


def _write_report(report: dict[str, Any], path: Path | None) -> None:
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cropweed-kd wheels", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="fetch the pinned sources, build the wheels, install and check them")
    p.add_argument("--out", type=Path, required=True, help="folder for the wheels and build_info.json")
    p.add_argument(
        "--work", type=Path, default=Path("build"), help="folder for sources and intermediate files"
    )
    p.add_argument("--cuda-home", help="CUDA toolkit to use (default: the PyPI toolkit, then CUDA_HOME)")
    p.add_argument("--arch", help="target capability such as 12.0 (default: the visible GPU)")
    p.add_argument("--jobs", type=int, help="parallel compile jobs (default: CPU count)")
    p.add_argument("--report", type=Path)

    p = sub.add_parser("install", help="verify sha256 against build_info.json, install, check")
    p.add_argument("wheel_dir", type=Path)
    p.add_argument("--work", type=Path, default=Path("build"))
    p.add_argument("--report", type=Path)

    p = sub.add_parser("check", help="run the op checks against the installed extensions")
    p.add_argument("--work", type=Path, default=Path("build"))
    p.add_argument("--msda-ops", type=Path, help="Mask2Former ops folder (default: fetch the pinned commit)")
    p.add_argument("--report", type=Path)

    p = sub.add_parser("push", help="upload wheels and build_info.json to wheels/<tag>/ of a HF dataset repo")
    p.add_argument("wheel_dir", type=Path)
    p.add_argument("--repo", required=True)
    p.add_argument("--report", type=Path)

    p = sub.add_parser("pull", help="download wheels/<tag>/ of a HF dataset repo")
    p.add_argument("--repo", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--tag", help="default: computed from the installed torch and the visible GPU")
    p.add_argument("--report", type=Path)

    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            report = build(args.out, args.work, args.cuda_home, args.arch, args.jobs)
        elif args.command == "install":
            report = install(args.wheel_dir, args.work)
        elif args.command == "check":
            report = check(args.work, args.msda_ops)
        elif args.command == "push":
            report = push(args.wheel_dir, args.repo)
        else:
            report = pull(args.repo, args.out, args.tag)
    except (WheelError, InstallError) as exc:
        report = {"ok": False, "error": str(exc)}
        print(f"[wheels] ERROR: {exc}", file=sys.stderr, flush=True)
    _write_report(report, args.report)
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
