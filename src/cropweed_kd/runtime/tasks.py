"""Named jobs, run end to end: ``cropweed-kd task <name>``.

A task is a fixed sequence of ``cropweed-kd`` commands and the extras they need. One run writes
into ``<work>/runs/<task>/<UTC time>/``:

- the JSON report of every step,
- ``task.log``, the full output of every step,
- ``report.json``, which combines them with the commit, package versions and timings,

then uploads that folder to the dataset repo ``<hf-user>/cropweed-kd-results`` under
``<task>/<UTC time>/``. A task that trains a model also uploads its fp32 weights to
``<hf-user>/cropweed-kd-ckpt`` under the same path. Without an HF account the run still happens
and nothing is uploaded.

Launchers such as the molab notebook only install the package and call this command, so a new
job is added here and the launcher does not change.

Usage::

    cropweed-kd task smoke --work /data/work
    cropweed-kd task build_wheels --work /data/work --hf-user <user> --install-extras
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import IO, Any

from cropweed_kd.runtime.pyenv import InstallError, find_repo_root, pip_install

DATA_REPO = "cropweed-kd-data"
RESULTS_REPO = "cropweed-kd-results"
CKPT_REPO = "cropweed-kd-ckpt"
REPORT = "report.json"
LOG = "task.log"
VERSIONS_OF = ("cropweed-kd", "torch", "torchvision")


class TaskError(RuntimeError):
    """A task cannot start: missing source checkout or missing HF account."""


@dataclass
class Context:
    """What a task's steps are built from."""

    work: Path
    run_dir: Path
    root: Path | None
    hf_user: str | None

    @property
    def data_repo(self) -> str | None:
        return f"{self.hf_user}/{DATA_REPO}" if self.hf_user else None

    def manifest(self, name: str) -> Path:
        if self.root is None:
            raise TaskError("this task reads data/manifests from the source checkout: pip install -e <repo>")
        return self.root / "data" / "manifests" / name


@dataclass
class Step:
    """One ``cropweed-kd`` command; ``report`` is the JSON file it writes, if any."""

    name: str
    args: list[str]
    report: Path | None = None


def _no_files(ctx: Context) -> list[Path]:
    return []


@dataclass
class Task:
    name: str
    help: str
    steps: Callable[[Context], list[Step]]
    extras: tuple[str, ...] = ()
    needs_hf: bool = False
    stop_on_failure: bool = True
    keep: Callable[[Context], list[Path]] = field(default=_no_files)
    """Files or folders copied into the run folder at the end, whatever the outcome."""
    weights: Callable[[Context], list[Path]] | None = None
    """Files uploaded to ``<hf-user>/cropweed-kd-ckpt`` at the end, whatever the outcome. The first
    is the weight file: without it nothing is uploaded; the others go with it if they exist."""


# ---------------------------------------------------------------- the tasks


def _reporting(ctx: Context, name: str, args: list[str], report: str) -> Step:
    """A step whose command writes its JSON report into the run folder (``--report``)."""
    path = ctx.run_dir / report
    return Step(name, [*args, "--report", str(path)], path)


def _phenobench(ctx: Context) -> Step:
    """Download PhenoBench, convert it into ``<work>/data/phenobench`` and verify the manifest."""
    manifest, splits = ctx.manifest("phenobench.csv"), ctx.manifest("phenobench_splits.csv")
    fetch = ["fetch-phenobench", "--work", str(ctx.work / "data")]
    fetch += ["--manifest", str(manifest), "--splits", str(splits)]
    return _reporting(ctx, "phenobench", fetch, "fetch.json")


def _phenobench_root(ctx: Context) -> Path:
    return ctx.work / "data" / "phenobench"


def _wheels_from_hub(ctx: Context, name: str) -> list[Step]:
    """Download the prebuilt detectron2 and MSDeformAttn wheels, verify, install and check them."""
    if not ctx.data_repo:
        raise TaskError(f"{name} downloads from <hf-user>/cropweed-kd-data: give --hf-user or HF_TOKEN")
    wheels = str(ctx.work / "wheels_hf")
    pull = ["wheels", "pull", "--repo", ctx.data_repo, "--out", wheels]
    install = ["wheels", "install", wheels, "--work", str(ctx.work / "build")]
    return [
        _reporting(ctx, "pull", pull, "wheels_pull.json"),
        _reporting(ctx, "install", install, "wheels_install.json"),
    ]


def _smoke(ctx: Context) -> list[Step]:
    smoke = ctx.run_dir / "smoke.json"
    return [
        Step("gpu", ["smoke", "--out", str(smoke), "--work", str(ctx.work)], smoke),
        _phenobench(ctx),
    ]


def _build_wheels(ctx: Context) -> list[Step]:
    wheels = str(ctx.work / "wheels")
    build = ["wheels", "build", "--out", wheels, "--work", str(ctx.work / "build")]
    steps = [_reporting(ctx, "build", build, "wheels_build.json")]
    if ctx.data_repo:
        push = ["wheels", "push", wheels, "--repo", ctx.data_repo]
        steps.append(_reporting(ctx, "push", push, "wheels_push.json"))
    return steps


def _build_wheels_keep(ctx: Context) -> list[Path]:
    return [ctx.work / "wheels" / "logs", ctx.work / "wheels" / "build_info.json"]


def _check_wheels(ctx: Context) -> list[Step]:
    return _wheels_from_hub(ctx, "check_wheels")


def _mask2former_probe_dir(ctx: Context) -> Path:
    return ctx.work / "mask2former" / "probe" / ctx.run_dir.name


def _mask2former_probe(ctx: Context) -> list[Step]:
    out = _mask2former_probe_dir(ctx)
    probe = ["mask2former", "probe", "--data", str(_phenobench_root(ctx)), "--out", str(out)]
    return [
        *_wheels_from_hub(ctx, "mask2former_probe"),
        _phenobench(ctx),
        _reporting(ctx, "probe", probe, "probe.json"),
    ]


MASK2FORMER_SEEDS = (0, 1, 2)


def _mask2former_run_dir(ctx: Context) -> Path:
    return ctx.work / "mask2former" / "r50" / ctx.run_dir.name


def _mask2former_seed(seed: int) -> Callable[[Context], list[Step]]:
    """One seed of Mask2Former R50 at 1 mm/px: the authors' recipe, the PhenoBench schedule."""

    def steps(ctx: Context) -> list[Step]:
        out = _mask2former_run_dir(ctx)
        train = ["mask2former", "train", "--data", str(_phenobench_root(ctx)), "--out", str(out)]
        train += ["--seed", str(seed)]
        return [
            *_wheels_from_hub(ctx, f"mask2former_r50_seed{seed}"),
            _phenobench(ctx),
            _reporting(ctx, "train", train, "train.json"),
        ]

    return steps


MASK2FORMER_KEEP = (
    "summary.json",
    "per_image.parquet",
    "metrics.json",
    "log.txt",
    "config.yaml",
    "weights.json",
    "predictions_val.zip",  # val predictions of the best checkpoint
    "submission_test.zip",  # the Codabench submission of the best checkpoint
)


def _mask2former_keep(ctx: Context) -> list[Path]:
    # Results, logs and prediction archives; checkpoints and labels stay on the local disk.
    out = _mask2former_run_dir(ctx)
    return [out / f for f in MASK2FORMER_KEEP]


def _mask2former_weights(ctx: Context) -> list[Path]:
    # The best checkpoint in fp32, its sha256 and the config that builds the model.
    out = _mask2former_run_dir(ctx)
    return [out / f for f in ("model_best_fp32.pth", "weights.json", "config.yaml")]


def _mask2former_probe_keep(ctx: Context) -> list[Path]:
    # Logs and configuration only; the checkpoint and labels stay on the local disk.
    out = _mask2former_probe_dir(ctx)
    return [out / "log.txt", out / "config.yaml", out / "metrics.json"]


TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task(
            "smoke",
            "GPU checks; download PhenoBench and verify it against the manifest",
            _smoke,
            extras=("eval",),
            stop_on_failure=False,
        ),
        Task(
            "build_wheels",
            "build detectron2 and MSDeformAttn, check them, upload them to <hf-user>/cropweed-kd-data",
            _build_wheels,
            extras=("build", "cuda13"),
            keep=_build_wheels_keep,
        ),
        Task(
            "check_wheels",
            "download the wheels from <hf-user>/cropweed-kd-data, verify, install and check them",
            _check_wheels,
            needs_hf=True,
        ),
        Task(
            "mask2former_probe",
            "Mask2Former R50 on PhenoBench: GPU memory and speed at the recipe's batch, "
            "loader determinism, fp32 evaluation checked against the devkit",
            _mask2former_probe,
            extras=("eval", "d2"),
            needs_hf=True,
            keep=_mask2former_probe_keep,
        ),
        *(
            Task(
                f"mask2former_r50_seed{seed}",
                f"Mask2Former R50 at 1 mm/px, seed {seed}: the authors' recipe with the PhenoBench "
                "schedule (25,000 iterations at batch 16, about 8 h); the best checkpoint on val is "
                "scored against the devkit, predicts the test split for Codabench and is kept in fp32",
                _mask2former_seed(seed),
                extras=("eval", "d2"),
                needs_hf=True,
                keep=_mask2former_keep,
                weights=_mask2former_weights,
            )
            for seed in MASK2FORMER_SEEDS
        ),
    )
}


# ---------------------------------------------------------------- running


def _whoami() -> str | None:
    """Owner of the HF token in the environment or the local cache; None without a token."""
    try:
        from huggingface_hub import whoami

        name = whoami().get("name")
    except Exception:
        return None
    return str(name) if name else None


def resolve_hf_user(explicit: str | None) -> str | None:
    return explicit or _whoami()


def _writable(repo: str, repo_type: str = "dataset") -> bool | None:
    """Whether the HF token may write to ``repo``; None when its scope cannot be read."""
    try:
        from huggingface_hub import whoami

        token = whoami().get("auth", {}).get("accessToken", {})
    except Exception:
        return None
    role = token.get("role")
    if role in ("write", "admin"):
        return True
    if role == "read":
        return False
    if role != "fineGrained":
        return None
    owner = repo.split("/")[0]
    for scope in (token.get("fineGrained") or {}).get("scoped", []):
        entity = scope.get("entity", {})
        if "repo.write" not in scope.get("permissions", []):
            continue
        if (entity.get("type") == repo_type and entity.get("name") == repo) or (
            entity.get("type") in ("user", "org") and entity.get("name") == owner
        ):
            return True
    return False


def _versions() -> dict[str, str | None]:
    found: dict[str, str | None] = {}
    for name in VERSIONS_OF:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def _git_commit(root: Path | None) -> str | None:
    if root is None or not (root / ".git").exists():
        return None
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return result.stdout.strip() or None


def _command(args: list[str]) -> list[str]:
    return [sys.executable, "-m", "cropweed_kd", *args]


def _stream(cmd: list[str], log: IO[str]) -> tuple[int, float]:
    """Run a command, copying its output line by line to stdout and to the log."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    start = time.time()
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
    return proc.returncode, round(time.time() - start, 1)


def _keep(paths: list[Path], run_dir: Path) -> list[str]:
    kept = []
    for path in paths:
        if path.is_dir():
            shutil.copytree(path, run_dir / path.name, dirs_exist_ok=True)
        elif path.is_file():
            shutil.copy2(path, run_dir / path.name)
        else:
            continue
        kept.append(path.name)
    return kept


def push_run(run_dir: Path, repo: str, path_in_repo: str) -> dict[str, Any]:
    """Upload the run folder; a failure is reported, not raised, so the local report survives."""
    try:
        from huggingface_hub import HfApi

        HfApi().upload_folder(
            folder_path=str(run_dir),
            path_in_repo=path_in_repo,
            repo_id=repo,
            repo_type="dataset",
            commit_message=path_in_repo,
        )
    except Exception as exc:
        return {
            "ok": False,
            "repo": repo,
            "path": path_in_repo,
            "error": f"{type(exc).__name__}: {exc}"[-2000:],
        }
    return {"ok": True, "repo": repo, "path": path_in_repo}


def push_files(files: list[Path], repo: str, path_in_repo: str) -> dict[str, Any]:
    """Upload ``files`` in one commit to ``<path_in_repo>/<name>``; a failure is reported, not raised."""
    names = [f.name for f in files]
    try:
        from huggingface_hub import CommitOperationAdd, HfApi

        ops = [
            CommitOperationAdd(path_in_repo=f"{path_in_repo}/{f.name}", path_or_fileobj=str(f)) for f in files
        ]
        HfApi().create_commit(repo_id=repo, repo_type="dataset", operations=ops, commit_message=path_in_repo)
    except Exception as exc:
        return {
            "ok": False,
            "repo": repo,
            "path": path_in_repo,
            "files": names,
            "error": f"{type(exc).__name__}: {exc}"[-2000:],
        }
    return {"ok": True, "repo": repo, "path": path_in_repo, "files": names}


def _write(info: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, default=str) + "\n", encoding="utf-8")


def run_task(
    name: str,
    work: Path,
    hf_user: str | None = None,
    install_extras: bool = False,
    push: bool = True,
    report: Path | None = None,
) -> dict[str, Any]:
    """Run one task and return its combined report (also written to the run folder)."""
    task = TASKS[name]
    started = time.time()
    token_owner = _whoami()
    user = hf_user or token_owner
    if task.needs_hf and not user:
        raise TaskError(f"task {name} needs an HF account: give --hf-user or set HF_TOKEN")
    if user and push and token_owner is None:
        # Fail before a long run whose results could not be uploaded anyway.
        raise TaskError(
            f"no valid HF token, so nothing could be uploaded to {user}/{RESULTS_REPO}: "
            "set HF_TOKEN (on molab: the notebook's Secrets, then restart the notebook) or pass --no-push"
        )
    if user and push and token_owner is not None:
        # Same reason: an 8-hour run whose weights cannot be uploaded is lost when the session ends.
        repos = [f"{user}/{RESULTS_REPO}"] + ([f"{user}/{CKPT_REPO}"] if task.weights else [])
        denied = [r for r in repos if _writable(r) is False]
        if denied:
            raise TaskError(
                f"the HF token cannot write to {', '.join(denied)}: give it write access "
                "(fine-grained token: Repositories permissions) or pass --no-push"
            )
    root = find_repo_root()
    if install_extras and task.extras and root is None:
        raise TaskError("--install-extras needs an editable install: pip install -e <repo>")

    run_name = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = work / "runs" / name / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = Context(work=work, run_dir=run_dir, root=root, hf_user=user)
    notes = [] if user else ["no HF account: nothing is uploaded"]
    if user and not push:
        notes.append("--no-push: the run folder is not uploaded")
    info: dict[str, Any] = {
        "task": name,
        "run": run_name,
        "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "ok": False,
        "commit": _git_commit(root),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hf_user": user,
        "notes": notes,
        "steps": [],
    }

    with (run_dir / LOG).open("a", encoding="utf-8") as log:

        def say(message: str) -> None:
            line = f"[task] {message}\n"
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()

        failed = False
        if install_extras and task.extras:
            spec = f"{root}[{','.join(task.extras)}]"
            say(f"installing extras: -e {spec}")
            t0 = time.time()
            try:
                pip_install(["-e", spec])
                info["extras"] = {"ok": True, "installed": list(task.extras)}
            except InstallError as exc:
                info["extras"] = {"ok": False, "installed": list(task.extras), "error": str(exc)[-3000:]}
                say(f"installing extras FAILED:\n{exc}")
                failed = True
            info["extras"]["seconds"] = round(time.time() - t0, 1)
        info["packages"] = _versions()

        steps = [] if failed else task.steps(ctx)
        for i, step in enumerate(steps, 1):
            command = "cropweed-kd " + " ".join(step.args)
            if failed and task.stop_on_failure:
                info["steps"].append(
                    {"name": step.name, "command": command, "skipped": "an earlier step failed"}
                )
                continue
            say(f"step {i}/{len(steps)} {step.name}: {command}")
            code, seconds = _stream(_command(step.args), log)
            entry: dict[str, Any] = {
                "name": step.name,
                "command": command,
                "returncode": code,
                "seconds": seconds,
            }
            if step.report is not None and step.report.exists():
                entry["report"] = json.loads(step.report.read_text(encoding="utf-8"))
            info["steps"].append(entry)
            failed = failed or code != 0
            say(f"step {step.name}: {'ok' if code == 0 else f'FAILED (exit {code})'} in {seconds} s")

        info["kept"] = _keep(task.keep(ctx), run_dir)
        info["ok"] = not failed
        if task.weights:
            listed = task.weights(ctx)
            files = [p for p in listed if p.is_file()] if listed and listed[0].is_file() else []
            if not files:
                info["weights"] = {"ok": False, "error": f"no weight file {listed[0] if listed else ''}"}
            elif not (push and user):
                notes.append(f"weights not uploaded: they stay in {files[0].parent}")
            else:
                say(f"uploading {', '.join(p.name for p in files)} to {user}/{CKPT_REPO}")
                info["weights"] = push_files(files, f"{user}/{CKPT_REPO}", f"{name}/{run_name}")
                say(f"weights upload: {info['weights']}")
                if not info["weights"]["ok"]:
                    info["ok"] = False
                    notes.append(f"WEIGHTS NOT UPLOADED: download {files[0].parent} before the session ends")
        info["seconds"] = round(time.time() - started, 1)
        say(f"{name} done in {info['seconds']} s, ok={info['ok']}")

    _write(info, run_dir / REPORT)
    if push and user:
        info["pushed"] = push_run(run_dir, f"{user}/{RESULTS_REPO}", f"{name}/{run_name}")
        print(f"[task] upload: {info['pushed']}", flush=True)
        _write(info, run_dir / REPORT)
    if report is not None:
        _write(info, report)
    return info


def _epilog() -> str:
    width = max(map(len, TASKS))
    return "tasks:\n" + "\n".join(f"  {t.name:<{width}}  {t.help}" for t in TASKS.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cropweed-kd task",
        description="Run a named job end to end and upload its report.",
        epilog=_epilog(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("name", choices=list(TASKS), metavar="task", help="one of: " + ", ".join(TASKS))
    parser.add_argument("--work", type=Path, required=True, help="working folder on the local disk")
    parser.add_argument(
        "--hf-user",
        help=f"HF account that owns {DATA_REPO} and {RESULTS_REPO} (default: the owner of the HF token)",
    )
    parser.add_argument(
        "--install-extras",
        action="store_true",
        help="first install the extras the task needs into this environment (editable install only)",
    )
    parser.add_argument(
        "--no-push", action="store_true", help=f"do not upload the run folder to {RESULTS_REPO}"
    )
    parser.add_argument("--report", type=Path, help="also write the combined report here")
    args = parser.parse_args(argv)
    try:
        info = run_task(
            args.name, args.work, args.hf_user, args.install_extras, not args.no_push, args.report
        )
    except TaskError as exc:
        print(f"[task] ERROR: {exc}", file=sys.stderr, flush=True)
        if args.report is not None:
            _write({"task": args.name, "ok": False, "error": str(exc)}, args.report)
        return 1
    return 0 if info["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
