import json
from pathlib import Path

import pytest

from cropweed_kd.runtime import tasks
from cropweed_kd.runtime.tasks import Context, Step, Task, TaskError

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_token(monkeypatch):
    """Never ask the HF API who owns a token, whatever is cached on this machine."""
    monkeypatch.setattr(tasks, "_whoami", lambda: None)


@pytest.fixture
def token_of_someone(monkeypatch):
    monkeypatch.setattr(tasks, "_whoami", lambda: "someone")


@pytest.fixture
def no_push(monkeypatch):
    calls = []

    def fake_push(run_dir, repo, path_in_repo):
        calls.append((run_dir, repo, path_in_repo))
        return {"ok": True, "repo": repo, "path": path_in_repo}

    monkeypatch.setattr(tasks, "push_run", fake_push)
    return calls


def ctx(tmp_path, user=None, root=ROOT):
    return Context(work=tmp_path, run_dir=tmp_path / "run", root=root, hf_user=user)


def test_registry():
    assert set(tasks.TASKS) == {
        "smoke",
        "build_wheels",
        "check_wheels",
        "mask2former_probe",
        "mask2former_recipe",
    }
    assert all(t.help for t in tasks.TASKS.values())
    assert tasks.TASKS["build_wheels"].extras == ("build", "cuda13")
    assert tasks.TASKS["check_wheels"].needs_hf
    assert tasks.TASKS["mask2former_probe"].needs_hf
    assert tasks.TASKS["mask2former_probe"].extras == ("eval", "d2")


def test_help_lists_the_tasks(capsys):
    with pytest.raises(SystemExit) as exit_:
        tasks.main(["--help"])
    assert exit_.value.code == 0
    out = capsys.readouterr().out
    for name in tasks.TASKS:
        assert name in out


def test_unknown_task_is_a_usage_error(tmp_path):
    with pytest.raises(SystemExit) as exit_:
        tasks.main(["no-such-task", "--work", str(tmp_path)])
    assert exit_.value.code == 2


def test_smoke_reads_the_committed_manifests(tmp_path):
    steps = tasks._smoke(ctx(tmp_path))
    assert [s.name for s in steps] == ["gpu", "phenobench"]
    paths = [Path(a) for a in steps[1].args if a.endswith(".csv")]
    assert len(paths) == 2 and all(p.is_file() for p in paths)


def test_smoke_without_a_checkout_is_an_error(tmp_path):
    with pytest.raises(TaskError):
        tasks._smoke(ctx(tmp_path, root=None))


def test_build_wheels_pushes_only_with_an_account(tmp_path):
    assert [s.name for s in tasks._build_wheels(ctx(tmp_path))] == ["build"]
    steps = tasks._build_wheels(ctx(tmp_path, user="someone"))
    assert [s.name for s in steps] == ["build", "push"]
    assert "someone/cropweed-kd-data" in steps[1].args


def test_mask2former_probe_installs_wheels_fetches_data_then_probes(tmp_path):
    c = ctx(tmp_path, user="someone")
    steps = tasks._mask2former_probe(c)
    assert [s.name for s in steps] == ["pull", "install", "phenobench", "probe"]
    probe = steps[-1].args
    assert probe[:2] == ["mask2former", "probe"]
    assert probe[probe.index("--data") + 1] == str(tmp_path / "data" / "phenobench")
    out = Path(probe[probe.index("--out") + 1])
    assert c.run_dir not in out.parents  # checkpoints never land in the uploaded folder
    assert {p.name for p in tasks._mask2former_probe_keep(c)} == {"log.txt", "config.yaml", "metrics.json"}
    with pytest.raises(TaskError):
        tasks._mask2former_probe(ctx(tmp_path))


def test_mask2former_recipe_trains_three_seeds_and_keeps_only_results(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks, "_committed", lambda root, path: True)
    c = ctx(tmp_path, user="someone")
    steps = tasks._mask2former_recipe(c)
    assert [s.name for s in steps] == ["pull", "install", "phenobench", "seed0", "seed1", "seed2"]
    for seed, step in zip((0, 1, 2), steps[3:], strict=True):
        args = step.args
        assert args[:2] == ["mask2former", "train"]
        assert args[args.index("--seed") + 1] == str(seed)
        assert args[args.index("--schedule") + 1] == "1" and args[args.index("--lr-scale") + 1] == "1"
        assert c.run_dir not in Path(args[args.index("--out") + 1]).parents
    kept = tasks._mask2former_recipe_keep(c)
    assert len(kept) == 15
    assert all(not name.endswith(".pth") for _, name in kept)


def test_mask2former_recipe_refuses_before_the_tuning_file_is_committed(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks, "_committed", lambda root, path: False)
    with pytest.raises(TaskError, match="ADR-0005"):
        tasks._mask2former_recipe(ctx(tmp_path, user="someone"))


def test_committed_means_tracked_and_unchanged(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "--allow-empty", "-m", "start")
    f = tmp_path / "configs" / "tuning" / "m.yaml"
    f.parent.mkdir(parents=True)
    f.write_text("a: 1\n")
    rel = Path("configs/tuning/m.yaml")
    assert not tasks._committed(tmp_path, rel)  # untracked
    git("add", rel.as_posix())
    git("-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "tuning")
    assert tasks._committed(tmp_path, rel)
    f.write_text("a: 2\n")
    assert not tasks._committed(tmp_path, rel)  # changed after the commit


def test_keep_copies_files_into_named_subfolders(tmp_path):
    src = tmp_path / "out" / "seed0"
    src.mkdir(parents=True)
    (src / "summary.json").write_text("{}")
    run_dir = tmp_path / "run"
    kept = tasks._keep(
        [(src / "summary.json", "seed0/summary.json"), (src / "missing.json", "seed0/x")], run_dir
    )
    assert kept == ["seed0/summary.json"]
    assert (run_dir / "seed0" / "summary.json").read_text() == "{}"


def test_mask2former_command_line_accepts_the_task_arguments(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from cropweed_kd.frameworks.detectron2 import mask2former

    seen = {}

    def fake_probe(settings, iters, eval_images):
        seen.update(settings=settings, iters=iters, eval_images=eval_images)
        return {"ok": True}

    monkeypatch.setattr(mask2former, "probe", fake_probe)
    report = tmp_path / "probe.json"
    args = ["probe", "--data", "D", "--out", "O", "--report", str(report), "SOLVER.AMP.ENABLED", "False"]
    assert mask2former.main(args) == 0
    assert seen["settings"].data_root == Path("D")
    assert seen["settings"].ims_per_batch is None  # the recipe's batch
    assert seen["settings"].opts == ["SOLVER.AMP.ENABLED", "False"]
    assert (seen["iters"], seen["eval_images"]) == (60, 40)
    assert report.exists()


def test_check_wheels_needs_an_account(tmp_path, no_token, capsys):
    report = tmp_path / "r.json"
    assert tasks.main(["check_wheels", "--work", str(tmp_path), "--report", str(report)]) == 1
    assert json.loads(report.read_text())["ok"] is False
    assert "HF account" in capsys.readouterr().err


def test_explicit_user_wins(monkeypatch):
    monkeypatch.setattr(tasks, "_whoami", lambda: "token-owner")
    assert tasks.resolve_hf_user("given") == "given"
    assert tasks.resolve_hf_user(None) == "token-owner"


def fake_task(monkeypatch, steps, stop_on_failure=True, extras=()):
    task = Task("fake", "test task", steps, extras=extras, stop_on_failure=stop_on_failure)
    monkeypatch.setitem(tasks.TASKS, "fake", task)


def three_steps(c):
    report = c.run_dir / "first.json"
    report.write_text('{"ok": true, "value": 7}')
    return [
        Step("first", ["--version"], report),
        Step("broken", ["no-such-command"]),
        Step("last", ["--version"]),
    ]


def test_stops_at_the_first_failure(tmp_path, monkeypatch, no_token, no_push):
    fake_task(monkeypatch, three_steps)
    info = tasks.run_task("fake", tmp_path)
    assert info["ok"] is False
    first, broken, last = info["steps"]
    assert first["returncode"] == 0 and first["report"] == {"ok": True, "value": 7}
    assert broken["returncode"] == 2
    assert last["skipped"]
    run_dir = tmp_path / "runs" / "fake" / info["run"]
    assert json.loads((run_dir / "report.json").read_text())["ok"] is False
    assert "unknown command" in (run_dir / "task.log").read_text(encoding="utf-8")
    assert no_push == []
    assert info["notes"] == ["no HF account: nothing is uploaded"]


def test_keeps_going_when_steps_are_independent(tmp_path, monkeypatch, no_token, no_push):
    fake_task(monkeypatch, three_steps, stop_on_failure=False)
    info = tasks.run_task("fake", tmp_path)
    assert [s.get("returncode") for s in info["steps"]] == [0, 2, 0]
    assert info["ok"] is False


def test_pushes_the_run_folder_and_copies_the_report(tmp_path, monkeypatch, no_push, token_of_someone):
    fake_task(monkeypatch, lambda c: [Step("only", ["--version"])])
    copy = tmp_path / "out" / "report.json"
    info = tasks.run_task("fake", tmp_path / "work", hf_user="someone", report=copy)
    assert info["ok"] is True
    [(run_dir, repo, path)] = no_push
    assert repo == "someone/cropweed-kd-results"
    assert path == f"fake/{info['run']}"
    assert run_dir == tmp_path / "work" / "runs" / "fake" / info["run"]
    assert json.loads(copy.read_text())["pushed"]["ok"] is True


def test_no_push_flag(tmp_path, monkeypatch, no_push):
    fake_task(monkeypatch, lambda c: [Step("only", ["--version"])])
    report = tmp_path / "r.json"
    code = tasks.main(
        ["fake", "--work", str(tmp_path), "--hf-user", "someone", "--no-push", "--report", str(report)]
    )
    assert code == 0
    assert no_push == []
    assert json.loads(report.read_text())["notes"] == ["--no-push: the run folder is not uploaded"]


def test_installs_the_extras_into_this_environment(tmp_path, monkeypatch, no_token, no_push):
    installed = []
    monkeypatch.setattr(tasks, "pip_install", installed.append)
    fake_task(monkeypatch, lambda c: [Step("only", ["--version"])], extras=("build", "cuda13"))
    info = tasks.run_task("fake", tmp_path, install_extras=True)
    assert installed == [["-e", f"{ROOT}[build,cuda13]"]]
    assert info["extras"]["ok"] is True


def test_failed_install_skips_the_steps(tmp_path, monkeypatch, no_token, no_push):
    def broken(args):
        raise tasks.InstallError("no network")

    monkeypatch.setattr(tasks, "pip_install", broken)
    fake_task(monkeypatch, lambda c: [Step("only", ["--version"])], extras=("eval",))
    info = tasks.run_task("fake", tmp_path, install_extras=True)
    assert info["ok"] is False
    assert info["extras"]["ok"] is False and "no network" in info["extras"]["error"]
    assert info["steps"] == []


def test_build_wheels_keeps_the_build_logs(tmp_path):
    logs = tmp_path / "wheels" / "logs"
    logs.mkdir(parents=True)
    (logs / "detectron2.log").write_text("x")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    kept = tasks._keep(tasks._build_wheels_keep(ctx(tmp_path)), run_dir)
    assert kept == ["logs"]
    assert (run_dir / "logs" / "detectron2.log").is_file()


def test_stops_before_running_without_a_valid_token(tmp_path, monkeypatch, no_push, capsys):
    ran = []
    fake_task(monkeypatch, lambda c: ran.append(1) or [Step("only", ["--version"])])
    report = tmp_path / "r.json"
    code = tasks.main(["fake", "--work", str(tmp_path), "--hf-user", "someone", "--report", str(report)])
    assert code == 1
    assert ran == [] and no_push == []
    assert "no valid HF token" in json.loads(report.read_text())["error"]
    assert "no valid HF token" in capsys.readouterr().err
