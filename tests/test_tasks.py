import json
from pathlib import Path

import pytest

from cropweed_kd.runtime import tasks
from cropweed_kd.runtime.tasks import Context, Step, Task, TaskError

ROOT = Path(__file__).resolve().parents[1]
WRITABLE = tasks._writable


@pytest.fixture(autouse=True)
def no_token(monkeypatch):
    """Never ask the HF API who owns a token or what it may do, whatever is cached on this machine."""
    monkeypatch.setattr(tasks, "_whoami", lambda: None)
    monkeypatch.setattr(tasks, "_writable", lambda repo, repo_type="dataset": True)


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


@pytest.fixture
def weight_pushes(monkeypatch):
    calls = []

    def fake_push_files(files, repo, path_in_repo):
        calls.append(([f.name for f in files], repo, path_in_repo))
        return {"ok": True, "repo": repo, "path": path_in_repo, "files": [f.name for f in files]}

    monkeypatch.setattr(tasks, "push_files", fake_push_files)
    return calls


def ctx(tmp_path, user=None, root=ROOT):
    return Context(work=tmp_path, run_dir=tmp_path / "run", root=root, hf_user=user)


def test_registry():
    assert set(tasks.TASKS) == {
        "smoke",
        "build_wheels",
        "check_wheels",
        "mask2former_probe",
        "mask2former_r50_seed0",
        "mask2former_r50_seed1",
        "mask2former_r50_seed2",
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


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_mask2former_seed_task_trains_one_seed_and_keeps_only_results(tmp_path, seed):
    task = tasks.TASKS[f"mask2former_r50_seed{seed}"]
    assert task.needs_hf and task.extras == ("eval", "d2")
    c = ctx(tmp_path, user="someone")
    steps = task.steps(c)
    assert [s.name for s in steps] == ["pull", "install", "phenobench", "train"]
    args = steps[-1].args
    assert args[:2] == ["mask2former", "train"]
    assert args[args.index("--seed") + 1] == str(seed)
    assert "--schedule" not in args and "--max-iter" not in args  # the PhenoBench schedule, untouched
    assert c.run_dir not in Path(args[args.index("--out") + 1]).parents
    kept = {p.name for p in task.keep(c)}
    assert kept == {
        "summary.json",
        "per_image.parquet",
        "metrics.json",
        "log.txt",
        "config.yaml",
        "weights.json",
        "predictions_val.zip",
        "submission_test.zip",
    }
    assert task.weights is not None
    weights = task.weights(c)
    assert {p.name for p in weights} == {"model_best_fp32.pth", "weights.json", "config.yaml"}
    assert all(c.run_dir not in p.parents for p in weights)  # never copied into the results folder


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


def weights_task(monkeypatch, write=True, fail=False):
    def steps(c):
        if write:
            (c.work / "model.pth").write_bytes(b"w")
        return [Step("only", ["no-such-command" if fail else "--version"])]

    def weights(c):
        (c.work / "config.yaml").write_text("always there")
        return [c.work / "model.pth", c.work / "absent.json", c.work / "config.yaml"]

    task = Task("fake", "test task", steps, weights=weights)
    monkeypatch.setitem(tasks.TASKS, "fake", task)


def test_uploads_the_weights_to_the_ckpt_repo(
    tmp_path, monkeypatch, no_push, weight_pushes, token_of_someone
):
    weights_task(monkeypatch)
    info = tasks.run_task("fake", tmp_path, hf_user="someone")
    assert info["ok"] is True
    assert weight_pushes == [
        (["model.pth", "config.yaml"], "someone/cropweed-kd-ckpt", f"fake/{info['run']}")
    ]
    assert info["weights"]["ok"] is True
    [(run_dir, _, _)] = no_push
    assert (
        json.loads((run_dir / "report.json").read_text())["weights"]["ok"] is True
    )  # in the uploaded report


def test_weights_of_a_failed_run_are_still_uploaded(
    tmp_path, monkeypatch, no_push, weight_pushes, token_of_someone
):
    weights_task(monkeypatch, fail=True)
    info = tasks.run_task("fake", tmp_path, hf_user="someone")
    assert info["ok"] is False
    assert [names for names, _, _ in weight_pushes] == [["model.pth", "config.yaml"]]


def test_nothing_goes_to_the_ckpt_repo_without_the_weight_file(
    tmp_path, monkeypatch, no_push, weight_pushes, token_of_someone
):
    weights_task(monkeypatch, write=False, fail=True)
    info = tasks.run_task("fake", tmp_path, hf_user="someone")
    assert info["ok"] is False and weight_pushes == []
    assert info["weights"]["ok"] is False and "model.pth" in info["weights"]["error"]


def test_a_failed_weights_upload_fails_the_task(tmp_path, monkeypatch, no_push, token_of_someone):
    monkeypatch.setattr(
        tasks, "push_files", lambda files, repo, path: {"ok": False, "repo": repo, "error": "quota"}
    )
    weights_task(monkeypatch)
    info = tasks.run_task("fake", tmp_path, hf_user="someone")
    assert info["ok"] is False
    assert any("WEIGHTS NOT UPLOADED" in n for n in info["notes"])


def test_weights_stay_local_without_push(tmp_path, monkeypatch, no_push, weight_pushes):
    weights_task(monkeypatch)
    info = tasks.run_task("fake", tmp_path, hf_user="someone", push=False)
    assert info["ok"] is True and weight_pushes == []
    assert "weights" not in info
    assert any("weights not uploaded: they stay in" in n for n in info["notes"])


def test_stops_before_running_when_the_token_cannot_write_the_ckpt_repo(
    tmp_path, monkeypatch, no_push, weight_pushes, token_of_someone, capsys
):
    monkeypatch.setattr(tasks, "_writable", lambda repo, repo_type="dataset": not repo.endswith("-ckpt"))
    weights_task(monkeypatch)
    report = tmp_path / "r.json"
    code = tasks.main(["fake", "--work", str(tmp_path), "--hf-user", "someone", "--report", str(report)])
    assert code == 1
    assert not (tmp_path / "model.pth").exists()  # nothing ran
    assert no_push == [] and weight_pushes == []
    assert "someone/cropweed-kd-ckpt" in json.loads(report.read_text())["error"]


def fine_grained(*scoped):
    return {
        "auth": {
            "accessToken": {"role": "fineGrained", "fineGrained": {"global": [], "scoped": list(scoped)}}
        }
    }


def scope(kind, name, *permissions):
    return {"entity": {"type": kind, "name": name}, "permissions": list(permissions)}


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (fine_grained(scope("dataset", "u/cropweed-kd-ckpt", "repo.content.read", "repo.write")), True),
        (fine_grained(scope("dataset", "u/cropweed-kd-ckpt", "repo.content.read")), False),
        (fine_grained(scope("dataset", "u/cropweed-kd-results", "repo.write")), False),
        (fine_grained(scope("model", "u/cropweed-kd-ckpt", "repo.write")), False),
        (fine_grained(scope("user", "u", "repo.write")), True),
        (fine_grained(scope("user", "u")), False),
        ({"auth": {"accessToken": {"role": "write"}}}, True),
        ({"auth": {"accessToken": {"role": "read"}}}, False),
        ({"auth": {}}, None),
    ],
)
def test_reads_write_access_from_the_token_scope(monkeypatch, answer, expected):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "whoami", lambda: answer)
    assert WRITABLE("u/cropweed-kd-ckpt") is expected
