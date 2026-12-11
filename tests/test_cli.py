import subprocess
import sys
from pathlib import Path

from cropweed_kd import cli

ROOT = Path(__file__).resolve().parents[1]


def test_help_lists_every_command(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    for name in cli.COMMANDS:
        assert name in out


def test_unknown_command_is_an_error(capsys):
    assert cli.main(["no-such-command"]) == 2
    assert "unknown command" in capsys.readouterr().err


def test_every_command_module_has_main():
    import importlib

    for module, _ in cli.COMMANDS.values():
        assert callable(importlib.import_module(module).main)


def test_dispatch_runs_the_command():
    manifest = ROOT / "data" / "manifests" / "phenobench.csv"
    splits = ROOT / "data" / "manifests" / "phenobench_splits.csv"
    code = cli.main(["make-splits", "--manifest", str(manifest), "--out", str(splits), "--check"])
    assert code == 0


def test_python_dash_m_entry_point():
    result = subprocess.run([sys.executable, "-m", "cropweed_kd", "--help"], capture_output=True, text=True)
    assert result.returncode == 0
    assert "make-splits" in result.stdout
