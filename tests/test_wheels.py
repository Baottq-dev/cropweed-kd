import hashlib
import json
import re
import subprocess
from pathlib import Path

import pytest

from cropweed_kd.runtime import wheels


def test_pinned_sources_are_full_commits():
    names = [s.name for s in wheels.SOURCES]
    assert len(names) == len(set(names))
    for source in wheels.SOURCES:
        assert re.fullmatch(r"[0-9a-f]{40}", source.commit), source
        assert source.url.startswith("https://github.com/")
    assert set(wheels.MSDA_OPS_DIR) == {"Mask2Former", "OneFormer", "MaskDINO"}


def test_wheel_tag():
    assert wheels.wheel_tag("2.11.0+cu130", "13.0", (12, 0)) == "torch2.11.0-cu130-sm120"
    assert wheels.wheel_tag("2.11.0", "12.8", (9, 0)) == "torch2.11.0-cu128-sm90"


# ---- the pre-approved patch is applied only when the original fails at the two dispatch lines

CU = "/w/src/Mask2Former/mask2former/modeling/pixel_decoder/ops/src/cuda/ms_deform_attn_cuda.cu"
NVCC_DISPATCH_LOG = (
    f"  {CU}(69): error: no suitable conversion\n"
    f"  {CU}(139): error: no suitable conversion\n"
    '  2 errors detected in the compilation of "ms_deform_attn_cuda.cu".\n'
)


def test_compile_errors_parses_nvcc_and_gcc():
    log = NVCC_DISPATCH_LOG + "/w/src/vision.cpp:12:5: error: 'foo' was not declared\n"
    found = wheels.compile_errors(log)
    assert (
        "/w/src/Mask2Former/mask2former/modeling/pixel_decoder/ops/src/cuda/ms_deform_attn_cuda.cu",
        69,
    ) in found
    assert ("/w/src/vision.cpp", 12) in found
    assert len(found) == 3


def test_only_dispatch_errors_allows_the_patch():
    assert wheels.only_dispatch_errors(wheels.compile_errors(NVCC_DISPATCH_LOG))


@pytest.mark.parametrize(
    "log",
    [
        "",  # failed without a compiler error (missing nvcc, linker, ...)
        NVCC_DISPATCH_LOG + "/w/x/ms_deform_attn_cuda.cu(40): error: other problem\n",
        NVCC_DISPATCH_LOG + "/w/x/ms_deform_attn.h:34:9: error: other problem\n",
    ],
)
def test_other_errors_block_the_patch(log):
    assert not wheels.only_dispatch_errors(wheels.compile_errors(log))


def _cuda_file(tmp_path: Path, lines_with_call: tuple[int, ...]) -> Path:
    lines = [f"// line {i}\n" for i in range(1, 160)]
    for n in lines_with_call:
        lines[n - 1] = f'    {wheels.DISPATCH_OLD} "kernel_{n}", ([&] {{\n'
    path = tmp_path / "ms_deform_attn_cuda.cu"
    path.write_text("".join(lines), encoding="utf-8")
    return path


def test_patch_dispatch_changes_exactly_the_two_lines(tmp_path):
    path = _cuda_file(tmp_path, wheels.DISPATCH_LINES)
    before = path.read_text(encoding="utf-8").splitlines()
    record = wheels.patch_dispatch(path)
    after = path.read_text(encoding="utf-8").splitlines()
    changed = [i + 1 for i, (a, b) in enumerate(zip(before, after, strict=True)) if a != b]
    assert changed == list(wheels.DISPATCH_LINES)
    assert all(wheels.DISPATCH_NEW in after[n - 1] for n in wheels.DISPATCH_LINES)
    assert record["lines"] == list(wheels.DISPATCH_LINES)


def test_patch_dispatch_refuses_unexpected_source(tmp_path):
    path = _cuda_file(tmp_path, (69,))
    with pytest.raises(wheels.WheelError):
        wheels.patch_dispatch(path)


# ---- stored wheels


def _wheel_dir(tmp_path: Path, ok: bool = True) -> Path:
    files = {
        "detectron2-0.6-cp312-cp312-linux_x86_64.whl": b"d2",
        "MultiScaleDeformableAttention-1.0.whl": b"ms",
    }
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    info = {
        "tag": "torch2.11.0-cu130-sm120",
        "torch": "2.11.0+cu130",
        "torch_cuda": "13.0",
        "arch_list": "12.0+PTX",
        "ok": ok,
        "wheels": [{"file": n, "sha256": hashlib.sha256(d).hexdigest()} for n, d in files.items()],
    }
    (tmp_path / wheels.BUILD_INFO).write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


def test_verify_wheels_accepts_matching_files(tmp_path):
    folder = _wheel_dir(tmp_path)
    files = wheels.verify_wheels(folder, wheels.read_build_info(folder))
    assert len(files) == 2


def test_verify_wheels_rejects_changed_or_missing_files(tmp_path):
    folder = _wheel_dir(tmp_path)
    info = wheels.read_build_info(folder)
    (folder / "MultiScaleDeformableAttention-1.0.whl").write_bytes(b"tampered")
    with pytest.raises(wheels.WheelError, match="sha256"):
        wheels.verify_wheels(folder, info)
    (folder / "MultiScaleDeformableAttention-1.0.whl").unlink()
    with pytest.raises(wheels.WheelError, match="missing"):
        wheels.verify_wheels(folder, info)


def test_check_compatible(tmp_path):
    info = wheels.read_build_info(_wheel_dir(tmp_path))
    assert wheels.check_compatible(info, "2.11.0+cu130", "13.0", (12, 0)) == []
    assert wheels.check_compatible(info, "2.11.0+cu130", "13.0", (12, 1))  # newer GPU: PTX, with a warning
    with pytest.raises(wheels.WheelError):
        wheels.check_compatible(info, "2.11.0+cu130", "13.0", (9, 0))
    with pytest.raises(wheels.WheelError):
        wheels.check_compatible(info, "2.10.0+cu130", "13.0", (12, 0))


def test_push_refuses_a_failed_build(tmp_path):
    folder = _wheel_dir(tmp_path, ok=False)
    with pytest.raises(wheels.WheelError, match="refusing"):
        wheels.push(folder, "user/repo")


def test_cli_reports_errors_as_json(tmp_path, capsys):
    report = tmp_path / "report.json"
    code = wheels.main(
        ["push", str(_wheel_dir(tmp_path, ok=False)), "--repo", "user/repo", "--report", str(report)]
    )
    assert code == 1
    assert json.loads(report.read_text(encoding="utf-8"))["ok"] is False


# ---- sources


def test_compiled_sources_digest_ignores_python_wrappers(tmp_path):
    def make(root: Path, kernel: str, wrapper: str) -> Path:
        (root / "src" / "cuda").mkdir(parents=True)
        (root / "functions").mkdir()
        (root / "setup.py").write_text("setup()\n")
        (root / "src" / "cuda" / "k.cu").write_text(kernel)
        (root / "functions" / "f.py").write_text(wrapper)
        return root

    a = make(tmp_path / "a", "kernel", "wrapper a")
    b = make(tmp_path / "b", "kernel", "wrapper b")
    c = make(tmp_path / "c", "kernel changed", "wrapper a")
    assert wheels.compiled_sources_digest(a) == wheels.compiled_sources_digest(b)
    assert wheels.compiled_sources_digest(a) != wheels.compiled_sources_digest(c)


def _git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def test_fetch_source_checks_out_the_exact_commit_clean(tmp_path):
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git("init", "-q", cwd=upstream)
    _git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=upstream)
    for i in (1, 2):
        (upstream / "f.txt").write_text(f"v{i}\n")
        _git("add", "f.txt", cwd=upstream)
        _git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", f"v{i}", cwd=upstream)
        if i == 1:
            first = _git("rev-parse", "HEAD", cwd=upstream)
    source = wheels.Source("demo", upstream.as_uri(), first)
    dest = wheels.fetch_source(source, tmp_path / "dest")
    assert (dest / "f.txt").read_text() == "v1\n"

    (dest / "f.txt").write_text("patched\n")
    (dest / "build").mkdir()
    wheels.fetch_source(source, dest)  # a second run resets local changes and build output
    assert (dest / "f.txt").read_text() == "v1\n"
    assert not (dest / "build").exists()


UPSTREAM_TEST_TEMPLATE = """
import sys


class GradcheckError(RuntimeError):
    pass


class OutOfMemoryError(RuntimeError):
    pass


def check_gradient_numerical(channels=4, grad_value=True, grad_sampling_loc=True, grad_attn_weight=True):
    if channels in OOM:
        raise OutOfMemoryError("CUDA out of memory. Tried to allocate 17.14 GiB.")
    if channels in BROKEN:
        for _ in range(3):
            print("error in ms_deformable_col2im_cuda: " + ERROR)
        sys.stderr.write("torch.autograd.gradcheck.GradcheckError: Jacobian mismatch\\n")
        raise GradcheckError("Jacobian mismatch")
    print(f"* {{FLAG}} check_gradient_numerical(D={{channels}})")


BROKEN = {broken}
OOM = {oom}
ERROR = {error!r}
FLAG = {flag!r}

if __name__ == "__main__":
    print("* True check_forward_equal_with_pytorch_double: max_abs_err 8.67e-19 max_rel_err 1.98e-16")
    print("* True check_forward_equal_with_pytorch_float: max_abs_err 4.66e-10 max_rel_err 1.13e-07")
    for channels in [30, 32, 64, 71, 1025, 2048, 3096]:
        check_gradient_numerical(channels, True, True, True)
"""

RESOURCES = "too many resources requested for launch"


def fake_upstream(tmp_path, broken=(), error=RESOURCES, flag="True", oom=()):
    (tmp_path / "test.py").write_text(
        UPSTREAM_TEST_TEMPLATE.format(
            broken=set(broken) or "set()", oom=set(oom) or "set()", error=error, flag=flag
        )
    )
    return tmp_path


def test_upstream_test_passes_when_every_check_passes(tmp_path):
    result = wheels.run_upstream_test(fake_upstream(tmp_path))
    assert result["ok"] is True
    assert len(result["lines"]) == wheels.UPSTREAM_TEST_LINES == 9
    assert "separate_runs" not in result


def test_upstream_test_accepts_only_the_recorded_d2048_failure(tmp_path):
    result = wheels.run_upstream_test(fake_upstream(tmp_path, broken={2048}))
    assert result["ok"] is True
    assert result["accepted_failure"]["check"] == "check_gradient_numerical(D=2048)"
    assert result["cuda_errors"] == [f"error in ms_deformable_col2im_cuda: {RESOURCES}"]
    assert result["exception"].endswith("GradcheckError")
    assert len(result["lines"]) == 7
    [d3096] = result["separate_runs"]
    assert d3096["ok"] is True
    assert d3096["lines"] == ["* True check_gradient_numerical(D=3096)"]


def test_upstream_test_fails_if_a_later_check_fails_on_its_own(tmp_path):
    result = wheels.run_upstream_test(fake_upstream(tmp_path, broken={2048, 3096}))
    assert result["ok"] is False
    assert result["separate_runs"][0]["cuda_errors"]


@pytest.mark.parametrize(
    "broken, error",
    [
        ({1025}, RESOURCES),  # a different check fails
        ({2048}, "an illegal memory access was encountered"),  # a different CUDA error
        ({71, 2048}, RESOURCES),  # more than the accepted failure
    ],
)
def test_upstream_test_rejects_other_failures(tmp_path, broken, error):
    result = wheels.run_upstream_test(fake_upstream(tmp_path, broken=broken, error=error))
    assert result["ok"] is False
    assert "separate_runs" not in result


def test_upstream_test_rejects_a_false_line(tmp_path):
    result = wheels.run_upstream_test(fake_upstream(tmp_path, flag="False"))
    assert result["ok"] is False


def test_d3096_out_of_memory_is_recorded_as_not_runnable(tmp_path):
    result = wheels.run_upstream_test(fake_upstream(tmp_path, broken={2048}, oom={3096}))
    assert result["ok"] is True
    assert result["not_runnable"] == ["check_gradient_numerical(D=3096)"]
    [d3096] = result["separate_runs"]
    assert d3096["not_runnable"]["exception"] == "OutOfMemoryError"
    assert d3096["lines"] == []


def test_out_of_memory_elsewhere_is_still_a_failure(tmp_path):
    result = wheels.run_upstream_test(fake_upstream(tmp_path, oom={1025}))
    assert result["ok"] is False
    assert "separate_runs" not in result
