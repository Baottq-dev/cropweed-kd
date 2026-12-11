"""GPU smoke checks for a fresh molab session.

    cropweed-kd smoke --out smoke_env.json

Each check is independent and records its own error, so one failure does not hide the
others. The checks answer the questions the plan leaves open before P1:

- is the session the expected GPU, driver and torch build (sm_120 in the arch list);
- does bf16 autocast give a real speed-up over fp32 and TF32, with a sane error;
- does ``torch.compile`` work on this image (Triton, inductor) and how long it takes;
- does SDPA pick a fused attention kernel.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from cropweed_kd.runtime import run_info


def _guard(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        return {"ok": True, **fn()}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=3)}


def _time_cuda(fn: Callable[[], Any], repeats: int = 20) -> float:
    import torch

    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats


def check_matmul(n: int = 8192) -> dict[str, Any]:
    import torch

    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    flops = 2 * n**3
    out: dict[str, Any] = {"n": n}

    torch.backends.cuda.matmul.allow_tf32 = False
    ref = a.double() @ b.double()
    out["fp32_tflops"] = round(flops / _time_cuda(lambda: a @ b) / 1e12, 1)
    torch.backends.cuda.matmul.allow_tf32 = True
    out["tf32_tflops"] = round(flops / _time_cuda(lambda: a @ b) / 1e12, 1)
    torch.backends.cuda.matmul.allow_tf32 = False
    a16, b16 = a.bfloat16(), b.bfloat16()
    out["bf16_tflops"] = round(flops / _time_cuda(lambda: a16 @ b16) / 1e12, 1)
    rel = ((a16 @ b16).double() - ref).norm() / ref.norm()
    out["bf16_rel_error"] = float(f"{rel.item():.2e}")
    return out


def check_compile() -> dict[str, Any]:
    import torch
    from torch import nn

    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.GELU(),
        nn.Conv2d(64, 64, 3, padding=1),
        nn.GELU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 10),
    ).cuda()
    x = torch.randn(32, 3, 256, 256, device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        eager = model(x).float()
        compiled = torch.compile(model)
        start = time.perf_counter()
        first = compiled(x).float()
        torch.cuda.synchronize()
        compile_s = time.perf_counter() - start
        t_eager = _time_cuda(lambda: model(x))
        t_comp = _time_cuda(lambda: compiled(x))
    return {
        "compile_seconds": round(compile_s, 1),
        "speedup": round(t_eager / t_comp, 2),
        "max_abs_diff": float(f"{(eager - first).abs().max().item():.2e}"),
    }


def check_sdpa() -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    q, k, v = (torch.randn(8, 16, 4096, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    out: dict[str, Any] = {}
    for name, backend in (
        ("flash", SDPBackend.FLASH_ATTENTION),
        ("efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("cudnn", SDPBackend.CUDNN_ATTENTION),
        ("math", SDPBackend.MATH),
    ):
        try:
            with sdpa_kernel(backend):
                seconds = _time_cuda(lambda: F.scaled_dot_product_attention(q, k, v), repeats=10)
            out[f"{name}_ms"] = round(seconds * 1e3, 2)
        except RuntimeError as exc:
            out[f"{name}_ms"] = f"unavailable: {str(exc).splitlines()[0][:120]}"
    return out


def run(work_dir: str | None = None) -> dict[str, Any]:
    report: dict[str, Any] = {"env": run_info.collect(work_dir)}
    torch_ok = (report["env"]["torch"] or {}).get("cuda_available")
    if not torch_ok:
        report["checks"] = {"skipped": "no CUDA device visible to torch"}
        return report
    report["checks"] = {
        "matmul": _guard(check_matmul),
        "compile": _guard(check_compile),
        "sdpa": _guard(check_sdpa),
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cropweed-kd smoke", description="GPU smoke checks.")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--work", help="folder whose free disk space to report")
    args = parser.parse_args(argv)
    report = run(args.work)
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    checks = report.get("checks", {})
    failed = [k for k, v in checks.items() if isinstance(v, dict) and not v.get("ok", True)]
    return 1 if failed or "skipped" in checks else 0


if __name__ == "__main__":
    sys.exit(main())
