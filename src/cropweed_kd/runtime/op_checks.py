"""Numerical checks of the compiled extensions, run right after building or installing them.

    python -m cropweed_kd.runtime.op_checks --msda-ops <Mask2Former>/mask2former/modeling/pixel_decoder/ops

- ``MultiScaleDeformableAttention``: forward output and the gradients for value, sampling
  locations and attention weights, compared in fp32 with ``ms_deform_attn_core_pytorch``. That
  reference is loaded from the original repository's ``functions/ms_deform_attn_func.py``, not
  re-implemented here. The pass mark is a max absolute error below 1e-4.
- ``detectron2._C``: the kernels detectron2 compiles itself (rotated box IoU, rotated NMS,
  rotated ROIAlign) give the same result on GPU as on CPU. Axis-aligned NMS and ROIAlign come
  from torchvision and are not part of this build.

Each check records its own error, so one failure does not hide the other.
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import json
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

MSDA_TOLERANCE = 1e-4
D2_TOLERANCE = 1e-4


def _guard(fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    try:
        result = fn()
        return {"ok": bool(result.pop("passed")), **result}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=4)}


def load_msda_reference(ops_dir: Path) -> ModuleType:
    """Load ``functions/ms_deform_attn_func.py`` from the original source tree as a module.

    Loading the file directly avoids ``mask2former/__init__.py``, which imports detectron2
    configs and the whole model zoo; the file itself needs only torch and the compiled op.
    """
    path = ops_dir / "functions" / "ms_deform_attn_func.py"
    spec = importlib.util.spec_from_file_location("_upstream_ms_deform_attn_func", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_msdeformattn(ops_dir: Path) -> dict[str, Any]:
    import torch

    ref = load_msda_reference(ops_dir)
    device = torch.device("cuda")
    torch.manual_seed(0)
    # Sizes of Mask2Former's pixel decoder: 8 heads x 32 channels, 3 levels, 4 points.
    batch, heads, channels, queries, points = 2, 8, 32, 300, 4
    shapes = torch.as_tensor([(32, 32), (16, 16), (8, 8)], dtype=torch.long, device=device)
    level_start = torch.cat((shapes.new_zeros((1,)), shapes.prod(1).cumsum(0)[:-1]))
    length, levels = int(shapes.prod(1).sum()), shapes.shape[0]

    value = torch.rand(batch, length, heads, channels, device=device, requires_grad=True)
    locations = torch.rand(batch, queries, heads, levels, points, 2, device=device, requires_grad=True)
    weights = torch.rand(batch, queries, heads, levels, points, device=device) + 1e-5
    weights = (weights / weights.sum((-1, -2), keepdim=True)).detach().requires_grad_()
    grad_out = torch.rand(batch, queries, heads * channels, device=device)
    inputs = (value, locations, weights)

    out_cuda = ref.MSDeformAttnFunction.apply(value, shapes, level_start, locations, weights, 128)
    grads_cuda = torch.autograd.grad(out_cuda, inputs, grad_out)
    out_ref = ref.ms_deform_attn_core_pytorch(value, shapes, locations, weights)
    grads_ref = torch.autograd.grad(out_ref, inputs, grad_out)

    names = ["output", "grad_value", "grad_sampling_locations", "grad_attention_weights"]
    pairs = zip(names, (out_cuda, *grads_cuda), (out_ref, *grads_ref), strict=True)
    errors = {name: float((a - b).abs().max()) for name, a, b in pairs}
    return {
        "passed": all(e < MSDA_TOLERANCE for e in errors.values()),
        "dtype": "float32",
        "tolerance": MSDA_TOLERANCE,
        "max_abs_err": errors,
    }


def load_detectron2_extension() -> ModuleType:
    """Load ``detectron2._C`` without running ``detectron2/__init__.py``.

    That ``__init__`` imports fvcore and PyYAML; this check is about the compiled binary only.
    Loading the extension registers its ``torch.ops.detectron2`` kernels.
    """
    import torch  # noqa: F401  (the extension links against libtorch)

    spec = importlib.util.find_spec("detectron2")
    if spec is None or not spec.submodule_search_locations:
        raise ImportError("detectron2 is not installed")
    package = Path(next(iter(spec.submodule_search_locations)))
    binaries = sorted(package.glob("_C*.so")) + sorted(package.glob("_C*.pyd"))
    if not binaries:
        raise ImportError(f"no compiled _C extension in {package}")
    loader = importlib.machinery.ExtensionFileLoader("detectron2._C", str(binaries[0]))
    ext_spec = importlib.util.spec_from_loader("detectron2._C", loader)
    if ext_spec is None:
        raise ImportError(f"cannot load {binaries[0]}")
    module = importlib.util.module_from_spec(ext_spec)
    loader.exec_module(module)
    return module


def _rotated_boxes(n: int, span: float, generator: Any) -> Any:
    import torch

    xy = torch.rand(n, 2, generator=generator) * span
    wh = torch.rand(n, 2, generator=generator) * 35 + 5
    angle = torch.rand(n, 1, generator=generator) * 360 - 180
    return torch.cat([xy, wh, angle], dim=1)


def check_detectron2() -> dict[str, Any]:
    import torch

    ext = load_detectron2_extension()
    ops = torch.ops.detectron2
    gen = torch.Generator().manual_seed(0)

    boxes1, boxes2 = _rotated_boxes(64, 100, gen), _rotated_boxes(48, 100, gen)
    iou_err = float(
        (ops.box_iou_rotated(boxes1.cuda(), boxes2.cuda()).cpu() - ops.box_iou_rotated(boxes1, boxes2))
        .abs()
        .max()
    )

    boxes, scores = _rotated_boxes(300, 60, gen), torch.rand(300, generator=gen)
    keep_gpu = ops.nms_rotated(boxes.cuda(), scores.cuda(), 0.5).cpu()
    keep_cpu = ops.nms_rotated(boxes, scores, 0.5)
    nms_equal = bool(torch.equal(keep_gpu, keep_cpu))

    features = torch.rand(2, 16, 32, 32, generator=gen)
    rois = torch.cat(
        [torch.randint(0, 2, (40, 1), generator=gen).float(), _rotated_boxes(40, 24, gen)], dim=1
    )
    rois[:, 1:3] += 4
    rois[:, 3:5] = rois[:, 3:5] / 3
    align_gpu = ops.roi_align_rotated_forward(features.cuda(), rois.cuda(), 1.0, 7, 7, 2).cpu()
    align_err = float((align_gpu - ops.roi_align_rotated_forward(features, rois, 1.0, 7, 7, 2)).abs().max())

    return {
        "passed": bool(ext.has_cuda()) and nms_equal and iou_err < D2_TOLERANCE and align_err < D2_TOLERANCE,
        "has_cuda": bool(ext.has_cuda()),
        "cuda_version": ext.get_cuda_version(),
        "compiler": ext.get_compiler_version(),
        "box_iou_rotated_max_abs_err": iou_err,
        "nms_rotated_equal": nms_equal,
        "nms_rotated_kept": int(keep_cpu.numel()),
        "roi_align_rotated_max_abs_err": align_err,
        "tolerance": D2_TOLERANCE,
    }


def run(msda_ops: Path) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        return {"ok": False, "error": "no CUDA device visible to torch"}
    report: dict[str, Any] = {
        "msdeformattn": _guard(lambda: check_msdeformattn(msda_ops)),
        "detectron2": _guard(check_detectron2),
    }
    report["ok"] = all(v["ok"] for v in report.values())
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the compiled detectron2 and MSDeformAttn extensions.")
    parser.add_argument("--msda-ops", type=Path, required=True, help="the original Mask2Former ops folder")
    parser.add_argument("--json", type=Path, help="write the report here")
    args = parser.parse_args(argv)
    report = run(args.msda_ops)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
