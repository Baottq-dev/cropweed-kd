"""detectron2 ``DatasetEvaluator``s for Mask2Former's panoptic output on PhenoBench.

``PhenoBenchEvaluator`` converts each prediction to the PhenoBench maps
(``convert.from_panoptic``), optionally writes them as the PNGs ``phenobench-eval`` reads, and
feeds ``eval.panoptic``, whose numbers are identical to the devkit's. The metric maps stay on the
model's device; the float steps of the metric run on the CPU exactly as in the devkit.

``PredictionWriter`` only writes the PNGs, for images without labels (the hidden test split).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from detectron2.evaluation import DatasetEvaluator

from cropweed_kd.data import schema
from cropweed_kd.eval.panoptic import PhenoBenchMetrics, Prediction, load_ground_truth
from cropweed_kd.frameworks.detectron2.convert import from_panoptic
from cropweed_kd.utils.io import write_png

KEY = "phenobench"
EXPORT_KEY = "phenobench_export"


def _maps(output: dict[str, Any]) -> tuple[Any, Any]:
    """The PhenoBench semantics and plant instances (uint16 numpy) of one panoptic output."""
    segment_ids, segments = output["panoptic_seg"]
    return from_panoptic(segment_ids.cpu().numpy(), segments)


class PredictionWriter(DatasetEvaluator):
    """Write ``<export_dir>/semantics/<name>`` and ``plant_instances/<name>``; score nothing."""

    def __init__(self, export_dir: Path) -> None:
        self.export_dir = Path(export_dir)
        self.names: list[str] = []
        self._started = time.monotonic()

    def reset(self) -> None:
        self.names = []
        self._started = time.monotonic()

    def process(self, inputs: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> None:
        for inp, out in zip(inputs, outputs, strict=True):
            name = Path(inp["file_name"]).name
            semantics, instances = _maps(out)
            write_png(self.export_dir / schema.SEMANTICS / name, semantics)
            write_png(self.export_dir / schema.PLANT_INSTANCES / name, instances)
            self.names.append(name)

    def evaluate(self) -> dict[str, dict[str, float]]:
        return {EXPORT_KEY: {"images": float(len(self.names)), "seconds": time.monotonic() - self._started}}


class PhenoBenchEvaluator(DatasetEvaluator):
    def __init__(self, gt_root: Path, split: str, export_dir: Path | None = None) -> None:
        self.gt_root = Path(gt_root)
        self.split = split
        self.export_dir = export_dir
        self.metrics = PhenoBenchMetrics()
        self._started = time.monotonic()

    def reset(self) -> None:
        self.metrics = PhenoBenchMetrics()
        self._started = time.monotonic()

    def process(self, inputs: list[dict[str, Any]], outputs: list[dict[str, Any]]) -> None:
        for inp, out in zip(inputs, outputs, strict=True):
            name = Path(inp["file_name"]).name
            device = out["panoptic_seg"][0].device
            semantics, instances = _maps(out)
            if self.export_dir is not None:
                write_png(self.export_dir / schema.SEMANTICS / name, semantics)
                write_png(self.export_dir / schema.PLANT_INSTANCES / name, instances)
            gt = load_ground_truth(self.gt_root, self.split, name)
            gt.semantics = gt.semantics.to(device)
            gt.plant_instances = gt.plant_instances.to(device)
            gt.plant_visibility = gt.plant_visibility.to(device)
            pred = Prediction(
                semantics=torch.from_numpy(semantics.astype("int64")).to(device),
                plant_instances=torch.from_numpy(instances.astype("int64")).to(device),
            )
            self.metrics.update(name, gt, pred)

    def evaluate(self) -> dict[str, dict[str, float]]:
        results = self.metrics.compute()
        results["eval_seconds"] = time.monotonic() - self._started
        return {KEY: results}
