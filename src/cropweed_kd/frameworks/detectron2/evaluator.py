"""A detectron2 ``DatasetEvaluator`` that scores Mask2Former's panoptic output on PhenoBench.

It converts each prediction to the PhenoBench maps (``convert.from_panoptic``), optionally
writes them as the PNGs ``phenobench-eval`` reads, and feeds ``eval.panoptic``, whose numbers
are identical to the devkit's. The metric maps stay on the model's device; the float steps of
the metric run on the CPU exactly as in the devkit.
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
            segment_ids, segments = out["panoptic_seg"]
            device = segment_ids.device
            semantics, instances = from_panoptic(segment_ids.cpu().numpy(), segments)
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
