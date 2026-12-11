"""The official PhenoBench devkit (``phenobench[eval]``), called as ``phenobench-eval`` calls it.

Numbers for the paper come from here. ``run_official`` returns what the command prints for the
panoptic and leaf-instance tasks on the train or val split, rounded the same way. The test
split is scored on Codabench, not here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Keys that phenobench-eval prints, mapped to the names used in cropweed-kd reports.
ROUNDED_KEYS = ("iou_soil", "iou_crop", "iou_weed", "miou", "pq_crop", "pq_weed", "pq_plants", "pq_leaf")


def run_official(
    gt_root: Path, split: str, pred_dir: Path, plants: bool = True, leaves: bool = False
) -> dict[str, float]:
    """Run the devkit's evaluation functions on a prediction folder.

    ``pq_plus`` is computed as ``phenobench-eval --task panoptic`` prints it: from the rounded
    IoU of soil and the rounded PQ of crop and weed.
    """
    from phenobench.evaluation.evaluate_leaf_instance_masks_panoptic import evaluate_leaf_instances
    from phenobench.evaluation.evaluate_plant_instance_masks_panoptic import evaluate_plant_instances
    from phenobench.evaluation.evaluate_semantics import evaluate_semantics

    args: dict[str, Any] = {"phenobench_dir": Path(gt_root), "prediction_dir": Path(pred_dir), "split": split}
    out: dict[str, float] = {}
    if plants:
        sem = evaluate_semantics(dict(args))
        out |= {
            "iou_soil": sem["soil"],
            "iou_crop": sem["crop"],
            "iou_weed": sem["weed"],
            "miou": sem["mIoU"],
        }
        inst = evaluate_plant_instances(dict(args))
        classwise = inst["plants_cls"]
        out["pq_plants"] = inst["plants_pq"]
        out["pq_crop"] = classwise[1]["pq"]
        out["pq_weed"] = classwise[2]["pq"]
        out["pq_plus"] = round((out["iou_soil"] + out["pq_crop"] + out["pq_weed"]) / 3, 2)
    if leaves:
        out["pq_leaf"] = evaluate_leaf_instances(dict(args))["leaves_pq"]
    return out


def rounded(metrics: dict[str, float]) -> dict[str, float]:
    """cropweed-kd metrics (unrounded) rounded the way phenobench-eval prints them."""
    out = {k: round(metrics[k], 2) for k in ROUNDED_KEYS if k in metrics}
    if {"iou_soil", "pq_crop", "pq_weed"} <= out.keys():
        out["pq_plus"] = round((out["iou_soil"] + out["pq_crop"] + out["pq_weed"]) / 3, 2)
    return out


def compare(metrics: dict[str, float], official: dict[str, float]) -> dict[str, Any]:
    """Every number phenobench-eval prints must be identical after rounding."""
    ours = rounded(metrics)
    keys = sorted(official.keys() & ours.keys())
    differ = {k: {"cropweed_kd": ours[k], "official": official[k]} for k in keys if ours[k] != official[k]}
    return {"ok": bool(keys) and not differ, "compared": keys, "differ": differ}
