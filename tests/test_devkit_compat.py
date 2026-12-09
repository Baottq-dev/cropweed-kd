"""The converted layout must be read correctly by the official PhenoBench devkit.

With the ground truth itself as prediction, every official metric has to be 100. This
catches wrong bit depths: the devkit divides 8-bit maps by 255 and keeps 16-bit maps.
"""

from __future__ import annotations

import pytest

pytest.importorskip("phenobench.evaluation.evaluate_semantics")

from phenobench.evaluation.evaluate_leaf_instance_masks_panoptic import evaluate_leaf_instances
from phenobench.evaluation.evaluate_plant_instance_masks_panoptic import evaluate_plant_instances
from phenobench.evaluation.evaluate_semantics import evaluate_semantics

from cropweed_kd.data import schema
from cropweed_kd.data.convert import phenobench_fiftyone as conv
from cropweed_kd.utils.io import read_png, write_png

pytestmark = [pytest.mark.eval, pytest.mark.filterwarnings("ignore::UserWarning")]


def test_ground_truth_as_prediction_scores_100(synthetic_export, tmp_path):
    src, _ = synthetic_export
    root = tmp_path / "phenobench"
    conv.convert(src, root, splits=("train",))
    pred = tmp_path / "pred"
    for p in (root / "train" / schema.SEMANTICS).iterdir():
        sem = read_png(p).copy()
        sem[sem == schema.SemanticClass.PARTIAL_CROP] = schema.SemanticClass.CROP
        sem[sem == schema.SemanticClass.PARTIAL_WEED] = schema.SemanticClass.WEED
        write_png(pred / schema.SEMANTICS / p.name, sem)
        for folder in (schema.PLANT_INSTANCES, schema.LEAF_INSTANCES):
            write_png(pred / folder / p.name, read_png(root / "train" / folder / p.name))

    args = {"phenobench_dir": root, "prediction_dir": pred, "split": "train", "export": tmp_path / "export"}
    sem = evaluate_semantics(dict(args))
    assert sem["mIoU"] == pytest.approx(100.0)
    plants = evaluate_plant_instances(dict(args))
    assert plants["plants_pq"] == pytest.approx(100.0)
    leaves = evaluate_leaf_instances(dict(args))
    assert leaves["leaves_pq"] == pytest.approx(100.0)
