"""The Mask2Former adapter end to end on a tiny synthetic PhenoBench, on CPU.

Runs where detectron2, the Mask2Former submodule, panopticapi and the devkit are available: on
molab after ``cropweed-kd wheels install``, or on a laptop with CROPWEED_KD_DETECTRON2_SRC (see
``conftest.py``). The model is the recipe's R50 Mask2Former from random weights on 128x128 tiles,
so the scores mean nothing; what is checked is the plumbing: the authors' trainer runs with the
PhenoBench loader and evaluator, the best checkpoint is scored, the scores agree with the devkit,
its test predictions pass the official submission validator, and its weights are saved in fp32.
"""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("detectron2")
pytest.importorskip("panopticapi")
pytest.importorskip("phenobench.evaluation.evaluate_semantics")

from cropweed_kd.data import schema
from cropweed_kd.frameworks.detectron2 import mask2former as m2f
from cropweed_kd.utils.io import write_png

pytestmark = [pytest.mark.detectron2, pytest.mark.eval, pytest.mark.filterwarnings("ignore")]

SIZE = 128
TINY = [
    "SOLVER.AMP.ENABLED", "False",
    "INPUT.IMAGE_SIZE", str(SIZE),
    "MODEL.MASK_FORMER.TRAIN_NUM_POINTS", "1024",
]  # fmt: skip


def write_tiles(root: Path, split: str, n: int, rng: np.random.Generator, labels: bool = True) -> None:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    for k in range(n):
        name = f"{split}_{k:02d}.png"
        sem = np.zeros((SIZE, SIZE), np.uint16)
        inst = np.zeros((SIZE, SIZE), np.uint16)
        vis = np.zeros((SIZE, SIZE), np.uint8)
        for plant in range(int(rng.integers(1, 6))):
            cy, cx, r = rng.uniform(0, SIZE), rng.uniform(0, SIZE), rng.uniform(5, 20)
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
            cls = int(rng.integers(1, 3))
            visible = int(rng.choice([255, 255, 60]))
            sem[mask] = cls if visible >= 128 else cls + 2
            inst[mask] = 10 + plant
            vis[mask] = visible
        image = rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)
        image[sem > 0, 1] = 200
        from PIL import Image

        out = root / split / schema.IMAGES / name
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(out)
        if not labels:  # the hidden test split
            continue
        write_png(root / split / schema.SEMANTICS / name, sem)
        write_png(root / split / schema.PLANT_INSTANCES / name, inst)
        write_png(root / split / schema.PLANT_VISIBILITY / name, vis)


@pytest.fixture
def tiny_phenobench(tmp_path: Path) -> Path:
    rng = np.random.default_rng(0)
    root = tmp_path / "phenobench"
    write_tiles(root, "train", 6, rng)
    write_tiles(root, "val", 3, rng)
    write_tiles(root, "test", 2, rng, labels=False)
    return root


def settings(root: Path, out: Path, **kw: object) -> m2f.Settings:
    base: dict[str, object] = {
        "data_root": root,
        "out_dir": out,
        "seed": 0,
        "ims_per_batch": 2,
        "num_workers": 0,
        "test_size": SIZE,
        "weights": "",
        "device": "cpu",
        "opts": list(TINY),
    }
    return m2f.Settings(**(base | kw))  # type: ignore[arg-type]


def test_train_keeps_best_and_last_and_scores_like_the_devkit(tiny_phenobench, tmp_path):
    out = tmp_path / "run"
    # 14 is the shortest schedule whose second LR step (0.963 x 14 = 13.5 -> 13) is before the end
    summary = m2f.train(settings(tiny_phenobench, out, max_iter=14, eval_period=7))
    assert summary["status"] == "finished"
    assert [e["steps"] for e in summary["evaluations"]] == [7, 14]
    assert summary["best"]["steps"] in (7, 14)
    assert summary["solver"]["steps"] == list(m2f.scaled_steps(14)) == [12, 13]
    assert any("vertical=True" in a for a in summary["augmentations"])
    assert summary["val_best"]["agreement"]["ok"], summary["val_best"]
    assert summary["data"][m2f.TRAIN]["images"] == 6
    for name in ("model_best.pth", "model_final.pth", "per_image.parquet", "summary.json", "config.yaml"):
        assert (out / name).exists(), name
    assert not list(out.glob("model_0*.pth"))  # no periodic checkpoints
    assert len(list((out / "predictions" / "val_best" / schema.SEMANTICS).glob("*.png"))) == 3
    assert "errors" not in summary, summary.get("errors")
    assert m2f.train_ok(summary)

    # The Codabench submission: every test image in both folders, accepted by the official validator.
    assert summary["data"][m2f.TEST] == {"split": "test", "images": 2, "labels": None}
    assert summary["submission"]["images"] == 2
    assert summary["submission"]["validator"]["ok"], summary["submission"]["validator"]
    with zipfile.ZipFile(out / m2f.SUBMISSION_ZIP) as archive:
        assert sorted(archive.namelist()) == sorted(
            [f"{folder}/" for folder in ("semantics", "plant_instances")]
            + [f"{folder}/test_{k:02d}.png" for folder in ("semantics", "plant_instances") for k in range(2)]
        )
    with zipfile.ZipFile(out / m2f.VAL_PREDICTIONS_ZIP) as archive:
        assert len([n for n in archive.namelist() if n.endswith(".png")]) == 6

    # The fp32 weights reproduce the val scores of the checkpoint they come from.
    info = summary["weights_out"]
    assert info["all_floating_fp32"] and info["checkpoint"] == "model_best.pth"
    assert (out / m2f.WEIGHTS_FILE).stat().st_size == info["bytes"]
    assert (out / m2f.WEIGHTS_INFO).exists()
    source = m2f.mask2former_dir()
    cfg = m2f.build_cfg(settings(tiny_phenobench, out, max_iter=14, eval_period=7), source)
    trainer_cls = m2f.make_trainer(m2f.load_train_net(source), tiny_phenobench)
    model = m2f.load_model(cfg, trainer_cls, out / m2f.WEIGHTS_FILE)
    again, _ = m2f.evaluate_val(cfg, trainer_cls, model, tiny_phenobench, tmp_path / "again")
    first = summary["val_best"]["metrics"]
    assert {k: again[k] for k in first if k != "eval_seconds"} == {
        k: v for k, v in first.items() if k != "eval_seconds"
    }


def test_probe_reports_determinism_speed_and_agreement(tiny_phenobench, tmp_path):
    # Spawned workers (Windows) do not inherit the CPU stubs of conftest.py; molab forks them.
    workers = (0, 0) if sys.platform == "win32" and os.environ.get("CROPWEED_KD_DETECTRON2_SRC") else (0, 3)
    report = m2f.probe(
        settings(tiny_phenobench, tmp_path / "probe"), iters=3, eval_images=2, compare_workers=workers
    )
    assert report["loader_check"]["same"] is True
    assert report["eval"]["agreement"]["ok"], report["eval"]
    assert report["train"]["iterations"] == 3
    assert report["ok"] is True


def test_schedule_is_the_phenobench_baseline_length():
    assert m2f.one_x_iters(8) == 50_000  # the baseline's own batch
    assert m2f.one_x_iters(16) == 25_000  # 400,000 images = 284 epochs of 1,407
    assert m2f.scaled_steps(25_000) == (22_222, 24_074)  # 0.8889 and 0.9630 of the schedule
    assert m2f.eval_period_for(25_000) == 2_500
