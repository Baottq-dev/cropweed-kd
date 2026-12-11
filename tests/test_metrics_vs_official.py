"""cropweed-kd metrics against the official devkit, number for number.

The devkit rounds what it returns to two decimals; ``round`` is replaced inside its modules so
that the unrounded values can be compared. The synthetic scenes cover the cases where the rules
matter: partial plants at the visibility boundary (127 and 128), predictions mostly inside a
partial plant, splits, merges, class swaps, mixed semantics inside one predicted instance,
predicted classes absent from the ground truth, and images without plants.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from cropweed_kd.data import schema
from cropweed_kd.eval import panoptic
from cropweed_kd.eval.official import compare, rounded
from cropweed_kd.utils.io import read_png, write_png

devkit = pytest.importorskip("phenobench.evaluation.evaluate_semantics")

from phenobench.evaluation import evaluate_leaf_instance_masks_panoptic as devkit_leaves  # noqa: E402
from phenobench.evaluation import evaluate_plant_instance_masks_panoptic as devkit_plants  # noqa: E402
from phenobench.evaluation import evaluate_semantics as devkit_semantics  # noqa: E402

pytestmark = [pytest.mark.eval, pytest.mark.filterwarnings("ignore::UserWarning")]

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_VAL = REPO_ROOT / "data" / "processed" / "phenobench"
SIZE = 96
CROP, WEED = int(schema.SemanticClass.CROP), int(schema.SemanticClass.WEED)
PARTIAL = {CROP: int(schema.SemanticClass.PARTIAL_CROP), WEED: int(schema.SemanticClass.PARTIAL_WEED)}


# ---------------------------------------------------------------- synthetic scenes


def _disc(cy: float, cx: float, ry: float, rx: float) -> np.ndarray:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0


def make_scene(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Plants painted in order (later ones cover earlier ones), each split into leaves."""
    sem = np.zeros((SIZE, SIZE), np.uint16)
    pid = np.zeros((SIZE, SIZE), np.uint16)
    pvis = np.zeros((SIZE, SIZE), np.uint8)
    lid = np.zeros((SIZE, SIZE), np.uint16)
    lvis = np.zeros((SIZE, SIZE), np.uint8)
    n_plants = int(rng.integers(0, 9))
    next_leaf = int(rng.integers(1, 500))
    for k in range(n_plants):
        cls = CROP if rng.random() < 0.55 else WEED
        vis = int(rng.choice([255, 255, 200, 128, 127, 60, 0]))
        mask = _disc(
            rng.uniform(-5, SIZE + 5), rng.uniform(-5, SIZE + 5), rng.uniform(3, 16), rng.uniform(3, 16)
        )
        if not mask.any():
            continue
        plant_id = 100 + 7 * k + int(rng.integers(0, 5))
        pid[mask] = plant_id
        sem[mask] = cls if vis >= panoptic.VISIBLE_FROM else PARTIAL[cls]
        pvis[mask] = vis
        ys, xs = np.nonzero(mask)
        cy, cx = ys.mean(), xs.mean()
        angle = np.arctan2(np.mgrid[:SIZE, :SIZE][0] - cy, np.mgrid[:SIZE, :SIZE][1] - cx)
        n_leaves = int(rng.integers(1, 4))
        sector = np.floor((angle + np.pi) / (2 * np.pi) * n_leaves).clip(0, n_leaves - 1)
        for s in range(n_leaves):
            leaf = mask & (sector == s)
            if leaf.any():
                lid[leaf] = next_leaf
                lvis[leaf] = int(rng.choice([255, 180, 128, 127, 30]))
                next_leaf += int(rng.integers(1, 4))
    return {"sem": sem, "pid": pid, "pvis": pvis, "lid": lid, "lvis": lvis}


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    return np.roll(np.roll(mask, dy, axis=0), dx, axis=1)


def perturb(scene: dict[str, np.ndarray], rng: np.random.Generator, key: str) -> np.ndarray:
    """A plausible but imperfect instance map derived from the ground truth one."""
    gt = scene[key]
    out = np.zeros_like(gt)
    ids = [int(i) for i in np.unique(gt) if i]
    new_id = int(rng.integers(1, 30000))
    for inst in ids:
        mask = gt == inst
        op = rng.choice(["keep", "shift", "drop", "split", "erode"], p=[0.35, 0.25, 0.1, 0.15, 0.15])
        if op == "drop":
            continue
        if op == "shift":
            mask = _shift(mask, int(rng.integers(-3, 4)), int(rng.integers(-3, 4)))
        if op == "erode":
            mask = mask & _shift(mask, 1, 0) & _shift(mask, -1, 0) & _shift(mask, 0, 1)
        if op == "split":
            ys, xs = np.nonzero(mask)
            if len(ys):
                half = mask & (np.mgrid[:SIZE, :SIZE][1] < np.median(xs))
                out[mask & ~half] = new_id
                new_id += int(rng.integers(1, 50))
                mask = half
        out[mask] = new_id
        new_id += int(rng.integers(1, 50))
    if len(ids) >= 2 and rng.random() < 0.5:  # merge two instances
        a, b = rng.choice(ids, size=2, replace=False)
        merged = (gt == a) | (gt == b)
        out[merged] = new_id
        new_id += 1
    for _ in range(int(rng.integers(0, 3))):  # false positives
        blob = _disc(rng.uniform(0, SIZE), rng.uniform(0, SIZE), rng.uniform(2, 6), rng.uniform(2, 6))
        out[blob & (out == 0)] = new_id
        new_id += int(rng.integers(1, 50))
    return out


def predicted_semantics(
    scene: dict[str, np.ndarray], inst: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Class per predicted instance, with swaps, mixed instances and class pixels without id."""
    sem = np.zeros_like(scene["sem"])
    folded = scene["sem"].copy()
    for cls, part in PARTIAL.items():
        folded[folded == part] = cls
    for i in np.unique(inst):
        if not i:
            continue
        mask = inst == i
        votes = folded[mask]
        cls = (
            int(np.bincount(votes, minlength=3)[1:].argmax()) + 1 if votes.any() else int(rng.integers(1, 3))
        )
        if rng.random() < 0.15:
            cls = 3 - cls
        sem[mask] = cls
        if rng.random() < 0.15:  # part of the instance gets the other class
            sem[mask & (np.mgrid[:SIZE, :SIZE][0] % 2 == 0)] = 3 - cls
    stray = _disc(rng.uniform(0, SIZE), rng.uniform(0, SIZE), 3, 3) & (inst == 0)
    sem[stray] = int(rng.integers(1, 3))
    return sem


def write_dataset(root: Path, pred: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    gt_dir = root / "val"
    for k in range(n):
        name = f"img_{k:03d}.png"
        scene = make_scene(rng)
        write_png(gt_dir / schema.IMAGES / name, np.zeros((SIZE, SIZE), np.uint8))
        write_png(gt_dir / schema.SEMANTICS / name, scene["sem"])
        write_png(gt_dir / schema.PLANT_INSTANCES / name, scene["pid"])
        write_png(gt_dir / schema.PLANT_VISIBILITY / name, scene["pvis"])
        write_png(gt_dir / schema.LEAF_INSTANCES / name, scene["lid"])
        write_png(gt_dir / schema.LEAF_VISIBILITY / name, scene["lvis"])

        plant_pred = perturb(scene, rng, "pid")
        # a prediction lying mostly inside a partial plant, when there is one
        partial = np.isin(scene["sem"], list(PARTIAL.values()))
        if partial.any():
            ys, xs = np.nonzero(partial)
            j = int(rng.integers(0, len(ys)))
            blob = _disc(ys[j], xs[j], 2, 2)
            plant_pred[blob] = 60001
        write_png(pred / schema.PLANT_INSTANCES / name, plant_pred.astype(np.uint16))
        write_png(pred / schema.SEMANTICS / name, predicted_semantics(scene, plant_pred, rng))
        write_png(pred / schema.LEAF_INSTANCES / name, perturb(scene, rng, "lid").astype(np.uint16))


@pytest.fixture
def unrounded_devkit(monkeypatch):
    """The devkit's evaluation functions without their final rounding to two decimals."""
    for module in (devkit_semantics, devkit_plants, devkit_leaves):
        monkeypatch.setattr(module, "round", lambda x, ndigits=None: x, raising=False)


def official_unrounded(root: Path, pred: Path) -> dict[str, float]:
    args = {"phenobench_dir": root, "prediction_dir": pred, "split": "val"}
    sem = devkit_semantics.evaluate_semantics(dict(args))
    plants = devkit_plants.evaluate_plant_instances(dict(args))
    leaves = devkit_leaves.evaluate_leaf_instances(dict(args))
    out = {
        "iou_soil": sem["soil"],
        "iou_crop": sem["crop"],
        "iou_weed": sem["weed"],
        "miou": sem["mIoU"],
        "pq_plants": plants["plants_pq"],
        "pq_leaf": leaves["leaves_pq"],
    }
    for cls, res in plants["plants_cls"].items():
        out[{CROP: "pq_crop", WEED: "pq_weed"}.get(cls, f"pq_class{cls}")] = res["pq"]
    return out


# ---------------------------------------------------------------- tests


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_identical_to_the_devkit_on_synthetic_scenes(tmp_path, unrounded_devkit, seed):
    root, pred = tmp_path / "gt", tmp_path / "pred"
    write_dataset(root, pred, n=24, seed=seed)
    official = official_unrounded(root, pred)
    ours = panoptic.evaluate_dir(root, "val", pred, plants=True, leaves=True).compute()
    for key, value in official.items():
        assert ours[key] == value, key  # same float32 steps, so not just close: equal


def test_ground_truth_as_prediction_scores_100(tmp_path):
    root, pred = tmp_path / "gt", tmp_path / "pred"
    write_dataset(root, pred, n=12, seed=5)
    for name in (p.name for p in (root / "val" / schema.SEMANTICS).iterdir()):
        sem = read_png(root / "val" / schema.SEMANTICS / name)
        write_png(pred / schema.SEMANTICS / name, sem)
        for sub in (schema.PLANT_INSTANCES, schema.LEAF_INSTANCES):
            shutil.copy(root / "val" / sub / name, pred / sub / name)
    ours = panoptic.evaluate_dir(root, "val", pred, plants=True, leaves=True).compute()
    for key in ("iou_soil", "iou_crop", "iou_weed", "miou", "pq_crop", "pq_weed", "pq_plus", "pq_leaf"):
        assert ours[key] == pytest.approx(100.0), key


def test_rounded_report_matches_what_phenobench_eval_prints(tmp_path):
    root, pred = tmp_path / "gt", tmp_path / "pred"
    write_dataset(root, pred, n=16, seed=9)
    from cropweed_kd.eval.official import run_official

    official = run_official(root, "val", pred, plants=True, leaves=True)
    ours = panoptic.evaluate_dir(root, "val", pred, plants=True, leaves=True).compute()
    result = compare(ours, official)
    assert result["ok"], result
    assert {"pq_plus", "pq_crop", "pq_weed", "iou_soil", "pq_leaf"} <= set(result["compared"])
    assert rounded(ours)["pq_plus"] == official["pq_plus"]


def test_per_image_rows(tmp_path):
    root, pred = tmp_path / "gt", tmp_path / "pred"
    write_dataset(root, pred, n=6, seed=11)
    metrics = panoptic.evaluate_dir(root, "val", pred, plants=True, leaves=True)
    rows = metrics.rows()
    assert [r["name"] for r in rows] == sorted(r["name"] for r in rows)
    assert all(sum(v for k, v in r.items() if k.startswith("px_")) == SIZE * SIZE for r in rows)


def test_visibility_must_be_constant_per_instance():
    inst = torch.tensor([[1, 1], [0, 0]])
    vis = torch.tensor([[255, 100], [0, 0]])
    with pytest.raises(ValueError, match="constant"):
        panoptic.filter_partial(inst * 0, inst, inst, inst, vis)


@pytest.mark.localdata
def test_identical_to_the_devkit_on_real_validation_images(tmp_path, unrounded_devkit):
    """40 real val images: ground truth with eroded masks, dropped instances and swapped classes."""
    if not (LOCAL_VAL / "val" / schema.SEMANTICS).is_dir():
        pytest.skip("converted PhenoBench not found under data/processed/phenobench")
    names = sorted(p.name for p in (LOCAL_VAL / "val" / schema.SEMANTICS).glob("*.png"))[::19][:40]
    root, pred = tmp_path / "gt", tmp_path / "pred"
    rng = np.random.default_rng(0)
    for name in names:
        for sub in schema.ALL_FOLDERS:
            dst = root / "val" / sub / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(LOCAL_VAL / "val" / sub / name, dst)
        sem = read_png(LOCAL_VAL / "val" / schema.SEMANTICS / name).astype(np.int64)
        for key, sub in (("pid", schema.PLANT_INSTANCES), ("lid", schema.LEAF_INSTANCES)):
            gt = read_png(LOCAL_VAL / "val" / sub / name).astype(np.int64)
            out = np.zeros_like(gt)
            for inst in np.unique(gt):
                if not inst or rng.random() < 0.1:
                    continue
                mask = gt == inst
                if rng.random() < 0.5:
                    mask = mask & np.roll(mask, 2, axis=0) & np.roll(mask, 2, axis=1)
                out[mask] = inst
            write_png(pred / sub / name, out.astype(np.uint16))
            if key == "pid":
                pred_sem = np.where(out > 0, sem, 0)
                pred_sem[pred_sem == schema.SemanticClass.PARTIAL_CROP] = CROP
                pred_sem[pred_sem == schema.SemanticClass.PARTIAL_WEED] = WEED
                swap = np.isin(out, rng.choice(np.unique(out), size=3))
                pred_sem[swap & (pred_sem > 0)] = 3 - pred_sem[swap & (pred_sem > 0)]
                write_png(pred / schema.SEMANTICS / name, pred_sem.astype(np.uint16))
    official = official_unrounded(root, pred)
    ours = panoptic.evaluate_dir(root, "val", pred, plants=True, leaves=True).compute()
    for key, value in official.items():
        assert ours[key] == value, key


def test_evaluate_command_reports_agreement_with_the_devkit(tmp_path, capsys):
    root, pred = tmp_path / "gt", tmp_path / "pred"
    write_dataset(root, pred, n=8, seed=13)
    report, per_image = tmp_path / "report.json", tmp_path / "per_image.csv"
    args = ["--gt", str(root), "--split", "val", "--pred", str(pred), "--leaves", "--official"]
    code = panoptic.main([*args, "--report", str(report), "--per-image", str(per_image)])
    assert code == 0
    import json

    data = json.loads(report.read_text())
    assert data["agreement"]["ok"] is True
    assert "pq_plus" in data["metrics"] and "pq_plus" in data["official"]
    assert per_image.read_text().splitlines()[0].startswith("name,")
    assert len(per_image.read_text().splitlines()) == 1 + 8
