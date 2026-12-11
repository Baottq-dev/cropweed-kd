"""PhenoBench metrics, computed the way the official devkit computes them.

Reference: ``phenobench`` 0.1.0, ``phenobench.evaluation`` (the ``phenobench-eval`` command).

- **Semantics.** Partial crops and weeds (classes 3 and 4) count as crop and weed. IoU of soil,
  crop and weed comes from one confusion matrix over every pixel of the split.
- **Plant panoptic.** Plants that are mostly outside the tile (stored visibility below 128, that
  is visibility <= 0.5) are removed from the ground truth. A predicted instance lying more than
  half inside such a plant is ignored. Then, for every image and every class left in the ground
  truth, PQ = sum of matched IoU / (TP + FP/2 + FN/2), with a match when IoU > 0.5. The score of
  a class is the mean over the images that contain it.
- **Leaf instances.** The same with a single class taken from the instance map.

The devkit loops over every pair of instances on the CPU, which takes minutes per evaluation.
Here the overlaps come from one ``bincount`` per class, on any device. The arithmetic after that
follows the devkit step by step, on the CPU and in float32: IoU, the sum of matched IoU in the
order of prediction ids, and the running mean over images in file-name order. So the results
agree with the devkit exactly, not just approximately. ``tests/test_metrics_vs_official.py``
checks this on synthetic data and on the real validation split.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cropweed_kd.data import schema
from cropweed_kd.utils.io import read_png

# Visibility is stored as round(v * 255). The devkit keeps a plant when v > 0.5, which for the
# stored value means >= 128 (127 / 255 = 0.498 and 128 / 255 = 0.502).
VISIBLE_FROM = 128
N_SEMANTIC = 3  # soil, crop, weed after folding the partial classes


@dataclass
class GroundTruth:
    """Label maps of one image, as stored in the official layout (2-D integer tensors)."""

    semantics: torch.Tensor  # 0..4
    plant_instances: torch.Tensor
    plant_visibility: torch.Tensor  # uint8, round(v * 255), constant per plant
    leaf_instances: torch.Tensor | None = None
    leaf_visibility: torch.Tensor | None = None


@dataclass
class Prediction:
    """Predicted maps of one image, in the format the devkit reads (2-D integer tensors)."""

    semantics: torch.Tensor | None = None
    plant_instances: torch.Tensor | None = None
    leaf_instances: torch.Tensor | None = None


@dataclass
class ClassResult:
    """PQ of one class in one image, with the counts behind it."""

    pq: float  # float32 value as the devkit computes it; nan when there is nothing to count
    tp: int
    fp: int
    fn: int
    iou_sum: float


@dataclass
class ImageResult:
    name: str
    confusion: np.ndarray | None = None  # [3, 3] int64, rows = ground truth, columns = prediction
    plants: dict[int, ClassResult] = field(default_factory=dict)  # classes left in the ground truth
    leaves: ClassResult | None = None

    def row(self) -> dict[str, Any]:
        """Flat record for the per-image table used by the bootstrap statistics."""
        out: dict[str, Any] = {"name": self.name}
        if self.confusion is not None:
            for i, gt in enumerate(schema.CANONICAL_CLASSES):
                for j, pred in enumerate(schema.CANONICAL_CLASSES):
                    out[f"px_{gt}_as_{pred}"] = int(self.confusion[i, j])
        names = {int(schema.SemanticClass.CROP): "crop", int(schema.SemanticClass.WEED): "weed"}
        for cls, res in sorted(self.plants.items()):
            key = names.get(cls, f"class{cls}")
            out |= {
                f"pq_{key}": res.pq,
                f"tp_{key}": res.tp,
                f"fp_{key}": res.fp,
                f"fn_{key}": res.fn,
                f"iou_sum_{key}": res.iou_sum,
            }
        if self.leaves is not None:
            res = self.leaves
            out |= {
                "pq_leaf": res.pq,
                "tp_leaf": res.tp,
                "fp_leaf": res.fp,
                "fn_leaf": res.fn,
                "iou_sum_leaf": res.iou_sum,
            }
        return out


# ---------------------------------------------------------------- one image


def fold_partial(semantics: torch.Tensor) -> torch.Tensor:
    """Partial crop -> crop, partial weed -> weed (``convert_partial_semantics`` of the devkit)."""
    out = semantics.clone()
    out[semantics == schema.SemanticClass.PARTIAL_CROP] = schema.SemanticClass.CROP
    out[semantics == schema.SemanticClass.PARTIAL_WEED] = schema.SemanticClass.WEED
    return out


def semantic_confusion(pred: torch.Tensor, gt: torch.Tensor) -> np.ndarray:
    """[3, 3] confusion matrix after folding the partial classes, like the devkit's IoU."""
    p = fold_partial(pred).long().flatten()
    g = fold_partial(gt).long().flatten()
    if p.numel() and (int(p.max()) >= N_SEMANTIC or int(g.max()) >= N_SEMANTIC or int(p.min()) < 0):
        raise ValueError("semantic maps must hold classes 0..4")
    counts = torch.bincount(g * N_SEMANTIC + p, minlength=N_SEMANTIC * N_SEMANTIC)
    result: np.ndarray = counts.reshape(N_SEMANTIC, N_SEMANTIC).cpu().numpy().astype(np.int64)
    return result


def _partial_ids(instances: torch.Tensor, visibility: torch.Tensor) -> torch.Tensor:
    """Ids of ground-truth instances with visibility <= 0.5."""
    ids, inverse = torch.unique(instances, return_inverse=True)
    vis = visibility.to(torch.int64).flatten()
    inverse = inverse.flatten()
    low = torch.full((len(ids),), 255, dtype=torch.int64, device=vis.device)
    high = torch.zeros(len(ids), dtype=torch.int64, device=vis.device)
    low = low.scatter_reduce(0, inverse, vis, reduce="amin")
    high = high.scatter_reduce(0, inverse, vis, reduce="amax")
    labelled = ids > 0
    if bool((low != high)[labelled].any()):
        raise ValueError("visibility must be constant within each instance, as the devkit assumes")
    return ids[labelled & (high < VISIBLE_FROM)]


def filter_partial(
    pred_semantics: torch.Tensor,
    pred_instances: torch.Tensor,
    gt_semantics: torch.Tensor,
    gt_instances: torch.Tensor,
    gt_visibility: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``filter_partial_masks`` of the devkit, without changing the inputs.

    The semantics of partial ground-truth instances become 0. A predicted instance becomes
    semantics 0 when more than half of its pixels lie inside one partial instance.
    """
    partial = _partial_ids(gt_instances, gt_visibility)
    if len(partial) == 0:
        return pred_semantics, gt_semantics
    in_partial = torch.isin(gt_instances, partial)
    gt_semantics = gt_semantics.masked_fill(in_partial, 0)

    pred_ids, pred_inv = torch.unique(pred_instances, return_inverse=True)
    areas = torch.bincount(pred_inv.flatten(), minlength=len(pred_ids))
    part_ids, part_inv = torch.unique(gt_instances[in_partial], return_inverse=True)
    key = pred_inv[in_partial] * len(part_ids) + part_inv
    inside = torch.bincount(key, minlength=len(pred_ids) * len(part_ids)).reshape(len(pred_ids), -1)
    # The devkit computes a / (b + 1e-12) with int64 sums, which torch evaluates in float32.
    # Done on the CPU, like the devkit, whatever device the maps are on.
    share = inside.cpu().to(torch.float32) / (areas.cpu().to(torch.float32)[:, None] + 1e-12)
    drop = ((share > 0.5).any(dim=1) & (pred_ids.cpu() > 0)).to(pred_ids.device)
    if bool(drop.any()):
        pred_semantics = pred_semantics.masked_fill(drop[pred_inv], 0)
    return pred_semantics, gt_semantics


def pq_single_class(pred: torch.Tensor, gt: torch.Tensor) -> ClassResult:
    """``compute_pq_single_class`` of the devkit; ``pred`` and ``gt`` are instance maps of one class.

    Instance maps assign one id per pixel, so a prediction and a ground-truth instance with IoU
    above 0.5 cannot share that with any other instance. The devkit's greedy loop therefore
    matches exactly the pairs with IoU > 0.5, which is what is counted here.
    """
    pred_ids, pred_inv = torch.unique(pred, return_inverse=True)
    gt_ids, gt_inv = torch.unique(gt, return_inverse=True)
    pred_inv, gt_inv = pred_inv.flatten(), gt_inv.flatten()
    pred_area = torch.bincount(pred_inv, minlength=len(pred_ids))
    gt_area = torch.bincount(gt_inv, minlength=len(gt_ids))
    both = (pred.flatten() > 0) & (gt.flatten() > 0)
    key = pred_inv[both] * len(gt_ids) + gt_inv[both]
    inter = torch.bincount(key, minlength=len(pred_ids) * len(gt_ids)).reshape(len(pred_ids), len(gt_ids))

    pred_keep, gt_keep = pred_ids > 0, gt_ids > 0
    inter = inter[pred_keep][:, gt_keep].cpu()
    pred_area, gt_area = pred_area[pred_keep].cpu(), gt_area[gt_keep].cpu()
    n_pred, n_gt = int(pred_keep.sum()), int(gt_keep.sum())

    union = pred_area[:, None] + gt_area[None, :] - inter
    iou = inter.to(torch.float32) / union.to(torch.float32)
    matched = iou > 0.5
    if bool((matched.sum(dim=1) > 1).any()) or bool((matched.sum(dim=0) > 1).any()):
        raise AssertionError("an IoU > 0.5 match must be unique; are the instance maps valid?")

    numerator = torch.tensor(0.0)
    for row in range(n_pred):  # prediction ids in ascending order, as in the devkit
        hit = torch.nonzero(matched[row]).flatten()
        if len(hit):
            numerator += iou[row, hit[0]]
    tp = int(matched.sum())
    fp, fn = n_pred - tp, n_gt - tp
    pq = numerator / (tp + 0.5 * fp + 0.5 * fn)
    return ClassResult(pq=float(pq), tp=tp, fp=fp, fn=fn, iou_sum=float(numerator))


def panoptic_per_class(
    pred_semantics: torch.Tensor,
    gt_semantics: torch.Tensor,
    pred_instances: torch.Tensor,
    gt_instances: torch.Tensor,
) -> dict[int, ClassResult]:
    """``compute_pq`` of the devkit: one result per class present in the ground truth."""
    classes = torch.unique(gt_semantics).to(torch.int64)
    out: dict[int, ClassResult] = {}
    for cls in classes[classes > 0].tolist():
        pred = torch.where(pred_semantics == cls, pred_instances, 0)
        gt = torch.where(gt_semantics == cls, gt_instances, 0)
        out[cls] = pq_single_class(pred, gt)
    return out


def evaluate_image(
    name: str, gt: GroundTruth, pred: Prediction, plants: bool = True, leaves: bool = False
) -> ImageResult:
    """Every per-image quantity the split-level metrics are built from."""
    result = ImageResult(name=name)
    if plants:
        if pred.semantics is None or pred.plant_instances is None:
            raise ValueError(f"{name}: plant metrics need predicted semantics and plant instances")
        result.confusion = semantic_confusion(pred.semantics, gt.semantics)
        pred_sem, gt_sem = filter_partial(
            pred.semantics, pred.plant_instances, gt.semantics, gt.plant_instances, gt.plant_visibility
        )
        result.plants = panoptic_per_class(pred_sem, gt_sem, pred.plant_instances, gt.plant_instances)
    if leaves:
        if pred.leaf_instances is None or gt.leaf_instances is None or gt.leaf_visibility is None:
            raise ValueError(f"{name}: leaf metrics need leaf instances and leaf visibility")
        pred_sem = (pred.leaf_instances > 0).to(torch.uint8)
        gt_sem = (gt.leaf_instances > 0).to(torch.uint8)
        pred_sem, gt_sem = filter_partial(
            pred_sem, pred.leaf_instances, gt_sem, gt.leaf_instances, gt.leaf_visibility
        )
        per_class = panoptic_per_class(pred_sem, gt_sem, pred.leaf_instances, gt.leaf_instances)
        result.leaves = per_class.get(1)
    return result


# ---------------------------------------------------------------- the split


def devkit_mean(values: list[float]) -> float:
    """Mean over images exactly as ``PanopticQuality.compute_pq`` updates it (float32 steps)."""
    mean = 0.0
    for count, value in enumerate(values, start=1):
        pq = torch.tensor(value, dtype=torch.float32)
        mean = pq.item() if count == 1 else ((mean * (count - 1) + pq) / count).item()
    return mean


def _iou_percent(confusion: np.ndarray) -> torch.Tensor:
    """``MulticlassJaccardIndex(average=None).compute() * 100`` of torchmetrics 0.10.3."""
    conf = torch.from_numpy(confusion).to(torch.float32)
    num = torch.diag(conf)
    denom = conf.sum(0) + conf.sum(1) - num
    iou = torch.where(denom == 0, torch.zeros_like(num), num / denom)
    return iou * 100.0


class PhenoBenchMetrics:
    """Collects ``ImageResult`` objects; ``compute`` gives the split-level metrics in percent."""

    def __init__(self) -> None:
        self.images: dict[str, ImageResult] = {}

    def add(self, result: ImageResult) -> None:
        if result.name in self.images:
            raise ValueError(f"image {result.name} added twice")
        self.images[result.name] = result

    def update(
        self, name: str, gt: GroundTruth, pred: Prediction, plants: bool = True, leaves: bool = False
    ) -> ImageResult:
        result = evaluate_image(name, gt, pred, plants=plants, leaves=leaves)
        self.add(result)
        return result

    def rows(self) -> list[dict[str, Any]]:
        return [self.images[name].row() for name in sorted(self.images)]

    def compute(self) -> dict[str, float]:
        """Unrounded metrics, in percent. Round to 2 decimals to get what ``phenobench-eval`` prints."""
        ordered = [self.images[name] for name in sorted(self.images)]  # the devkit's file order
        out: dict[str, float] = {"n_images": float(len(ordered))}

        confusions = [r.confusion for r in ordered if r.confusion is not None]
        if confusions:
            iou = _iou_percent(np.sum(confusions, axis=0))
            for name, value in zip(schema.CANONICAL_CLASSES, iou.tolist(), strict=True):
                out[f"iou_{name}"] = value
            out["miou"] = float(iou.mean())

        # Classes in the order they first appear, like the devkit's dict, so that the
        # average over classes adds the same floats in the same order.
        per_class: dict[int, list[float]] = {}
        for r in ordered:
            for cls, res in r.plants.items():
                per_class.setdefault(cls, []).append(res.pq)
        if per_class:
            class_means = {cls: devkit_mean(values) for cls, values in per_class.items()}
            out["pq_plants"] = _average_like_devkit(list(class_means.values())) * 100
            for cls, mean in class_means.items():
                key = {1: "pq_crop", 2: "pq_weed"}.get(cls, f"pq_class{cls}")
                out[key] = mean * 100
            if {"iou_soil", "pq_crop", "pq_weed"} <= out.keys():
                out["pq_plus"] = (out["iou_soil"] + out["pq_crop"] + out["pq_weed"]) / 3

        leaves = [r.leaves.pq for r in ordered if r.leaves is not None]
        if leaves:
            out["pq_leaf"] = devkit_mean(leaves) * 100
        return out


def _average_like_devkit(values: list[float]) -> float:
    """``average_pq``: a plain Python mean over classes."""
    total = 0.0
    for value in values:
        total += value
    return total / len(values)


# ---------------------------------------------------------------- files


def load_ground_truth(root: Path, split: str, name: str, leaves: bool = False) -> GroundTruth:
    folder = root / split

    def read(sub: str) -> torch.Tensor:
        return torch.from_numpy(read_png(folder / sub / name).astype(np.int64))

    return GroundTruth(
        semantics=read(schema.SEMANTICS),
        plant_instances=read(schema.PLANT_INSTANCES),
        plant_visibility=read(schema.PLANT_VISIBILITY),
        leaf_instances=read(schema.LEAF_INSTANCES) if leaves else None,
        leaf_visibility=read(schema.LEAF_VISIBILITY) if leaves else None,
    )


def load_prediction(pred_dir: Path, name: str, plants: bool = True, leaves: bool = False) -> Prediction:
    def read(sub: str) -> torch.Tensor:
        return torch.from_numpy(read_png(pred_dir / sub / name).astype(np.int64))

    return Prediction(
        semantics=read(schema.SEMANTICS) if plants else None,
        plant_instances=read(schema.PLANT_INSTANCES) if plants else None,
        leaf_instances=read(schema.LEAF_INSTANCES) if leaves else None,
    )


def evaluate_dir(
    gt_root: Path, split: str, pred_dir: Path, plants: bool = True, leaves: bool = False
) -> PhenoBenchMetrics:
    """Evaluate a prediction folder in the layout ``phenobench-eval`` reads."""
    names = sorted(p.name for p in (gt_root / split / schema.SEMANTICS).glob("*.png"))
    if not names:
        raise FileNotFoundError(f"no ground truth under {gt_root / split / schema.SEMANTICS}")
    needed = ([schema.SEMANTICS, schema.PLANT_INSTANCES] if plants else []) + (
        [schema.LEAF_INSTANCES] if leaves else []
    )
    for sub in needed:
        missing = [n for n in names if not (pred_dir / sub / n).exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} predictions missing in {pred_dir / sub}, e.g. {missing[0]}"
            )
    metrics = PhenoBenchMetrics()
    for name in names:
        gt = load_ground_truth(gt_root, split, name, leaves=leaves)
        pred = load_prediction(pred_dir, name, plants=plants, leaves=leaves)
        metrics.update(name, gt, pred, plants=plants, leaves=leaves)
    return metrics


def write_per_image(path: Path, rows: list[dict[str, Any]]) -> None:
    """Per-image table as Parquet (``.parquet``, needs pyarrow) or CSV (any other suffix)."""
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k != "name", k))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.table({k: [r.get(k) for r in rows] for k in fields})
        pq.write_table(table, path)
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cropweed-kd evaluate",
        description="PhenoBench metrics of a prediction folder, computed like phenobench-eval.",
    )
    parser.add_argument("--gt", type=Path, required=True, help="root of the official layout")
    parser.add_argument("--split", default="val", choices=schema.LABELED_SPLITS)
    parser.add_argument(
        "--pred", type=Path, required=True, help="folder with semantics/, plant_instances/ ..."
    )
    parser.add_argument("--no-plants", action="store_true", help="skip semantics and plant panoptic")
    parser.add_argument("--leaves", action="store_true", help="also evaluate leaf instances")
    parser.add_argument("--official", action="store_true", help="also run the devkit and compare")
    parser.add_argument("--per-image", type=Path, help="write the per-image table here (.parquet or .csv)")
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)

    plants = not args.no_plants
    metrics = evaluate_dir(args.gt, args.split, args.pred, plants=plants, leaves=args.leaves)
    report: dict[str, Any] = {"metrics": metrics.compute()}
    if args.official:
        from cropweed_kd.eval.official import compare, run_official

        official = run_official(args.gt, args.split, args.pred, plants=plants, leaves=args.leaves)
        report["official"] = official
        report["agreement"] = compare(report["metrics"], official)
    if args.per_image:
        write_per_image(args.per_image, metrics.rows())
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    agreement = report.get("agreement")
    return 0 if agreement is None or agreement["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
