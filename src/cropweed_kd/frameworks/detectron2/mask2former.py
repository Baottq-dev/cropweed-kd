"""Mask2Former on PhenoBench, trained by the authors' ``train_net.Trainer``.

Recipe: ``configs/coco/panoptic-segmentation/maskformer2_R50_bs16_50ep.yaml`` of the pinned
Mask2Former commit, starting from the ImageNet R-50 weights the config names. What the adapter
sets, and why:

- Datasets: PhenoBench train and val; soil is stuff, crop and weed are things.
- ``MODEL.SEM_SEG_HEAD.NUM_CLASSES`` = 3 (soil, crop, weed).
- ``SOLVER.MAX_ITER``: the length of the official PhenoBench Mask2Former baseline, 400,000
  images (50,000 iterations at batch 8), i.e. 25,000 iterations at the recipe's batch of 16
  (284 epochs of the 1,407 training images). ``schedule`` scales it; it stays 1 unless a run
  must be shortened to fit a session (ADR-0007). Nothing is tuned (ADR-0011).
- ``SOLVER.STEPS``: at the recipe's fractions of ``MAX_ITER`` (0.889 and 0.963). The shape of
  the schedule is the recipe's; only its length comes from the PhenoBench baseline.
- A vertical flip right after the recipe's horizontal flip (ADR-0006).
- ``TEST.EVAL_PERIOD``: 10% of the schedule; the best checkpoint by PQ+ and the last one are
  kept (ADR-0005). ``SOLVER.CHECKPOINT_PERIOD``: never, so nothing else is written (ADR-0007).
- ``DATALOADER.ASPECT_RATIO_GROUPING`` off. Every tile is 1024x1024, so grouping changes only
  the order of samples. With it off, batch k holds samples kB to (k+1)B-1 of the seeded order
  for any number of workers.
- ``INPUT.MIN_SIZE_TEST`` and ``MAX_SIZE_TEST`` = ``test_size``.
- Inference produces the panoptic output only; the semantic and instance outputs are not used.
- ``SEED``: the run's seed. Sample order and augmentation follow (seed, epoch, image index).

Everything else (LSJ scale range and crop, AdamW with backbone multiplier 0.1, weight decay,
full-model gradient clipping, warm-up, AMP fp16, queries, losses, inference thresholds) is the
recipe as published. Evaluation runs in true fp32 (ADR-0008).

After training, the best checkpoint (by PQ+ on val) gives everything a run leaves behind:

- ``summary.json`` and ``per_image.parquet``: its val scores, checked against the devkit;
- ``predictions_val.zip``: its val predictions, for analyses that need no model;
- ``submission_test.zip``: its predictions on the hidden test split in the Codabench layout,
  passed by the official ``phenobench.tools.validator``;
- ``model_best_fp32.pth`` with ``weights.json``: its fp32 weights (detectron2 format,
  ``{"model": state_dict}``) and their sha256.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from cropweed_kd.data import schema
from cropweed_kd.frameworks.detectron2 import convert
from cropweed_kd.frameworks.detectron2.upstream import R50_PANOPTIC_CONFIG, load_train_net, mask2former_dir

TRAIN = "phenobench_train_panoptic"
VAL = "phenobench_val_panoptic"
TEST = "phenobench_test_images"  # the hidden test split: images only
METRIC = "phenobench/pq_plus"

SUBMISSION_ZIP = "submission_test.zip"
VAL_PREDICTIONS_ZIP = "predictions_val.zip"
WEIGHTS_FILE = "model_best_fp32.pth"
WEIGHTS_INFO = "weights.json"

# Length of the official PhenoBench baseline (PRBonn/phenobench-baselines,
# leaf_instance_segmentation/mask2former/configs/Base-PhenorobPlants-PanopticSegmentation.yaml,
# which the panoptic baseline uses): MAX_ITER 50,000 at IMS_PER_BATCH 8.
PHENOBENCH_SCHEDULE_IMAGES = 50_000 * 8
# maskformer2_R50_bs16_50ep: step decays at these iterations of 368,750.
RECIPE_MAX_ITER = 368_750
RECIPE_STEPS = (327_778, 355_092)
EVAL_FRACTION = 0.1


@dataclass
class Settings:
    data_root: Path  # official PhenoBench layout
    out_dir: Path
    seed: int = 0
    schedule: float = 1.0  # multiple of the PhenoBench schedule; 1 unless a session forces less
    ims_per_batch: int | None = None  # None: the recipe's 16
    max_iter: int | None = None  # replaces the schedule (probes, tests)
    eval_period: int | None = None  # None: 10% of the schedule; 0: no evaluation during training
    num_workers: int | None = None  # None: the recipe's 4; changes speed only
    test_size: int = 1024
    budget_hours: float | None = None
    weights: str | None = None  # None: the recipe's ImageNet R-50
    device: str | None = None
    opts: list[str] = field(default_factory=list)  # further KEY VALUE overrides, recorded


def one_x_iters(ims_per_batch: int) -> int:
    """Iterations of the PhenoBench schedule at ``ims_per_batch``."""
    return round(PHENOBENCH_SCHEDULE_IMAGES / ims_per_batch)


def scaled_steps(max_iter: int) -> tuple[int, ...]:
    return tuple(round(max_iter * step / RECIPE_MAX_ITER) for step in RECIPE_STEPS)


def eval_period_for(max_iter: int) -> int:
    return max(1, math.ceil(max_iter * EVAL_FRACTION))


# ---------------------------------------------------------------- data


def _register(name: str, dicts: list[dict[str, Any]], gt_root: Path, split: str) -> None:
    from detectron2.data import DatasetCatalog, MetadataCatalog

    if name in DatasetCatalog.list():
        DatasetCatalog.remove(name)
        MetadataCatalog.remove(name)
    DatasetCatalog.register(name, lambda: dicts)
    MetadataCatalog.get(name).set(
        thing_classes=list(convert.CLASS_NAMES),
        stuff_classes=list(convert.CLASS_NAMES),
        thing_dataset_id_to_contiguous_id={c: c for c in convert.THING_CLASSES},
        stuff_dataset_id_to_contiguous_id={c: c for c in range(len(convert.CLASS_NAMES))},
        ignore_label=255,
        gt_root=str(gt_root),
        split=split,
    )


def register_datasets(gt_root: Path, prepared: Path, splits: dict[str, str]) -> dict[str, Any]:
    """Write the panoptic labels and register ``{dataset name: split}`` with detectron2."""
    info: dict[str, Any] = {}
    for name, split in splits.items():
        start = time.monotonic()
        dicts = convert.prepare_split(gt_root, split, prepared)
        info[name] = {
            "split": split,
            "images": len(dicts),
            "labels_sha256": convert.labels_digest(dicts),
            "seconds": round(time.monotonic() - start, 1),
        }
        _register(name, dicts, gt_root, split)
    return info


def register_images(gt_root: Path, split: str, name: str) -> dict[str, Any]:
    """Register the images of a split without labels (every file of ``<split>/images``)."""
    from PIL import Image

    folder = gt_root / split / schema.IMAGES
    files = sorted(p for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(f"no images in {folder}")
    dicts = []
    for path in files:
        with Image.open(path) as image:
            width, height = image.size
        dicts.append({"file_name": str(path), "image_id": path.stem, "height": height, "width": width})
    _register(name, dicts, gt_root, split)
    return {"split": split, "images": len(dicts), "labels": None}


def subset_root(gt_root: Path, split: str, names: list[str], dest: Path) -> Path:
    """A copy of the official layout holding only ``names`` (for the devkit on a subset)."""
    for folder in schema.ALL_FOLDERS:
        src_dir = gt_root / split / folder
        if not src_dir.is_dir():
            continue
        out_dir = dest / split / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(src_dir / name, out_dir / name)
    return dest


# ---------------------------------------------------------------- config


def build_cfg(settings: Settings, source: Path) -> Any:
    from detectron2.config import get_cfg
    from detectron2.projects.deeplab import add_deeplab_config
    from mask2former import add_maskformer2_config

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskformer2_config(cfg)
    cfg.merge_from_file(str(source / R50_PANOPTIC_CONFIG))
    batch = settings.ims_per_batch or cfg.SOLVER.IMS_PER_BATCH
    max_iter = settings.max_iter or round(one_x_iters(batch) * settings.schedule)
    period = eval_period_for(max_iter) if settings.eval_period is None else settings.eval_period

    cfg.DATASETS.TRAIN = (TRAIN,)
    cfg.DATASETS.TEST = (VAL,)
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = len(convert.CLASS_NAMES)
    if settings.weights is not None:
        cfg.MODEL.WEIGHTS = settings.weights
    if settings.device is not None:
        cfg.MODEL.DEVICE = settings.device
    cfg.SOLVER.IMS_PER_BATCH = batch
    cfg.SOLVER.MAX_ITER = max_iter
    cfg.SOLVER.STEPS = scaled_steps(max_iter)
    cfg.SOLVER.CHECKPOINT_PERIOD = 10 * max_iter + 1  # never: only model_final and model_best
    cfg.TEST.EVAL_PERIOD = period
    cfg.DATALOADER.ASPECT_RATIO_GROUPING = False
    if settings.num_workers is not None:
        cfg.DATALOADER.NUM_WORKERS = settings.num_workers
    cfg.INPUT.MIN_SIZE_TEST = settings.test_size
    cfg.INPUT.MAX_SIZE_TEST = settings.test_size
    cfg.MODEL.MASK_FORMER.TEST.PANOPTIC_ON = True
    cfg.MODEL.MASK_FORMER.TEST.SEMANTIC_ON = False
    cfg.MODEL.MASK_FORMER.TEST.INSTANCE_ON = False
    cfg.SEED = settings.seed
    cfg.OUTPUT_DIR = str(settings.out_dir)
    if settings.opts:
        cfg.merge_from_list(settings.opts)
    cfg.freeze()
    return cfg


def with_vertical_flip(tfm_gens: list[Any]) -> list[Any]:
    """The recipe's augmentations with a vertical flip right after its horizontal flip."""
    from detectron2.data import transforms as T

    kinds = [type(t).__name__ for t in tfm_gens]
    if kinds != ["RandomFlip", "ResizeScale", "FixedSizeCrop"]:
        raise RuntimeError(f"unexpected recipe augmentations {kinds}; check the Mask2Former pin")
    return [tfm_gens[0], T.RandomFlip(horizontal=False, vertical=True), *tfm_gens[1:]]


# ---------------------------------------------------------------- trainer


def make_trainer(train_net: Any, gt_root: Path, budget_hours: float | None = None) -> Any:
    """The authors' Trainer with the PhenoBench data loader, evaluator and hooks."""
    from detectron2.data import DatasetCatalog, build_detection_train_loader
    from detectron2.engine import HookBase, hooks
    from mask2former import COCOPanopticNewBaselineDatasetMapper

    from cropweed_kd.frameworks.detectron2.evaluator import KEY, PhenoBenchEvaluator
    from cropweed_kd.train.precision import strict_fp32
    from cropweed_kd.train.sampler import EpochSampler, SeededMapDataset
    from cropweed_kd.train.time_budget import TimeBudget

    class BudgetHook(HookBase):
        def __init__(self, budget: TimeBudget, eval_period: int) -> None:
            self.budget = budget
            self.eval_period = eval_period

        def after_step(self) -> None:
            done = self.trainer.iter + 1
            latest = self.trainer.storage.latest().get(f"{KEY}/eval_seconds")
            if latest is not None and latest[1] == self.trainer.iter:
                self.budget.eval_done(latest[0])
            self.budget.step_done(done)
            if done % 20 == 0:
                evals_left = (self.trainer.max_iter - done) // self.eval_period + 1 if self.eval_period else 0
                forecast = self.budget.check(done, evals_left)
                if forecast is not None:
                    self.trainer.storage.put_scalar("forecast_hours", forecast / 3600, smoothing_hint=False)

    class PhenoBenchTrainer(train_net.Trainer):
        augmentations: ClassVar[list[str]] = []

        @classmethod
        def build_train_loader(cls, cfg: Any) -> Any:
            mapper = COCOPanopticNewBaselineDatasetMapper(cfg, True)
            mapper.tfm_gens = with_vertical_flip(mapper.tfm_gens)
            cls.augmentations = [str(t) for t in mapper.tfm_gens]
            dicts = DatasetCatalog.get(cfg.DATASETS.TRAIN[0])
            return build_detection_train_loader(
                dataset=SeededMapDataset(dicts, mapper, cfg.SEED),
                mapper=None,
                sampler=EpochSampler(len(dicts), cfg.SEED),
                total_batch_size=cfg.SOLVER.IMS_PER_BATCH,
                aspect_ratio_grouping=cfg.DATALOADER.ASPECT_RATIO_GROUPING,
                num_workers=cfg.DATALOADER.NUM_WORKERS,
            )

        @classmethod
        def build_evaluator(cls, cfg: Any, dataset_name: str, output_folder: Any = None) -> Any:
            from detectron2.data import MetadataCatalog

            split = MetadataCatalog.get(dataset_name).split
            return PhenoBenchEvaluator(gt_root, split)

        @classmethod
        def test(cls, cfg: Any, model: Any, evaluators: Any = None) -> Any:
            with strict_fp32():
                return super().test(cfg, model, evaluators)

        def build_hooks(self) -> list[Any]:
            ret: list[Any] = super().build_hooks()
            at = next(i for i, h in enumerate(ret) if isinstance(h, hooks.EvalHook)) + 1
            period = self.cfg.TEST.EVAL_PERIOD
            if period > 0:
                ret.insert(at, hooks.BestCheckpointer(period, self.checkpointer, METRIC, "max"))
                at += 1
            if budget_hours is not None:
                budget = TimeBudget(budget_hours * 3600, self.cfg.SOLVER.MAX_ITER)
                ret.insert(at, BudgetHook(budget, period))
            return ret

    return PhenoBenchTrainer


# ---------------------------------------------------------------- one run


def _setup(settings: Settings, with_test: bool = False) -> tuple[Any, Any, Path, dict[str, Any]]:
    from detectron2.engine import default_setup
    from detectron2.utils.logger import setup_logger

    source = mask2former_dir()
    train_net = load_train_net(source)
    settings.out_dir.mkdir(parents=True, exist_ok=True)
    prepared = settings.out_dir / "labels"
    data = register_datasets(settings.data_root, prepared, {TRAIN: "train", VAL: "val"})
    if with_test:  # before training, so a missing test split stops the run at once
        data[TEST] = register_images(settings.data_root, "test", TEST)
    cfg = build_cfg(settings, source)
    default_setup(cfg, argparse.Namespace(config_file="", eval_only=False, opts=settings.opts))
    setup_logger(output=cfg.OUTPUT_DIR, name="mask2former")
    setup_logger(output=cfg.OUTPUT_DIR, name="cropweed_kd")
    return cfg, train_net, source, data


def weights_info(weights: str) -> dict[str, Any] | None:
    """Where the initial weights came from and the sha256 of the file actually loaded."""
    if not weights:
        return None
    from detectron2.utils.file_io import PathManager

    from cropweed_kd.runtime.wheels import sha256_file

    local = Path(PathManager.get_local_path(weights))
    return {
        "source": weights,
        "file": local.name,
        "bytes": local.stat().st_size,
        "sha256": sha256_file(local),
    }


def _eval_history(out_dir: Path, max_iter: int) -> list[dict[str, Any]]:
    """Every evaluation detectron2 wrote to ``metrics.json`` during training.

    detectron2 stores a periodic evaluation under the 0-based index of the step just finished
    and the final one under ``max_iter``; ``steps`` is the number of steps done in both cases.
    """
    path = out_dir / "metrics.json"
    if not path.exists():
        return []
    prefix = METRIC.split("/")[0] + "/"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if METRIC in record:
            iteration = int(record["iteration"])
            rows.append(
                {"iteration": iteration, "steps": min(iteration + 1, max_iter)}
                | {k.removeprefix(prefix): v for k, v in record.items() if k.startswith(prefix)}
            )
    return rows


def load_model(cfg: Any, trainer_cls: Any, weights: Path) -> Any:
    from detectron2.checkpoint import DetectionCheckpointer

    model = trainer_cls.build_model(cfg)
    DetectionCheckpointer(model).load(str(weights))
    return model


def evaluate_val(
    cfg: Any, trainer_cls: Any, model: Any, gt_root: Path, export_dir: Path
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Score a model on val in fp32, writing the prediction PNGs."""
    from cropweed_kd.frameworks.detectron2.evaluator import KEY, PhenoBenchEvaluator

    evaluator = PhenoBenchEvaluator(gt_root, "val", export_dir=export_dir)
    results = trainer_cls.test(cfg, model, [evaluator])
    return results[KEY], evaluator.metrics.rows()


def predict_images(cfg: Any, trainer_cls: Any, model: Any, dataset: str, export_dir: Path) -> dict[str, Any]:
    """Predict every image of ``dataset`` in fp32 and write the PNGs; nothing is scored."""
    from cropweed_kd.frameworks.detectron2.evaluator import EXPORT_KEY, PredictionWriter

    c = cfg.clone()
    c.defrost()
    c.DATASETS.TEST = (dataset,)
    c.freeze()
    results = trainer_cls.test(c, model, [PredictionWriter(export_dir)])[EXPORT_KEY]
    return {"images": int(results["images"]), "seconds": round(results["seconds"], 1)}


def export_weights(model: Any, path: Path) -> dict[str, Any]:
    """Save the model's weights as a detectron2 checkpoint ``{"model": state_dict}``.

    Every floating-point tensor must be fp32 (training autocasts but keeps fp32 weights), so a
    teacher or a later evaluation loads exactly what was evaluated here. Otherwise nothing is
    written.
    """
    import torch

    from cropweed_kd.runtime.wheels import sha256_file

    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    not_fp32 = sorted(k for k, v in state.items() if v.is_floating_point() and v.dtype != torch.float32)
    if not_fp32:
        raise ValueError(f"{len(not_fp32)} floating-point tensors are not fp32, e.g. {not_fp32[:5]}")
    dtypes: dict[str, int] = {}
    for tensor in state.values():
        dtypes[str(tensor.dtype)] = dtypes.get(str(tensor.dtype), 0) + 1
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"model": state}, tmp)
    os.replace(tmp, path)
    return {
        "file": path.name,
        "format": 'detectron2 checkpoint {"model": state_dict}',
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "tensors": len(state),
        "parameters": sum(p.numel() for p in model.parameters()),
        "dtypes": dtypes,
        "all_floating_fp32": True,
    }


def train(settings: Settings) -> dict[str, Any]:
    import torch

    from cropweed_kd.eval import submission
    from cropweed_kd.eval.official import compare, run_official
    from cropweed_kd.eval.panoptic import write_per_image
    from cropweed_kd.runtime import run_info
    from cropweed_kd.train.precision import precision_flags
    from cropweed_kd.train.time_budget import BudgetExceeded

    started = time.monotonic()
    cfg, train_net, source, data = _setup(settings, with_test=True)
    trainer_cls = make_trainer(train_net, settings.data_root, settings.budget_hours)
    summary: dict[str, Any] = {
        "model": "mask2former_r50",
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(settings).items()},
        "recipe": {"config": R50_PANOPTIC_CONFIG.as_posix(), "mask2former_commit": run_info.git_info(source)},
        "machine": run_info.torch_info(),
        "data": data,
        "solver": {
            "ims_per_batch": cfg.SOLVER.IMS_PER_BATCH,
            "base_lr": cfg.SOLVER.BASE_LR,
            "max_iter": cfg.SOLVER.MAX_ITER,
            "steps": list(cfg.SOLVER.STEPS),
            "eval_period": cfg.TEST.EVAL_PERIOD,
            "weights": cfg.MODEL.WEIGHTS,
            "schedule": settings.schedule,
            "schedule_images": cfg.SOLVER.MAX_ITER * cfg.SOLVER.IMS_PER_BATCH,
            "schedule_source": "phenobench-baselines Mask2Former: MAX_ITER 50000 x IMS_PER_BATCH 8",
        },
        # detectron2's AMPTrainer autocasts to its default dtype, float16.
        "precision": {
            "train_amp": bool(cfg.SOLVER.AMP.ENABLED),
            "train_amp_dtype": "float16" if cfg.SOLVER.AMP.ENABLED else None,
        },
        "status": "running",
    }
    trainer = trainer_cls(cfg)
    summary["weights"] = weights_info(cfg.MODEL.WEIGHTS)
    summary["augmentations"] = trainer_cls.augmentations
    summary["precision"]["train_flags"] = precision_flags()
    trainer.resume_or_load(resume=False)
    try:
        trainer.train()
        summary["status"] = "finished"
    except BudgetExceeded as exc:
        summary["status"] = "over_budget"
        summary["error"] = str(exc)
    summary["train_seconds"] = round(time.monotonic() - started, 1)
    summary["evaluations"] = _eval_history(settings.out_dir, cfg.SOLVER.MAX_ITER)
    if torch.cuda.is_available():
        summary["max_memory_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    if summary["status"] == "finished" and summary["evaluations"]:
        out = settings.out_dir
        best = max(summary["evaluations"], key=lambda r: r["pq_plus"])
        summary["best"] = {"steps": best["steps"], "iteration": best["iteration"], "pq_plus": best["pq_plus"]}
        summary["last"] = summary["evaluations"][-1]
        model = load_model(cfg, trainer_cls, out / "model_best.pth")

        def weights() -> None:
            # First: with the weights saved, everything below can be redone without training.
            summary["weights_out"] = export_weights(model, out / WEIGHTS_FILE) | {
                "checkpoint": "model_best.pth",
                "best": summary["best"],
                "config": "config.yaml",
                "model": summary["model"],
                "mask2former_commit": summary["recipe"]["mask2former_commit"],
            }
            _write_json(out / WEIGHTS_INFO, summary["weights_out"])

        def val() -> None:
            # Scores checked against the devkit, and the predictions kept.
            val_dir = out / "predictions" / "val_best"
            metrics, rows = evaluate_val(cfg, trainer_cls, model, settings.data_root, val_dir)
            write_per_image(out / "per_image.parquet", rows)
            official = run_official(settings.data_root, "val", val_dir, plants=True, leaves=False)
            summary["val_best"] = {
                "metrics": metrics,
                "official": official,
                "agreement": compare(metrics, official),
            }
            names = [Path(d["file_name"]).name for d in _dataset(VAL)]
            summary["val_predictions"] = submission.write_zip(val_dir, out / VAL_PREDICTIONS_ZIP, names)

        def test() -> None:
            # The Codabench submission, checked by the official validator.
            test_dir = out / "predictions" / "test_best"
            predicted = predict_images(cfg, trainer_cls, model, TEST, test_dir)
            names = [Path(d["file_name"]).name for d in _dataset(TEST)]
            summary["submission"] = predicted | submission.write_zip(test_dir, out / SUBMISSION_ZIP, names)
            summary["submission"]["validator"] = submission.validate(out / SUBMISSION_ZIP, settings.data_root)

        # Each part runs whatever happens to the others, so one failure loses nothing else.
        for part, run in (("weights", weights), ("val", val), ("test", test)):
            try:
                run()
            except Exception as exc:
                logging.getLogger(__name__).exception("after training: %s failed", part)
                summary.setdefault("errors", {})[part] = f"{type(exc).__name__}: {exc}"[-2000:]
    summary["seconds"] = round(time.monotonic() - started, 1)
    _write_json(settings.out_dir / "summary.json", summary)
    return summary


def _dataset(name: str) -> list[dict[str, Any]]:
    from detectron2.data import DatasetCatalog

    return list(DatasetCatalog.get(name))


def train_ok(summary: dict[str, Any]) -> bool:
    """A run counts only if it finished, matches the devkit, and left a valid submission and fp32 weights."""
    return bool(
        summary.get("status") == "finished"
        and not summary.get("errors")
        and summary.get("val_best", {}).get("agreement", {}).get("ok", False)
        and summary.get("submission", {}).get("validator", {}).get("ok", False)
        and summary.get("weights_out", {}).get("all_floating_fp32", False)
    )


# ---------------------------------------------------------------- probe


def probe(
    settings: Settings, iters: int, eval_images: int, compare_workers: tuple[int, int] = (0, 3)
) -> dict[str, Any]:
    """Short run on the target machine: memory, speed, determinism, and evaluation vs the devkit."""
    import torch
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import DatasetCatalog
    from detectron2.engine import HookBase

    from cropweed_kd.eval.official import compare, run_official
    from cropweed_kd.frameworks.detectron2.evaluator import KEY, PhenoBenchEvaluator

    started = time.monotonic()
    settings.max_iter = iters
    settings.eval_period = 0
    # The 1x schedule's LR steps, so the probe trains at the LR of the start of a real run
    # (detectron2 drops steps beyond MAX_ITER).
    steps = scaled_steps(one_x_iters(settings.ims_per_batch or 16))
    settings.opts = [*settings.opts, "SOLVER.STEPS", str(steps)]
    cfg, train_net, _, data = _setup(settings)
    trainer_cls = make_trainer(train_net, settings.data_root)
    report: dict[str, Any] = {"data": data, "ok": False}

    # 1. The loader gives the same first batches whatever the number of workers.
    first = []
    for workers in compare_workers:
        c = cfg.clone()
        c.defrost()
        c.DATALOADER.NUM_WORKERS = workers
        loader = iter(trainer_cls.build_train_loader(c))
        batches = [next(loader) for _ in range(2)]
        first.append(
            [(b["image"], b["instances"].gt_masks, b["instances"].gt_classes) for x in batches for b in x]
        )
    same = all(
        torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])
        for a, b in zip(first[0], first[1], strict=True)
    )
    report["loader_check"] = {"workers": list(compare_workers), "batches": 2, "same": same}
    report["augmentations"] = trainer_cls.augmentations

    # 2. Training speed and memory at the recipe's batch size.
    step_times: list[float] = []

    class Timer(HookBase):
        def before_step(self) -> None:
            self.t = time.perf_counter()

        def after_step(self) -> None:
            if cuda:
                torch.cuda.synchronize()
            step_times.append(time.perf_counter() - self.t)

    cuda = torch.cuda.is_available()
    trainer = trainer_cls(cfg)
    trainer.register_hooks([Timer()])
    trainer.resume_or_load(resume=False)
    report["weights"] = weights_info(cfg.MODEL.WEIGHTS)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    report["train"] = {
        "ims_per_batch": cfg.SOLVER.IMS_PER_BATCH,
        "num_workers": cfg.DATALOADER.NUM_WORKERS,
        "one_x_iters": one_x_iters(cfg.SOLVER.IMS_PER_BATCH),
        "gpu_memory_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        if cuda
        else None,
    }
    try:
        trainer.train()
    except torch.OutOfMemoryError as exc:
        report["train"] |= {
            "out_of_memory": True,
            "iterations": len(step_times),
            "max_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            "error": str(exc).splitlines()[0],
        }
        report["seconds"] = round(time.monotonic() - started, 1)
        return report
    steady = step_times[min(10, len(step_times) // 2) :]
    pace = statistics.median(steady)
    data_time = [v for v, _ in trainer.storage.history("data_time").values()]
    report["train"] |= {
        "out_of_memory": False,
        "iterations": len(step_times),
        "seconds_per_iter_median": round(pace, 4),
        "data_seconds_per_iter_median": round(statistics.median(data_time[len(data_time) // 2 :]), 4)
        if data_time
        else None,
        "max_memory_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
    }

    # 3. fp32 evaluation on the first val images, checked against the devkit on the same images.
    names = sorted(Path(d["file_name"]).name for d in DatasetCatalog.get(VAL))[:eval_images]
    subset = subset_root(settings.data_root, "val", names, settings.out_dir / "probe_gt")
    probe_val = "phenobench_val_probe"
    keep = set(names)
    register = {d["image_id"]: d for d in DatasetCatalog.get(VAL) if Path(d["file_name"]).name in keep}
    from detectron2.data import MetadataCatalog

    if probe_val in DatasetCatalog.list():
        DatasetCatalog.remove(probe_val)
        MetadataCatalog.remove(probe_val)
    DatasetCatalog.register(probe_val, lambda: list(register.values()))
    MetadataCatalog.get(probe_val).set(
        **{k: v for k, v in MetadataCatalog.get(VAL).as_dict().items() if k != "name"}
    )
    c = cfg.clone()
    c.defrost()
    c.DATASETS.TEST = (probe_val,)
    export = settings.out_dir / "probe_predictions"
    evaluator = PhenoBenchEvaluator(subset, "val", export_dir=export)
    model = trainer_cls.build_model(c)
    DetectionCheckpointer(model).load(str(settings.out_dir / "model_final.pth"))
    eval_start = time.monotonic()
    results = trainer_cls.test(c, model, [evaluator])[KEY]
    eval_seconds = time.monotonic() - eval_start
    official = run_official(subset, "val", export, plants=True, leaves=False)
    agreement = compare(results, official)
    per_image = eval_seconds / len(names)
    n_val = data[VAL]["images"]
    report["eval"] = {
        "images": len(names),
        "seconds_per_image": round(per_image, 3),
        "metrics": results,
        "official": official,
        "agreement": agreement,
    }
    one_x = report["train"]["one_x_iters"]
    report["forecast_1x_hours"] = round((one_x * pace + 11 * n_val * per_image) / 3600, 2)
    report["seconds"] = round(time.monotonic() - started, 1)
    report["ok"] = bool(same and agreement["ok"])
    return report


# ---------------------------------------------------------------- command line


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", type=Path, required=True, help="PhenoBench in the official layout")
    parser.add_argument("--out", type=Path, required=True, help="run folder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch", type=int, help="images per batch (default: the recipe's 16)")
    parser.add_argument("--workers", type=int, help="data-loader workers (default: the recipe's 4)")
    parser.add_argument("--test-size", type=int, default=1024)
    parser.add_argument("--report", type=Path, help="also write the JSON report here")
    parser.add_argument("opts", nargs=argparse.REMAINDER, help="further detectron2 KEY VALUE overrides")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cropweed-kd mask2former", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser(
        "train",
        help="one training run; the best checkpoint is scored on val, predicts test and is saved in fp32",
    )
    _common(p_train)
    p_train.add_argument(
        "--schedule", type=float, default=1.0, help="multiple of the PhenoBench schedule (default 1)"
    )
    p_train.add_argument("--max-iter", type=int, help="replace the schedule (tests)")
    p_train.add_argument("--budget-hours", type=float, default=10.5)
    p_probe = sub.add_parser("probe", help="memory, speed, loader determinism and evaluation check")
    _common(p_probe)
    p_probe.add_argument("--iters", type=int, default=60)
    p_probe.add_argument("--eval-images", type=int, default=40)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO)
    settings = Settings(
        data_root=args.data,
        out_dir=args.out,
        seed=args.seed,
        ims_per_batch=args.batch,
        num_workers=args.workers,
        test_size=args.test_size,
        opts=[o for o in args.opts if o != "--"],
    )
    if args.command == "train":
        settings.schedule = args.schedule
        settings.max_iter = args.max_iter
        settings.budget_hours = args.budget_hours
        report = train(settings)
        ok = train_ok(report)
    else:
        report = probe(settings, args.iters, args.eval_images)
        ok = report["ok"]
    report["ok"] = bool(ok)
    if args.report:
        _write_json(args.report, report)
    print(json.dumps({k: report[k] for k in ("ok", "status", "seconds") if k in report}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
