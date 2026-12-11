"""PhenoBench labels to and from the panoptic format Mask2Former reads and writes.

**Training labels.** Mask2Former's COCO panoptic mapper (``coco_panoptic_lsj``, the mapper of
the recipe) reads an RGB PNG whose colour encodes a segment id (``panopticapi.utils.rgb2id``)
plus a list of segments with their class. Each PhenoBench tile becomes:

- one *stuff* segment for soil, class 0, id ``SOIL_ID``;
- one *thing* segment per plant, class 1 (crop) or 2 (weed), id = the plant's instance id.

Partial crops and weeds (classes 3 and 4, plants cut by the tile border) are trained as crop and
weed, the canonical three-class space of ``schema.CANONICAL_CLASSES``. The devkit treats them the
same way for IoU and leaves them out of PQ, which ``eval.panoptic`` reproduces.

Instance ids are 16-bit, so ``SOIL_ID`` = 65536 never collides with a plant, and neither id can
be 0xFFFFFF, the colour the mapper's crop pads with.

**Predictions.** Mask2Former's panoptic inference returns a map of segment ids and, per
segment, the class and whether it is a thing. Soil and unassigned pixels become semantics 0
with no instance; each thing segment becomes one plant with its class.
"""

from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cropweed_kd.data import schema
from cropweed_kd.utils.io import read_png

SOIL_ID = 1 << 16
SOIL, CROP, WEED = (
    int(schema.SemanticClass.SOIL),
    int(schema.SemanticClass.CROP),
    int(schema.SemanticClass.WEED),
)
CLASS_NAMES = schema.CANONICAL_CLASSES  # contiguous ids 0, 1, 2
THING_CLASSES = (CROP, WEED)
PANOPTIC_DIR = "panoptic"  # RGB-encoded segment maps, one folder per split
INDEX = "{split}.json"


def fold_partial(semantics: np.ndarray) -> np.ndarray:
    out = semantics.astype(np.int64)
    out[out == schema.SemanticClass.PARTIAL_CROP] = CROP
    out[out == schema.SemanticClass.PARTIAL_WEED] = WEED
    return out


def id2rgb(ids: np.ndarray) -> np.ndarray:
    """``panopticapi.utils.id2rgb``: R + 256 G + 256² B."""
    ids = ids.astype(np.int64)
    rgb = np.zeros((*ids.shape, 3), dtype=np.uint8)
    for channel in range(3):
        rgb[..., channel] = ids % 256
        ids = ids // 256
    return rgb


def rgb2id(rgb: np.ndarray) -> np.ndarray:
    """``panopticapi.utils.rgb2id``."""
    rgb = rgb.astype(np.int64)
    out: np.ndarray = rgb[..., 0] + 256 * rgb[..., 1] + 256 * 256 * rgb[..., 2]
    return out


def to_panoptic(
    semantics: np.ndarray, plant_instances: np.ndarray
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Segment-id map (int64) and segment list of one tile."""
    sem = fold_partial(semantics)
    inst = plant_instances.astype(np.int64)
    if np.any((sem > SOIL) != (inst > 0)):
        raise ValueError("every plant pixel needs an instance id and every instance pixel a plant class")
    ids = np.where(inst > 0, inst, SOIL_ID)
    segments: list[dict[str, Any]] = []
    soil_area = int((inst == 0).sum())
    if soil_area:
        segments.append({"id": SOIL_ID, "category_id": SOIL, "iscrowd": 0, "isthing": 0, "area": soil_area})
    plant_ids, first, areas = np.unique(inst.ravel(), return_index=True, return_counts=True)
    for plant_id, pos, area in zip(plant_ids, first, areas, strict=True):
        if plant_id == 0:
            continue
        classes = np.unique(sem[inst == plant_id])
        if len(classes) != 1:
            raise ValueError(f"plant {plant_id} has more than one class: {classes.tolist()}")
        cls = int(sem.ravel()[pos])
        segments.append(
            {"id": int(plant_id), "category_id": cls, "iscrowd": 0, "isthing": 1, "area": int(area)}
        )
    return ids, segments


def from_panoptic(segment_ids: np.ndarray, segments: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """PhenoBench ``semantics`` and ``plant_instances`` (uint16) from a predicted panoptic map."""
    ids = np.asarray(segment_ids).astype(np.int64)
    semantics = np.zeros(ids.shape, dtype=np.uint16)
    instances = np.zeros(ids.shape, dtype=np.uint16)
    for seg in segments:
        cls = int(seg["category_id"])
        if cls not in (SOIL, *THING_CLASSES):
            raise ValueError(f"unknown class {cls}")
        mask = ids == int(seg["id"])
        semantics[mask] = cls
        if seg["isthing"]:
            if not 0 < int(seg["id"]) < 1 << 16:
                raise ValueError(f"segment id {seg['id']} does not fit a 16-bit instance map")
            instances[mask] = int(seg["id"])
    return semantics, instances


# ---------------------------------------------------------------- a whole split


def _convert_one(args: tuple[str, str, str]) -> dict[str, Any]:
    from PIL import Image

    split_dir, name, out_dir = (Path(a) for a in args)
    ids, segments = to_panoptic(
        read_png(split_dir / schema.SEMANTICS / name), read_png(split_dir / schema.PLANT_INSTANCES / name)
    )
    out = Path(out_dir) / str(name)
    tmp = out.with_name(out.name + ".tmp")
    Image.fromarray(id2rgb(ids)).save(tmp, format="PNG")
    os.replace(tmp, out)
    height, width = ids.shape
    return {
        "file_name": str(split_dir / schema.IMAGES / name),
        "image_id": Path(name).stem,
        "height": int(height),
        "width": int(width),
        "pan_seg_file_name": str(out),
        "segments_info": segments,
    }


def prepare_split(root: Path, split: str, out: Path, workers: int | None = None) -> list[dict[str, Any]]:
    """Write the panoptic PNGs of one split and return its detectron2 dataset dicts.

    The dicts are also written to ``out/<split>.json`` with a digest of their content, so a run
    can record exactly which labels it trained on.
    """
    split_dir = root / split
    names = sorted(p.name for p in (split_dir / schema.SEMANTICS).glob("*.png"))
    if not names:
        raise FileNotFoundError(f"no labels under {split_dir / schema.SEMANTICS}")
    pan_dir = out / PANOPTIC_DIR / split
    pan_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(split_dir), name, str(pan_dir)) for name in names]
    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 1))
    if workers == 1:
        dicts = [_convert_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(workers) as pool:
            dicts = list(pool.map(_convert_one, jobs, chunksize=16))
    write_index(out / INDEX.format(split=split), dicts)
    return dicts


def labels_digest(dicts: list[dict[str, Any]]) -> str:
    """sha256 of the segments of every image, independent of where the files live."""
    payload = [(d["image_id"], d["height"], d["width"], d["segments_info"]) for d in dicts]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def write_index(path: Path, dicts: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"labels_sha256": labels_digest(dicts), "images": dicts}), encoding="utf-8")
    os.replace(tmp, path)


def read_index(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    dicts: list[dict[str, Any]] = data["images"]
    if labels_digest(dicts) != data["labels_sha256"]:
        raise ValueError(f"{path} does not match its own digest")
    return dicts
