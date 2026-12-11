"""Shared fixtures: a tiny synthetic FiftyOne export of PhenoBench.

The synthetic export follows the real one field by field (checked against
Voxel51/PhenoBench_Raw at the pinned revision): boxes from ``scipy.ndimage.find_objects``
as relative [x, y, w, h], masks as base64(zlib(.npy)) cropped to the box, visibility as
v/255 rounded to 4 decimals, leaves pointing to their parent plant id.
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys
import types
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cropweed_kd.data.schema import SemanticClass
from cropweed_kd.utils.io import write_png

SIZE = 64
REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_PHENOBENCH = REPO_ROOT / "data" / "PhenoBench_Raw"


def _detectron2_from_source() -> None:
    """Optional: run the ``detectron2`` tests on a CPU machine without the compiled wheel.

    Point CROPWEED_KD_DETECTRON2_SRC at a checkout of the pinned detectron2 commit. Its compiled
    module and the MSDeformAttn op are replaced by empty modules. Nothing in these tests calls
    detectron2's compiled ops, and on CPU tensors Mask2Former uses its PyTorch MSDeformAttn.
    """
    src = os.environ.get("CROPWEED_KD_DETECTRON2_SRC")
    if not src:
        return
    sys.path.insert(0, src)
    compiled = types.ModuleType("detectron2._C")
    # detectron2's environment report asks the compiled module how it was built.
    compiled.get_compiler_version = lambda: "none (CPU test stub)"  # type: ignore[attr-defined]
    compiled.get_cuda_version = lambda: "none (CPU test stub)"  # type: ignore[attr-defined]
    sys.modules.setdefault("detectron2._C", compiled)
    sys.modules.setdefault("MultiScaleDeformableAttention", types.ModuleType("MultiScaleDeformableAttention"))


_detectron2_from_source()


@dataclass
class TruthSample:
    split: str
    name: str
    image: np.ndarray
    semantics: np.ndarray | None = None
    plant_ids: np.ndarray | None = None
    plant_vis: np.ndarray | None = None
    leaf_ids: np.ndarray | None = None
    leaf_vis: np.ndarray | None = None


def encode_mask(mask: np.ndarray) -> dict:
    buf = io.BytesIO()
    np.save(buf, mask.astype(bool))
    return {"$binary": {"base64": base64.b64encode(zlib.compress(buf.getvalue())).decode(), "subType": "00"}}


def detections_from_maps(
    ids: np.ndarray, vis: np.ndarray, labels: dict[int, str], parents: dict[int, int] | None = None
) -> list[dict]:
    height, width = ids.shape
    dets = []
    for inst_id in sorted(labels):
        ys, xs = np.nonzero(ids == inst_id)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        det = {
            "_cls": "Detection",
            "label": labels[inst_id],
            "bounding_box": [x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height],
            "mask": encode_mask(ids[y0:y1, x0:x1] == inst_id),
            "source_instance_id": int(inst_id),
            "visibility": round(int(vis[ys[0], xs[0]]) / 255, 4),
        }
        if parents is not None:
            det["source_plant_instance_id"] = parents[inst_id]
        dets.append(det)
    return dets


def _labeled_sample(split: str, name: str, rng: np.random.Generator, id_offset: int) -> TruthSample:
    sem = np.zeros((SIZE, SIZE), np.uint16)
    pid = np.zeros((SIZE, SIZE), np.uint16)
    pvis = np.zeros((SIZE, SIZE), np.uint8)
    lid = np.zeros((SIZE, SIZE), np.uint16)
    lvis = np.zeros((SIZE, SIZE), np.uint8)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    plants = [  # (id, class, visibility 0..255, centre, radius)
        (id_offset + 501, SemanticClass.CROP, 255, (20, 20), 9),
        (id_offset + 77, SemanticClass.WEED, 200, (48, 14), 5),
        (id_offset + 1203, SemanticClass.PARTIAL_CROP, 90, (60, 60), 8),  # cut by the border
        (id_offset + 640, SemanticClass.PARTIAL_WEED, 30, (2, 50), 4),
    ]
    for inst_id, cls, vis, (cy, cx), r in plants:
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        sem[disc], pid[disc], pvis[disc] = cls, inst_id, vis
    # two leaves on the first crop, one on the partial crop
    crop = pid == id_offset + 501
    lid[crop & (xx < 20)], lvis[crop & (xx < 20)] = 900, 255
    lid[crop & (xx >= 20)], lvis[crop & (xx >= 20)] = 13, 128
    part = pid == id_offset + 1203
    lid[part], lvis[part] = 4000, 64
    image = rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)
    return TruthSample(split, name, image, sem, pid, pvis, lid, lvis)


def build_export(root: Path, truths: list[TruthSample]) -> None:
    """Write samples.json, data/*.png and fields/ground_truth_semantic/*.png under root."""
    labels_of = {
        SemanticClass.CROP: "crop",
        SemanticClass.WEED: "weed",
        SemanticClass.PARTIAL_CROP: "partial_crop",
        SemanticClass.PARTIAL_WEED: "partial_weed",
    }
    samples = []
    for t in truths:
        (root / "data").mkdir(parents=True, exist_ok=True)
        Image.fromarray(t.image).save(root / "data" / t.name)
        sample = {
            "filepath": f"data/{t.name}",
            "split": t.split,
            "tags": [t.split],
            "ground_truth_semantic": None,
            "ground_truth_plants": None,
            "ground_truth_leaves": None,
        }
        if t.semantics is not None:
            write_png(root / "fields" / "ground_truth_semantic" / t.name, t.semantics)
            plant_labels = {
                int(i): labels_of[SemanticClass(int(t.semantics[t.plant_ids == i][0]))]
                for i in np.unique(t.plant_ids)
                if i
            }
            parents = {int(i): int(t.plant_ids[t.leaf_ids == i][0]) for i in np.unique(t.leaf_ids) if i}
            sample["ground_truth_semantic"] = {
                "_cls": "Segmentation",
                "mask_path": f"fields/ground_truth_semantic/{t.name}",
            }
            sample["ground_truth_plants"] = {
                "_cls": "Detections",
                "detections": detections_from_maps(t.plant_ids, t.plant_vis, plant_labels),
            }
            sample["ground_truth_leaves"] = {
                "_cls": "Detections",
                "detections": detections_from_maps(
                    t.leaf_ids, t.leaf_vis, dict.fromkeys(parents, "leaf"), parents
                ),
            }
        samples.append(sample)
    with open(root / "samples.json", "w", encoding="utf-8") as fh:
        json.dump({"samples": samples}, fh)


@pytest.fixture
def synthetic_export(tmp_path: Path) -> tuple[Path, list[TruthSample]]:
    rng = np.random.default_rng(0)
    truths = [
        _labeled_sample("train", "05-15_00001_P0030852.png", rng, 0),
        _labeled_sample("train", "05-15_00002_P0030853.png", rng, 7),
        _labeled_sample("val", "05-15_00003_P0030859.png", rng, 0),
        TruthSample("test", "phenoBench_00000.png", rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)),
    ]
    src = tmp_path / "export"
    build_export(src, truths)
    return src, truths
