"""Convert the FiftyOne export of PhenoBench into the official PhenoBench layout.

Source: Hugging Face dataset ``Voxel51/PhenoBench_Raw``, pinned to ``PINNED_REVISION``.
The export keeps the original 16-bit ``semantics/*.png`` (``ground_truth_semantic.mask_path``)
but stores plants and leaves as FiftyOne ``Detections``. Each detection holds

- ``bounding_box``: [x, y, w, h] relative to the image size,
- ``mask``: a boolean array cropped to that box (``.npy``, zlib, base64),
- ``source_instance_id``: the original id from ``plant_instances`` / ``leaf_instances``,
- ``visibility``: the original 0..255 visibility divided by 255, rounded to 4 decimals,
- ``source_plant_instance_id`` (leaves only): the id of the parent plant.

The boxes come from ``scipy.ndimage.find_objects`` on the original maps, so corners are exact
multiples of 1/1024 and the mask shape equals the box size. That makes the original
``plant_instances``, ``leaf_instances``, ``plant_visibility`` and ``leaf_visibility`` maps
recoverable pixel for pixel. Every sample is checked while it is converted:

- box corners and sizes are integers, and the mask shape equals the box size;
- plant masks never overlap and their union equals ``semantics > 0``;
- every plant pixel has the semantic class of the plant's label;
- leaf masks never overlap, and each leaf's parent plant exists in the same image;
- ``visibility * 255`` is an integer up to the 4-decimal rounding.

Any violation raises ``ConversionError``; nothing is silently repaired.

Leaves may cover a few pixels that the plant map assigns to a neighbouring crop plant. This
is a property of the original annotation (the leaf and plant maps are separate layers) and is
kept as is; the count of such pixels is reported in the conversion statistics.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cropweed_kd.data import schema
from cropweed_kd.data.manifest import ManifestRow, compare, read_manifest, row_for_array, write_manifest
from cropweed_kd.utils.io import read_png, write_png

HF_REPO_ID = "Voxel51/PhenoBench_Raw"
PINNED_REVISION = "a0d588138e85880fff26054c0180f537d7c8f947"
GSD_MM = 1.0  # approximate, from the dataset description (21 m flight height)

# Totals over train + val stated in the dataset card, cross-checked by its authors against
# the source PNGs. The conversion must reproduce them exactly.
EXPECTED_TOTALS = {"plants": 30_424, "leaves": 106_767}

_VIS_TOL = 0.02  # 4-decimal rounding of v/255 moves v*255 by at most 0.0128


class ConversionError(RuntimeError):
    """The source data does not satisfy an invariant the conversion relies on."""


def decode_mask(obj: dict[str, Any]) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(obj["$binary"]["base64"]))
    mask = np.load(io.BytesIO(raw), allow_pickle=False)
    if mask.ndim != 2:
        raise ConversionError(f"instance mask has shape {mask.shape}, expected 2-D")
    return mask.astype(bool, copy=False)


def box_slices(
    bbox: list[float], mask_shape: tuple[int, int], image_shape: tuple[int, int]
) -> tuple[slice, slice]:
    """Pixel slices of a relative [x, y, w, h] box, checked against the mask shape."""
    height, width = image_shape
    x, y, w, h = bbox
    px = (x * width, y * height, w * width, h * height)
    if any(abs(v - round(v)) > 1e-6 for v in px):
        raise ConversionError(f"box {bbox} is not aligned to the pixel grid")
    x0, y0, bw, bh = (round(v) for v in px)
    if (bh, bw) != tuple(mask_shape):
        raise ConversionError(f"box size {(bh, bw)} differs from mask shape {tuple(mask_shape)}")
    if x0 < 0 or y0 < 0 or x0 + bw > width or y0 + bh > height:
        raise ConversionError(f"box {bbox} leaves the image")
    return slice(y0, y0 + bh), slice(x0, x0 + bw)


def visibility_to_uint8(visibility: float) -> int:
    scaled = visibility * 255.0
    value = round(scaled)
    if abs(scaled - value) > _VIS_TOL or not 0 <= value <= 255:
        raise ConversionError(f"visibility {visibility} is not a multiple of 1/255")
    return int(value)


@dataclass
class RenderedInstances:
    ids: np.ndarray  # uint16 instance map
    visibility: np.ndarray  # uint8 visibility map
    labels: dict[int, str]  # instance id -> label
    parents: dict[int, int]  # leaf id -> parent plant id (empty for plants)


def render_instances(detections: list[dict[str, Any]], image_shape: tuple[int, int]) -> RenderedInstances:
    """Paint box-cropped masks back into full-size id and visibility maps."""
    ids = np.zeros(image_shape, np.uint16)
    vis = np.zeros(image_shape, np.uint8)
    labels: dict[int, str] = {}
    parents: dict[int, int] = {}
    for det in detections:
        inst_id = int(det["source_instance_id"])
        if not 0 < inst_id <= np.iinfo(np.uint16).max:
            raise ConversionError(f"instance id {inst_id} does not fit in uint16")
        if inst_id in labels:
            raise ConversionError(f"instance id {inst_id} appears twice in one image")
        mask = decode_mask(det["mask"])
        rows, cols = box_slices(det["bounding_box"], mask.shape, image_shape)
        window = ids[rows, cols]
        if window[mask].any():
            raise ConversionError(f"instance {inst_id} overlaps another instance")
        window[mask] = inst_id
        vis[rows, cols][mask] = visibility_to_uint8(float(det["visibility"]))
        labels[inst_id] = det["label"]
        if "source_plant_instance_id" in det:
            parents[inst_id] = int(det["source_plant_instance_id"])
    return RenderedInstances(ids, vis, labels, parents)


def check_plants(plants: RenderedInstances, semantics: np.ndarray) -> None:
    if not np.array_equal(plants.ids > 0, semantics > 0):
        n = int(np.count_nonzero((plants.ids > 0) != (semantics > 0)))
        raise ConversionError(f"plant masks and semantics disagree on {n} pixels")
    for inst_id, label in plants.labels.items():
        expected = schema.PLANT_LABEL_TO_SEMANTIC.get(label)
        if expected is None:
            raise ConversionError(f"unknown plant label {label!r}")
        if not np.all(semantics[plants.ids == inst_id] == expected):
            raise ConversionError(f"plant {inst_id} ({label}) has pixels of another semantic class")


def check_leaves(leaves: RenderedInstances, plants: RenderedInstances) -> int:
    """Validate leaf parents; return the number of leaf pixels lying on another plant."""
    for leaf_id, parent in leaves.parents.items():
        if parent not in plants.labels:
            raise ConversionError(f"leaf {leaf_id} refers to missing plant {parent}")
    if len(leaves.parents) != len(leaves.labels):
        raise ConversionError("a leaf has no parent plant id")
    parent_map = np.zeros(65536, np.int64)
    for leaf_id, parent in leaves.parents.items():
        parent_map[leaf_id] = parent
    leaf_px = leaves.ids > 0
    return int(np.count_nonzero(plants.ids[leaf_px] != parent_map[leaves.ids[leaf_px]]))


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


@dataclass
class SampleResult:
    rows: list[ManifestRow]
    stats: Counter = field(default_factory=Counter)


def convert_sample(sample: dict[str, Any], src_root: Path, dst_root: Path) -> SampleResult:
    split = sample["split"]
    name = Path(sample["filepath"]).name
    out = dst_root / split
    rows: list[ManifestRow] = []
    stats: Counter = Counter()

    src_image = src_root / sample["filepath"]
    _copy_file(src_image, out / schema.IMAGES / name)
    image = read_png(out / schema.IMAGES / name)
    rows.append(row_for_array(split, schema.IMAGES, name, image))
    stats["images"] += 1
    if split not in schema.LABELED_SPLITS:
        return SampleResult(rows, stats)

    try:
        sem_src = src_root / sample["ground_truth_semantic"]["mask_path"]
        semantics = read_png(sem_src)
        if semantics.dtype != np.uint16 or semantics.shape != image.shape[:2]:
            raise ConversionError(
                f"semantics is {semantics.dtype} {semantics.shape}, expected uint16 {image.shape[:2]}"
            )
        if semantics.max() > max(schema.SemanticClass):
            raise ConversionError(f"semantics has value {semantics.max()}")

        shape = semantics.shape
        plants = render_instances(sample["ground_truth_plants"]["detections"], shape)
        check_plants(plants, semantics)
        leaf_dets = (sample.get("ground_truth_leaves") or {}).get("detections", [])
        leaves = render_instances(leaf_dets, shape)
        stats["leaf_pixels_on_other_plant"] += check_leaves(leaves, plants)
    except ConversionError as exc:
        raise ConversionError(f"{split}/{name}: {exc}") from exc

    _copy_file(sem_src, out / schema.SEMANTICS / name)  # keep the original 16-bit file byte for byte
    outputs = {
        schema.SEMANTICS: semantics,
        schema.PLANT_INSTANCES: plants.ids,
        schema.PLANT_VISIBILITY: plants.visibility,
        schema.LEAF_INSTANCES: leaves.ids,
        schema.LEAF_VISIBILITY: leaves.visibility,
    }
    for folder, array in outputs.items():
        if array.dtype != schema.FOLDER_DTYPE[folder]:
            raise ConversionError(f"{folder} would be written as {array.dtype}")
        if folder != schema.SEMANTICS:
            write_png(out / folder / name, array)
        rows.append(row_for_array(split, folder, name, array))

    stats["plants"] += len(plants.labels)
    stats["leaves"] += len(leaves.labels)
    for label in plants.labels.values():
        stats[f"plants_{label}"] += 1
    return SampleResult(rows, stats)


def load_samples(src_root: Path, splits: tuple[str, ...]) -> list[dict[str, Any]]:
    with open(src_root / "samples.json", encoding="utf-8") as fh:
        samples = json.load(fh)["samples"]
    chosen = [s for s in samples if s["split"] in splits]
    chosen.sort(key=lambda s: (s["split"], Path(s["filepath"]).name))
    return chosen


def _convert_one(args: tuple[dict[str, Any], Path, Path]) -> SampleResult:
    return convert_sample(*args)


@dataclass
class ConversionReport:
    rows: list[ManifestRow]
    stats: dict[str, Counter]
    seconds: float


def convert(
    src_root: str | os.PathLike,
    dst_root: str | os.PathLike,
    splits: tuple[str, ...] = schema.SPLITS,
    workers: int = 1,
) -> ConversionReport:
    src_root, dst_root = Path(src_root), Path(dst_root)
    start = time.time()
    samples = load_samples(src_root, splits)
    jobs = [(s, src_root, dst_root) for s in samples]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_convert_one, jobs, chunksize=8))
    else:
        results = [_convert_one(j) for j in jobs]

    rows: list[ManifestRow] = []
    stats: dict[str, Counter] = {}
    for sample, result in zip(samples, results, strict=True):
        rows.extend(result.rows)
        stats.setdefault(sample["split"], Counter()).update(result.stats)
    report = ConversionReport(rows, stats, time.time() - start)
    _write_meta(dst_root, report)
    return report


def _write_meta(dst_root: Path, report: ConversionReport) -> None:
    meta = {
        "dataset": "phenobench",
        "source": {"hf_repo_id": HF_REPO_ID, "revision": PINNED_REVISION},
        "converter": "cropweed_kd.data.convert.phenobench_fiftyone",
        "gsd_mm": GSD_MM,
        "semantic_classes": {c.value: c.name.lower() for c in schema.SemanticClass},
        "license_note": "CC BY-SA 4.0 on the Hugging Face card and phenobench.org; CC BY-NC-SA in the "
        "original zip. Keep converted data private.",
        "stats": {split: dict(sorted(c.items())) for split, c in sorted(report.stats.items())},
    }
    dst_root.mkdir(parents=True, exist_ok=True)
    with open(dst_root / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, sort_keys=False)
        fh.write("\n")


def check_expected_totals(stats: dict[str, Counter]) -> list[str]:
    """Compare plant and leaf totals over train + val with the dataset card."""
    problems = []
    if not set(schema.LABELED_SPLITS) <= stats.keys():
        return ["train and val must both be converted to check the totals"]
    for key, expected in EXPECTED_TOTALS.items():
        got = sum(stats[s][key] for s in schema.LABELED_SPLITS)
        if got != expected:
            problems.append(f"{key}: got {got}, expected {expected}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cropweed-kd convert-phenobench", description=__doc__.splitlines()[0]
    )
    parser.add_argument(
        "--src", type=Path, required=True, help="folder of the FiftyOne export (samples.json)"
    )
    parser.add_argument("--dst", type=Path, required=True, help="output root in the PhenoBench layout")
    parser.add_argument("--splits", nargs="+", default=list(schema.SPLITS), choices=schema.SPLITS)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--manifest", type=Path, help="write the content-hash manifest here")
    out.add_argument("--verify", type=Path, help="compare the output with this manifest")
    args = parser.parse_args(argv)

    report = convert(args.src, args.dst, tuple(args.splits), args.workers)
    for split, counter in sorted(report.stats.items()):
        print(f"{split}: " + ", ".join(f"{k}={v}" for k, v in sorted(counter.items())))
    print(f"converted {len(report.rows)} files in {report.seconds:.0f} s")

    status = 0
    if set(schema.LABELED_SPLITS) <= set(args.splits):
        problems = check_expected_totals(report.stats)
        print("totals vs dataset card: " + ("; ".join(problems) if problems else "match"))
        status |= bool(problems)
    if args.manifest:
        write_manifest(report.rows, args.manifest)
        print(f"wrote {args.manifest}")
    if args.verify:
        expected = [r for r in read_manifest(args.verify) if r.split in args.splits]
        diff = compare(expected, report.rows)
        print(f"verify against {args.verify}: {diff.summary()}")
        status |= not diff.ok
    return status


if __name__ == "__main__":
    sys.exit(main())
