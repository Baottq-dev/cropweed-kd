from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from cropweed_kd.data import schema
from cropweed_kd.data.convert import phenobench_fiftyone as conv
from cropweed_kd.data.manifest import compare, read_manifest, write_manifest
from cropweed_kd.utils.io import read_png

from .conftest import LOCAL_PHENOBENCH, build_export


def test_round_trip_recovers_every_map(synthetic_export, tmp_path):
    src, truths = synthetic_export
    dst = tmp_path / "out"
    report = conv.convert(src, dst)

    for t in truths:
        out = dst / t.split
        assert np.array_equal(read_png(out / schema.IMAGES / t.name), t.image)
        if t.semantics is None:
            assert not (out / schema.SEMANTICS).exists()
            continue
        expected = {
            schema.SEMANTICS: t.semantics,
            schema.PLANT_INSTANCES: t.plant_ids,
            schema.PLANT_VISIBILITY: t.plant_vis,
            schema.LEAF_INSTANCES: t.leaf_ids,
            schema.LEAF_VISIBILITY: t.leaf_vis,
        }
        for folder, truth in expected.items():
            got = read_png(out / folder / t.name)
            assert got.dtype == schema.FOLDER_DTYPE[folder], folder
            assert np.array_equal(got, truth), folder

    assert report.stats["train"]["plants"] == 8
    assert report.stats["train"]["leaves"] == 6
    assert report.stats["train"]["plants_partial_weed"] == 2
    assert report.stats["test"] == Counter(images=1)
    assert len(report.rows) == 3 * 6 + 1
    meta = json.loads((dst / "meta.json").read_text(encoding="utf-8"))
    assert meta["source"]["revision"] == conv.PINNED_REVISION


def test_conversion_is_deterministic(synthetic_export, tmp_path):
    src, _ = synthetic_export
    a = conv.convert(src, tmp_path / "a")
    b = conv.convert(src, tmp_path / "b", workers=2)
    assert sorted(a.rows) == sorted(b.rows)
    write_manifest(a.rows, tmp_path / "m.csv")
    assert compare(read_manifest(tmp_path / "m.csv"), b.rows).ok


def test_manifest_verification_catches_a_changed_label(synthetic_export, tmp_path):
    src, truths = synthetic_export
    good = conv.convert(src, tmp_path / "a").rows

    t = truths[0]
    t.semantics[t.plant_ids == 501] = schema.SemanticClass.WEED  # crop becomes weed
    src2 = tmp_path / "export2"
    build_export(src2, truths)
    bad = conv.convert(src2, tmp_path / "b").rows
    diff = compare(good, bad)
    assert not diff.ok
    assert ("train", schema.SEMANTICS, t.name) in diff.changed
    assert ("train", schema.PLANT_INSTANCES, t.name) not in diff.changed


def _first_labeled(src: Path) -> dict:
    data = json.loads((src / "samples.json").read_text(encoding="utf-8"))
    return next(s for s in data["samples"] if s["split"] == "train")


def test_rejects_overlapping_plants(synthetic_export, tmp_path):
    src, _ = synthetic_export
    sample = _first_labeled(src)
    dets = sample["ground_truth_plants"]["detections"]
    dets.append(dict(dets[0], source_instance_id=9999))
    with pytest.raises(conv.ConversionError, match="overlaps"):
        conv.convert_sample(sample, src, tmp_path / "out")


def test_rejects_plant_with_wrong_semantic_class(synthetic_export, tmp_path):
    src, _ = synthetic_export
    sample = _first_labeled(src)
    crop = next(d for d in sample["ground_truth_plants"]["detections"] if d["label"] == "crop")
    crop["label"] = "weed"
    with pytest.raises(conv.ConversionError, match="another semantic class"):
        conv.convert_sample(sample, src, tmp_path / "out")


def test_rejects_missing_plant(synthetic_export, tmp_path):
    src, _ = synthetic_export
    sample = _first_labeled(src)
    sample["ground_truth_plants"]["detections"].pop()
    with pytest.raises(conv.ConversionError, match="disagree"):
        conv.convert_sample(sample, src, tmp_path / "out")


def test_rejects_leaf_with_unknown_parent(synthetic_export, tmp_path):
    src, _ = synthetic_export
    sample = _first_labeled(src)
    sample["ground_truth_leaves"]["detections"][0]["source_plant_instance_id"] = 31337
    with pytest.raises(conv.ConversionError, match="missing plant"):
        conv.convert_sample(sample, src, tmp_path / "out")


def test_box_must_match_mask_and_pixel_grid():
    mask_shape = (4, 6)
    assert conv.box_slices([2 / 64, 3 / 64, 6 / 64, 4 / 64], mask_shape, (64, 64)) == (
        slice(3, 7),
        slice(2, 8),
    )
    with pytest.raises(conv.ConversionError, match="pixel grid"):
        conv.box_slices([2.5 / 64, 3 / 64, 6 / 64, 4 / 64], mask_shape, (64, 64))
    with pytest.raises(conv.ConversionError, match="differs"):
        conv.box_slices([2 / 64, 3 / 64, 5 / 64, 4 / 64], mask_shape, (64, 64))
    with pytest.raises(conv.ConversionError, match="leaves the image"):
        conv.box_slices([60 / 64, 3 / 64, 6 / 64, 4 / 64], mask_shape, (64, 64))


@pytest.mark.parametrize("value", [0, 1, 30, 64, 90, 128, 200, 254, 255])
def test_visibility_survives_four_decimal_rounding(value):
    assert conv.visibility_to_uint8(round(value / 255, 4)) == value


def test_visibility_rejects_values_off_the_255_grid():
    with pytest.raises(conv.ConversionError):
        conv.visibility_to_uint8(0.5)  # 127.5


@pytest.mark.localdata
@pytest.mark.skipif(
    not (LOCAL_PHENOBENCH / "samples.json").exists(), reason="local PhenoBench copy not present"
)
def test_real_samples_match_committed_manifest(tmp_path):
    """Convert a few real images and compare them with the committed manifest."""
    manifest = Path(__file__).resolve().parents[1] / "data" / "manifests" / "phenobench.csv"
    samples = conv.load_samples(LOCAL_PHENOBENCH, schema.SPLITS)
    pick = [next(s for s in samples if s["split"] == split) for split in schema.SPLITS]
    rows = [r for s in pick for r in conv.convert_sample(s, LOCAL_PHENOBENCH, tmp_path).rows]
    expected = {(r.split, r.folder, r.name): r for r in read_manifest(manifest)}
    for r in rows:
        assert expected[(r.split, r.folder, r.name)] == r
