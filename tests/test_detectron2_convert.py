"""PhenoBench labels to Mask2Former's panoptic format and predictions back (no detectron2 needed)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cropweed_kd.data import schema
from cropweed_kd.frameworks.detectron2 import convert
from cropweed_kd.frameworks.detectron2.upstream import SUBMODULE, pinned_in_repo
from cropweed_kd.runtime.wheels import MASK2FORMER
from cropweed_kd.utils.io import write_png

REPO_ROOT = Path(__file__).resolve().parents[1]
PC, PW = int(schema.SemanticClass.PARTIAL_CROP), int(schema.SemanticClass.PARTIAL_WEED)


def tile() -> tuple[np.ndarray, np.ndarray]:
    sem = np.zeros((8, 10), np.uint16)
    inst = np.zeros((8, 10), np.uint16)
    sem[1:3, 1:4], inst[1:3, 1:4] = convert.CROP, 7
    sem[4:7, 2:5], inst[4:7, 2:5] = convert.WEED, 65535  # largest 16-bit id
    sem[0:2, 8:10], inst[0:2, 8:10] = PC, 12  # partial crop at the border
    sem[6:8, 8:10], inst[6:8, 8:10] = PW, 3
    return sem, inst


def test_tile_becomes_soil_stuff_plus_one_thing_per_plant():
    sem, inst = tile()
    ids, segments = convert.to_panoptic(sem, inst)
    by_id = {s["id"]: s for s in segments}
    assert by_id[convert.SOIL_ID] == {
        "id": convert.SOIL_ID,
        "category_id": convert.SOIL,
        "iscrowd": 0,
        "isthing": 0,
        "area": int((inst == 0).sum()),
    }
    assert {i: (s["category_id"], s["isthing"]) for i, s in by_id.items() if i != convert.SOIL_ID} == {
        3: (convert.WEED, 1),  # partial weed trained as weed
        7: (convert.CROP, 1),
        12: (convert.CROP, 1),  # partial crop trained as crop
        65535: (convert.WEED, 1),
    }
    assert sum(s["area"] for s in segments) == sem.size
    assert set(np.unique(ids)) == set(by_id)


def test_colour_encoding_round_trip_and_reserved_ids():
    sem, inst = tile()
    ids, _ = convert.to_panoptic(sem, inst)
    assert np.array_equal(convert.rgb2id(convert.id2rgb(ids)), ids)
    assert convert.rgb2id(np.array([[[255, 255, 255]]]))[0, 0] not in ids  # the crop's padding colour


def test_prediction_back_to_phenobench_maps():
    seg = np.array([[0, 1, 1], [2, 2, 3], [3, 3, 0]], dtype=np.int32)
    segments = [
        {"id": 1, "category_id": convert.CROP, "isthing": True},
        {"id": 2, "category_id": convert.SOIL, "isthing": False},
        {"id": 3, "category_id": convert.WEED, "isthing": True},
    ]
    sem, inst = convert.from_panoptic(seg, segments)
    assert sem.dtype == inst.dtype == np.uint16
    assert sem.tolist() == [[0, 1, 1], [0, 0, 2], [2, 2, 0]]
    assert inst.tolist() == [[0, 1, 1], [0, 0, 3], [3, 3, 0]]


def test_ground_truth_through_both_conversions_is_unchanged():
    sem, inst = tile()
    ids, segments = convert.to_panoptic(sem, inst)
    back_sem, back_inst = convert.from_panoptic(ids, segments)
    assert np.array_equal(back_inst, inst)
    assert np.array_equal(back_sem, convert.fold_partial(sem))


def test_inconsistent_labels_are_refused():
    sem, inst = tile()
    sem[0, 0] = convert.CROP  # crop pixel without instance
    with pytest.raises(ValueError, match="instance id"):
        convert.to_panoptic(sem, inst)
    sem, inst = tile()
    sem[1, 1] = convert.WEED  # one plant, two classes
    with pytest.raises(ValueError, match="more than one class"):
        convert.to_panoptic(sem, inst)


def test_prepare_split_writes_pngs_and_a_verified_index(tmp_path):
    sem, inst = tile()
    for name in ("b.png", "a.png"):
        write_png(tmp_path / "gt" / "train" / schema.SEMANTICS / name, sem)
        write_png(tmp_path / "gt" / "train" / schema.PLANT_INSTANCES / name, inst)
    dicts = convert.prepare_split(tmp_path / "gt", "train", tmp_path / "out", workers=1)
    assert [d["image_id"] for d in dicts] == ["a", "b"]
    pan = np.array(Image.open(dicts[0]["pan_seg_file_name"]))
    assert pan.shape == (8, 10, 3)
    assert np.array_equal(convert.rgb2id(pan), convert.to_panoptic(sem, inst)[0])
    assert dicts[0]["file_name"].endswith(str(Path("train") / schema.IMAGES / "a.png"))
    index = tmp_path / "out" / "train.json"
    assert convert.read_index(index) == dicts
    index.write_text(index.read_text().replace('"area": ', '"area": 1'))
    with pytest.raises(ValueError, match="digest"):
        convert.read_index(index)


def test_submodule_is_pinned_to_the_commit_the_wheels_were_built_from():
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    if not (REPO_ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    assert pinned_in_repo(REPO_ROOT) == MASK2FORMER.commit
    assert (REPO_ROOT / ".gitmodules").read_text().count(SUBMODULE.as_posix()) >= 1


def test_weights_are_saved_in_fp32_or_not_at_all(tmp_path):
    torch = pytest.importorskip("torch")
    from cropweed_kd.frameworks.detectron2 import mask2former as m2f
    from cropweed_kd.runtime.wheels import sha256_file

    model = torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.BatchNorm1d(2))
    info = m2f.export_weights(model, tmp_path / "w.pth")
    assert info["all_floating_fp32"]
    assert info["dtypes"] == {"torch.float32": 6, "torch.int64": 1}  # BatchNorm counts its batches
    assert info["sha256"] == sha256_file(tmp_path / "w.pth")
    loaded = torch.load(tmp_path / "w.pth", weights_only=True)  # plain tensors: loads without pickle code
    assert set(loaded) == {"model"}
    assert all(torch.equal(loaded["model"][k], v) for k, v in model.state_dict().items())

    model.half()
    with pytest.raises(ValueError, match="not fp32"):
        m2f.export_weights(model, tmp_path / "half.pth")
    assert not (tmp_path / "half.pth").exists()
