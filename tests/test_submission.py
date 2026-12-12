"""Codabench archives: layout, reproducibility, and the official validator's verdict."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from cropweed_kd.data import schema
from cropweed_kd.eval.submission import PANOPTIC_FOLDERS, SubmissionError, validate, write_zip
from cropweed_kd.utils.io import write_png

NAMES = ["06-05_00012_P0037840.png", "05-15_00001_P0030700.png", "05-26_00100_P0034300.png"]


def predictions(root: Path, names: list[str]) -> Path:
    for k, name in enumerate(names):
        write_png(root / schema.SEMANTICS / name, np.full((8, 8), k % 3, np.uint16))
        write_png(root / schema.PLANT_INSTANCES / name, np.full((8, 8), k, np.uint16))
    return root


def test_zip_holds_the_folders_and_one_png_per_image(tmp_path):
    pred = predictions(tmp_path / "pred", NAMES)
    info = write_zip(pred, tmp_path / "sub.zip", NAMES)
    with zipfile.ZipFile(tmp_path / "sub.zip") as archive:
        entries = archive.namelist()
        assert (
            archive.read(f"{schema.SEMANTICS}/{NAMES[0]}")
            == (pred / schema.SEMANTICS / NAMES[0]).read_bytes()
        )
    expected = []
    for folder in PANOPTIC_FOLDERS:
        expected += [f"{folder}/", *(f"{folder}/{n}" for n in sorted(NAMES))]
    assert entries == expected
    assert info["images"] == 3 and info["folders"] == list(PANOPTIC_FOLDERS)


def test_same_pngs_give_the_same_bytes(tmp_path):
    pred = predictions(tmp_path / "pred", NAMES)
    first = write_zip(pred, tmp_path / "a.zip", NAMES)
    second = write_zip(pred, tmp_path / "b.zip", list(reversed(NAMES)))
    assert first["sha256"] == second["sha256"]


def test_missing_or_unexpected_predictions_are_refused(tmp_path):
    pred = predictions(tmp_path / "pred", NAMES[:2])
    with pytest.raises(SubmissionError, match="missing"):
        write_zip(pred, tmp_path / "sub.zip", NAMES)
    with pytest.raises(SubmissionError, match="unexpected"):
        write_zip(pred, tmp_path / "sub.zip", NAMES[:1])
    assert not (tmp_path / "sub.zip").exists()


@pytest.mark.eval
def test_official_validator_accepts_a_complete_archive_and_rejects_a_partial_one(tmp_path):
    pytest.importorskip("phenobench.tools.validator")
    root = tmp_path / "phenobench"
    for name in NAMES:
        write_png(root / "test" / schema.IMAGES / name, np.zeros((8, 8), np.uint8))
    pred = predictions(tmp_path / "pred", NAMES)
    write_zip(pred, tmp_path / "ok.zip", NAMES)
    verdict = validate(tmp_path / "ok.zip", root)
    assert verdict["ok"], verdict["output"]
    assert "Everything ready for submission" in verdict["output"]

    write_zip(predictions(tmp_path / "partial", NAMES[:2]), tmp_path / "partial.zip", NAMES[:2])
    verdict = validate(tmp_path / "partial.zip", root)
    assert not verdict["ok"]
    assert "Missing prediction" in verdict["output"]
