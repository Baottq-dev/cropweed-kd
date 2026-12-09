from __future__ import annotations

import numpy as np
from PIL import Image

from cropweed_kd.data.manifest import (
    ManifestRow,
    array_digest,
    compare,
    read_manifest,
    row_for_file,
    write_manifest,
)


def test_digest_ignores_png_compression(tmp_path):
    arr = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    for level in (0, 9):
        (tmp_path / f"c{level}" / "images").mkdir(parents=True)
        Image.fromarray(arr).save(tmp_path / f"c{level}" / "images" / "a.png", compress_level=level)
    a = (tmp_path / "c0" / "images" / "a.png").read_bytes()
    b = (tmp_path / "c9" / "images" / "a.png").read_bytes()
    assert a != b
    assert (
        row_for_file(tmp_path, "c0", "images", "a.png").sha256
        == row_for_file(tmp_path, "c9", "images", "a.png").sha256
    )


def test_digest_depends_on_dtype_and_shape():
    a = np.zeros((4, 4), np.uint8)
    assert array_digest(a) != array_digest(a.astype(np.uint16))
    assert array_digest(a) != array_digest(a.reshape(2, 8))


def _row(name: str, sha: str = "0" * 64) -> ManifestRow:
    return ManifestRow("train", "images", name, "uint8", 2, 2, 3, sha)


def test_write_read_round_trip_is_sorted(tmp_path):
    rows = [_row("b.png"), _row("a.png")]
    write_manifest(rows, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == sorted(rows)
    assert (tmp_path / "m.csv").read_bytes().count(b"\r") == 0


def test_compare_reports_each_kind_of_difference():
    expected = [_row("a.png"), _row("b.png"), _row("c.png")]
    actual = [_row("a.png"), _row("b.png", "1" * 64), _row("d.png")]
    diff = compare(expected, actual)
    assert diff.missing == [("train", "images", "c.png")]
    assert diff.unexpected == [("train", "images", "d.png")]
    assert diff.changed == [("train", "images", "b.png")]
    assert not diff.ok
    assert compare(expected, expected).ok
