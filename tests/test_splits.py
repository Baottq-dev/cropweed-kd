from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import pytest

from cropweed_kd.data import splits

MANIFESTS = Path(__file__).resolve().parents[1] / "data" / "manifests"


def test_parse_name():
    assert splits.parse_name("05-26_00412_P0034280.png") == ("2020-05-26", "P0034280")
    with pytest.raises(ValueError):
        splits.parse_name("phenoBench_00000.png")


def test_strips_cut_on_number_jumps():
    caps = ["P0030853", "P0030688", "P0030692", "P0030852", "P0030690", "P0030855"]
    assert splits.strips(caps) == [["P0030688", "P0030690", "P0030692"], ["P0030852", "P0030853", "P0030855"]]


def test_internal_val_is_a_strip_end_closest_to_target():
    counts = {"P0000100": 10, "P0000101": 10, "P0000102": 10, "P0000500": 3, "P0000501": 3}
    # target 0.15 * 36 = 5.4: candidates of size 3 (diff 2.4), 6 (diff 0.6) -> the 2-capture strip
    assert splits.choose_internal_val(counts) == ["P0000500", "P0000501"]
    # a middle capture is never chosen, even if its size is best
    counts = {"P0000100": 40, "P0000101": 9, "P0000102": 40}
    assert splits.choose_internal_val(counts) in (["P0000100"], ["P0000102"])


def test_assign_subsets_rejects_capture_in_two_official_splits():
    names = {"train": ["05-15_00001_P0030852.png"], "val": ["05-15_00002_P0030852.png"]}
    with pytest.raises(ValueError, match="more than one official split"):
        splits.assign_subsets(names)


@pytest.fixture(scope="module")
def committed() -> list[splits.SplitRow]:
    return splits.read_splits(MANIFESTS / "phenobench_splits.csv")


def test_committed_subsets_have_official_sizes(committed):
    counts = defaultdict(int)
    for r in committed:
        counts[r.official_split] += 1
    assert dict(counts) == {"train": 1407, "val": 772, "test": 693}


def test_committed_subsets_never_share_a_capture(committed):
    groups = defaultdict(set)
    for r in committed:
        if r.group_id:
            groups[r.subset].add(r.group_id)
    assert not groups["train"] & groups["val_internal"]
    assert not groups["train"] & groups["val"]
    assert not groups["val_internal"] & groups["val"]


def test_committed_subsets_cover_every_date(committed):
    by_date = defaultdict(lambda: defaultdict(int))
    for r in committed:
        if r.official_split == "train":
            by_date[r.date][r.subset] += 1
    assert len(by_date) == 3
    for date, c in by_date.items():
        share = c["val_internal"] / (c["val_internal"] + c["train"])
        assert 0.10 <= share <= 0.20, (date, share)


def test_committed_subsets_follow_the_rule(committed):
    """The committed CSV is exactly what the rule gives on the committed manifest."""
    names = splits.names_from_manifest(MANIFESTS / "phenobench.csv")
    assert splits.assign_subsets(names) == committed
