"""Pre-registered subsets of PhenoBench.

Four subsets, fixed once and committed as ``data/manifests/phenobench_splits.csv``:

- ``train``: official train minus the internal validation captures.
- ``val_internal``: whole captures taken from official train.
- ``val``: the official validation split.
- ``test``: the official test split, unlabeled; scored by the PhenoBench evaluation server.

How they are used. The main protocol fits every model on the full official train split
(``train`` plus ``val_internal``, 1,407 images), tunes hyperparameters and selects
checkpoints on ``val``, and reports on ``test`` through the PhenoBench server on Codabench.
The ``train``/``val_internal`` cut is the fallback if the server stops accepting
submissions: ``val`` then becomes the reporting set and selection moves to ``val_internal``.

Why whole captures. A training file name is ``MM-DD_NNNNN_PXXXXXXX.png``: flight date, tile
index and the full-resolution capture it was cut from. Tiles of one capture overlap by 50%,
so a capture is the smallest unit that can be held out without sharing pixels with its
own tiles. Neighbouring captures still overlap on the ground (75% forward and 50% side
overlap during the flight), and the export carries no geo-reference. Instance ids measure
the overlap only in part: they are reused across splits, and on 2020-05-15 even within a
split (80 training ids are a crop in one image and a weed in another). On 2020-05-26 and
2020-06-05 the ids are consistent within a split, and by that measure 83-87% of the
held-out plants also appear in other training captures of the same date. The internal
split therefore reduces leakage but is far from independent, which is why it is never used
for reported numbers.

Rule, applied per flight date so that each growth stage is represented:

1. Order the date's training captures by number and cut them into strips wherever the
   number jumps by more than ``STRIP_GAP`` (consecutive captures of one flight line).
2. Candidates are runs of captures that start at the first or end at the last capture of a
   strip, so a held-out block touches the remaining training captures of its strip on one
   side only.
3. Take the candidate whose image count is closest to ``VAL_FRACTION`` of the date's
   training images. Ties go to fewer captures, then to the lower first capture number.

The rule has no random component, so it gives the same subsets on every machine.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from cropweed_kd.data import schema

VAL_FRACTION = 0.15
STRIP_GAP = 10
SEASON_YEAR = 2020  # every labeled PhenoBench image was recorded in the 2020 season

SUBSETS = ("train", "val_internal", "val", "test")
_NAME = re.compile(r"^(?P<mmdd>\d{2}-\d{2})_(?P<tile>\d{5})_(?P<capture>P\d{7})\.png$")


@dataclass(frozen=True, order=True)
class SplitRow:
    name: str
    official_split: str
    subset: str
    date: str
    group_id: str


def parse_name(name: str) -> tuple[str, str]:
    """Return (ISO date, capture id) of a labeled PhenoBench file name."""
    m = _NAME.match(name)
    if m is None:
        raise ValueError(f"unexpected PhenoBench file name {name!r}")
    return f"{SEASON_YEAR}-{m['mmdd']}", m["capture"]


def capture_number(capture: str) -> int:
    return int(capture[1:])


def strips(captures: list[str], gap: int = STRIP_GAP) -> list[list[str]]:
    ordered = sorted(captures, key=capture_number)
    out: list[list[str]] = []
    for cap in ordered:
        if out and capture_number(cap) - capture_number(out[-1][-1]) <= gap:
            out[-1].append(cap)
        else:
            out.append([cap])
    return out


def choose_internal_val(counts: dict[str, int], fraction: float = VAL_FRACTION) -> list[str]:
    """Pick the held-out captures of one date from {capture: number of images}."""
    target = fraction * sum(counts.values())
    candidates: set[tuple[str, ...]] = set()
    for strip in strips(list(counts)):
        for k in range(1, len(strip) + 1):
            candidates.add(tuple(strip[:k]))
            candidates.add(tuple(strip[-k:]))

    def key(run: tuple[str, ...]) -> tuple[float, int, int]:
        size = sum(counts[c] for c in run)
        return (abs(size - target), len(run), capture_number(run[0]))

    best: tuple[str, ...] = min(sorted(candidates), key=key)
    return list(best)


def assign_subsets(names_by_split: dict[str, list[str]]) -> list[SplitRow]:
    rows: list[SplitRow] = []
    capture_split: dict[str, str] = {}
    per_date: dict[str, Counter] = defaultdict(Counter)
    parsed: dict[str, tuple[str, str]] = {}

    for split in schema.LABELED_SPLITS:
        for name in names_by_split.get(split, []):
            date, capture = parse_name(name)
            parsed[name] = (date, capture)
            if capture_split.setdefault(capture, split) != split:
                raise ValueError(f"capture {capture} occurs in more than one official split")
            if split == "train":
                per_date[date][capture] += 1

    held_out = {c for counts in per_date.values() for c in choose_internal_val(counts)}

    for split in schema.LABELED_SPLITS:
        for name in names_by_split.get(split, []):
            date, capture = parsed[name]
            subset = split if split == "val" else ("val_internal" if capture in held_out else "train")
            rows.append(SplitRow(name, split, subset, date, capture))
    for name in names_by_split.get("test", []):
        rows.append(SplitRow(name, "test", "test", "", ""))
    return sorted(rows, key=lambda r: (SUBSETS.index(r.subset), r.name))


def names_from_layout(root: str | os.PathLike) -> dict[str, list[str]]:
    root = Path(root)
    out = {}
    for split in schema.SPLITS:
        folder = root / split / schema.IMAGES
        if folder.is_dir():
            out[split] = sorted(p.name for p in folder.iterdir() if p.suffix == ".png")
    return out


def names_from_manifest(path: str | os.PathLike) -> dict[str, list[str]]:
    from cropweed_kd.data.manifest import read_manifest

    out: dict[str, list[str]] = defaultdict(list)
    for row in read_manifest(path):
        if row.folder == schema.IMAGES:
            out[row.split].append(row.name)
    return {k: sorted(v) for k, v in out.items()}


_HEADER = [f.name for f in fields(SplitRow)]


def write_splits(rows: list[SplitRow], path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(_HEADER)
        writer.writerows(astuple(r) for r in rows)
    os.replace(tmp, path)


def read_splits(path: str | os.PathLike) -> list[SplitRow]:
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != _HEADER:
            raise ValueError(f"{path}: unexpected header {reader.fieldnames}, expected {_HEADER}")
        return [SplitRow(**r) for r in reader]


def subset_names(path: str | os.PathLike, subset: str) -> list[str]:
    if subset not in SUBSETS:
        raise ValueError(f"unknown subset {subset!r}; choose from {SUBSETS}")
    return [r.name for r in read_splits(path) if r.subset == subset]


def describe(rows: list[SplitRow]) -> str:
    lines = []
    by_subset = Counter(r.subset for r in rows)
    lines.append("images: " + ", ".join(f"{s}={by_subset[s]}" for s in SUBSETS))
    dates = sorted({r.date for r in rows if r.official_split == "train"})
    for date in dates:
        train = [r for r in rows if r.date == date and r.official_split == "train"]
        held = sorted({r.group_id for r in train if r.subset == "val_internal"})
        n_held = sum(r.subset == "val_internal" for r in train)
        lines.append(
            f"{date}: val_internal {n_held}/{len(train)} images ({n_held / len(train):.1%}), "
            f"captures {', '.join(held)}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cropweed-kd make-splits", description="Make the pre-registered PhenoBench subsets."
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--manifest", type=Path, help="content manifest (data/manifests/phenobench.csv)")
    src.add_argument("--root", type=Path, help="converted dataset in the PhenoBench layout")
    parser.add_argument("--out", type=Path, required=True, help="where to write the subsets CSV")
    parser.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    args = parser.parse_args(argv)

    names = names_from_manifest(args.manifest) if args.manifest else names_from_layout(args.root)
    rows = assign_subsets(names)
    print(describe(rows))
    if args.check:
        same = read_splits(args.out) == rows
        print(f"{args.out}: " + ("matches" if same else "DIFFERS"))
        return 0 if same else 1
    write_splits(rows, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
