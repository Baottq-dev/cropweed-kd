"""Download PhenoBench at the pinned revision, convert it and verify it against the manifest.

Used at the start of every molab session: the dataset is never stored in our own Hugging
Face repos (0 GB of quota), so each session rebuilds it and must prove it got the same
pixels as the committed manifest. Any difference stops the run.

    cropweed-kd fetch-phenobench --work /root/cropweed_kd_work/data \
        --manifest data/manifests/phenobench.csv --splits data/manifests/phenobench_splits.csv \
        --report /root/cropweed_kd_work/fetch_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from cropweed_kd.data import splits as splits_mod
from cropweed_kd.data.convert import phenobench_fiftyone as conv
from cropweed_kd.data.manifest import compare, read_manifest

# Only what the converter reads. The export also has README.md, fiftyone.yml, metadata.json.
ALLOW_PATTERNS = ["samples.json", "data/*", "fields/ground_truth_semantic/*"]


def _folder_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def download(raw_dir: Path, revision: str = conv.PINNED_REVISION, max_workers: int = 16) -> dict[str, Any]:
    from huggingface_hub import snapshot_download

    start = time.time()
    snapshot_download(
        repo_id=conv.HF_REPO_ID,
        repo_type="dataset",
        revision=revision,
        local_dir=raw_dir,
        allow_patterns=ALLOW_PATTERNS,
        max_workers=max_workers,
    )
    seconds = time.time() - start
    size = _folder_bytes(raw_dir)
    return {
        "repo_id": conv.HF_REPO_ID,
        "revision": revision,
        "seconds": round(seconds, 1),
        "bytes_on_disk": size,
        # Includes files already present from an earlier call, so only meaningful on a fresh disk.
        "mb_per_s": round(size / 2**20 / seconds, 1) if seconds > 0 else None,
    }


def prepare(
    work: Path,
    manifest: Path,
    splits_csv: Path | None = None,
    workers: int | None = None,
    raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Download (unless ``raw_dir`` is given), convert into ``work/phenobench`` and verify."""
    out_dir = work / "phenobench"
    report: dict[str, Any] = {"ok": False}
    if raw_dir is None:
        raw_dir = work / "PhenoBench_Raw"
        report["download"] = download(raw_dir)

    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    conversion = conv.convert(raw_dir, out_dir, workers=workers)
    problems = conv.check_expected_totals(conversion.stats)
    diff = compare(read_manifest(manifest), conversion.rows)
    report["convert"] = {
        "seconds": round(conversion.seconds, 1),
        "workers": workers,
        "files": len(conversion.rows),
        "totals_vs_card": problems or "match",
        "manifest": str(manifest),
        "manifest_check": diff.summary(),
    }
    ok = diff.ok and not problems
    if splits_csv is not None:
        same = splits_mod.read_splits(splits_csv) == splits_mod.assign_subsets(
            splits_mod.names_from_layout(out_dir)
        )
        report["splits_check"] = "matches" if same else "DIFFERS"
        ok = ok and same
    report["root"] = str(out_dir)
    report["ok"] = ok
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cropweed-kd fetch-phenobench", description="Fetch, convert and verify PhenoBench."
    )
    parser.add_argument("--work", type=Path, required=True, help="working folder on the local disk")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--splits", type=Path, help="committed subsets CSV to check as well")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--raw", type=Path, help="use this existing export instead of downloading")
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)

    report = prepare(args.work, args.manifest, args.splits, args.workers, args.raw)
    text = json.dumps(report, indent=2)
    print(text)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
