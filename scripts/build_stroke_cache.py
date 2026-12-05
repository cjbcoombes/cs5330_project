"""Build the CROHME stroke caches used by StrokeVariationDataset.

Usage:
    uv run python scripts/build_stroke_cache.py
    uv run python scripts/build_stroke_cache.py --splits train

Reads data/raw/crohme/crohme_2023/ (same SPLITS as scripts/prepare_data.py --
train is assembled from CROHME2023_train + CROHME2019, deliberately never
train/Artificial_data) and writes data/processed/crohme_strokes_<split>.npz.

Each split's cache's (ids, labels) must match the corresponding
data/processed/crohme_<split>/labels.tsv exactly -- both are built from the
same InkML files via the same tokenize_latex/is_corrupt_label pipeline, so
the stroke-rendering path and the pre-rendered-image path agree on ground
truth. This script checks that for any split whose labels.tsv already
exists and reports a mismatch loudly rather than silently diverging.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from hmer_latex.data.stroke_cache import save_stroke_cache

REPO_ROOT = Path(__file__).resolve().parent.parent
CROHME_2023 = REPO_ROOT / "data" / "raw" / "crohme" / "crohme_2023" / "TC11_CROHME23" / "INKML"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Mirrors scripts/prepare_data.py:SPLITS exactly -- never point this at
# train/Artificial_data.
SPLITS: dict[str, list[Path]] = {
    "train": [CROHME_2023 / "train" / "CROHME2023_train", CROHME_2023 / "train" / "CROHME2019"],
    "val": [CROHME_2023 / "val"],
    "test": [CROHME_2023 / "test"],
}


def _read_labels_tsv(path: Path) -> list[tuple[str, str]]:
    with open(path, newline="") as f:
        return [(row[0], row[1]) for row in csv.reader(f, delimiter="\t") if row]


def check_against_labels_tsv(split: str, cache_path: Path) -> str | None:
    """Compare a just-written cache's (ids, labels) against
    crohme_<split>/labels.tsv, if it exists. Returns a diagnostic string on
    mismatch, else None. Images are named "<id>.png", so ids and filenames
    are stems of the same thing.
    """
    labels_tsv = PROCESSED_DIR / f"crohme_{split}" / "labels.tsv"
    if not labels_tsv.exists():
        return None

    from hmer_latex.data.stroke_cache import StrokeCache

    cache = StrokeCache(cache_path)
    cache_pairs = {id_: label for id_, label in cache.samples}

    tsv_rows = _read_labels_tsv(labels_tsv)
    tsv_pairs = {Path(filename).stem: label for filename, label in tsv_rows}

    if cache_pairs == tsv_pairs:
        return None

    missing_in_cache = set(tsv_pairs) - set(cache_pairs)
    missing_in_tsv = set(cache_pairs) - set(tsv_pairs)
    disagreeing = {
        k
        for k in set(cache_pairs) & set(tsv_pairs)
        if cache_pairs[k] != tsv_pairs[k]
    }
    return (
        f"{split}: cache has {len(cache_pairs)} ids, labels.tsv has {len(tsv_pairs)}; "
        f"{len(missing_in_cache)} missing from cache, {len(missing_in_tsv)} missing from "
        f"tsv, {len(disagreeing)} disagree"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    args = parser.parse_args()

    missing = [d for s in args.splits for d in SPLITS[s] if not d.is_dir()]
    if missing:
        raise SystemExit(
            "Missing raw data:\n  "
            + "\n  ".join(str(d) for d in missing)
            + "\n\nRun: uv run python scripts/download_data.py crohme"
        )

    print(f"\n{'=' * 58}\nbuild_stroke_cache summary\n{'=' * 58}")
    mismatches: list[str] = []
    for split in args.splits:
        out_path = PROCESSED_DIR / f"crohme_strokes_{split}.npz"
        written, skipped, corrupt = save_stroke_cache(SPLITS[split], out_path)
        print(
            f"  crohme_strokes_{split:<6} {written:>6} written   {skipped:>4} skipped"
            f"   ({corrupt} corrupt)  -> {out_path}"
        )
        mismatch = check_against_labels_tsv(split, out_path)
        if mismatch is not None:
            mismatches.append(mismatch)

    if mismatches:
        raise SystemExit(
            "Stroke cache disagrees with the rendered labels.tsv (ground "
            "truth would differ between the image and stroke training "
            "paths):\n  " + "\n  ".join(mismatches)
        )
    print("\n  all caches' (ids, labels) match their crohme_<split>/labels.tsv")


if __name__ == "__main__":
    main()
