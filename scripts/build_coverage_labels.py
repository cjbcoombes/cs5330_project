"""Split each HME100K split's labels.tsv by whether CROHME's vocabulary
covers every token in the expression.

Why this exists (not in the original plan doc -- added when the vocab-union
work surfaced a real coverage gap): HME100K has 70 tokens CROHME never uses,
spread across ~22% of HME100K train expressions, and CROHME contains *zero*
occurrences of some capitals (D, J, K, Q, U, Z) that HME100K uses thousands
of times. That's a genuine, irreducible corpus gap -- roughly a fifth of
HME100K expressions contain at least one symbol CROHME-only pretraining
could never have taught. Folded into the overall ExpRate, it bounds (and
muddies) the four-arm transfer comparison. This script isolates it: restrict
ExpRate to the subset HME100K expressions whose symbols are *entirely*
covered by CROHME's token set, so the transfer measurement isn't diluted by
a gap no amount of pretraining could close.

Usage:
    uv run python scripts/build_coverage_labels.py
    uv run python scripts/build_coverage_labels.py --splits hme100k_test

For each `data/processed/<split>/labels.tsv` in `--splits` (default: train,
val, test), writes, alongside it:

    labels_covered.tsv    rows whose every token is in CROHME train's vocab
    labels_uncovered.tsv  the complement

Then those are just `--labels-file labels_covered.tsv` / `labels_uncovered.tsv`
on `hmer_latex.evaluate` -- reusing the existing labels_file mechanism
(`HMEDataset`, `loaders.make_loader`) rather than adding new machinery.

The covering token set is derived from `crohme_train/labels.tsv` only --
never val/test -- matching how `vocab.json` itself is built, so "covered"
means exactly "CROHME pretraining could have seen every symbol here."
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
CROHME_TRAIN_LABELS = PROCESSED_DIR / "crohme_train" / "labels.tsv"

DEFAULT_SPLITS = ["hme100k_train", "hme100k_val", "hme100k_test"]


def read_rows(labels_path: Path) -> list[list[str]]:
    with open(labels_path, newline="") as f:
        return [row for row in csv.reader(f, delimiter="\t") if row]


def write_rows(labels_path: Path, rows: list[list[str]]) -> None:
    with open(labels_path, "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(rows)


def crohme_token_set(crohme_train_labels: Path) -> set[str]:
    """The set of tokens appearing anywhere in CROHME's *train* labels --
    exactly what a CROHME-pretrained model could have learned to emit.

    Train only, never val/test: this mirrors how `Vocab.build_from_labels`
    is invoked in `scripts/prepare_data.py`, and using val/test here would
    leak information no actual pretraining run has access to.
    """
    tokens: set[str] = set()
    for _, latex in crohme_train_labels_rows(crohme_train_labels):
        tokens.update(latex.strip().split())
    return tokens


def crohme_train_labels_rows(path: Path) -> list[tuple[str, str]]:
    return [(row[0], row[1]) for row in read_rows(path)]


def partition(rows: list[list[str]], covering_tokens: set[str]) -> tuple[list[list[str]], list[list[str]]]:
    covered, uncovered = [], []
    for row in rows:
        latex = row[1]
        if set(latex.strip().split()) <= covering_tokens:
            covered.append(row)
        else:
            uncovered.append(row)
    return covered, uncovered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=DEFAULT_SPLITS, help="processed split dirs, e.g. hme100k_test")
    parser.add_argument(
        "--crohme-train-labels",
        default=str(CROHME_TRAIN_LABELS),
        help="source of the covering token set (CROHME train only, never val/test)",
    )
    args = parser.parse_args()

    crohme_labels_path = Path(args.crohme_train_labels)
    if not crohme_labels_path.exists():
        raise SystemExit(
            f"Missing {crohme_labels_path}.\n\nRun: uv run python scripts/prepare_data.py"
        )

    covering_tokens = crohme_token_set(crohme_labels_path)
    print(f"CROHME train covering set: {len(covering_tokens)} tokens, from {crohme_labels_path}")

    print(f"\n{'=' * 66}\nbuild_coverage_labels summary\n{'=' * 66}")
    for split in args.splits:
        split_dir = PROCESSED_DIR / split
        labels_path = split_dir / "labels.tsv"
        if not labels_path.exists():
            print(f"  {split:<16} missing {labels_path}, skipped")
            continue

        rows = read_rows(labels_path)
        covered, uncovered = partition(rows, covering_tokens)
        write_rows(split_dir / "labels_covered.tsv", covered)
        write_rows(split_dir / "labels_uncovered.tsv", uncovered)

        total = len(rows)
        frac = (len(covered) / total * 100) if total else 0.0
        print(
            f"  {split:<16} {total:>7} total   {len(covered):>7} covered "
            f"({frac:5.2f}%)   {len(uncovered):>7} uncovered"
        )


if __name__ == "__main__":
    main()
