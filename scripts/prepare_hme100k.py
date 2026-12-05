"""Preprocess HME100K to the labels.tsv + PNGs layout `HMEDataset` expects.

Usage:
    uv run python scripts/prepare_hme100k.py
    uv run python scripts/prepare_hme100k.py --splits test --workers 8
    uv run python scripts/prepare_hme100k.py --mode sauvola

Reads data/raw/hme100k/hme100k/HME100K/ (already downloaded by
download_data.py) and writes data/processed/:

    hme100k_train/  labels.tsv + PNGs   ~73,993 (74,502 minus CJK-bearing)
    hme100k_val/                           2,000   carved out of train
    hme100k_test/                         24,607   + labels_{easy,medium,hard}.tsv

Each raw JPEG is preprocessed with `preprocess_photo.to_canvas` (contrast
normalize to the black-ink-on-white "L" convention `render_inkml` uses, so
`HMEDataset` plugs in unchanged) and every label is piped through
`vocab.tokenize_latex`, exactly as `scripts/prepare_data.py` does for CROHME.

Two things this script does deliberately that aren't obvious from the specs
alone:

- **CJK/fullwidth filtering applies to the *train* split only.** 509 of the
  74,502 train labels (0.68%) contain a CJK or fullwidth character ("、"
  dominates) -- junk vocabulary entries that cost real tokens for ~nothing.
  The *test* split is left untouched: `subset/{easy,medium,hard}.json`
  partition the test stems exactly (7,721 + 10,450 + 6,436 = 24,607), and
  filtering test would break that partition for no benefit (nothing trains
  on test labels, so there's no vocab pollution to avoid).
- **The val split is carved out of train with a seeded random sample**, not
  first-N, so every arm that reruns this script sees the identical 2,000
  held-out samples regardless of training seed.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import random
import re
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from hmer_latex.data.preprocess_photo import to_canvas
from hmer_latex.data.vocab import is_corrupt_label, tokenize_latex

REPO_ROOT = Path(__file__).resolve().parent.parent
HME100K_DIR = REPO_ROOT / "data" / "raw" / "hme100k" / "hme100k" / "HME100K"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# Matches any CJK or fullwidth-form codepoint. Full-width punctuation like
# "、" and "。" dominate the HME100K occurrences; the wider fullwidth block
# is included so a stray fullwidth digit/letter is caught too.
CJK_RE = re.compile("[　-鿿＀-￯]")


def _read_raw_labels(path: Path) -> list[tuple[str, str]]:
    """(image filename, raw label) pairs, straight off disk -- not yet
    tokenized or filtered."""
    with open(path, newline="") as f:
        return [(row[0], row[1]) for row in csv.reader(f, delimiter="\t") if row]


def _process_one(args: tuple[Path, Path, str, int, int]) -> tuple[str, str | None]:
    """Worker body for the multiprocessing.Pool: decode + preprocess + save
    one image. Returns (output filename, error string or None).

    A module-level function (not a closure) so it's picklable -- required
    for `multiprocessing.Pool`, same constraint `datasets._invert` notes for
    DataLoader workers spawned on macOS.
    """
    src, dst, mode, target_height, max_width = args
    try:
        with Image.open(src) as image:
            canvas = to_canvas(image, mode=mode, target_height=target_height, max_width=max_width)
        canvas.save(dst)
        return dst.name, None
    except Exception as exc:  # noqa: BLE001 -- one bad file shouldn't kill a 74.5k-image run
        return dst.name, f"{type(exc).__name__}: {exc}"


def _run_pool(
    tasks: list[tuple[Path, Path, str, int, int]], workers: int, desc: str
) -> dict[str, str | None]:
    """filename -> error (or None on success), for every task, in order."""
    if workers <= 0:
        results = [_process_one(t) for t in tqdm(tasks, desc=desc)]
    else:
        with multiprocessing.Pool(workers) as pool:
            results = list(
                tqdm(pool.imap(_process_one, tasks, chunksize=64), total=len(tasks), desc=desc)
            )
    return dict(results)


def _write_labels(out_dir: Path, filename: str, rows: list[tuple[str, str]]) -> None:
    with open(out_dir / filename, "w", newline="") as f:
        csv.writer(f, delimiter="\t").writerows(rows)


def prepare_train_and_val(
    mode: str,
    target_height: int,
    max_width: int,
    val_size: int,
    val_seed: int,
    workers: int,
    write_train: bool,
    write_val: bool,
    labels_only: bool = False,
) -> dict[str, tuple[int, int, int]]:
    """Decode+preprocess the raw train split, carve off a val subset, and
    write whichever of hme100k_train/hme100k_val were asked for.

    `labels_only=True` is the fast re-prep path for a labels-canonicalization
    change (Stage 1.5): the raw JPEGs and the preprocessing (`to_canvas`) are
    unchanged, only `tokenize_latex`'s output differs, so there is no reason
    to re-decode 74.5k JPEGs to rewrite a labels.tsv column. It skips
    `_run_pool` and instead keeps a row only if `{stem}.png` already exists
    in the target split dir (reusing whatever image-decode failures the
    original full run already baked in), then rewrites labels.tsv in place.

    Returns {"train": (n_written, n_cjk_dropped, n_corrupt_dropped),
             "val": (n_written, 0, 0)}.
    """
    raw = _read_raw_labels(HME100K_DIR / "train_labels.txt")

    kept: list[tuple[str, str]] = []  # (filename, tokenized label)
    n_cjk = 0
    n_corrupt = 0
    for filename, raw_label in raw:
        if CJK_RE.search(raw_label):
            n_cjk += 1
            continue
        label = tokenize_latex(raw_label)
        if is_corrupt_label(label):
            n_corrupt += 1
            continue
        kept.append((filename, label))

    # Seeded, not first-N: every arm that reruns this script must see the
    # identical held-out set regardless of training seed. Unaffected by
    # labels_only as long as the set of corrupt-dropped rows is unchanged
    # between runs -- true here since HME100K contributes 0 of the 7 corrupt
    # expressions (all 7 are CROHME).
    rng = random.Random(val_seed)
    val_indices = set(rng.sample(range(len(kept)), min(val_size, len(kept))))

    train_rows = [row for i, row in enumerate(kept) if i not in val_indices]
    val_rows = [row for i, row in enumerate(kept) if i in val_indices]

    counts: dict[str, tuple[int, int, int]] = {}
    src_dir = HME100K_DIR / "train_images"

    def _write_split(split_name: str, rows_in: list[tuple[str, str]], extra: int) -> None:
        out_dir = PROCESSED_DIR / f"hme100k_{split_name}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if labels_only:
            rows = [
                (f"{Path(filename).stem}.png", label)
                for filename, label in rows_in
                if (out_dir / f"{Path(filename).stem}.png").exists()
            ]
            n_failed = len(rows_in) - len(rows)
        else:
            tasks = [
                (
                    src_dir / filename,
                    out_dir / f"{Path(filename).stem}.png",
                    mode,
                    target_height,
                    max_width,
                )
                for filename, _ in rows_in
            ]
            errors = _run_pool(tasks, workers, out_dir.name)
            rows = [
                (f"{Path(filename).stem}.png", label)
                for filename, label in rows_in
                if errors[f"{Path(filename).stem}.png"] is None
            ]
            n_failed = len(rows_in) - len(rows)
            for filename, error in errors.items():
                if error is not None:
                    tqdm.write(f"  skipped {filename}: {error}")
        _write_labels(out_dir, "labels.tsv", rows)
        counts[split_name] = (len(rows), extra, n_corrupt if split_name == "train" else 0)
        if n_failed:
            print(f"  ({n_failed} {split_name} images missing/failed)")

    if write_train:
        _write_split("train", train_rows, n_cjk)
    if write_val:
        _write_split("val", val_rows, 0)

    return counts


def prepare_test(
    mode: str, target_height: int, max_width: int, workers: int, labels_only: bool = False
) -> tuple[int, dict[str, int]]:
    """Decode+preprocess the raw test split and write hme100k_test/, plus
    labels_{easy,medium,hard}.tsv carved from subset/*.json (no CJK or
    corrupt filtering -- see the module docstring; filtering test would break
    the exact 7,721 + 10,450 + 6,436 = 24,607 subset partition for no
    benefit, since nothing trains on test labels).

    `labels_only=True` skips image decode/preprocess and reuses whatever
    hme100k_test/*.png already exist on disk -- see prepare_train_and_val's
    docstring for why this is safe for a labels-only canonicalization change.

    Returns (n_written, {subset_name: n_rows}).
    """
    raw = _read_raw_labels(HME100K_DIR / "test_labels.txt")
    tokenized = [(filename, tokenize_latex(label)) for filename, label in raw]

    out_dir = PROCESSED_DIR / "hme100k_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_dir = HME100K_DIR / "test_images"

    if labels_only:
        ok = {
            f"{Path(filename).stem}.png": (out_dir / f"{Path(filename).stem}.png").exists()
            for filename, _ in tokenized
        }
    else:
        tasks = [
            (src_dir / filename, out_dir / f"{Path(filename).stem}.png", mode, target_height, max_width)
            for filename, _ in tokenized
        ]
        errors = _run_pool(tasks, workers, out_dir.name)
        for filename, error in errors.items():
            if error is not None:
                tqdm.write(f"  skipped {filename}: {error}")
        ok = {name: error is None for name, error in errors.items()}

    label_by_stem = {
        Path(filename).stem: label
        for filename, label in tokenized
        if ok[f"{Path(filename).stem}.png"]
    }
    rows = [(f"{stem}.png", label) for stem, label in label_by_stem.items()]
    _write_labels(out_dir, "labels.tsv", rows)

    subset_counts: dict[str, int] = {}
    for subset_name in ("easy", "medium", "hard"):
        stems = json.loads((HME100K_DIR / "subset" / f"{subset_name}.json").read_text())
        subset_rows = [(f"{stem}.png", label_by_stem[stem]) for stem in stems if stem in label_by_stem]
        _write_labels(out_dir, f"labels_{subset_name}.tsv", subset_rows)
        subset_counts[subset_name] = len(subset_rows)

    return len(rows), subset_counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["train", "val", "test"])
    parser.add_argument("--mode", choices=["stretch", "sauvola"], default="stretch")
    parser.add_argument("--target-height", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=512)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--val-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--labels-only",
        action="store_true",
        help=(
            "Skip image decode/preprocess and only rewrite labels.tsv, reusing "
            "whatever PNGs already exist under data/processed/hme100k_*/. Use "
            "this for a labels-canonicalization-only change (e.g. a "
            "tokenize_latex rule update) -- the images are untouched, so "
            "re-decoding 74.5k JPEGs is pure waste."
        ),
    )
    args = parser.parse_args()

    missing = [
        p
        for p in (HME100K_DIR / "train_labels.txt", HME100K_DIR / "test_labels.txt")
        if not p.is_file()
    ]
    if missing:
        raise SystemExit(
            "Missing raw data:\n  "
            + "\n  ".join(str(p) for p in missing)
            + "\n\nRun: uv run python scripts/download_data.py hme100k"
        )

    counts: dict[str, tuple[int, int, int]] = {}
    subset_counts: dict[str, int] = {}

    if "train" in args.splits or "val" in args.splits:
        counts.update(
            prepare_train_and_val(
                mode=args.mode,
                target_height=args.target_height,
                max_width=args.max_width,
                val_size=args.val_size,
                val_seed=args.val_seed,
                workers=args.workers,
                write_train="train" in args.splits,
                write_val="val" in args.splits,
                labels_only=args.labels_only,
            )
        )

    if "test" in args.splits:
        n_test, subset_counts = prepare_test(
            mode=args.mode,
            target_height=args.target_height,
            max_width=args.max_width,
            workers=args.workers,
            labels_only=args.labels_only,
        )
        counts["test"] = (n_test, 0, 0)

    canvas = f"mode={args.mode}, ink height {args.target_height}, max width {args.max_width}"
    tag = " [labels-only]" if args.labels_only else ""
    print(f"\n{'=' * 58}\nprepare_hme100k summary  ({canvas}){tag}\n{'=' * 58}")
    for split, (written, n_cjk, n_corrupt) in counts.items():
        name = f"hme100k_{split}"
        if split == "train":
            print(
                f"  {name:<20} {written:>6} written   {n_cjk:>4} CJK-dropped"
                f"   {n_corrupt:>3} corrupt-dropped"
            )
        else:
            print(f"  {name:<20} {written:>6} written")
    if subset_counts:
        total = sum(subset_counts.values())
        print(f"  subsets: " + ", ".join(f"{k}={v}" for k, v in subset_counts.items()) + f"  (sum {total})")


if __name__ == "__main__":
    main()
