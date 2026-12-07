"""Build the curated sample manifest the viz tool's dropdown reads from.

Why this exists: `/api/samples` used to list an entire test split --
3,499 CROHME rows, 24,607 HME100K rows -- and `SampleStore.list_samples`
opened every one of those images just to report its width/height. That is
fine for a dataset-prep script but useless for a dev tool whose whole point
is "pick one example and look at it." It is also the wrong *kind* of list:
nothing distinguishes a one-token expression from a twelve-fraction wall of
LaTeX, or an HME100K photo CROHME's vocab can't even spell. This script
picks a small, stratified, reproducible set instead, and writes it to
`src/hmer_latex/viz/curated_samples.json` -- committed, because `data/` is
gitignored and the id list has to survive that.

CROHME selection stratifies by reference length (short <=10 tokens, medium
11-30, long >30 -- `ISICal19_1201_em_750.png`'s `- \frac 1 { 1 9 2 }` is
short; a multi-line system of equations is long) and restricts to ids
present in `crohme_strokes_test.npz`, so every curated CROHME sample can be
re-rendered through `data/variations.py`'s knobs (ids there are InkML
stems; the viz's sample id is `<stem>.png`).

HME100K selection crosses the two partitions `scripts/prepare_hme100k.py`
and `scripts/build_coverage_labels.py` already wrote next to `labels.tsv`:
difficulty (`labels_easy/medium/hard.tsv`) and CROHME-vocab coverage
(`labels_covered/uncovered.tsv` -- see that script's docstring for why
coverage matters: ~22% of HME100K test is symbols no CROHME pretraining
could have taught). Crossing them surfaces the interesting cells for the
CROHME->HME100K transfer comparison, e.g. "hard + uncovered" is the case
transfer should struggle hardest with.

Usage:
    uv run python scripts/build_viz_samples.py
    uv run python scripts/build_viz_samples.py --seed 1 --per-source 30 --force
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

CROHME_TEST_DIR = PROCESSED_DIR / "crohme_test"
CROHME_STROKE_CACHE = PROCESSED_DIR / "crohme_strokes_test.npz"
HME100K_TEST_DIR = PROCESSED_DIR / "hme100k_test"

DEFAULT_OUT = REPO_ROOT / "src" / "hmer_latex" / "viz" / "curated_samples.json"

CROHME_BUCKETS = [("short", 8), ("medium", 9), ("long", 8)]
HME100K_CELLS = [
    (("easy", "covered"), 4),
    (("easy", "uncovered"), 4),
    (("medium", "covered"), 4),
    (("medium", "uncovered"), 4),
    (("hard", "covered"), 4),
    (("hard", "uncovered"), 5),  # +1 to round 24 -> 25
]


def read_rows(labels_path: Path) -> list[list[str]]:
    with open(labels_path, newline="") as f:
        return [row for row in csv.reader(f, delimiter="\t") if row]


def bucket_for_length(n_tokens: int) -> str:
    if n_tokens <= 10:
        return "short"
    if n_tokens <= 30:
        return "medium"
    return "long"


def redistribute_shortfall(
    quotas: dict, pool_sizes: dict, rng: random.Random
) -> dict:
    """If any bucket's pool is smaller than its quota, take all of it and
    spread the shortfall across the other buckets (round-robin, biggest
    remaining pool first), reporting what happened. Returns the adjusted
    per-bucket quota dict; mutates nothing passed in."""
    quotas = dict(quotas)
    shortfall = 0
    for key, quota in list(quotas.items()):
        available = pool_sizes[key]
        if available < quota:
            print(
                f"    ! bucket {key!r} has only {available} available "
                f"(wanted {quota}); taking all of it"
            )
            shortfall += quota - available
            quotas[key] = available

    while shortfall > 0:
        # candidates that still have unused pool capacity
        candidates = [
            key
            for key in quotas
            if pool_sizes[key] > quotas[key]
        ]
        if not candidates:
            print(f"    ! {shortfall} samples short overall; no pool has spare capacity")
            break
        candidates.sort(key=lambda k: pool_sizes[k] - quotas[k], reverse=True)
        key = candidates[0]
        quotas[key] += 1
        shortfall -= 1

    return quotas


def build_crohme_samples(rng: random.Random, per_source: int) -> list[dict]:
    if not CROHME_TEST_DIR.joinpath("labels.tsv").exists():
        raise SystemExit(
            f"Missing {CROHME_TEST_DIR / 'labels.tsv'}.\n\n"
            "Run: uv run python scripts/prepare_data.py"
        )
    if not CROHME_STROKE_CACHE.exists():
        raise SystemExit(
            f"Missing {CROHME_STROKE_CACHE}.\n\n"
            "Run: uv run python scripts/build_stroke_cache.py"
        )

    from hmer_latex.data.stroke_cache import StrokeCache

    cache = StrokeCache(CROHME_STROKE_CACHE)
    cache_stems = set(cache.ids)

    rows = read_rows(CROHME_TEST_DIR / "labels.tsv")
    total_rows = len(rows)

    buckets: dict[str, list[str]] = {"short": [], "medium": [], "long": []}
    eligible = 0
    for filename, latex in rows:
        stem = filename.rsplit(".", 1)[0]
        if stem not in cache_stems:
            continue
        eligible += 1
        n_tokens = len(latex.strip().split())
        buckets[bucket_for_length(n_tokens)].append(filename)

    print(f"  crohme_test: {eligible}/{total_rows} rows eligible (present in stroke cache)")
    if eligible != total_rows:
        print(
            f"    ! {total_rows - eligible} row(s) missing from the stroke cache -- "
            "expected 0, investigate if this is nonzero"
        )

    base_quota = {name: n for name, n in CROHME_BUCKETS}
    # scale quotas if --per-source != 25, preserving the ~8/9/8 ratio
    scale = per_source / sum(base_quota.values())
    quotas = {name: max(1, round(n * scale)) for name, n in base_quota.items()}
    pool_sizes = {name: len(ids) for name, ids in buckets.items()}
    quotas = redistribute_shortfall(quotas, pool_sizes, rng)

    samples = []
    print("    bucket counts (selected/available):")
    for name, _ in CROHME_BUCKETS:
        quota = quotas[name]
        pool = buckets[name]
        chosen = rng.sample(pool, min(quota, len(pool)))
        print(f"      {name:<8} {len(chosen):>3}/{len(pool)}")
        for filename in chosen:
            samples.append({"id": filename, "tags": [name]})

    return samples


def build_hme100k_samples(rng: random.Random, per_source: int) -> list[dict]:
    difficulty_files = {
        "easy": HME100K_TEST_DIR / "labels_easy.tsv",
        "medium": HME100K_TEST_DIR / "labels_medium.tsv",
        "hard": HME100K_TEST_DIR / "labels_hard.tsv",
    }
    coverage_files = {
        "covered": HME100K_TEST_DIR / "labels_covered.tsv",
        "uncovered": HME100K_TEST_DIR / "labels_uncovered.tsv",
    }
    missing = [p for p in {**difficulty_files, **coverage_files}.values() if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing HME100K partition file(s):\n  "
            + "\n  ".join(str(p) for p in missing)
            + "\n\nRun: uv run python scripts/prepare_hme100k.py "
            "&& uv run python scripts/build_coverage_labels.py"
        )

    difficulty_ids = {
        name: {row[0] for row in read_rows(path)} for name, path in difficulty_files.items()
    }
    coverage_ids = {
        name: {row[0] for row in read_rows(path)} for name, path in coverage_files.items()
    }

    cells: dict[tuple[str, str], list[str]] = {}
    for diff_name, diff_ids in difficulty_ids.items():
        for cov_name, cov_ids in coverage_ids.items():
            cells[(diff_name, cov_name)] = sorted(diff_ids & cov_ids)

    print("  hme100k_test: cell sizes (difficulty x coverage):")
    for (diff, cov), ids in cells.items():
        print(f"    {diff:<6} x {cov:<9} {len(ids)}")

    base_quota = {cell: n for cell, n in HME100K_CELLS}
    scale = per_source / sum(base_quota.values())
    quotas = {cell: max(1, round(n * scale)) for cell, n in base_quota.items()}
    pool_sizes = {cell: len(cells[cell]) for cell in quotas}
    quotas = redistribute_shortfall(quotas, pool_sizes, rng)

    samples = []
    print("    cell counts (selected/available):")
    for cell, _ in HME100K_CELLS:
        quota = quotas[cell]
        pool = cells[cell]
        chosen = rng.sample(pool, min(quota, len(pool)))
        diff, cov = cell
        print(f"      {diff:<6} x {cov:<9} {len(chosen):>3}/{len(pool)}")
        for filename in chosen:
            samples.append({"id": filename, "tags": [diff, cov]})

    return samples


def build_manifest(seed: int, per_source: int) -> dict:
    rng = random.Random(seed)

    print(f"{'=' * 66}\nbuild_viz_samples summary (seed={seed}, per_source={per_source})\n{'=' * 66}")

    crohme_samples = sorted(build_crohme_samples(rng, per_source), key=lambda s: s["id"])
    hme100k_samples = sorted(build_hme100k_samples(rng, per_source), key=lambda s: s["id"])

    print(f"\n  total: crohme_test={len(crohme_samples)}  hme100k_test={len(hme100k_samples)}")

    return {
        "sources": [
            {
                "id": "crohme_test",
                "label": "CROHME 2023 test",
                "dir": "data/processed/crohme_test",
                "stroke_cache": "data/processed/crohme_strokes_test.npz",
                "samples": crohme_samples,
            },
            {
                "id": "hme100k_test",
                "label": "HME100K test",
                "dir": "data/processed/hme100k_test",
                "samples": hme100k_samples,
            },
        ]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, help="RNG seed (default: 0)")
    parser.add_argument(
        "--per-source", type=int, default=25, help="target sample count per source (default: 25)"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output manifest path (default: {DEFAULT_OUT.relative_to(REPO_ROOT)})",
    )
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing manifest that would change"
    )
    args = parser.parse_args()

    manifest = build_manifest(args.seed, args.per_source)
    new_text = json.dumps(manifest, indent=2) + "\n"

    if args.out.exists() and not args.force:
        existing_text = args.out.read_text()
        if existing_text != new_text:
            raise SystemExit(
                f"\n{args.out} already exists and would change. "
                "Pass --force to overwrite, or delete it to regenerate."
            )
        print(f"\n  {args.out} already up to date, no changes written")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(new_text)
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
