"""Builds `submission_files.txt`: the exact file list for the informal
submission zip, one repo-relative path per line.

Not a general-purpose packaging tool -- the checkpoint/data selections
below are this submission's specific choices (see the conversation that
produced this script), not something later runs should expect to rederive
automatically. Re-run after changing which checkpoints/notebooks are kept;
don't hand-edit submission_files.txt.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Tracked files, minus cluster/report-only material that doesn't belong in
# an informal submission: sbatch job scripts (cluster-specific), the
# pre-implementation viz planning doc (superseded by the shipped tool), and
# the two notebooks (+ their rendered figures) built specifically to produce
# report figures rather than to demo anything.
EXCLUDED_TRACKED_PREFIXES = (
    "scripts/bttr_eval.sbatch",
    "scripts/bttr_run1.sbatch",
    "scripts/bttr_run2_resume.sbatch",
    "scripts/bttr_run2.sbatch",
    "scripts/row_lstm_epoch_timing.sbatch",
    "scripts/row_lstm_run1.sbatch",
    "scripts/xfer_finetune.sbatch",
    "scripts/xfer_pipeline.sbatch",
    "scripts/xfer_pretrain.sbatch",
    "scripts/xfer2_datascale.sbatch",
    "scripts/xfer2_finetune.sbatch",
    "scripts/xfer2_pretrain.sbatch",
    "scripts/xfer2_timing.sbatch",
    "docs/viz_tool_plan.md",
    "notebooks/viz_augmentation_levels.ipynb",
    "notebooks/xfer2_level_seed_matrix.ipynb",
    "notebooks/figures/augmentation_levels.png",
    "notebooks/figures/xfer2_level_seed_matrix.png",
    "project_proposal.pdf",
)

# Checkpoint runs kept for the submission: enough to run the viz demo and
# inspect_generate.ipynb without shipping all ~30 local runs (~4.5G).
# bttr_run1_scratch3_12368262 is required by inspect_generate.ipynb; the
# rest are the final reported results (row LSTM encoder, one seed each of
# the xfer2 CROHME->HME100K transfer arms). Only last.pt per run, not
# best.pt -- inspect_generate.ipynb's CHECKPOINT is last.pt to match.
CHECKPOINT_RUNS = [
    "bttr_run1_scratch3_12368262",
    "row_lstm_run1_12507084",
    "xfer2_pre_plain_s0",
    "xfer2_pre_small_s0",
]
CHECKPOINT_VARIANTS = ("last.pt",)

# Vocab files: one per vocabulary a kept checkpoint's stored vocab_path
# points at, plus vocab.json since it's config.py's default for a fresh
# run and scripts/prepare_data.py's output.
VOCAB_FILES = [
    "data/processed/vocab.json",
    "data/processed/vocab_old.json",
    "data/processed/vocab_pre_bttr.json",
    "data/processed/vocab_union.json",
]

# inspect_generate.ipynb's make_loader(..., limit=24) reads the first 24
# rows of crohme_test/labels.tsv, in file order -- not the whole split.
NOTEBOOK_SAMPLE_COUNT = 24

# Untracked files that still belong in the submission.
EXTRA_FILES = [
    "PROFESSOR_START_HERE.md",
]


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, check=True, text=True
    ).stdout.splitlines()
    return [f for f in out if not f.startswith(EXCLUDED_TRACKED_PREFIXES)]


def checkpoint_files() -> list[str]:
    paths = []
    for run in CHECKPOINT_RUNS:
        for variant in CHECKPOINT_VARIANTS:
            p = REPO_ROOT / "checkpoints" / run / variant
            if p.is_file():
                paths.append(f"checkpoints/{run}/{variant}")
    return paths


def curated_viz_sample_files() -> list[str]:
    """Every (dir, labels.tsv, image) the viz app's curated manifest
    actually opens, per src/hmer_latex/viz/curated_samples.json."""
    manifest = json.loads((REPO_ROOT / "src/hmer_latex/viz/curated_samples.json").read_text())
    paths = []
    for source in manifest["sources"]:
        rel_dir = source["dir"]
        paths.append(f"{rel_dir}/labels.tsv")
        for sample in source["samples"]:
            paths.append(f"{rel_dir}/{sample['id']}")
        stroke_cache = source.get("stroke_cache")
        if stroke_cache:
            paths.append(stroke_cache)
    return paths


def notebook_sample_files() -> list[str]:
    """The first NOTEBOOK_SAMPLE_COUNT images inspect_generate.ipynb's
    make_loader(..., limit=24) call will actually read."""
    labels_path = REPO_ROOT / "data/processed/crohme_test/labels.tsv"
    lines = labels_path.read_text().splitlines()[:NOTEBOOK_SAMPLE_COUNT]
    filenames = [line.split("\t", 1)[0] for line in lines if line]
    return ["data/processed/crohme_test/labels.tsv"] + [
        f"data/processed/crohme_test/{name}" for name in filenames
    ]


def main() -> None:
    files = set(tracked_files())
    files.update(checkpoint_files())
    files.update(curated_viz_sample_files())
    files.update(notebook_sample_files())
    files.update(VOCAB_FILES)
    files.update(EXTRA_FILES)

    missing = [f for f in files if not (REPO_ROOT / f).is_file()]
    if missing:
        raise SystemExit(f"manifest references missing files: {missing}")

    out_path = REPO_ROOT / "submission_files.txt"
    out_path.write_text("\n".join(sorted(files)) + "\n")
    print(f"wrote {len(files)} paths to {out_path}")


if __name__ == "__main__":
    main()
