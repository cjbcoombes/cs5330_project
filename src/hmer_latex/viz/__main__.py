"""`python -m hmer_latex.viz` -- launch the local viz Flask app."""

from __future__ import annotations

import argparse
from pathlib import Path

from .app import create_app

# Repo root, derived from this file's location (src/hmer_latex/viz/__main__.py
# -> repo root is four parents up), not the process's cwd -- so `python -m
# hmer_latex.viz` works the same whether launched from the repo root or
# anywhere else.
_REPO_ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Local HMER inference viz tool")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument(
        "--device",
        default="cpu",
        help=(
            "Device to run inference on. Defaults to 'cpu' deliberately: this "
            "repo's pyproject.toml documents an MPS crash "
            "(MPSGraph.mm ... Placeholder shape mismatches) on "
            "HMERModel.generate's growing-length decode loop on older torch "
            "builds, so 'mps'/'cuda' are opt-in, not the default."
        ),
    )
    parser.add_argument(
        "--checkpoint-root",
        default=str(_REPO_ROOT / "checkpoints"),
        help="Directory containing one subdirectory per run, each with a best.pt and/or last.pt.",
    )
    parser.add_argument(
        "--sample-manifest",
        default=None,
        help=(
            "Path to the curated sample manifest (see curated_samples.json / "
            "scripts/build_viz_samples.py). Defaults to the manifest packaged "
            "alongside hmer_latex.viz, so this works from an installed package "
            "with no repo checkout."
        ),
    )
    parser.add_argument(
        "--data-root",
        default=str(_REPO_ROOT),
        help=(
            "Root that the manifest's 'dir'/'stroke_cache' entries (and every "
            "checkpoint's stored vocab_path) are resolved against. Defaults to "
            "the repo root derived from this file's location, not the process "
            "cwd, so launching from elsewhere still finds data/ and vocab files."
        ),
    )
    args = parser.parse_args()

    app = create_app(
        checkpoint_root=args.checkpoint_root,
        sample_manifest=args.sample_manifest,
        data_root=args.data_root,
        device=args.device,
    )
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
