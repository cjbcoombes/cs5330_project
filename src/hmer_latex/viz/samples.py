"""Sample-image discovery for the viz app.

For this milestone, "sample root" is just a directory laid out like
`data/processed/crohme_test/`: a flat folder of `.png` images plus a
`labels.tsv` (filename<TAB>space-joined-LaTeX-tokens), the same format
`HMEDataset._load_labels` reads (see data/datasets.py). Building the full
curated-sample picker (filtering by length/difficulty, a nicer id scheme,
etc.) is M3's job -- this just exposes whatever is already in that
directory.
"""

from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image


class SampleStore:
    """Scans a directory of (image, label) pairs, as a `labels.tsv`
    directory, and exposes them by id."""

    def __init__(self, sample_root: str | Path):
        self.sample_root = Path(sample_root)

        # {sample_id: {"filename": str, "reference_tokens": list[str]}}
        self._entries: dict[str, dict] = {}
        labels_path = self.sample_root / "labels.tsv"
        if labels_path.is_file():
            with open(labels_path, newline="") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if not row:
                        continue
                    filename, latex = row[0], row[1]
                    image_path = self.sample_root / filename
                    if not image_path.is_file():
                        # labels.tsv can reference images that didn't make
                        # it into this particular directory snapshot --
                        # skip rather than error, this is a dev tool.
                        continue
                    # filename is already unique within the directory, so
                    # it doubles as a stable, human-readable sample id.
                    self._entries[filename] = {
                        "filename": filename,
                        "reference_tokens": latex.strip().split(),
                    }

    def list_samples(self) -> list[dict]:
        """JSON-serializable list of `{id, filename, reference, reference_tokens,
        width, height}` for every scanned sample, in sorted-by-id order."""
        out = []
        for sample_id, entry in sorted(self._entries.items()):
            width = height = None
            try:
                with Image.open(self.sample_root / entry["filename"]) as img:
                    width, height = img.size
            except OSError:
                pass  # unreadable image -- still list it, just without dims
            out.append(
                {
                    "id": sample_id,
                    "filename": entry["filename"],
                    "reference": " ".join(entry["reference_tokens"]),
                    "reference_tokens": entry["reference_tokens"],
                    "width": width,
                    "height": height,
                }
            )
        return out

    def get_sample(self, sample_id: str) -> tuple[Image.Image, list[str]]:
        """Returns (PIL.Image, reference_tokens). Raises `KeyError` for an
        unknown id."""
        if sample_id not in self._entries:
            raise KeyError(f"unknown sample id: {sample_id!r}")
        entry = self._entries[sample_id]
        image = Image.open(self.sample_root / entry["filename"])
        image.load()  # read the file now, while we still hold the path
        return image, entry["reference_tokens"]

    def image_path(self, sample_id: str) -> Path:
        """Path to the raw image file for `sample_id`, for `send_file`.
        Raises `KeyError` for an unknown id."""
        if sample_id not in self._entries:
            raise KeyError(f"unknown sample id: {sample_id!r}")
        return self.sample_root / self._entries[sample_id]["filename"]
