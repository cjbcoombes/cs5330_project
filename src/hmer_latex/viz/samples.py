"""Sample-image discovery for the viz app.

Two layers:

- `SampleStore` scans a single directory laid out like
  `data/processed/crohme_test/`: a flat folder of `.png` images plus a
  `labels.tsv` (filename<TAB>space-joined-LaTeX-tokens), the same format
  `HMEDataset._load_labels` reads (see data/datasets.py).
- `SampleCatalog` sits on top of a committed manifest
  (`curated_samples.json`, built by `scripts/build_viz_samples.py`) and
  builds one `SampleStore` per manifest source, restricted to that
  source's curated id list. This is the curated-sample picker the module
  docstring used to defer as "M3's job" -- that milestone has landed, so
  the catalog (not a bare directory scan) is now the entry point `app.py`
  uses; `SampleStore` remains the lower layer it's built from.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from hmer_latex.data.stroke_cache import StrokeCache


class SampleStore:
    """Scans a directory of (image, label) pairs, as a `labels.tsv`
    directory, and exposes them by id."""

    def __init__(
        self,
        sample_root: str | Path,
        only: set[str] | None = None,
        labels_file: str = "labels.tsv",
    ):
        self.sample_root = Path(sample_root)

        # {sample_id: {"filename": str, "reference_tokens": list[str]}}
        self._entries: dict[str, dict] = {}
        labels_path = self.sample_root / labels_file
        if labels_path.is_file():
            with open(labels_path, newline="") as f:
                for row in csv.reader(f, delimiter="\t"):
                    if not row:
                        continue
                    filename, latex = row[0], row[1]
                    if only is not None and filename not in only:
                        # Restricted to a manifest's curated id list --
                        # everything else in labels.tsv is irrelevant to
                        # this source and shouldn't be scanned/opened.
                        continue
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
        """JSON-serializable list of `{id, filename, reference,
        reference_tokens}` for every scanned sample, in sorted-by-id
        order. Deliberately doesn't open each image for `width`/`height`
        -- nothing downstream reads either field, and doing so used to
        cost one `PIL.Image.open` per row (3,499 for CROHME test alone)."""
        out = []
        for sample_id, entry in sorted(self._entries.items()):
            out.append(
                {
                    "id": sample_id,
                    "filename": entry["filename"],
                    "reference": " ".join(entry["reference_tokens"]),
                    "reference_tokens": entry["reference_tokens"],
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


class SampleCatalog:
    """Curated, multi-source sample picker, backed by a committed manifest
    (see `curated_samples.json` / `scripts/build_viz_samples.py`).

    Each manifest source maps to one `SampleStore`, scoped to that
    source's curated id list via `only=`. A source whose `dir` doesn't
    exist on disk (or whose manifest ids don't resolve to any PNG) is
    reported *unavailable* through `list_sources`, not raised -- this is
    a local dev tool, and data/ is gitignored, so "the HME100K split
    isn't checked out on this machine" is an expected, non-fatal state.
    """

    def __init__(self, manifest_path: str | Path, data_root: str | Path | None = None):
        self.manifest_path = Path(manifest_path)
        # This file lives at src/hmer_latex/viz/samples.py -- three
        # parents up is src/, four is the repo root. Matches
        # viz/__main__.py's `_REPO_ROOT` and registry.py's default.
        self.data_root = (
            Path(data_root) if data_root is not None else Path(__file__).resolve().parents[3]
        )

        with open(self.manifest_path) as f:
            manifest = json.load(f)

        # {source_id: {"label", "dir", "stroke_cache_path" (Path | None),
        #  "tags_by_id", "store", "available", "unavailable_reason"}}
        self._sources: dict[str, dict] = {}
        # Lazily built, cached per source -- a StrokeCache loads a whole
        # .npz, so it shouldn't happen until a render actually needs it.
        self._stroke_caches: dict[str, StrokeCache] = {}

        for source in manifest["sources"]:
            source_id = source["id"]
            ids = [entry["id"] for entry in source["samples"]]
            tags_by_id = {entry["id"]: entry.get("tags", []) for entry in source["samples"]}
            sample_dir = self.data_root / source["dir"]
            stroke_cache_rel = source.get("stroke_cache")
            stroke_cache_path = (
                self.data_root / stroke_cache_rel if stroke_cache_rel is not None else None
            )

            available = True
            unavailable_reason = None
            store: SampleStore | None = None
            if not sample_dir.is_dir():
                available = False
                unavailable_reason = f"directory not found: {sample_dir}"
            else:
                store = SampleStore(sample_dir, only=set(ids))
                if not store.list_samples():
                    # Directory exists but none of the manifest's curated
                    # ids resolved to an on-disk image + label row.
                    available = False
                    unavailable_reason = "no curated samples resolved on disk"

            self._sources[source_id] = {
                "label": source["label"],
                "dir": sample_dir,
                "stroke_cache_path": stroke_cache_path,
                "tags_by_id": tags_by_id,
                "store": store,
                "available": available,
                "unavailable_reason": unavailable_reason,
            }

    def _require_source(self, source_id: str) -> dict:
        if source_id not in self._sources:
            raise KeyError(f"unknown source id: {source_id!r}")
        return self._sources[source_id]

    def list_sources(self) -> list[dict]:
        """`[{id, label, count, supports_variations, available,
        unavailable_reason}]`, in manifest order."""
        out = []
        for source_id, entry in self._sources.items():
            count = len(entry["store"].list_samples()) if entry["store"] is not None else 0
            stroke_cache_path = entry["stroke_cache_path"]
            supports_variations = stroke_cache_path is not None and stroke_cache_path.is_file()
            out.append(
                {
                    "id": source_id,
                    "label": entry["label"],
                    "count": count,
                    "supports_variations": supports_variations,
                    "available": entry["available"],
                    "unavailable_reason": entry["unavailable_reason"],
                }
            )
        return out

    def list_samples(self, source_id: str) -> list[dict]:
        """Today's `SampleStore.list_samples` shape plus `tags` from the
        manifest, in the manifest's sorted-by-id order. Raises `KeyError`
        for an unknown source id."""
        entry = self._require_source(source_id)
        if entry["store"] is None:
            return []
        out = []
        for sample in entry["store"].list_samples():
            sample = dict(sample)
            sample["tags"] = entry["tags_by_id"].get(sample["id"], [])
            out.append(sample)
        return out

    def get_sample(self, source_id: str, sample_id: str) -> tuple[Image.Image, list[str]]:
        """Returns (PIL.Image, reference_tokens). Raises `KeyError` for an
        unknown source or sample id."""
        entry = self._require_source(source_id)
        if entry["store"] is None:
            raise KeyError(f"unknown sample id: {sample_id!r}")
        return entry["store"].get_sample(sample_id)

    def image_path(self, source_id: str, sample_id: str) -> Path:
        """Path to the raw image file for `sample_id` within `source_id`,
        for `send_file`. Raises `KeyError` for an unknown source or
        sample id."""
        entry = self._require_source(source_id)
        if entry["store"] is None:
            raise KeyError(f"unknown sample id: {sample_id!r}")
        return entry["store"].image_path(sample_id)

    def stroke_cache(self, source_id: str) -> StrokeCache:
        """Lazily construct (and cache) the `StrokeCache` for `source_id`.
        Raises `KeyError` for an unknown source id, or if that source
        doesn't declare a stroke cache in the manifest."""
        entry = self._require_source(source_id)
        stroke_cache_path = entry["stroke_cache_path"]
        if stroke_cache_path is None:
            raise KeyError(f"source {source_id!r} has no stroke cache (no variations support)")
        if source_id not in self._stroke_caches:
            self._stroke_caches[source_id] = StrokeCache(stroke_cache_path)
        return self._stroke_caches[source_id]
