"""Parse CROHME InkML once per split into a single .npz "stroke cache".

Rendering on the fly (`render_inkml.render_strokes`) is cheap (~0.26 ms/
sample, see the plan doc), but re-parsing the XML every epoch is not free
and the stroke-variation training path (`data/variations.py`,
`StrokeVariationDataset` in `datasets.py`) wants to re-rasterize the *same*
underlying ink many times with different jitter. This module does the InkML
parse once per split and stores the result as flat numpy arrays, so loading
is just a few array slices rather than an XML parse.

The on-disk layout concatenates every expression's points into one (N, 2)
array, with two offset arrays recording where each stroke and each
expression begins:

    points          (N, 2)   float32   all points, all strokes, all expressions
    stroke_offsets  (S + 1,) int64     stroke i is points[stroke_offsets[i]:stroke_offsets[i+1]]
    expr_offsets    (E + 1,) int64     expression j's strokes are stroke_offsets[expr_offsets[j]:expr_offsets[j+1]+1]
    ids             (E,)     str       expression id (the source .inkml stem)
    labels          (E,)     str       tokenized, canonicalized LaTeX label

Labels go through the exact same `tokenize_latex` + `is_corrupt_label`
pipeline as `render_inkml.render_dataset`, so the cache's (ids, labels) must
match a `labels.tsv` written by that function byte-for-byte -- that equality
is verified in `scripts/build_stroke_cache.py` and in the tests here.
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from tqdm import tqdm

from hmer_latex.data.render_inkml import parse_inkml
from hmer_latex.data.vocab import is_corrupt_label


def _collect(inkml_dirs: list[Path], show_progress: bool = True):
    paths: list[Path] = []
    for inkml_dir in inkml_dirs:
        paths.extend(sorted(Path(inkml_dir).rglob("*.inkml")))

    points_chunks: list[np.ndarray] = []
    stroke_offsets = [0]
    expr_offsets = [0]
    ids: list[str] = []
    labels: list[str] = []

    skipped = 0
    corrupt = 0
    for path in tqdm(paths, desc="stroke_cache", disable=not show_progress):
        try:
            expr = parse_inkml(path)
        except ET.ParseError:
            skipped += 1
            continue
        except Exception:  # noqa: BLE001 -- mirror render_dataset's tolerance
            skipped += 1
            continue

        if not expr.label:
            skipped += 1
            continue
        if is_corrupt_label(expr.label):
            skipped += 1
            corrupt += 1
            continue
        if not expr.strokes:
            skipped += 1
            continue

        for stroke in expr.strokes:
            points_chunks.append(stroke.astype(np.float32))
            stroke_offsets.append(stroke_offsets[-1] + len(stroke))
        expr_offsets.append(len(stroke_offsets) - 1)
        ids.append(path.stem)
        labels.append(expr.label)

    points = (
        np.concatenate(points_chunks, axis=0)
        if points_chunks
        else np.zeros((0, 2), dtype=np.float32)
    )
    return {
        "points": points,
        "stroke_offsets": np.asarray(stroke_offsets, dtype=np.int64),
        "expr_offsets": np.asarray(expr_offsets, dtype=np.int64),
        "ids": np.asarray(ids, dtype=object),
        "labels": np.asarray(labels, dtype=object),
    }, skipped, corrupt


def save_stroke_cache(
    inkml_dirs: list[Path], out_path: Path, show_progress: bool = True
) -> tuple[int, int, int]:
    """Parse `inkml_dirs` and write the cache to `out_path` (.npz).

    Returns (n_written, n_skipped, n_corrupt), matching
    `render_inkml.render_dataset`'s return shape.
    """
    arrays, skipped, corrupt = _collect(inkml_dirs, show_progress=show_progress)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    return len(arrays["ids"]), skipped, corrupt


class StrokeCache:
    """Loads a .npz written by `save_stroke_cache` and serves
    `(strokes, label)` pairs -- exactly `render_strokes`'s input contract."""

    def __init__(self, path: Path):
        data = np.load(Path(path), allow_pickle=True)
        self.points: np.ndarray = data["points"]
        self.stroke_offsets: np.ndarray = data["stroke_offsets"]
        self.expr_offsets: np.ndarray = data["expr_offsets"]
        self.ids: list[str] = [str(x) for x in data["ids"]]
        self.labels: list[str] = [str(x) for x in data["labels"]]
        # Built once here rather than linear-scanned per lookup -- the viz
        # tool's sample ids are InkML stems (`<stem>.png` minus the
        # extension) and a user dragging sliders expects get_by_id to be
        # instant, not O(E) per render.
        self._id_to_idx: dict[str, int] = {expr_id: i for i, expr_id in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[list[np.ndarray], str]:
        s_lo, s_hi = self.expr_offsets[idx], self.expr_offsets[idx + 1]
        strokes = [
            self.points[self.stroke_offsets[s] : self.stroke_offsets[s + 1]]
            for s in range(s_lo, s_hi)
        ]
        return strokes, self.labels[idx]

    def get_by_id(self, expr_id: str) -> tuple[list[np.ndarray], str]:
        """Look up by the InkML stem instead of cache index -- the viz
        layer only ever has a sample id (a filename stem), never the
        cache's internal row number, so this is the entry point it uses."""
        try:
            idx = self._id_to_idx[expr_id]
        except KeyError:
            raise KeyError(f"unknown expression id: {expr_id!r}") from None
        return self[idx]

    @property
    def samples(self) -> list[tuple[str, str]]:
        """(id, label) pairs, parallel to HMEDataset.samples."""
        return list(zip(self.ids, self.labels))
