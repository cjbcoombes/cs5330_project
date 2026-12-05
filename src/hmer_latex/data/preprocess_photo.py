"""Preprocess photographed handwritten-math images (HME100K) to the same
black-ink-on-white grayscale convention `render_inkml` produces for CROHME.

HME100K images are tightly cropped JPEGs, mixed RGB/L, low-contrast and
unevenly lit (measured: 5th pct luminance 30, median 165, 95th pct 176;
heights p5=29, p50=57, p95=151). Per-channel mean spread is only ~7.7/255 --
ink is near-neutral, so plain luminance (`convert("L")`) loses nothing and no
channel trick helps.

This module owns exactly one primitive, mirroring `render_strokes`'s role for
InkML:

    to_canvas(image, mode, target_height, max_width) -> Image.Image

Output is `"L"`, background white (255-ish), ink dark -- the same
`BACKGROUND`/`INK` convention as `render_inkml`, so `HMEDataset` and
`datasets.default_transform`'s polarity inversion work completely unchanged.
There is no scipy / opencv / scikit-image in this project's venv (hand-tuned
platform-split torch pins protect a CUDA driver ceiling on the HPC), so
everything here is numpy + PIL.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

MIN_SIDE = 4  # floor on any output dimension; mirrors render_inkml's min_side


def _resize_to_canvas(image: Image.Image, target_height: int, max_width: int) -> Image.Image:
    """Resize preserving aspect ratio to `target_height` tall, width capped
    at `max_width`. Mirrors `render_strokes`'s single-scale-factor, width-cap
    logic: fit the height, then back off if that would overflow `max_width`
    (which comes out shorter than `target_height` instead of clipped).

    `width`/`height` are floored at 1 so a 1-pixel-tall or zero-area input
    image can't produce a zero or negative scale factor.
    """
    width, height = image.size
    width, height = max(width, 1), max(height, 1)

    scale = target_height / height
    scale = min(scale, max_width / width)

    new_width = int(np.clip(round(width * scale), MIN_SIDE, max_width))
    new_height = int(np.clip(round(height * scale), MIN_SIDE, target_height))
    return image.resize((new_width, new_height), Image.LANCZOS)


def _stretch(arr: np.ndarray) -> np.ndarray:
    """Per-image 2nd/98th percentile contrast stretch, clipped to [0, 255].

    Keeps paper texture and faint strokes rather than binarizing them away --
    the point is to measure the real photographic domain gap, not to
    preprocess it into looking like CROHME.
    """
    lo, hi = np.percentile(arr, [2, 98])
    if hi - lo < 1e-6:
        # Uniform (or near-uniform) image: stretching would divide by ~0.
        # Leave it as a flat mid-gray rather than blowing up to noise.
        return np.full_like(arr, 255.0 if arr.mean() > 127 else 0.0, dtype=np.float64)
    stretched = (arr.astype(np.float64) - lo) * (255.0 / (hi - lo))
    return np.clip(stretched, 0.0, 255.0)


def _integral_image(arr: np.ndarray) -> np.ndarray:
    """Zero-padded 2D cumulative sum, for O(1) windowed sums via inclusion-
    exclusion. Standard "summed-area table" trick, used here in place of
    scipy.ndimage's uniform_filter (not available in this venv)."""
    return np.pad(arr.astype(np.float64), ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)


def _windowed_mean_var(arr: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Local mean and variance over a (2*radius+1)^2 window, via two integral
    images (one of the values, one of the squared values)."""
    h, w = arr.shape
    integral = _integral_image(arr)
    integral_sq = _integral_image(arr.astype(np.float64) ** 2)

    y0 = np.clip(np.arange(h) - radius, 0, h)
    y1 = np.clip(np.arange(h) + radius + 1, 0, h)
    x0 = np.clip(np.arange(w) - radius, 0, w)
    x1 = np.clip(np.arange(w) + radius + 1, 0, w)

    def window_sum(table: np.ndarray) -> np.ndarray:
        # table is the padded integral image; inclusion-exclusion over the
        # four corners of each pixel's window, broadcast across rows/cols.
        a = table[y1[:, None], x1[None, :]]
        b = table[y0[:, None], x1[None, :]]
        c = table[y1[:, None], x0[None, :]]
        d = table[y0[:, None], x0[None, :]]
        return a - b - c + d

    counts = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    sums = window_sum(integral)
    sums_sq = window_sum(integral_sq)
    mean = sums / counts
    var = np.maximum(sums_sq / counts - mean**2, 0.0)
    return mean, var


def _sauvola(arr: np.ndarray, radius: int = 8, k: float = 0.2, r: float = 128.0) -> np.ndarray:
    """Sauvola local adaptive threshold: near-binary output.

    threshold(x, y) = mean(x, y) * (1 + k * (std(x, y) / r - 1))

    A pixel darker than its local threshold is ink (0); otherwise background
    (255). Kept as an ablation, not the default -- binarizing toward the
    CROHME look would make transfer partly a measurement of our own
    preprocessing rather than of the real photographic domain gap.
    """
    mean, var = _windowed_mean_var(arr, radius)
    std = np.sqrt(var)
    threshold = mean * (1.0 + k * (std / r - 1.0))
    return np.where(arr.astype(np.float64) <= threshold, 0.0, 255.0)


def to_canvas(
    image: Image.Image,
    mode: str = "stretch",
    target_height: int = 64,
    max_width: int = 512,
) -> Image.Image:
    """Photographed math image -> black-ink-on-white `"L"` canvas.

    Pipeline: `convert("L")` (plain luminance is enough -- ink is
    near-neutral, see module docstring) -> resize to `target_height` tall
    preserving aspect, width capped at `max_width` (LANCZOS) -> contrast
    normalize. Resize happens *before* normalizing so percentiles/thresholds
    are computed on what the model actually sees, not on the raw crop.

    `mode`:
      - "stretch" (default): per-image 2nd/98th percentile contrast stretch.
      - "sauvola": local adaptive threshold, near-binary.
    """
    if mode not in ("stretch", "sauvola"):
        raise ValueError(f"unknown mode {mode!r}, expected 'stretch' or 'sauvola'")

    gray = image.convert("L")
    resized = _resize_to_canvas(gray, target_height=target_height, max_width=max_width)
    arr = np.asarray(resized)

    if mode == "stretch":
        out = _stretch(arr)
    else:
        out = _sauvola(arr)

    return Image.fromarray(out.astype(np.uint8), mode="L")
