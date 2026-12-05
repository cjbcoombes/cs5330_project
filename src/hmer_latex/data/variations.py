"""Synthetic "photographic" variation of CROHME ink, for training a model
that generalizes from clean rendered strokes to photographed handwriting
(HME100K). See the plan doc's Stage 3 for the full rationale; the two facts
that shape every knob here:

1. `render_inkml.render_strokes` normalizes the stroke bounding box to
   `target_height` and places ink top-left with **no centring**. A global
   uniform *scale* on the coordinates is therefore a no-op (normalized back
   out), and a global *translation* is a no-op (bbox-relative, no centring).
   Only transforms that change the *shape* of the bbox or the relative
   geometry within it are real: rotation, shear, aspect-ratio change, warp,
   per-stroke jitter, dropout, truncation. Effective-resolution and position
   variation have to be expressed as `target_height` jitter and `margin`
   jitter passed into `render_strokes`, not as scale/translate on the
   coordinates -- doing it the other way is a silent no-op bug.
2. The measured HME100K/CROHME domain gap is as much photometric (faint,
   low-contrast, unevenly lit ink; JPEG artifacts) as geometric. The
   photometric knobs below are deliberately not an afterthought to the
   geometric ones.

Three knob groups:

- *Stroke-space* (on coordinates, before rasterizing, so nothing clips):
  rotation, shear, aspect-ratio scaling, a smooth low-frequency displacement
  field, small per-stroke offset jitter, stroke dropout, stroke truncation.
- *Render/raster* (passed into `render_strokes`): `stroke_width`,
  `target_height`, `margin`.
- *Photometric* (post-raster, on the black-on-white PIL image, so the
  result still feeds `datasets.default_transform` unchanged): opacity/
  contrast reduction, Gaussian blur, a smooth illumination gradient,
  paper-texture noise, a JPEG save/reload round-trip.

`LEVELS["none"]` is a true identity: every range collapses to its no-op
value and every stage early-returns rather than computing a null transform,
so `render_variant(strokes, LEVELS["none"], rng)` is bit-identical to
`render_strokes(strokes)` with defaults.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageFilter

from hmer_latex.data.render_inkml import render_strokes


@dataclass
class VariationConfig:
    # -- stroke-space geometry (shared across all strokes in an expression) --
    rotation_deg: tuple[float, float] = (0.0, 0.0)
    shear_deg: tuple[float, float] = (0.0, 0.0)
    aspect_scale: tuple[float, float] = (1.0, 1.0)  # >1 widens, <1 narrows

    # Smooth low-frequency displacement field: a coarse `warp_grid` x
    # `warp_grid` random grid, bilinear-upsampled, sampled at each point's
    # normalized position. `warp_amplitude` is a *fraction of the
    # expression's own bbox span* (not pixels), so its effect size doesn't
    # depend on target_height.
    warp_amplitude: float = 0.0
    warp_grid: int = 4

    # Per-stroke offset jitter, also a fraction of the bbox span.
    stroke_jitter: float = 0.0

    dropout_prob: float = 0.0  # per-stroke; never drops every stroke
    truncate_prob: float = 0.0  # per-stroke
    truncate_frac: tuple[float, float] = (0.0, 0.3)  # trailing fraction dropped

    # -- render/raster, passed straight into render_strokes --
    stroke_width: tuple[int, int] = (3, 3)
    target_height: tuple[int, int] = (64, 64)
    margin: tuple[int, int] = (4, 4)

    # -- photometric, post-raster on the black-on-white "L" image --
    opacity: tuple[float, float] = (1.0, 1.0)  # 1.0 = full-strength ink
    blur_radius: tuple[float, float] = (0.0, 0.0)
    illumination: float = 0.0  # amplitude of a smooth lighting gradient, 0..1
    texture_noise: float = 0.0  # std of additive paper-texture noise, 0..255 scale
    jpeg_quality: tuple[int, int] | None = None  # None = skip the round-trip


LEVELS: dict[str, VariationConfig] = {
    "none": VariationConfig(),
    "small": VariationConfig(
        rotation_deg=(-5.0, 5.0),
        shear_deg=(-4.0, 4.0),
        aspect_scale=(0.9, 1.1),
        warp_amplitude=0.02,
        warp_grid=4,
        stroke_jitter=0.01,
        dropout_prob=0.03,
        truncate_prob=0.05,
        truncate_frac=(0.05, 0.2),
        stroke_width=(2, 4),
        target_height=(56, 72),
        margin=(2, 8),
        opacity=(0.75, 1.0),
        blur_radius=(0.0, 0.6),
        illumination=0.15,
        texture_noise=6.0,
        jpeg_quality=(80, 100),
    ),
    "large": VariationConfig(
        rotation_deg=(-12.0, 12.0),
        shear_deg=(-10.0, 10.0),
        aspect_scale=(0.75, 1.3),
        warp_amplitude=0.06,
        warp_grid=4,
        stroke_jitter=0.025,
        dropout_prob=0.08,
        truncate_prob=0.12,
        truncate_frac=(0.1, 0.35),
        # Measured: HME100K stroke-width spread (p10/p50/p90 = 3.3/4.9/7.1)
        # is ~2x wider than CROHME's at a fixed stroke_width=3. Sweep 2..5
        # to cover it -- +/-1 around 3 is not enough (see the plan doc).
        stroke_width=(2, 5),
        target_height=(44, 84),
        margin=(2, 14),
        opacity=(0.45, 1.0),
        blur_radius=(0.0, 1.4),
        illumination=0.35,
        texture_noise=14.0,
        jpeg_quality=(40, 90),
    ),
}


def render_variant(
    strokes: list[np.ndarray], cfg: VariationConfig, rng: np.random.Generator
) -> Image.Image:
    """strokes -> a varied, rasterized "L" image, black ink (0) on white
    (255), matching render_strokes'/render_inkml's convention.

    `rng` is consumed in a fixed order (geometry, then raster params, then
    photometric), so a given (strokes, cfg, seeded rng) is always
    reproducible -- the seeding itself is the caller's job
    (`StrokeVariationDataset.set_epoch`).
    """
    strokes = _apply_geometry(strokes, cfg, rng)

    # Sampled values round-trip as explicit kwargs even when they land on
    # render_strokes's own defaults (3, 64, 4) -- passing a default
    # explicitly is identical to not passing it, which is what keeps
    # LEVELS["none"] (whose ranges are exactly (3, 3), (64, 64), (4, 4))
    # byte-for-byte equal to render_strokes(strokes) with no kwargs at all.
    stroke_width = int(rng.integers(cfg.stroke_width[0], cfg.stroke_width[1] + 1))
    target_height = int(rng.integers(cfg.target_height[0], cfg.target_height[1] + 1))
    margin = int(rng.integers(cfg.margin[0], cfg.margin[1] + 1))

    image = render_strokes(
        strokes, stroke_width=stroke_width, target_height=target_height, margin=margin
    )
    image = _apply_photometric(image, cfg, rng)
    return image


# -- stroke-space geometry --------------------------------------------------


def _apply_geometry(
    strokes: list[np.ndarray], cfg: VariationConfig, rng: np.random.Generator
) -> list[np.ndarray]:
    out = strokes

    if (
        cfg.rotation_deg != (0.0, 0.0)
        or cfg.shear_deg != (0.0, 0.0)
        or cfg.aspect_scale != (1.0, 1.0)
    ):
        angle = rng.uniform(*cfg.rotation_deg)
        shear = rng.uniform(*cfg.shear_deg)
        aspect = rng.uniform(*cfg.aspect_scale)
        out = _affine(out, angle, shear, aspect)

    if cfg.warp_amplitude > 0:
        out = _warp(out, cfg, rng)

    if cfg.stroke_jitter > 0:
        out = _jitter(out, cfg, rng)

    if cfg.dropout_prob > 0 and len(out) > 1:
        out = _dropout(out, cfg.dropout_prob, rng)

    if cfg.truncate_prob > 0:
        out = _truncate(out, cfg, rng)

    return out


def _affine(
    strokes: list[np.ndarray], angle_deg: float, shear_deg: float, aspect: float
) -> list[np.ndarray]:
    all_points = np.concatenate(strokes, axis=0)
    center = all_points.mean(axis=0)

    theta = np.radians(angle_deg)
    shear = np.radians(shear_deg)
    cos, sin = np.cos(theta), np.sin(theta)
    rot = np.array([[cos, -sin], [sin, cos]])
    shear_mat = np.array([[1.0, np.tan(shear)], [0.0, 1.0]])
    scale_mat = np.array([[aspect, 0.0], [0.0, 1.0 / aspect]])
    matrix = rot @ shear_mat @ scale_mat

    return [(stroke - center) @ matrix.T + center for stroke in strokes]


def _warp_field(grid: int, rng: np.random.Generator, size: int = 64) -> np.ndarray:
    """A (size, size, 2) smooth displacement field in [-1, 1], built by
    bilinear-upsampling a coarse random grid -- a smooth warp that reads as
    different handwriting, unlike per-point noise which just roughens the
    line into something that looks like nothing (see the plan doc)."""
    raw = rng.uniform(-1.0, 1.0, size=(grid, grid, 2)).astype(np.float32)
    field = np.empty((size, size, 2), dtype=np.float32)
    for c in range(2):
        img = Image.fromarray(raw[:, :, c], mode="F").resize((size, size), Image.BILINEAR)
        field[:, :, c] = np.asarray(img)
    return field


def _warp(
    strokes: list[np.ndarray], cfg: VariationConfig, rng: np.random.Generator
) -> list[np.ndarray]:
    all_points = np.concatenate(strokes, axis=0)
    lo = all_points.min(axis=0)
    span = np.maximum(all_points.max(axis=0) - lo, 1e-6)

    size = 64
    field = _warp_field(cfg.warp_grid, rng, size=size)
    amplitude = cfg.warp_amplitude * span.max()

    out = []
    for stroke in strokes:
        norm = np.clip((stroke - lo) / span, 0.0, 1.0)
        gx = np.clip((norm[:, 0] * (size - 1)).astype(int), 0, size - 1)
        gy = np.clip((norm[:, 1] * (size - 1)).astype(int), 0, size - 1)
        disp = field[gy, gx] * amplitude
        out.append(stroke + disp)
    return out


def _jitter(
    strokes: list[np.ndarray], cfg: VariationConfig, rng: np.random.Generator
) -> list[np.ndarray]:
    all_points = np.concatenate(strokes, axis=0)
    span = np.maximum(all_points.max(axis=0) - all_points.min(axis=0), 1e-6)
    scale = cfg.stroke_jitter * span.max()
    return [stroke + rng.normal(0.0, scale, size=2) for stroke in strokes]


def _dropout(
    strokes: list[np.ndarray], prob: float, rng: np.random.Generator
) -> list[np.ndarray]:
    keep = rng.random(len(strokes)) >= prob
    if not keep.any():
        keep[rng.integers(0, len(strokes))] = True
    return [s for s, k in zip(strokes, keep) if k]


def _truncate(
    strokes: list[np.ndarray], cfg: VariationConfig, rng: np.random.Generator
) -> list[np.ndarray]:
    out = []
    for stroke in strokes:
        if len(stroke) > 2 and rng.random() < cfg.truncate_prob:
            frac = rng.uniform(*cfg.truncate_frac)
            keep_n = max(2, int(round(len(stroke) * (1.0 - frac))))
            out.append(stroke[:keep_n])
        else:
            out.append(stroke)
    return out


# -- photometric -------------------------------------------------------------


def _apply_photometric(
    image: Image.Image, cfg: VariationConfig, rng: np.random.Generator
) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32)

    if cfg.opacity != (1.0, 1.0):
        opacity = rng.uniform(*cfg.opacity)
        arr = 255.0 - (255.0 - arr) * opacity

    if cfg.illumination > 0:
        h, w = arr.shape
        field = _warp_field(3, rng, size=max(h, w, 2))
        grad = field[:h, :w, 0]
        arr = arr + grad * (cfg.illumination * 255.0)

    if cfg.texture_noise > 0:
        arr = arr + rng.normal(0.0, cfg.texture_noise, size=arr.shape)

    arr = np.clip(arr, 0.0, 255.0)
    image = Image.fromarray(arr.astype(np.uint8), mode="L")

    if cfg.blur_radius != (0.0, 0.0):
        radius = rng.uniform(*cfg.blur_radius)
        if radius > 0:
            image = image.filter(ImageFilter.GaussianBlur(radius))

    if cfg.jpeg_quality is not None:
        quality = int(rng.integers(cfg.jpeg_quality[0], cfg.jpeg_quality[1] + 1))
        buf = io.BytesIO()
        image.convert("L").save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        image = Image.open(buf).convert("L")

    return image
