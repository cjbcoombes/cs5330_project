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
import math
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
    "small_2": VariationConfig(
        rotation_deg=(-3.0, 3.0),
        shear_deg=(-2.0, 2.0),
        aspect_scale=(0.9, 1.1),
        warp_amplitude=0.002,
        warp_grid=4,
        stroke_jitter=0.004,
        dropout_prob=0.01,
        truncate_prob=0.03,
        truncate_frac=(0.05, 0.1),
        stroke_width=(2, 3.5),
        target_height=(60, 72),
        margin=(2, 8),
        opacity=(0.75, 1.0),
        blur_radius=(0.0, 0.6),
        illumination=0.15,
        texture_noise=6.0,
        jpeg_quality=(80, 100),
    ),
    "large_2": VariationConfig(
        rotation_deg=(-6.0, 6.0),
        shear_deg=(-6.0, 6.0),
        aspect_scale=(0.75, 1.3),
        warp_amplitude=0.008,
        warp_grid=4,
        stroke_jitter=0.01,
        dropout_prob=0.05,
        truncate_prob=0.06,
        truncate_frac=(0.1, 0.3),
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


# -- UI knob spec -------------------------------------------------------
#
# One entry per slider the viz tool exposes. `group` matches the three
# groups named in the module docstring, so the frontend can section the
# panel without hardcoding anything VariationConfig doesn't already know.
# min/max are deliberately wider than LEVELS["large"] (which is tuned for
# *training* realism) so a human dragging a slider in the viz can push
# past the training distribution to see where a model breaks.
#
# Two knobs are not a 1:1 VariationConfig field:
# - `truncate_frac_max` is the upper end of `truncate_frac`'s range; the
#   lower end is fixed at 0.0 (a UI slider for "upper bound of a range
#   whose lower bound is always 0" is simpler than two sliders for a knob
#   that's a no-op unless truncate_prob > 0 anyway).
# - `jpeg_quality` is a single 0..100 slider where 0 means "off" (maps to
#   VariationConfig.jpeg_quality=None, skipping the round-trip entirely)
#   and 1..100 maps to the degenerate range (v, v). This is the one knob
#   whose UI value is not its config value -- see config_from_values.
#
# `warp_grid` is intentionally absent: both LEVELS entries fix it at 4,
# and it's a field-resolution knob, not a realism one.
KNOB_SPEC: tuple[dict, ...] = (
    # -- geometry (stroke-space, before rasterizing) --
    {
        "name": "rotation_deg",
        "label": "Rotation (deg)",
        "group": "geometry",
        "min": -20.0,
        "max": 20.0,
        "step": 1.0,
        "none_value": 0.0,
    },
    {
        "name": "shear_deg",
        "label": "Shear (deg)",
        "group": "geometry",
        "min": -16.0,
        "max": 16.0,
        "step": 1.0,
        "none_value": 0.0,
    },
    {
        "name": "aspect_scale",
        "label": "Aspect scale",
        "group": "geometry",
        "min": 0.5,
        "max": 1.5,
        "step": 0.01,
        "none_value": 1.0,
    },
    {
        "name": "warp_amplitude",
        "label": "Warp amplitude",
        "group": "geometry",
        "min": 0.0,
        "max": 0.1,
        "step": 0.005,
        "none_value": 0.0,
    },
    {
        "name": "stroke_jitter",
        "label": "Stroke jitter",
        "group": "geometry",
        "min": 0.0,
        "max": 0.05,
        "step": 0.001,
        "none_value": 0.0,
    },
    {
        "name": "dropout_prob",
        "label": "Stroke dropout prob",
        "group": "geometry",
        "min": 0.0,
        "max": 0.2,
        "step": 0.01,
        "none_value": 0.0,
    },
    {
        "name": "truncate_prob",
        "label": "Truncation prob",
        "group": "geometry",
        "min": 0.0,
        "max": 0.3,
        "step": 0.01,
        "none_value": 0.0,
    },
    {
        # Upper end of VariationConfig.truncate_frac=(0.0, v); see the
        # note above KNOB_SPEC.
        "name": "truncate_frac_max",
        "label": "Max truncation frac",
        "group": "geometry",
        "min": 0.0,
        "max": 0.5,
        "step": 0.01,
        "none_value": 0.3,
    },
    # -- raster (passed straight into render_strokes) --
    {
        "name": "stroke_width",
        "label": "Stroke width (px)",
        "group": "raster",
        "min": 1,
        "max": 8,
        "step": 1,
        "none_value": 3,
    },
    {
        "name": "target_height",
        "label": "Target height (px)",
        "group": "raster",
        "min": 32,
        "max": 128,
        "step": 1,
        "none_value": 64,
    },
    {
        "name": "margin",
        "label": "Margin (px)",
        "group": "raster",
        "min": 0,
        "max": 24,
        "step": 1,
        "none_value": 4,
    },
    # -- photometric (post-raster, on the black-on-white "L" image) --
    {
        "name": "opacity",
        "label": "Ink opacity",
        "group": "photometric",
        "min": 0.0,
        "max": 1.0,
        "step": 0.01,
        "none_value": 1.0,
    },
    {
        "name": "blur_radius",
        "label": "Blur radius (px)",
        "group": "photometric",
        "min": 0.0,
        "max": 3.0,
        "step": 0.1,
        "none_value": 0.0,
    },
    {
        "name": "illumination",
        "label": "Illumination gradient",
        "group": "photometric",
        "min": 0.0,
        "max": 0.6,
        "step": 0.01,
        "none_value": 0.0,
    },
    {
        "name": "texture_noise",
        "label": "Texture noise",
        "group": "photometric",
        "min": 0.0,
        "max": 30.0,
        "step": 1.0,
        "none_value": 0.0,
    },
    {
        # 0 = off (-> jpeg_quality=None); 1..100 -> (v, v). See the note
        # above KNOB_SPEC -- the one knob whose UI value isn't its config
        # value.
        "name": "jpeg_quality",
        "label": "JPEG quality (0 = off)",
        "group": "photometric",
        "min": 0,
        "max": 100,
        "step": 1,
        "none_value": 0,
    },
)

_KNOB_BY_NAME: dict[str, dict] = {spec["name"]: spec for spec in KNOB_SPEC}

# knob -> VariationConfig field whose type is an int-pair (stroke_width,
# target_height, margin round-trip through render_strokes as ints) or the
# jpeg sentinel (also int-valued). Everything else in KNOB_SPEC is float.
_INT_KNOBS = frozenset({"stroke_width", "target_height", "margin", "jpeg_quality"})


def _coerce_knob_value(raw: object, none_value: float) -> float:
    """Best-effort float(raw), falling back to `none_value` for anything
    that isn't a finite number -- this is fed straight from a browser's
    JSON body, so a missing/garbled/NaN slider value must degrade to the
    no-op rather than raising or poisoning the render with a NaN."""
    if isinstance(raw, bool):  # bool is an int subclass; reject explicitly
        return none_value
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return none_value
    if not math.isfinite(value):
        return none_value
    return value


def config_from_values(values: dict) -> VariationConfig:
    """Map a flat {knob_name: value} dict (the shape the viz frontend's
    sliders send) onto a VariationConfig.

    Each KNOB_SPEC entry is clamped to its [min, max] and widened from a
    single scalar into the degenerate (v, v) range the dataclass's
    range-typed fields expect -- the UI only ever sets exact values (see
    the plan doc's decision to not expose min/max sliders separately).
    Missing keys fall back to the knob's `none_value`; unknown keys and
    non-numeric/non-finite values are silently ignored/defaulted rather
    than raised, since this is a dev tool fed by a browser, not a
    validated API.

    `config_from_values({})` is exactly `LEVELS["none"]` -- every
    none_value above was chosen to make that true.
    """
    resolved: dict[str, float] = {}
    for spec in KNOB_SPEC:
        name = spec["name"]
        raw = values.get(name, spec["none_value"])
        value = _coerce_knob_value(raw, spec["none_value"])
        value = min(max(value, spec["min"]), spec["max"])
        if name in _INT_KNOBS:
            value = int(round(value))
        resolved[name] = value

    jpeg_v = resolved["jpeg_quality"]
    jpeg_quality = None if jpeg_v <= 0 else (jpeg_v, jpeg_v)

    return VariationConfig(
        rotation_deg=(resolved["rotation_deg"], resolved["rotation_deg"]),
        shear_deg=(resolved["shear_deg"], resolved["shear_deg"]),
        aspect_scale=(resolved["aspect_scale"], resolved["aspect_scale"]),
        warp_amplitude=resolved["warp_amplitude"],
        stroke_jitter=resolved["stroke_jitter"],
        dropout_prob=resolved["dropout_prob"],
        truncate_prob=resolved["truncate_prob"],
        truncate_frac=(0.0, resolved["truncate_frac_max"]),
        stroke_width=(resolved["stroke_width"], resolved["stroke_width"]),
        target_height=(resolved["target_height"], resolved["target_height"]),
        margin=(resolved["margin"], resolved["margin"]),
        opacity=(resolved["opacity"], resolved["opacity"]),
        blur_radius=(resolved["blur_radius"], resolved["blur_radius"]),
        illumination=resolved["illumination"],
        texture_noise=resolved["texture_noise"],
        jpeg_quality=jpeg_quality,
    )


def level_extremes(level: str) -> dict:
    """The flat UI-value dict (same shape config_from_values consumes)
    for the STRONGEST joint corner a level's ranges permit -- i.e. every
    range-typed knob pinned to the end of its range furthest from the
    knob's none_value, simultaneously. This is a stress case, not a
    representative sample of what training actually feeds the model.

    Measured (20,000 real draws from LEVELS["small"] via render_variant,
    scored by normalizing each knob's distance from its no-op value so
    this function's own output = 9.0 and a clean sample = 0.0): mean
    4.65, p50 4.68, p90 5.89, p99 6.79, max 8.14 -- ZERO of 20,000 draws
    reached this function's joint-worst-case value of 9.0, and the
    median draw is only about half as severe. Training's sampler treats
    each range knob independently (see render_variant/_apply_geometry/
    _apply_photometric), so the odds of every one of the 9 range knobs
    landing at its own extreme simultaneously are astronomically small --
    this corner is essentially never visited in practice. Use
    `sample_values` for a value that IS representative of what training
    draws; use this function only when you deliberately want the
    worst-case stress config (e.g. "does the model totally fall over at
    the edge of what this level allows").

    For each range-typed knob this picks the END OF THE RANGE FURTHEST
    FROM THE KNOB'S none_value -- not the midpoint. A midpoint rule is
    wrong here too, for a different reason: LEVELS["large"]'s
    rotation_deg=(-12, 12) and shear_deg=(-10, 10) are symmetric around
    their none_value of 0, so their midpoint IS the no-op, and
    target_height=(44, 84)'s midpoint (64) is *exactly* target_height's
    none_value too -- a midpoint-based "Large" would collapse back to
    "None" on half its knobs. The scalar knobs (warp_amplitude,
    stroke_jitter, dropout_prob, truncate_prob, illumination,
    texture_noise) aren't ranges and keep their value as-is;
    truncate_frac_max takes the upper end of truncate_frac (its lower
    end is always 0, see KNOB_SPEC).

    level_extremes("none") still round-trips through config_from_values
    back to LEVELS["none"] exactly: every "none" range is degenerate
    (lo == hi == none_value), so both the "furthest end" and the
    tie-break below land on the no-op value regardless.
    """
    if level not in LEVELS:
        raise KeyError(f"unknown variation level: {level!r}")
    cfg = LEVELS[level]

    def strongest(pair: tuple[float, float], none_value: float) -> float:
        lo, hi = pair
        # Ties (e.g. rotation_deg's symmetric +/-12) resolve to `hi` --
        # "pick the positive end for determinism".
        return hi if abs(hi - none_value) >= abs(lo - none_value) else lo

    # target_height's (44, 84) in LEVELS["large"] is an exact tie in
    # distance from none_value=64, so the generic rule above is
    # ambiguous and would arbitrarily pick `hi`. Break it toward the LOW
    # end on purpose: this module's own docstring explains that
    # effective-resolution variation has to be expressed as
    # target_height jitter, and the measured HME100K/CROHME domain gap
    # is toward smaller, lower-resolution photographed ink
    # (preprocess_photo.py records HME100K heights p5=29/p50=57 against
    # CROHME's rendered default of 64) -- low is the domain-relevant
    # "strongest" direction here, not an arbitrary tie-break.
    target_height_value = cfg.target_height[0]

    # jpeg_quality's none_value is the UI sentinel 0 ("off"), which isn't
    # a member of the (lo, hi) quality range at all, so the generic
    # "furthest from none_value" rule would wrongly pick the *highest*
    # (mildest) quality in the range (90 for "large", not 40). The
    # strongest variation is the worst image quality, i.e. the range's
    # low end; 0 ("off") only when the level skips the JPEG round-trip
    # entirely.
    jpeg_value = 0 if cfg.jpeg_quality is None else cfg.jpeg_quality[0]

    values: dict[str, float] = {
        "rotation_deg": strongest(cfg.rotation_deg, 0.0),
        "shear_deg": strongest(cfg.shear_deg, 0.0),
        "aspect_scale": strongest(cfg.aspect_scale, 1.0),
        "warp_amplitude": cfg.warp_amplitude,
        "stroke_jitter": cfg.stroke_jitter,
        "dropout_prob": cfg.dropout_prob,
        "truncate_prob": cfg.truncate_prob,
        "truncate_frac_max": cfg.truncate_frac[1],
        "stroke_width": round(strongest(cfg.stroke_width, 3)),
        "target_height": round(target_height_value),
        "margin": round(strongest(cfg.margin, 4)),
        "opacity": strongest(cfg.opacity, 1.0),
        "blur_radius": strongest(cfg.blur_radius, 0.0),
        "illumination": cfg.illumination,
        "texture_noise": cfg.texture_noise,
        "jpeg_quality": jpeg_value,
    }
    return values


def sample_values(level: str, rng: np.random.Generator) -> dict:
    """The flat UI-value dict (same shape config_from_values consumes)
    for a single DRAW from a level's actual ranges -- the sampling
    counterpart to `level_extremes`. This is what a preset button should
    fill the sliders with: `level_extremes` is honest about being a
    stress corner, but a corner is not what the user asked to see when
    they click "Small" -- they want "a plausible small-augmentation
    sample", which is a draw, not a bound.

    Each range-typed knob is drawn using the exact same sampling
    primitive `render_variant` uses for that field (see
    `_apply_geometry`/`_apply_photometric`):
      - rotation_deg, shear_deg, aspect_scale, opacity, blur_radius ->
        `rng.uniform(lo, hi)`
      - stroke_width, target_height, margin -> `int(rng.integers(lo,
        hi + 1))` (note the `+ 1`: render_variant's integers calls are
        upper-inclusive, matching a [lo, hi] UI range rather than numpy's
        own upper-exclusive convention)
      - jpeg_quality -> `int(rng.integers(lo, hi + 1))` when the level's
        cfg.jpeg_quality is a range, or `0` (the UI's "off" sentinel)
        when cfg.jpeg_quality is None
    truncate_frac_max takes the level's truncate_frac[1] unchanged (it's
    a sub-range bound consumed inside `_truncate`, not an independently
    sampled knob -- the actual per-stroke truncation fraction is drawn
    fresh by render_variant from (0, truncate_frac_max) for each stroke
    that gets truncated, so there's no single "the" draw of it to show
    here). The 6 amplitude knobs (warp_amplitude, stroke_jitter,
    dropout_prob, truncate_prob, illumination, texture_noise) are single
    floats in VariationConfig, not ranges -- `level_extremes` already
    passes them through unchanged, and this does too, since that exactly
    matches what training feeds the model for those knobs.

    HONESTY NOTE: a VariationConfig built from `sample_values(level, rng)`
    and then fed to `render_variant(strokes, cfg, rng2)` will NOT be
    bit-identical to `render_variant(strokes, LEVELS[level], rng)` at the
    same seed, even with rng2 seeded identically to rng. render_variant
    interleaves its own range draws with the stochastic stages' draws
    (warp field, jitter, dropout, truncation, illumination, texture) in a
    fixed order as it runs; `sample_values` draws only the 9 range knobs,
    back to back, in KNOB_SPEC order, which is a different sequence of
    calls against the same rng and therefore consumes it differently.
    What `sample_values` guarantees is a DISTRIBUTIONALLY MATCHED draw --
    each knob's own marginal is drawn from exactly the range training
    uses -- not a replay of a specific render_variant call. That's the
    right trade here: the viz's sliders need to show the user concrete,
    inspectable numbers they can then nudge by hand, which only works if
    "the knobs" are a flat dict of scalars up front, rather than numbers
    that only exist transiently inside a single render_variant call.
    """
    if level not in LEVELS:
        raise KeyError(f"unknown variation level: {level!r}")
    cfg = LEVELS[level]

    def draw_float(pair: tuple[float, float]) -> float:
        return float(rng.uniform(pair[0], pair[1]))

    def draw_int(pair: tuple[int, int]) -> int:
        return int(rng.integers(pair[0], pair[1] + 1))

    jpeg_value = 0 if cfg.jpeg_quality is None else draw_int(cfg.jpeg_quality)

    return {
        "rotation_deg": draw_float(cfg.rotation_deg),
        "shear_deg": draw_float(cfg.shear_deg),
        "aspect_scale": draw_float(cfg.aspect_scale),
        "warp_amplitude": cfg.warp_amplitude,
        "stroke_jitter": cfg.stroke_jitter,
        "dropout_prob": cfg.dropout_prob,
        "truncate_prob": cfg.truncate_prob,
        "truncate_frac_max": cfg.truncate_frac[1],
        "stroke_width": draw_int(cfg.stroke_width),
        "target_height": draw_int(cfg.target_height),
        "margin": draw_int(cfg.margin),
        "opacity": draw_float(cfg.opacity),
        "blur_radius": draw_float(cfg.blur_radius),
        "illumination": cfg.illumination,
        "texture_noise": cfg.texture_noise,
        "jpeg_quality": jpeg_value,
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
