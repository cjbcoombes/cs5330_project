"""Variation-renderer tests, against synthetic strokes (no real data)."""

import time

import numpy as np

from hmer_latex.data.render_inkml import render_strokes
from hmer_latex.data.variations import LEVELS, VariationConfig, render_variant


def make_strokes():
    return [
        np.array([[0.0, 0.0], [50.0, 30.0], [80.0, 10.0]]),
        np.array([[20.0, 40.0], [25.0, 45.0]]),
        np.array([[60.0, 5.0]]),  # a dot
    ]


def test_none_is_bit_identical_to_plain_render():
    strokes = make_strokes()
    plain = render_strokes(strokes)
    varied = render_variant(strokes, LEVELS["none"], np.random.default_rng(0))
    assert varied.mode == plain.mode
    assert varied.size == plain.size
    np.testing.assert_array_equal(np.asarray(varied), np.asarray(plain))


def test_none_identical_regardless_of_rng_state():
    """The "none" level must consume no effective randomness -- the output
    can't depend on the rng's internal state."""
    strokes = make_strokes()
    a = render_variant(strokes, LEVELS["none"], np.random.default_rng(1))
    b = render_variant(strokes, LEVELS["none"], np.random.default_rng(999))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_repeated_seed_is_identical():
    strokes = make_strokes()
    for level in ("small", "large"):
        a = render_variant(strokes, LEVELS[level], np.random.default_rng(42))
        b = render_variant(strokes, LEVELS[level], np.random.default_rng(42))
        assert a.size == b.size
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_different_seeds_produce_different_output():
    strokes = make_strokes()
    for level in ("small", "large"):
        images = [
            np.asarray(render_variant(strokes, LEVELS[level], np.random.default_rng(seed)))
            for seed in range(8)
        ]
        # Not every pair needs to differ (sizes can coincidentally match),
        # but they can't all be identical to the first.
        assert any(
            img.shape != images[0].shape or not np.array_equal(img, images[0])
            for img in images[1:]
        )


def test_output_stays_grayscale_black_on_white():
    strokes = make_strokes()
    for level in LEVELS:
        for seed in range(10):
            image = render_variant(strokes, LEVELS[level], np.random.default_rng(seed))
            assert image.mode == "L"
            arr = np.asarray(image)
            assert arr.min() <= 128  # some ink somewhere
            assert arr.max() >= 128  # background somewhere (not all-ink)


def test_large_level_keeps_ink_on_canvas_over_many_seeds():
    """Regression guard: the margin/rotation/warp interaction must not
    clip ink off the canvas or produce a blank render."""
    strokes = make_strokes()
    for seed in range(200):
        image = render_variant(strokes, LEVELS["large"], np.random.default_rng(seed))
        arr = np.asarray(image)
        assert (arr < 200).sum() > 0, f"seed {seed} produced no ink"


def test_stroke_dropout_never_empties_an_expression():
    strokes = make_strokes()
    cfg = VariationConfig(dropout_prob=0.99)
    for seed in range(200):
        image = render_variant(strokes, cfg, np.random.default_rng(seed))
        arr = np.asarray(image)
        assert (arr < 200).sum() > 0, f"seed {seed} dropped every stroke"


def test_warp_is_a_smooth_field_not_per_point_noise():
    """Adjacent points on the same stroke should be displaced similarly --
    a smooth low-frequency warp, not independent per-point jitter."""
    from hmer_latex.data.variations import _warp

    # A dense straight stroke: if warp were independent per-point noise,
    # consecutive displacements would be uncorrelated; a smooth field keeps
    # them close.
    stroke = np.stack([np.linspace(0, 100, 50), np.full(50, 10.0)], axis=1)
    cfg = VariationConfig(warp_amplitude=0.05, warp_grid=4)
    warped = _warp([stroke], cfg, np.random.default_rng(0))[0]
    disp = warped - stroke
    step_deltas = np.diff(disp, axis=0)
    # Consecutive displacement deltas should be small relative to the
    # overall displacement magnitude -- a smooth field, not noise.
    assert np.abs(step_deltas).mean() < np.abs(disp).std() + 1e-6


def test_render_variant_benchmark():
    """Not a correctness test -- prints ms/sample per level so the on-the-fly
    rendering cost is on record (baseline: render_strokes ~0.26 ms/sample
    at 14.4 strokes / 685 points per expression, per the plan doc)."""
    rng = np.random.Generator(np.random.PCG64(0))
    strokes = [
        np.cumsum(np.random.default_rng(i).normal(0, 3, size=(50, 2)), axis=0)
        for i in range(15)
    ]
    n = 200
    for level, cfg in LEVELS.items():
        start = time.perf_counter()
        for i in range(n):
            render_variant(strokes, cfg, rng)
        elapsed = (time.perf_counter() - start) / n * 1000
        print(f"render_variant[{level}]: {elapsed:.3f} ms/sample")
