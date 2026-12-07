"""Variation-renderer tests, against synthetic strokes (no real data)."""

import time

import numpy as np

from hmer_latex.data.render_inkml import render_strokes
from hmer_latex.data.variations import (
    KNOB_SPEC,
    LEVELS,
    VariationConfig,
    config_from_values,
    level_extremes,
    render_variant,
    sample_values,
)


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


def test_config_from_values_empty_dict_is_none_level():
    assert config_from_values({}) == LEVELS["none"]


def test_level_extremes_round_trip_for_every_level():
    for level in LEVELS:
        cfg = config_from_values(level_extremes(level))
        assert isinstance(cfg, VariationConfig)
    assert config_from_values(level_extremes("none")) == LEVELS["none"]


def test_none_level_extremes_matches_render_variant_identity():
    """The headline invariant, reached through the UI mapping this time:
    a slider panel reset to the "none" preset must reproduce bare
    render_strokes exactly, same as LEVELS["none"] does directly."""
    strokes = make_strokes()
    plain = np.asarray(render_strokes(strokes))
    cfg = config_from_values(level_extremes("none"))
    varied = np.asarray(render_variant(strokes, cfg, np.random.default_rng(0)))
    np.testing.assert_array_equal(varied, plain)


def test_config_from_values_clamps_out_of_range():
    for spec in KNOB_SPEC:
        name = spec["name"]
        above = config_from_values({name: spec["max"] + 1000})
        below = config_from_values({name: spec["min"] - 1000})
        at_max = config_from_values({name: spec["max"]})
        at_min = config_from_values({name: spec["min"]})
        assert above == at_max, f"{name} did not clamp to max"
        assert below == at_min, f"{name} did not clamp to min"


def test_config_from_values_garbage_falls_back_to_none_value():
    for spec in KNOB_SPEC:
        name = spec["name"]
        for garbage in (None, "abc", float("nan"), float("inf")):
            cfg = config_from_values({name: garbage})
            assert cfg == LEVELS["none"], f"{name}={garbage!r} did not fall back to none"

    # A missing key and an unrelated unknown key must also degrade to
    # the no-op, not raise.
    assert config_from_values({"not_a_real_knob": 999}) == LEVELS["none"]
    assert config_from_values({}) == LEVELS["none"]


def test_level_extremes_small_and_large_are_not_the_none_noop():
    """Regression guard: level_extremes used to use a midpoint rule, which
    silently collapsed rotation_deg/shear_deg (symmetric ranges) and
    target_height (midpoint == none_value exactly) back to "none" for
    every level. The preset has to actually move those knobs."""
    none_cfg = LEVELS["none"]
    for level in ("small", "large"):
        cfg = config_from_values(level_extremes(level))
        assert cfg != none_cfg
        assert cfg.rotation_deg != none_cfg.rotation_deg
        assert cfg.shear_deg != none_cfg.shear_deg
        assert cfg.aspect_scale != none_cfg.aspect_scale
        assert cfg.target_height != none_cfg.target_height


def test_large_level_extremes_render_differs_materially_from_none():
    """So a future refactor of level_extremes can't silently re-flatten
    the presets: Large has to actually look different from None."""
    strokes = make_strokes()
    none_cfg = config_from_values(level_extremes("none"))
    large_cfg = config_from_values(level_extremes("large"))
    none_img = np.asarray(
        render_variant(strokes, none_cfg, np.random.default_rng(0)), dtype=np.float32
    )
    large_img = np.asarray(
        render_variant(strokes, large_cfg, np.random.default_rng(0)), dtype=np.float32
    )
    # Images can differ in size (target_height/margin moved), so compare
    # on a common canvas padded to the larger shape rather than assuming
    # equal shapes.
    h = max(none_img.shape[0], large_img.shape[0])
    w = max(none_img.shape[1], large_img.shape[1])
    none_pad = np.full((h, w), 255.0, dtype=np.float32)
    large_pad = np.full((h, w), 255.0, dtype=np.float32)
    none_pad[: none_img.shape[0], : none_img.shape[1]] = none_img
    large_pad[: large_img.shape[0], : large_img.shape[1]] = large_img
    mean_abs_diff = np.abs(none_pad - large_pad).mean()
    assert mean_abs_diff > 5.0, f"large preset barely differs from none ({mean_abs_diff:.3f})"


def test_jpeg_quality_zero_means_off():
    assert config_from_values({"jpeg_quality": 0}).jpeg_quality is None
    assert config_from_values({"jpeg_quality": 75}).jpeg_quality == (75, 75)


def test_render_variant_determinism_with_values_mapping():
    strokes = make_strokes()
    cfg = config_from_values(level_extremes("large"))
    a = render_variant(strokes, cfg, np.random.default_rng(7))
    b = render_variant(strokes, cfg, np.random.default_rng(7))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    images = [
        np.asarray(render_variant(strokes, cfg, np.random.default_rng(seed)))
        for seed in range(8)
    ]
    assert any(
        img.shape != images[0].shape or not np.array_equal(img, images[0])
        for img in images[1:]
    )


def test_knob_spec_entries_are_all_honored_by_config_from_values():
    """Guards against KNOB_SPEC growing a knob that config_from_values
    forgets to map (or vice versa): pushing every knob to its max, one
    at a time, must change *something* relative to the none config."""
    none_cfg = config_from_values({})
    for spec in KNOB_SPEC:
        name = spec["name"]
        cfg = config_from_values({name: spec["max"]})
        if spec["max"] == spec["none_value"]:
            continue  # a knob whose max is itself a no-op can't move anything
        assert cfg != none_cfg, f"KNOB_SPEC entry {name!r} has no effect on VariationConfig"


def test_sample_values_returns_every_knob_and_is_a_valid_config():
    rng = np.random.default_rng(0)
    for level in LEVELS:
        values = sample_values(level, rng)
        assert set(values.keys()) == {spec["name"] for spec in KNOB_SPEC}
        cfg = config_from_values(values)
        assert isinstance(cfg, VariationConfig)


def test_sample_values_none_matches_level_extremes_and_round_trips():
    """A draw from a degenerate range is the no-op, same as the
    joint-extreme corner -- there's nothing to sample when lo == hi."""
    rng = np.random.default_rng(0)
    assert sample_values("none", rng) == level_extremes("none")
    assert config_from_values(sample_values("none", np.random.default_rng(1))) == LEVELS["none"]
    assert config_from_values(level_extremes("none")) == LEVELS["none"]


def test_sample_values_deterministic_for_same_seed():
    for level in ("small", "large"):
        a = sample_values(level, np.random.default_rng(123))
        b = sample_values(level, np.random.default_rng(123))
        assert a == b


def test_sample_values_different_seeds_differ():
    for level in ("small", "large"):
        draws = [sample_values(level, np.random.default_rng(seed)) for seed in range(10)]
        assert any(draws[i] != draws[0] for i in range(1, len(draws)))


def test_sample_values_unknown_level_raises_key_error():
    import pytest

    with pytest.raises(KeyError):
        sample_values("not_a_real_level", np.random.default_rng(0))


def test_sample_values_every_draw_within_level_range_and_knob_spec_bounds():
    spec_by_name = {spec["name"]: spec for spec in KNOB_SPEC}
    for level in LEVELS:
        cfg = LEVELS[level]
        for seed in range(50):
            values = sample_values(level, np.random.default_rng(seed))
            for name in (
                "rotation_deg",
                "shear_deg",
                "aspect_scale",
                "stroke_width",
                "target_height",
                "margin",
                "opacity",
                "blur_radius",
            ):
                lo, hi = getattr(cfg, name)
                assert lo <= values[name] <= hi, f"{level}/{name} draw out of level range"
                spec = spec_by_name[name]
                assert spec["min"] <= values[name] <= spec["max"], f"{level}/{name} out of KNOB_SPEC bounds"
            if cfg.jpeg_quality is not None:
                lo, hi = cfg.jpeg_quality
                assert lo <= values["jpeg_quality"] <= hi
            else:
                assert values["jpeg_quality"] == 0


def test_sample_values_small_draws_span_the_range_not_a_corner():
    """The regression guard for the original bug: `level_extremes` (the
    old `level_values`) always returns the joint-worst-case corner, which
    training essentially never visits (measured: 0 of 20,000 real
    render_variant draws from LEVELS["small"] reached it). `sample_values`
    must actually draw from the range -- hitting both halves of a
    range and averaging near its centre, not piling up at one end."""
    cfg = LEVELS["small"]
    rotations = [
        sample_values("small", np.random.default_rng(seed))["rotation_deg"] for seed in range(500)
    ]
    lo, hi = cfg.rotation_deg
    mid = (lo + hi) / 2
    below = sum(1 for r in rotations if r < mid)
    above = sum(1 for r in rotations if r >= mid)
    assert below > 50, "small rotation_deg draws never hit the lower half of the range"
    assert above > 50, "small rotation_deg draws never hit the upper half of the range"
    mean_rotation = sum(rotations) / len(rotations)
    span = hi - lo
    assert abs(mean_rotation - mid) < 0.15 * span, (
        f"mean rotation_deg draw ({mean_rotation:.2f}) is far from the range centre ({mid}); "
        "looks like a corner, not a distribution"
    )

    extreme = level_extremes("small")
    range_knobs = (
        "rotation_deg",
        "shear_deg",
        "aspect_scale",
        "stroke_width",
        "target_height",
        "margin",
        "opacity",
        "blur_radius",
        "jpeg_quality",
    )
    for seed in range(200):
        draw = sample_values("small", np.random.default_rng(seed))
        assert not all(draw[name] == extreme[name] for name in range_knobs), (
            f"seed {seed} draw equals level_extremes('small') on every range knob -- "
            "sample_values is still returning the worst-case corner"
        )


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
