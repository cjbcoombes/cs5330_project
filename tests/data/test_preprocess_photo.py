"""to_canvas tests, against synthetic PIL images built inline (no real data)."""

import numpy as np
import pytest
from PIL import Image

from hmer_latex.data.preprocess_photo import to_canvas


def _low_contrast_photo(width=200, height=60, bg=165, ink=120):
    """A low-contrast grayscale image with a dark rectangular "ink" block,
    standing in for an HME100K crop (measured median luminance ~165)."""
    arr = np.full((height, width), bg, dtype=np.uint8)
    arr[height // 3 : 2 * height // 3, width // 4 : 3 * width // 4] = ink
    return Image.fromarray(arr, mode="L")


def _rgb(image: Image.Image) -> Image.Image:
    return image.convert("RGB")


def test_output_is_grayscale_black_on_white():
    """Background must land light, ink dark -- the render_inkml convention
    that HMEDataset + default_transform's polarity inversion assume."""
    image = to_canvas(_low_contrast_photo())
    assert image.mode == "L"
    arr = np.asarray(image)
    assert arr.max() > 200  # background stretched toward white
    assert (arr < 128).sum() > 0  # the ink block survives as dark pixels


def test_accepts_rgb_input():
    out_rgb = to_canvas(_rgb(_low_contrast_photo()))
    out_l = to_canvas(_low_contrast_photo())
    assert out_rgb.mode == "L"
    np.testing.assert_array_equal(np.asarray(out_rgb), np.asarray(out_l))


def test_height_fits_target_height():
    image = to_canvas(_low_contrast_photo(width=200, height=60), target_height=64)
    assert image.height <= 64


def test_aspect_preserved_and_width_capped():
    # A tall/wide ratio that fits well under the width cap.
    image = to_canvas(_low_contrast_photo(width=200, height=60), target_height=64, max_width=512)
    assert image.height == 64
    expected_width = round(200 * 64 / 60)
    assert abs(image.width - expected_width) <= 1

    # A very wide image is width-limited instead, coming out shorter than
    # target_height rather than clipped -- mirrors render_strokes.
    wide = to_canvas(_low_contrast_photo(width=5000, height=20), target_height=64, max_width=512)
    assert wide.width == 512
    assert wide.height < 64


def test_low_contrast_input_is_stretched():
    """The whole point of "stretch" mode: a narrow input range should spread
    out toward the full [0, 255] range."""
    narrow = _low_contrast_photo(bg=165, ink=140)
    out = to_canvas(narrow, mode="stretch")
    arr = np.asarray(out)
    assert arr.max() - arr.min() > (165 - 140)


def test_uniform_image_does_not_divide_by_zero():
    """A flat image has no 2nd/98th percentile spread; must not raise or
    produce NaN/inf, and must stay a valid uint8 image."""
    flat = Image.new("L", (100, 30), 180)
    out = to_canvas(flat, mode="stretch")
    arr = np.asarray(out)
    assert np.isfinite(arr).all()
    assert arr.dtype == np.uint8


def test_one_pixel_tall_input_does_not_collapse_to_zero_size():
    tall = Image.new("L", (300, 1), 100)
    out = to_canvas(tall, target_height=64, max_width=512)
    assert out.width > 0 and out.height > 0


def test_extremely_wide_input_does_not_collapse_to_zero_size():
    wide = Image.new("L", (5000, 10), 100)
    out = to_canvas(wide, target_height=64, max_width=512)
    assert out.width > 0 and out.height > 0
    assert out.width <= 512


def test_sauvola_produces_near_binary_output():
    sharp = _low_contrast_photo(bg=200, ink=30)
    out = to_canvas(sharp, mode="sauvola")
    arr = np.asarray(out)
    # near-binary: (almost) every pixel is at one of two extremes
    extreme = np.isin(arr, [0, 255])
    assert extreme.mean() > 0.95


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        to_canvas(_low_contrast_photo(), mode="bogus")
