"""Stroke-cache tests, against synthetic InkML written to tmp_path (no real
data) -- per tests/data/test_render_inkml.py's fixture idiom."""

import numpy as np
import pytest

from hmer_latex.data.stroke_cache import StrokeCache, save_stroke_cache

INKML = """<ink xmlns="http://www.w3.org/2003/InkML">
<traceFormat><channel name="X" type="decimal"/><channel name="Y" type="decimal"/></traceFormat>
<annotation type="truth">$x^{2}$</annotation>
<trace id="0">10 10, 20 20, 30 10</trace>
<trace id="1">40 5, 45 8</trace>
</ink>
"""


@pytest.fixture
def inkml_dir(tmp_path):
    (tmp_path / "sample.inkml").write_text(INKML)
    return tmp_path


def test_round_trips_strokes_and_labels(tmp_path, inkml_dir):
    out = tmp_path / "cache.npz"
    written, skipped, corrupt = save_stroke_cache([inkml_dir], out, show_progress=False)
    assert (written, skipped, corrupt) == (1, 0, 0)

    cache = StrokeCache(out)
    assert len(cache) == 1
    strokes, label = cache[0]
    assert label == "x ^ { 2 }"
    assert len(strokes) == 2
    np.testing.assert_allclose(strokes[0], [[10.0, 10.0], [20.0, 20.0], [30.0, 10.0]])
    np.testing.assert_allclose(strokes[1], [[40.0, 5.0], [45.0, 8.0]])
    assert cache.samples == [("sample", "x ^ { 2 }")]


def test_corrupt_labels_are_dropped(tmp_path, inkml_dir):
    (inkml_dir / "corrupt.inkml").write_text(INKML.replace("$x^{2}$", "$x^{2}\\gtM$"))
    out = tmp_path / "cache.npz"
    written, skipped, corrupt = save_stroke_cache([inkml_dir], out, show_progress=False)
    assert written == 1
    assert corrupt == 1
    cache = StrokeCache(out)
    assert cache.ids == ["sample"]


def test_unparseable_file_is_skipped_not_fatal(tmp_path, inkml_dir):
    (inkml_dir / "broken.inkml").write_text("<ink>not closed")
    out = tmp_path / "cache.npz"
    written, skipped, corrupt = save_stroke_cache([inkml_dir], out, show_progress=False)
    assert written == 1
    assert skipped == 1
    assert corrupt == 0


def test_multiple_expressions_are_independently_sliceable(tmp_path):
    (tmp_path / "a.inkml").write_text(INKML)
    (tmp_path / "b.inkml").write_text(
        INKML.replace("$x^{2}$", "y").replace(
            '<trace id="0">10 10, 20 20, 30 10</trace>\n<trace id="1">40 5, 45 8</trace>',
            '<trace id="0">1 1, 2 2</trace>',
        )
    )
    out = tmp_path / "cache.npz"
    save_stroke_cache([tmp_path], out, show_progress=False)
    cache = StrokeCache(out)
    assert len(cache) == 2

    by_id = dict(zip(cache.ids, range(len(cache))))
    a_strokes, a_label = cache[by_id["a"]]
    b_strokes, b_label = cache[by_id["b"]]
    assert a_label == "x ^ { 2 }"
    assert len(a_strokes) == 2
    assert b_label == "y"
    assert len(b_strokes) == 1
    np.testing.assert_allclose(b_strokes[0], [[1.0, 1.0], [2.0, 2.0]])


def test_get_by_id_agrees_with_getitem(tmp_path):
    (tmp_path / "a.inkml").write_text(INKML)
    (tmp_path / "b.inkml").write_text(
        INKML.replace("$x^{2}$", "y").replace(
            '<trace id="0">10 10, 20 20, 30 10</trace>\n<trace id="1">40 5, 45 8</trace>',
            '<trace id="0">1 1, 2 2</trace>',
        )
    )
    out = tmp_path / "cache.npz"
    save_stroke_cache([tmp_path], out, show_progress=False)
    cache = StrokeCache(out)

    for idx, expr_id in enumerate(cache.ids):
        by_index_strokes, by_index_label = cache[idx]
        by_id_strokes, by_id_label = cache.get_by_id(expr_id)
        assert by_id_label == by_index_label
        assert len(by_id_strokes) == len(by_index_strokes)
        for a, b in zip(by_id_strokes, by_index_strokes):
            np.testing.assert_array_equal(a, b)


def test_get_by_id_unknown_id_raises_key_error(tmp_path, inkml_dir):
    out = tmp_path / "cache.npz"
    save_stroke_cache([inkml_dir], out, show_progress=False)
    cache = StrokeCache(out)
    with pytest.raises(KeyError):
        cache.get_by_id("does-not-exist")
