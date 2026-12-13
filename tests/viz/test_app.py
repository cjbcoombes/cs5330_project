"""Tests for the Flask viz app.

Builds a tiny checkpoint directory, a tiny two-source sample manifest, and
a tiny stroke cache on the fly, the same convention as tests/test_eval.py,
rather than depending on the real checkpoints/ or data/processed/
directories (which are gitignored and may not exist in CI).
"""

from __future__ import annotations

import base64
import io
import json
from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.variations import KNOB_SPEC, LEVELS
from hmer_latex.data.vocab import EOS, PAD, SOS, UNK, Vocab
from hmer_latex.eval import build_model
from hmer_latex.viz.app import create_app
from hmer_latex.viz.registry import ModelRegistry

V = 24


def _tiny_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.model.encoder = "simple"
    config.model.d_model = 16
    config.model.nhead = 1
    config.model.num_decoder_layers = 1
    config.model.dim_feedforward = 32
    config.model.max_seq_len = 16
    return config


def _tiny_vocab() -> Vocab:
    return Vocab([chr(ord("a") + i) for i in range(V - 5)])


def _write_checkpoint(run_dir, config, vocab, **extra) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(config, len(vocab))
    blob = {
        "model": model.state_dict(),
        "epoch": 3,
        "best_exprate": 0.5,
        "config": asdict(config),
        "vocab_path": config.data.vocab_path,
    }
    blob.update(extra)
    torch.save(blob, run_dir / "best.pt")


def _write_sample_dir(sample_dir, filename_to_label: dict[str, str]) -> None:
    sample_dir.mkdir(parents=True, exist_ok=True)
    with open(sample_dir / "labels.tsv", "w") as f:
        for filename, label in filename_to_label.items():
            f.write(f"{filename}\t{label}\n")
    rng = np.random.RandomState(0)
    for filename in filename_to_label:
        arr = rng.randint(0, 256, size=(32, 48), dtype=np.uint8)
        Image.fromarray(arr, mode="L").save(sample_dir / filename)


def _write_stroke_cache(path, id_to_strokes_label: dict[str, tuple[list, str]]) -> None:
    """Writes a .npz in the exact on-disk layout StrokeCache reads --
    see data/stroke_cache.py's module docstring for the field shapes.
    Avoids depending on save_stroke_cache's InkML parsing, since this
    fixture wants direct control over ids/strokes."""
    points_chunks = []
    stroke_offsets = [0]
    expr_offsets = [0]
    ids = []
    labels = []
    for expr_id, (strokes, label) in id_to_strokes_label.items():
        for stroke in strokes:
            arr = np.asarray(stroke, dtype=np.float32)
            points_chunks.append(arr)
            stroke_offsets.append(stroke_offsets[-1] + len(arr))
        expr_offsets.append(len(stroke_offsets) - 1)
        ids.append(expr_id)
        labels.append(label)
    points = np.concatenate(points_chunks, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        points=points,
        stroke_offsets=np.asarray(stroke_offsets, dtype=np.int64),
        expr_offsets=np.asarray(expr_offsets, dtype=np.int64),
        ids=np.asarray(ids, dtype=object),
        labels=np.asarray(labels, dtype=object),
    )


def _write_manifest(tmp_path, include_unavailable: bool = False) -> dict:
    """Builds two sample directories (one with a stroke cache, one
    without) plus a manifest referencing them, all under tmp_path. Returns
    the dict of paths/ids a test might want."""
    data_root = tmp_path / "root"

    crohme_dir = data_root / "crohme_like"
    _write_sample_dir(crohme_dir, {"img_0.png": "a b + a", "img_1.png": "a a"})

    hme_dir = data_root / "hme_like"
    _write_sample_dir(hme_dir, {"test_0.png": "b b"})

    stroke_cache_path = data_root / "crohme_strokes.npz"
    _write_stroke_cache(
        stroke_cache_path,
        {
            "img_0": ([[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], [[15.0, 5.0], [20.0, 5.0]]], "a b + a"),
            "img_1": ([[[0.0, 0.0], [5.0, 5.0]]], "a a"),
        },
    )

    sources = [
        {
            "id": "crohme_like",
            "label": "CROHME-like",
            "dir": "crohme_like",
            "stroke_cache": "crohme_strokes.npz",
            "samples": [
                {"id": "img_0.png", "tags": ["short"]},
                {"id": "img_1.png", "tags": ["medium"]},
            ],
        },
        {
            "id": "hme_like",
            "label": "HME-like",
            "dir": "hme_like",
            "samples": [{"id": "test_0.png", "tags": ["easy", "covered"]}],
        },
    ]
    if include_unavailable:
        sources.append(
            {
                "id": "missing_source",
                "label": "Missing source",
                "dir": "does_not_exist",
                "samples": [{"id": "whatever.png", "tags": []}],
            }
        )

    manifest_path = tmp_path / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"sources": sources}, f)

    return {"data_root": data_root, "manifest_path": manifest_path}


def _vocab_path(tmp_path):
    vocab = Vocab([chr(ord("a") + i) for i in range(V - 5)])
    path = tmp_path / "vocab.json"
    vocab.save(path)
    return path


def _vocab_without_sos_r2l(tmp_path, filename="vocab_no_r2l.json"):
    """A vocab file genuinely missing `<sos_r2l>` -- unlike `_vocab_path`'s
    `Vocab(...)`, which always has it (SPECIAL_TOKENS always includes it
    today), this builds the itos list by hand via `Vocab._from_itos` and
    saves+reloads it so `Vocab.load`'s verbatim path (it still contains
    other specials) keeps it absent. Models like `row_lstm_run1` -- whose
    on-disk vocab predates `<sos_r2l>` -- are instances of exactly this."""
    itos = [PAD, SOS, EOS, UNK] + [chr(ord("a") + i) for i in range(V - 4)]
    vocab = Vocab._from_itos(itos)
    path = tmp_path / filename
    vocab.save(path)
    return Vocab.load(path), path


def _build_app(tmp_path, vocab_path, include_unavailable: bool = False):
    config = _tiny_config()
    config.data.vocab_path = str(vocab_path)
    vocab = Vocab.load(vocab_path)

    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint(checkpoint_root / "good_run", config, vocab)

    # A second checkpoint whose saved config claims a d_model that doesn't
    # match its actual weights -- unloadable, same trick test_eval.py uses.
    bad_dir = checkpoint_root / "bad_run"
    _write_checkpoint(bad_dir, config, vocab)
    blob = torch.load(bad_dir / "best.pt", weights_only=False)
    blob["config"]["model"]["d_model"] = 256
    torch.save(blob, bad_dir / "best.pt")

    paths = _write_manifest(tmp_path, include_unavailable=include_unavailable)

    app = create_app(
        checkpoint_root=checkpoint_root,
        sample_manifest=paths["manifest_path"],
        data_root=paths["data_root"],
        device="cpu",
    )
    app.config.update(TESTING=True)
    return app


def test_health(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/health")

    assert res.status_code == 200
    assert res.get_json() == {"status": "ok"}


def test_list_checkpoints_reports_scanned_runs(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/checkpoints")
    body = res.get_json()

    assert res.status_code == 200
    ids = {entry["id"] for entry in body}
    assert ids == {"good_run:best", "bad_run:best"}
    by_id = {entry["id"]: entry for entry in body}
    assert by_id["good_run:best"]["metadata"]["loadable"] is True
    assert by_id["bad_run:best"]["metadata"]["loadable"] is False
    assert by_id["bad_run:best"]["metadata"]["load_error"] is not None


# -- /api/sources ------------------------------------------------------


def test_list_sources_reports_supports_variations_per_source(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/sources")
    body = res.get_json()

    assert res.status_code == 200
    by_id = {entry["id"]: entry for entry in body}
    assert by_id["crohme_like"]["supports_variations"] is True
    assert by_id["crohme_like"]["available"] is True
    assert by_id["crohme_like"]["count"] == 2
    assert by_id["hme_like"]["supports_variations"] is False
    assert by_id["hme_like"]["available"] is True
    assert by_id["hme_like"]["count"] == 1


def test_list_sources_reports_missing_directory_as_unavailable_not_500(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path), include_unavailable=True)
    client = app.test_client()

    res = client.get("/api/sources")
    body = res.get_json()

    assert res.status_code == 200
    by_id = {entry["id"]: entry for entry in body}
    assert by_id["missing_source"]["available"] is False
    assert by_id["missing_source"]["unavailable_reason"]


# -- /api/samples --------------------------------------------------------


def test_list_samples_happy_path_includes_tags(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/samples?source=crohme_like")
    body = res.get_json()

    assert res.status_code == 200
    assert len(body) == 2
    by_id = {entry["id"]: entry for entry in body}
    assert by_id["img_0.png"]["reference"] == "a b + a"
    assert by_id["img_0.png"]["reference_tokens"] == ["a", "b", "+", "a"]
    assert by_id["img_0.png"]["tags"] == ["short"]
    assert by_id["img_1.png"]["tags"] == ["medium"]
    assert "width" not in by_id["img_0.png"]
    assert "height" not in by_id["img_0.png"]


def test_list_samples_missing_source_param_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/samples")

    assert 400 <= res.status_code < 500
    assert "error" in res.get_json()


def test_list_samples_unknown_source_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/samples?source=does_not_exist")

    assert 400 <= res.status_code < 500
    assert "error" in res.get_json()


def test_sample_image_route_serves_bytes(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/samples/crohme_like/img_0.png/image")

    assert res.status_code == 200
    assert res.content_type.startswith("image/")


def test_sample_image_route_unknown_sample_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/samples/crohme_like/does_not_exist.png/image")

    assert 400 <= res.status_code < 500
    assert "error" in res.get_json()


# -- /api/variation_spec -------------------------------------------------


def test_variation_spec_has_every_knob_and_level(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/variation_spec")
    body = res.get_json()

    assert res.status_code == 200
    knob_names = {knob["name"] for knob in body["knobs"]}
    assert knob_names == {spec["name"] for spec in KNOB_SPEC}
    assert set(body["levels"].keys()) == set(LEVELS.keys())
    for level in LEVELS:
        assert set(body["levels"][level].keys()) == {spec["name"] for spec in KNOB_SPEC}


# -- /api/variation_sample -------------------------------------------------


def test_variation_sample_happy_path_for_every_level(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    for level in LEVELS:
        res = client.get(f"/api/variation_sample?level={level}&seed=1")
        body = res.get_json()
        assert res.status_code == 200
        assert body["level"] == level
        assert body["seed"] == 1
        assert set(body["values"].keys()) == {spec["name"] for spec in KNOB_SPEC}


def test_variation_sample_deterministic_at_fixed_seed(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    a = client.get("/api/variation_sample?level=small&seed=42").get_json()
    b = client.get("/api/variation_sample?level=small&seed=42").get_json()
    assert a["values"] == b["values"]


def test_variation_sample_different_seeds_differ(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    a = client.get("/api/variation_sample?level=small&seed=1").get_json()
    b = client.get("/api/variation_sample?level=small&seed=2").get_json()
    assert a["values"] != b["values"]


def test_variation_sample_missing_level_is_400(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/variation_sample?seed=1")
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_variation_sample_unknown_level_is_400(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/variation_sample?level=extra_large&seed=1")
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_variation_sample_garbage_seed_is_coerced_not_500(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/variation_sample?level=small&seed=not_a_number")
    body = res.get_json()
    assert res.status_code == 200
    assert body["seed"] == 0


# -- /api/render ----------------------------------------------------------


def test_render_happy_path_returns_data_url(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/render",
        json={"source": "crohme_like", "sample_id": "img_0.png", "variation": {}, "seed": 0},
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["image"].startswith("data:image/png;base64,")
    encoded = body["image"].split(",", 1)[1]
    png_bytes = base64.b64decode(encoded)
    Image.open(io.BytesIO(png_bytes)).load()  # decodes without raising


def test_render_same_seed_is_deterministic(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    variation = {"rotation_deg": 10.0, "stroke_width": 4}
    res1 = client.post(
        "/api/render",
        json={"source": "crohme_like", "sample_id": "img_0.png", "variation": variation, "seed": 42},
    )
    res2 = client.post(
        "/api/render",
        json={"source": "crohme_like", "sample_id": "img_0.png", "variation": variation, "seed": 42},
    )

    assert res1.get_json()["image"] == res2.get_json()["image"]


def test_render_unknown_source_returns_404(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/render",
        json={"source": "does_not_exist", "sample_id": "img_0.png"},
    )

    assert res.status_code == 404
    assert "error" in res.get_json()


def test_render_source_without_stroke_cache_returns_400(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/render",
        json={"source": "hme_like", "sample_id": "test_0.png"},
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_render_garbage_seed_does_not_500(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/render",
        json={"source": "crohme_like", "sample_id": "img_0.png", "seed": "not-a-number"},
    )

    assert res.status_code == 200
    assert res.get_json()["image"].startswith("data:image/png;base64,")


# -- /api/infer ------------------------------------------------------------


def test_infer_happy_path_returns_well_formed_diff(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "source": "crohme_like", "sample_id": "img_0.png"},
    )
    body = res.get_json()

    assert res.status_code == 200
    assert isinstance(body["latex"], str)
    assert isinstance(body["tokens"], list)
    assert body["reference"] == "a b + a"
    assert body["reference_tokens"] == ["a", "b", "+", "a"]
    assert isinstance(body["exact_match"], bool)
    assert isinstance(body["diff"], list)
    for entry in body["diff"]:
        assert len(entry) == 3
        op, pred_idx, ref_idx = entry
        assert op in {"equal", "sub", "ins", "del"}


def test_infer_includes_attention_and_image_fields(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "source": "crohme_like", "sample_id": "img_0.png"},
    )
    body = res.get_json()

    assert res.status_code == 200
    num_tokens = len(body["tokens"])

    assert isinstance(body["grid"], list) and len(body["grid"]) == 2
    assert isinstance(body["stride"], int)
    assert isinstance(body["image_size"], list) and len(body["image_size"]) == 2
    assert body["layers"] == 1
    assert body["heads"] == 1

    assert isinstance(body["preprocessed_image"], str)
    assert body["preprocessed_image"].startswith("data:image/png;base64,")
    encoded = body["preprocessed_image"].split(",", 1)[1]
    png_bytes = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (body["image_size"][1], body["image_size"][0])  # PIL is (W, H)

    h_grid, w_grid = body["grid"]
    assert len(body["cross_attn"]) == num_tokens
    for cell in body["cross_attn"]:
        assert len(cell) == h_grid
        for row in cell:
            assert len(row) == w_grid

    assert len(body["self_attn"]) == num_tokens
    for i, row in enumerate(body["self_attn"]):
        assert len(row) == i + 1


def test_infer_includes_full_attention_and_topk_consistent_with_reduced(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    # Explicit beam_width=1 (greedy): the rank-0 invariant asserted below
    # (candidates[0] == the chosen token) only holds for greedy decoding --
    # see inspect.py's module docstring. The default beam_width is now 5
    # (registry.decode_defaults), so this must be pinned explicitly rather
    # than relying on an omitted field.
    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": 1,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    num_tokens = len(body["tokens"])
    num_layers = body["layers"]
    num_heads = body["heads"]
    h_grid, w_grid = body["grid"]
    last_layer = num_layers - 1

    assert len(body["cross_attn_full"]) == num_tokens
    for cell in body["cross_attn_full"]:
        assert len(cell) == num_layers
        for per_layer in cell:
            assert len(per_layer) == num_heads
            for per_head in per_layer:
                assert len(per_head) == h_grid
                for row in per_head:
                    assert len(row) == w_grid

    assert len(body["self_attn_full"]) == num_tokens
    for i, cell in enumerate(body["self_attn_full"]):
        assert len(cell) == num_layers
        for per_layer in cell:
            assert len(per_layer) == num_heads
            for per_head in per_layer:
                assert len(per_head) == i + 1

    for i in range(num_tokens):
        full_cell = body["cross_attn_full"][i][last_layer]
        manual_mean = np.mean(np.array(full_cell), axis=0)
        reduced_cell = np.array(body["cross_attn"][i])
        np.testing.assert_allclose(manual_mean, reduced_cell, atol=2e-4)

    for i in range(num_tokens):
        full_cell = body["self_attn_full"][i][last_layer]
        manual_mean = np.mean(np.array(full_cell), axis=0)
        reduced_cell = np.array(body["self_attn"][i])
        np.testing.assert_allclose(manual_mean, reduced_cell, atol=2e-4)

    assert len(body["topk"]) == num_tokens
    for i, candidates in enumerate(body["topk"]):
        assert 1 <= len(candidates) <= 5
        assert candidates[0]["token"] == body["tokens"][i]
        for c in candidates:
            assert set(c.keys()) == {"token", "id", "prob"}


def test_infer_with_unloadable_checkpoint_returns_4xx_not_500(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "bad_run:best", "source": "crohme_like", "sample_id": "img_0.png"},
    )

    assert 400 <= res.status_code < 500
    body = res.get_json()
    assert "error" in body


def test_infer_with_unknown_checkpoint_id_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "does_not_exist", "source": "crohme_like", "sample_id": "img_0.png"},
    )

    assert 400 <= res.status_code < 500
    assert "error" in res.get_json()


def test_infer_with_strokes_returns_null_reference_fields(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    strokes = [
        [[0, 0], [10, 0], [10, 10]],  # an "L" shape
        [[15, 5], [20, 5]],
    ]
    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "strokes": strokes},
    )
    body = res.get_json()

    assert res.status_code == 200
    assert isinstance(body["latex"], str)
    assert isinstance(body["tokens"], list)
    assert body["reference"] is None
    assert body["reference_tokens"] is None
    assert body["diff"] is None
    assert body["exact_match"] is None

    num_tokens = len(body["tokens"])
    assert isinstance(body["grid"], list) and len(body["grid"]) == 2
    assert isinstance(body["preprocessed_image"], str)
    assert body["preprocessed_image"].startswith("data:image/png;base64,")
    assert len(body["cross_attn"]) == num_tokens
    assert len(body["self_attn"]) == num_tokens
    assert len(body["topk"]) == num_tokens


def test_infer_with_both_sample_id_and_strokes_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "strokes": [[[0, 0], [1, 1]]],
        },
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_infer_with_neither_sample_id_nor_strokes_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best"},
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_infer_with_sample_id_but_no_source_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "sample_id": "img_0.png"},
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_infer_with_empty_strokes_list_returns_4xx_not_500(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "strokes": []},
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_infer_with_empty_stroke_returns_4xx_not_500(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "strokes": [[]]},
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_infer_with_malformed_point_returns_4xx_not_500(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "strokes": [[[1, 2, 3]]]},
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_infer_includes_vocab_and_encoder_fields(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "source": "crohme_like", "sample_id": "img_0.png"},
    )
    body = res.get_json()

    assert res.status_code == 200
    # good_run was built with a fully-matching vocab, so no mismatch is
    # expected -- but the fields must always be present (not just "when
    # relevant"), so the frontend can rely on them unconditionally.
    assert "vocab_mismatch" in body
    assert "vocab_mismatch_message" in body
    assert "vocab_size" in body
    assert "encoder" in body
    assert isinstance(body["vocab_mismatch"], bool)


def test_list_checkpoints_carries_encoder_and_vocab_fields_through(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/checkpoints")
    body = res.get_json()

    assert res.status_code == 200
    by_id = {entry["id"]: entry for entry in body}
    good_meta = by_id["good_run:best"]["metadata"]
    # Whatever checkpoint_metadata currently reports for these keys (they
    # may be absent if running against a pre-contract eval.py, or present
    # with the contract's new keys) must round-trip through list_checkpoints
    # without choking _json_safe -- i.e. the keys are either missing or
    # JSON-safe scalars/None, never something jsonify can't serialize.
    for key in ("encoder", "vocab_mismatch", "vocab_mismatch_message", "vocab_size"):
        assert key not in good_meta or good_meta[key] is None or isinstance(good_meta[key], (bool, int, str))


def test_list_checkpoints_tolerates_metadata_missing_new_keys(tmp_path, monkeypatch):
    """Simulates a pre-contract eval.py whose checkpoint_metadata doesn't
    know about encoder/vocab_mismatch/vocab_size yet -- /api/checkpoints
    must still return 200 with the old keys intact, not KeyError."""
    import hmer_latex.viz.registry as registry_module

    original_checkpoint_metadata = registry_module.checkpoint_metadata

    def _stripped_checkpoint_metadata(path, vocab_path=None):
        result = original_checkpoint_metadata(path, vocab_path=vocab_path)
        for key in ("encoder", "vocab_mismatch", "vocab_mismatch_message", "vocab_size"):
            result.pop(key, None)
        return result

    monkeypatch.setattr(registry_module, "checkpoint_metadata", _stripped_checkpoint_metadata)

    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/checkpoints")
    body = res.get_json()

    assert res.status_code == 200
    by_id = {entry["id"]: entry for entry in body}
    assert by_id["good_run:best"]["metadata"]["loadable"] is True
    assert "encoder" not in by_id["good_run:best"]["metadata"]

    # /api/infer must also degrade gracefully (registry.metadata(...).get(...))
    # when the encoder key is missing from scanned metadata.
    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "source": "crohme_like", "sample_id": "img_0.png"},
    )
    infer_body = res.get_json()
    assert res.status_code == 200
    assert infer_body["encoder"] is None


def test_infer_with_unknown_sample_id_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "source": "crohme_like", "sample_id": "does_not_exist.png"},
    )

    assert 400 <= res.status_code < 500
    assert "error" in res.get_json()


def test_infer_with_variation_returns_prediction_and_unchanged_reference(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "variation": {"rotation_deg": 8.0},
            "seed": 7,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["reference"] == "a b + a"
    assert body["reference_tokens"] == ["a", "b", "+", "a"]
    assert isinstance(body["latex"], str)
    assert body["variation"] == {"rotation_deg": 8.0}
    assert body["seed"] == 7


def test_infer_with_variation_on_source_without_stroke_cache_returns_400(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "hme_like",
            "sample_id": "test_0.png",
            "variation": {"rotation_deg": 8.0},
        },
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


def test_infer_with_variation_on_strokes_path_returns_400(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "strokes": [[[0, 0], [1, 1]]],
            "variation": {"rotation_deg": 8.0},
        },
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


# -- decode controls (beam_width / bidirectional) -------------------------


def test_infer_honors_explicit_beam_width_and_echoes_it(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": 3,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["beam_width"] == 3
    assert body["bidirectional"] is False


def test_infer_beam_width_5_includes_nbest(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": 5,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["beam_width"] == 5
    assert body["nbest"] is not None
    assert len(body["nbest"]) == 5
    for entry in body["nbest"]:
        assert set(entry.keys()) == {"tokens", "latex", "logprob", "logprob_norm"}


def test_infer_beam_width_1_omits_nbest(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": 1,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["beam_width"] == 1
    assert body["nbest"] is None


def test_infer_bidirectional_against_vocab_without_sos_r2l_returns_400_not_500(tmp_path):
    narrow_vocab, narrow_vocab_path = _vocab_without_sos_r2l(tmp_path)
    config = _tiny_config()
    config.data.vocab_path = str(narrow_vocab_path)

    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint(checkpoint_root / "no_r2l_run", config, narrow_vocab)

    app = create_app(
        checkpoint_root=checkpoint_root,
        sample_manifest=_write_manifest(tmp_path)["manifest_path"],
        data_root=_write_manifest(tmp_path)["data_root"],
        device="cpu",
    )
    app.config.update(TESTING=True)
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "no_r2l_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "bidirectional": True,
        },
    )

    assert res.status_code == 400
    assert "error" in res.get_json()


@pytest.mark.parametrize("garbage", ["not_a_number", -5, 2.9, None])
def test_infer_garbage_beam_width_is_coerced_not_500(tmp_path, garbage):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": garbage,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert isinstance(body["beam_width"], int)
    assert 1 <= body["beam_width"] <= 10


def test_infer_beam_width_above_max_clamps_to_ten(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": 999,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["beam_width"] == 10


def test_checkpoints_metadata_carries_decode_default_fields(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/checkpoints")
    body = res.get_json()

    assert res.status_code == 200
    by_id = {entry["id"]: entry["metadata"] for entry in body}
    meta = by_id["good_run:best"]
    assert meta["beam_width"] == 5
    assert meta["bidirectional"] is False
    assert meta["supports_bidirectional"] is True  # Vocab(...) always has <sos_r2l> today


def test_decode_defaults_reads_bidirectional_from_stored_config(tmp_path):
    vocab = _tiny_vocab()
    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)

    config = _tiny_config()
    config.data.vocab_path = str(vocab_path)
    config.train.bidirectional = True

    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint(checkpoint_root / "bidir_run", config, vocab)

    registry = ModelRegistry(checkpoint_root, data_root=tmp_path)
    defaults = registry.decode_defaults("bidir_run:best")

    assert defaults == {"beam_width": 5, "bidirectional": True, "supports_bidirectional": True}


def test_decode_defaults_does_not_raise_for_missing_or_non_dict_config(tmp_path):
    vocab = _tiny_vocab()
    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)

    config = _tiny_config()
    config.data.vocab_path = str(vocab_path)

    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint(checkpoint_root / "no_config_run", config, vocab)
    blob_path = checkpoint_root / "no_config_run" / "best.pt"
    blob = torch.load(blob_path, weights_only=False)
    blob["config"] = None
    torch.save(blob, blob_path)

    _write_checkpoint(checkpoint_root / "weird_config_run", config, vocab)
    weird_path = checkpoint_root / "weird_config_run" / "best.pt"
    blob = torch.load(weird_path, weights_only=False)
    blob["config"] = "not a dict"
    torch.save(blob, weird_path)

    registry = ModelRegistry(checkpoint_root, data_root=tmp_path)

    for checkpoint_id in ("no_config_run:best", "weird_config_run:best"):
        defaults = registry.decode_defaults(checkpoint_id)
        assert defaults["bidirectional"] is False
        assert defaults["beam_width"] == 5


# -- bidirectional fusion card --------------------------------------------


def _build_bidirectional_app(tmp_path):
    """A checkpoint whose vocab has <sos_r2l> (Vocab(...) always does
    today), so bidirectional=True is actually decodable -- shared by the
    fusion tests below."""
    config = _tiny_config()
    vocab = _tiny_vocab()
    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    config.data.vocab_path = str(vocab_path)

    checkpoint_root = tmp_path / "checkpoints"
    _write_checkpoint(checkpoint_root / "good_run", config, vocab)

    paths = _write_manifest(tmp_path)
    app = create_app(
        checkpoint_root=checkpoint_root,
        sample_manifest=paths["manifest_path"],
        data_root=paths["data_root"],
        device="cpu",
    )
    app.config.update(TESTING=True)
    return app


def test_infer_bidirectional_includes_fusion_and_diff(tmp_path):
    app = _build_bidirectional_app(tmp_path)
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": 3,
            "bidirectional": True,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["bidirectional"] is True
    fusion = body["fusion"]
    assert fusion is not None
    assert fusion["winner"] in {"l2r", "r2l"}
    assert fusion["margin"] >= 0.0
    for direction in ("l2r", "r2l"):
        entry = fusion[direction]
        assert set(entry.keys()) == {"tokens", "latex", "logprob", "length", "logprob_norm"}
        assert entry["latex"] == " ".join(entry["tokens"])

    # The winner's tokens must be exactly the top-level prediction (modulo
    # the leading sos app.py's pred_tokens already drops).
    assert fusion[fusion["winner"]]["tokens"] == body["tokens"]

    # The inter-direction diff is well-formed, same op/shape contract as
    # the pred-vs-reference diff.
    assert isinstance(fusion["diff"], list)
    for entry in fusion["diff"]:
        assert len(entry) == 3
        op, pred_idx, ref_idx = entry
        assert op in {"equal", "sub", "ins", "del"}


def test_infer_non_bidirectional_omits_fusion(tmp_path):
    app = _build_bidirectional_app(tmp_path)
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "bidirectional": False,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["bidirectional"] is False
    assert body["fusion"] is None


# -- backwards attention / direction toggle (Slice 7) ----------------------

_DIRECTION_FIELDS = {"tokens", "topk", "cross_attn", "self_attn", "cross_attn_full", "self_attn_full"}


def test_infer_bidirectional_includes_directions_with_six_fields_per_direction(tmp_path):
    app = _build_bidirectional_app(tmp_path)
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "beam_width": 3,
            "bidirectional": True,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    directions = body["directions"]
    assert directions is not None
    assert set(directions.keys()) == {"l2r", "r2l"}

    for direction_key, payload in directions.items():
        assert set(payload.keys()) == _DIRECTION_FIELDS
        num_tokens = len(payload["tokens"])
        assert len(payload["topk"]) == num_tokens
        assert len(payload["cross_attn"]) == num_tokens
        assert len(payload["self_attn"]) == num_tokens
        assert len(payload["cross_attn_full"]) == num_tokens
        assert len(payload["self_attn_full"]) == num_tokens

        # Each direction's reduced cross_attn/self_attn is consistent with
        # its own *_full under the documented reduction (last layer, mean
        # over heads) -- the same check
        # test_infer_includes_full_attention_and_topk_consistent_with_reduced
        # makes for the top-level fields, mirrored per direction.
        num_layers = body["layers"]
        last_layer = num_layers - 1
        for i in range(num_tokens):
            full_cross_cell = payload["cross_attn_full"][i][last_layer]
            manual_mean = np.mean(np.array(full_cross_cell), axis=0)
            reduced_cross_cell = np.array(payload["cross_attn"][i])
            np.testing.assert_allclose(manual_mean, reduced_cross_cell, atol=2e-4)

            full_self_cell = payload["self_attn_full"][i][last_layer]
            manual_self_mean = np.mean(np.array(full_self_cell), axis=0)
            reduced_self_cell = np.array(payload["self_attn"][i])
            np.testing.assert_allclose(manual_self_mean, reduced_self_cell, atol=2e-4)


def test_infer_non_bidirectional_omits_directions(tmp_path):
    app = _build_bidirectional_app(tmp_path)
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={
            "checkpoint_id": "good_run:best",
            "source": "crohme_like",
            "sample_id": "img_0.png",
            "bidirectional": False,
        },
    )
    body = res.get_json()

    assert res.status_code == 200
    assert body["bidirectional"] is False
    assert body["directions"] is None


def test_index_route_renders(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/")

    assert res.status_code == 200
    assert b"checkpoint-select" in res.data
