"""Tests for the Flask viz app (M2 walking skeleton).

Builds a tiny checkpoint + tiny sample directory on the fly, the same
convention as tests/test_eval.py, rather than depending on the real
checkpoints/ or data/processed/ directories (which are gitignored and may
not exist in CI).
"""

from __future__ import annotations

import base64
import io
from dataclasses import asdict

import numpy as np
import torch
from PIL import Image

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.vocab import Vocab
from hmer_latex.eval import build_model
from hmer_latex.viz.app import create_app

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


def _build_app(tmp_path, vocab_path):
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

    sample_root = tmp_path / "samples"
    _write_sample_dir(sample_root, {"img_0.png": "a b + a"})

    app = create_app(checkpoint_root=checkpoint_root, sample_root=sample_root, device="cpu")
    app.config.update(TESTING=True)
    return app


def _vocab_path(tmp_path):
    vocab = Vocab([chr(ord("a") + i) for i in range(V - 5)])
    path = tmp_path / "vocab.json"
    vocab.save(path)
    return path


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


def test_list_samples_reports_scanned_images(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/samples")
    body = res.get_json()

    assert res.status_code == 200
    assert len(body) == 1
    assert body[0]["id"] == "img_0.png"
    assert body[0]["reference"] == "a b + a"
    assert body[0]["reference_tokens"] == ["a", "b", "+", "a"]
    assert body[0]["width"] == 48
    assert body[0]["height"] == 32


def test_infer_happy_path_returns_well_formed_diff(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "sample_id": "img_0.png"},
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
        json={"checkpoint_id": "good_run:best", "sample_id": "img_0.png"},
    )
    body = res.get_json()

    assert res.status_code == 200
    num_tokens = len(body["tokens"])

    # grid / stride / image_size
    assert isinstance(body["grid"], list) and len(body["grid"]) == 2
    assert isinstance(body["stride"], int)
    assert isinstance(body["image_size"], list) and len(body["image_size"]) == 2

    # layers / heads
    assert body["layers"] == 1  # _tiny_config: num_decoder_layers = 1
    assert body["heads"] == 1  # _tiny_config: nhead = 1

    # preprocessed_image: a data URL
    assert isinstance(body["preprocessed_image"], str)
    assert body["preprocessed_image"].startswith("data:image/png;base64,")
    encoded = body["preprocessed_image"].split(",", 1)[1]
    png_bytes = base64.b64decode(encoded)
    img = Image.open(io.BytesIO(png_bytes))
    assert img.size == (body["image_size"][1], body["image_size"][0])  # PIL is (W, H)

    # cross_attn: one (H', W') grid per predicted token.
    h_grid, w_grid = body["grid"]
    assert len(body["cross_attn"]) == num_tokens
    for cell in body["cross_attn"]:
        assert len(cell) == h_grid
        for row in cell:
            assert len(row) == w_grid

    # self_attn: position i's row covers full-sequence positions 0..i
    # inclusive (length i + 1) -- see app.py's documented offset
    # convention (self_attn[i] is the same decoder position as
    # cross_attn[i]/topk[i]: the position that produced pred_tokens[i]).
    assert len(body["self_attn"]) == num_tokens
    for i, row in enumerate(body["self_attn"]):
        assert len(row) == i + 1


def test_infer_includes_full_attention_and_topk_consistent_with_reduced(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "sample_id": "img_0.png"},
    )
    body = res.get_json()

    assert res.status_code == 200
    num_tokens = len(body["tokens"])
    num_layers = body["layers"]
    num_heads = body["heads"]
    h_grid, w_grid = body["grid"]
    last_layer = num_layers - 1

    # cross_attn_full[i]: (L, nhead, H', W')
    assert len(body["cross_attn_full"]) == num_tokens
    for cell in body["cross_attn_full"]:
        assert len(cell) == num_layers
        for per_layer in cell:
            assert len(per_layer) == num_heads
            for per_head in per_layer:
                assert len(per_head) == h_grid
                for row in per_head:
                    assert len(row) == w_grid

    # self_attn_full[i]: (L, nhead, i + 1)
    assert len(body["self_attn_full"]) == num_tokens
    for i, cell in enumerate(body["self_attn_full"]):
        assert len(cell) == num_layers
        for per_layer in cell:
            assert len(per_layer) == num_heads
            for per_head in per_layer:
                assert len(per_head) == i + 1

    # Regression check: averaging cross_attn_full over heads at the last
    # layer must reproduce the already-shipped cross_attn reduction
    # (same underlying data, not a second diverging computation).
    for i in range(num_tokens):
        full_cell = body["cross_attn_full"][i][last_layer]  # (nhead, H', W')
        manual_mean = np.mean(np.array(full_cell), axis=0)  # (H', W')
        reduced_cell = np.array(body["cross_attn"][i])
        np.testing.assert_allclose(manual_mean, reduced_cell, atol=2e-4)

    # Same cross-check for self_attn_full vs self_attn.
    for i in range(num_tokens):
        full_cell = body["self_attn_full"][i][last_layer]  # (nhead, i + 1)
        manual_mean = np.mean(np.array(full_cell), axis=0)  # (i + 1,)
        reduced_cell = np.array(body["self_attn"][i])
        np.testing.assert_allclose(manual_mean, reduced_cell, atol=2e-4)

    # topk: present, length up to 5, chosen token is always rank 0.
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
        json={"checkpoint_id": "bad_run:best", "sample_id": "img_0.png"},
    )

    assert 400 <= res.status_code < 500
    body = res.get_json()
    assert "error" in body


def test_infer_with_unknown_checkpoint_id_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "does_not_exist", "sample_id": "img_0.png"},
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

    # Everything else is populated exactly as for the sample-id path.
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
        json={"checkpoint_id": "good_run:best", "sample_id": "img_0.png"},
    )
    body = res.get_json()

    assert res.status_code == 200
    # good_run was built with a fully-matching vocab, so no mismatch is
    # expected -- but the fields must always be present (not just "when
    # relevant"), so the frontend can rely on them unconditionally.
    assert "vocab_mismatch" in body
    assert "vocab_mismatch_message" in body
    assert "reconstructed_vocab" in body
    assert "vocab_size" in body
    assert "encoder" in body
    assert isinstance(body["vocab_mismatch"], bool)
    assert isinstance(body["reconstructed_vocab"], bool)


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

    def _stripped_checkpoint_metadata(path):
        result = original_checkpoint_metadata(path)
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
        json={"checkpoint_id": "good_run:best", "sample_id": "img_0.png"},
    )
    infer_body = res.get_json()
    assert res.status_code == 200
    assert infer_body["encoder"] is None


def test_infer_with_unknown_sample_id_returns_4xx(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.post(
        "/api/infer",
        json={"checkpoint_id": "good_run:best", "sample_id": "does_not_exist.png"},
    )

    assert 400 <= res.status_code < 500
    assert "error" in res.get_json()


def test_sample_image_route_serves_bytes(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/api/samples/img_0.png/image")

    assert res.status_code == 200
    assert res.content_type.startswith("image/")


def test_index_route_renders(tmp_path):
    app = _build_app(tmp_path, _vocab_path(tmp_path))
    client = app.test_client()

    res = client.get("/")

    assert res.status_code == 200
    assert b"checkpoint-select" in res.data
