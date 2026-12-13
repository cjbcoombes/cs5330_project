"""Tests for ModelRegistry: checkpoint scanning, vocab-path resolution, and
the vocab-mismatch hard-reject in get_model.

Builds tiny checkpoints on the fly, the same convention as
tests/test_eval.py and tests/viz/test_app.py, rather than depending on the
real checkpoints/ or data/processed/ directories (gitignored, may not exist
in CI).
"""

from __future__ import annotations

import json
from dataclasses import asdict

import torch

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.vocab import Vocab
from hmer_latex.eval import build_model
from hmer_latex.viz.registry import ModelRegistry


def _tiny_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.model.encoder = "simple"
    config.model.d_model = 16
    config.model.nhead = 1
    config.model.num_decoder_layers = 1
    config.model.dim_feedforward = 32
    config.model.max_seq_len = 16
    return config


def _write_checkpoint(run_dir, config, vocab, vocab_path_override=None, **extra) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(config, len(vocab))
    blob = {
        "model": model.state_dict(),
        "epoch": 3,
        "best_exprate": 0.5,
        "config": asdict(config),
        "vocab_path": vocab_path_override if vocab_path_override is not None else config.data.vocab_path,
    }
    blob.update(extra)
    torch.save(blob, run_dir / "best.pt")


def test_relative_vocab_path_resolves_against_data_root(tmp_path, monkeypatch):
    """The checkpoint stores `vocab_path` as whatever was passed on the
    training command line -- typically relative to the repo root, not to
    wherever the viz process happens to be launched from. Resolving it
    against `data_root` (not cwd) is what makes `get_model` work regardless
    of launch directory."""
    data_root = tmp_path / "repo"
    data_root.mkdir()
    vocab = Vocab(["a", "b", "+"])
    vocab.save(data_root / "vocab.json")

    config = _tiny_config()
    config.data.vocab_path = "vocab.json"  # relative, as train.py writes it

    checkpoint_root = data_root / "checkpoints"
    _write_checkpoint(checkpoint_root / "run1", config, vocab, vocab_path_override="vocab.json")

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    registry = ModelRegistry(checkpoint_root, data_root=data_root)
    meta = registry.list_checkpoints()[0]["metadata"]
    assert meta["usable"] is True
    assert meta["vocab_mismatch"] is False

    model, loaded_vocab, device, _info = registry.get_model("run1:best")
    assert model is not None
    assert len(loaded_vocab) == len(vocab)


def test_get_model_rejects_vocab_mismatch_and_does_not_cache(tmp_path):
    data_root = tmp_path
    vocab = Vocab(["a", "b", "+"])
    vocab.save(data_root / "vocab.json")

    config = _tiny_config()
    config.data.vocab_path = "vocab.json"

    bigger_vocab = Vocab(["a", "b", "+", "c", "d"])  # checkpoint trained with more tokens
    checkpoint_root = data_root / "checkpoints"
    _write_checkpoint(checkpoint_root / "run1", config, bigger_vocab, vocab_path_override="vocab.json")

    registry = ModelRegistry(checkpoint_root, data_root=data_root)

    try:
        registry.get_model("run1:best")
        raised = False
    except RuntimeError as e:
        raised = True
        message = str(e)

    assert raised
    assert "vocab" in message.lower()
    assert "run1:best" not in registry._model_cache


def test_get_model_succeeds_and_caches_for_matching_checkpoint(tmp_path):
    data_root = tmp_path
    vocab = Vocab(["a", "b", "+"])
    vocab.save(data_root / "vocab.json")

    config = _tiny_config()
    config.data.vocab_path = "vocab.json"

    checkpoint_root = data_root / "checkpoints"
    _write_checkpoint(checkpoint_root / "run1", config, vocab, vocab_path_override="vocab.json")

    registry = ModelRegistry(checkpoint_root, data_root=data_root)

    first = registry.get_model("run1:best")
    second = registry.get_model("run1:best")

    assert first[0] is second[0]  # same cached model object, not reloaded
    assert "run1:best" in registry._model_cache


def test_list_checkpoints_is_json_serializable_and_carries_usable(tmp_path):
    data_root = tmp_path
    vocab = Vocab(["a", "b", "+"])
    vocab.save(data_root / "vocab.json")

    config = _tiny_config()
    config.data.vocab_path = "vocab.json"

    checkpoint_root = data_root / "checkpoints"
    _write_checkpoint(checkpoint_root / "run1", config, vocab, vocab_path_override="vocab.json")

    bigger_vocab = Vocab(["a", "b", "+", "c", "d"])
    _write_checkpoint(checkpoint_root / "run2", config, bigger_vocab, vocab_path_override="vocab.json")

    registry = ModelRegistry(checkpoint_root, data_root=data_root)
    listing = registry.list_checkpoints()

    serialized = json.dumps(listing)
    assert serialized

    by_id = {entry["id"]: entry["metadata"] for entry in listing}
    assert by_id["run1:best"]["usable"] is True
    assert by_id["run2:best"]["usable"] is False
