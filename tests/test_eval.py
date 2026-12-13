"""load_for_inference / checkpoint_metadata: tolerant checkpoint loading.

Builds tiny checkpoints on the fly (checkpoints/ is gitignored and may not
exist in CI) rather than depending on any real checkpoint file.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.vocab import SPECIAL_TOKENS, Vocab
from hmer_latex.eval import (
    _reconstruct_checkpoint_era_vocab,
    build_model,
    checkpoint_metadata,
    load_for_inference,
)


def _tiny_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.model.encoder = "simple"
    config.model.d_model = 16
    config.model.nhead = 1
    config.model.num_decoder_layers = 1
    config.model.dim_feedforward = 32
    config.model.max_seq_len = 16
    return config


def _write_vocab(tmp_path, tokens: list[str]) -> str:
    vocab = Vocab(tokens)
    path = tmp_path / "vocab.json"
    vocab.save(path)
    return str(path)


def _write_checkpoint(tmp_path, name: str, config: ExperimentConfig, vocab: Vocab, **extra) -> str:
    model = build_model(config, len(vocab))
    path = tmp_path / name
    blob = {
        "model": model.state_dict(),
        "epoch": 7,
        "best_exprate": 0.42,
        "best_val_loss": 1.23,
        "config": asdict(config),
        "vocab_path": config.data.vocab_path,
    }
    blob.update(extra)
    torch.save(blob, path)
    return str(path)


def test_strict_true_raises_on_unknown_config_key(tmp_path):
    """Regression guard: the old crash-on-stale-key behavior is the default."""
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    vocab = Vocab.load(vocab_path)

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, vocab)
    blob = torch.load(ckpt_path, weights_only=False)
    blob["config"]["data"]["image_size"] = 32  # a field that no longer exists
    torch.save(blob, ckpt_path)

    with pytest.raises(KeyError):
        load_for_inference(ckpt_path, torch.device("cpu"))


def test_strict_false_tolerates_unknown_config_key(tmp_path):
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    vocab = Vocab.load(vocab_path)

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, vocab)
    blob = torch.load(ckpt_path, weights_only=False)
    blob["config"]["data"]["image_size"] = 32
    blob["config"]["data"]["mode"] = "fancy"
    torch.save(blob, ckpt_path)

    model, loaded_vocab, loaded_config, info = load_for_inference(
        ckpt_path, torch.device("cpu"), strict=False
    )

    assert model is not None
    assert len(loaded_vocab) == len(vocab)
    assert "data.image_size" in info.unknown_config_keys
    assert "data.mode" in info.unknown_config_keys
    assert not info.vocab_mismatch


def test_strict_false_flags_vocab_mismatch_and_still_loads(tmp_path):
    """A checkpoint saved before `<sos_r2l>` grew the vocab should still load,
    at its own (smaller) vocab size, with a loud warning attached."""
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path

    small_vocab = Vocab(["a", "b"])  # fewer tokens than the current vocab.json
    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, small_vocab)

    model, vocab, _, info = load_for_inference(ckpt_path, torch.device("cpu"), strict=False)

    assert info.vocab_mismatch is True
    assert info.vocab_mismatch_message is not None
    assert str(len(small_vocab)) in info.vocab_mismatch_message
    # The model was built at the checkpoint's own (smaller) vocab size, not
    # len(vocab) -- that's what let load_state_dict succeed.
    assert model.decoder.embed.weight.shape[0] == len(small_vocab)


def test_load_for_inference_vocab_path_override_takes_precedence(tmp_path):
    """A caller-supplied vocab_path wins over both the blob's stored path and
    config.data.vocab_path -- this is what lets the viz registry hand over a
    cwd-resolved path instead of the checkpoint's relative one."""
    config = _tiny_config()
    stored_vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = stored_vocab_path
    vocab = Vocab.load(stored_vocab_path)

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, vocab)

    override_vocab_path = _write_vocab(tmp_path, ["x", "y", "z", "+"])
    override_vocab = Vocab.load(override_vocab_path)

    # The override vocab has a different size than what the checkpoint's
    # weights were built for, so this should trip vocab_mismatch -- proof
    # the override path, not the stored one, was actually used.
    model, loaded_vocab, _config, info = load_for_inference(
        ckpt_path, torch.device("cpu"), strict=False, vocab_path=override_vocab_path
    )

    assert loaded_vocab.itos == override_vocab.itos
    assert info.vocab_mismatch is True
    assert str(len(override_vocab)) in info.vocab_mismatch_message


def test_checkpoint_metadata_on_loadable_checkpoint(tmp_path):
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    vocab = Vocab.load(vocab_path)

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, vocab)

    meta = checkpoint_metadata(ckpt_path)

    assert meta["epoch"] == 7
    assert meta["best_exprate"] == 0.42
    assert meta["best_val_loss"] == 1.23
    assert meta["best_loss"] is None  # this checkpoint generation doesn't have it
    assert meta["config"] is not None
    assert meta["vocab_path"] == vocab_path
    assert meta["loadable"] is True
    assert meta["load_error"] is None
    assert meta["usable"] is True
    assert meta["vocab_mismatch"] is False
    assert meta["vocab_size"] == len(vocab)
    assert meta["vocab_size"] == meta["checkpoint_vocab_size"]


def test_checkpoint_metadata_flags_vocab_mismatch_as_unusable(tmp_path):
    """A checkpoint whose embedding is sized for N+k tokens while the current
    vocab file has N should still report loadable=True (the weights do load,
    at the checkpoint's own size) but usable=False -- this is the exact shape
    of the CROHME-era checkpoints vs. the post-canonicalization vocab.json."""
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    on_disk_vocab = Vocab.load(vocab_path)

    bigger_vocab = Vocab(["a", "b", "+", "c", "d"])  # 2 extra tokens vs. the on-disk vocab.json
    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, bigger_vocab)

    meta = checkpoint_metadata(ckpt_path)

    assert meta["loadable"] is True
    assert meta["usable"] is False
    assert meta["vocab_mismatch"] is True
    assert meta["vocab_mismatch_message"]
    assert meta["checkpoint_vocab_size"] == len(bigger_vocab)
    assert meta["vocab_size"] == len(on_disk_vocab)  # the vocab.json actually loaded, not the checkpoint's


def test_checkpoint_metadata_on_completely_unreadable_file_has_full_key_set(tmp_path):
    """Even when torch.load can't open the file at all, every key the viz
    picker depends on should be present (with stable None/False defaults)."""
    path = tmp_path / "not_a_checkpoint.pt"
    path.write_bytes(b"not a torch checkpoint")

    meta = checkpoint_metadata(path)

    assert meta["usable"] is False
    expected_keys = {
        "epoch",
        "best_exprate",
        "best_val_loss",
        "best_loss",
        "config",
        "vocab_path",
        "loadable",
        "load_error",
        "vocab_size",
        "checkpoint_vocab_size",
        "vocab_mismatch",
        "vocab_mismatch_message",
        "unknown_config_keys",
        "usable",
    }
    assert expected_keys <= meta.keys()


def test_checkpoint_metadata_defensive_about_best_metric_key(tmp_path):
    """Older checkpoint generations only wrote `best_loss`, not `best_exprate`
    or `best_val_loss` -- metadata should report what's there via .get()."""
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    vocab = Vocab.load(vocab_path)

    ckpt_path = _write_checkpoint(
        tmp_path,
        "ckpt.pt",
        config,
        vocab,
        best_exprate=None,
        best_val_loss=None,
        best_loss=0.9,
    )

    meta = checkpoint_metadata(ckpt_path)

    assert meta["best_exprate"] is None
    assert meta["best_val_loss"] is None
    assert meta["best_loss"] == 0.9
    assert meta["loadable"] is True


def test_checkpoint_metadata_unloadable_checkpoint_does_not_raise(tmp_path):
    """A checkpoint whose state_dict doesn't match its own saved config at all
    (not just a vocab-size mismatch) should be reported as unloadable, not
    raise out of checkpoint_metadata."""
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    vocab = Vocab.load(vocab_path)

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, vocab)

    # Corrupt it: claim a totally different d_model than the weights were
    # actually built with, so even strict=False's vocab-mismatch rescue can't
    # save it -- load_state_dict still fails on every other weight's shape.
    blob = torch.load(ckpt_path, weights_only=False)
    blob["config"]["model"]["d_model"] = 256
    torch.save(blob, ckpt_path)

    meta = checkpoint_metadata(ckpt_path)

    assert meta["epoch"] == 7  # still reported -- torch.load succeeded
    assert meta["config"] is not None
    assert meta["loadable"] is False
    assert meta["load_error"] is not None


def test_checkpoint_metadata_on_completely_unreadable_file(tmp_path):
    """torch.load itself failing should also be reported, not raised."""
    path = tmp_path / "not_a_checkpoint.pt"
    path.write_bytes(b"not a torch checkpoint")

    meta = checkpoint_metadata(path)

    assert meta["loadable"] is False
    assert meta["load_error"] is not None
    assert meta["epoch"] is None


def test_reconstruct_checkpoint_era_vocab_drops_only_the_added_special(tmp_path):
    """A 139-token current vocab vs. a 138-token checkpoint should reconstruct
    to exactly `SPECIAL_TOKENS[:-1]` + the current non-special tokens, in the
    same order -- i.e. index 4 is the first real token, not `<sos_r2l>`."""
    non_special = [f"tok{i}" for i in range(139 - len(SPECIAL_TOKENS))]
    current = Vocab(non_special)
    assert len(current) == 139

    reconstructed = _reconstruct_checkpoint_era_vocab(current, 138)

    assert reconstructed is not None
    assert len(reconstructed) == 138
    assert reconstructed.itos[: len(SPECIAL_TOKENS) - 1] == SPECIAL_TOKENS[:-1]
    assert reconstructed.itos[len(SPECIAL_TOKENS) - 1] == non_special[0]
    # Non-special ordering is preserved from the current vocab.
    assert reconstructed.itos[len(SPECIAL_TOKENS) - 1 :] == non_special


def test_reconstruct_checkpoint_era_vocab_refuses_when_checkpoint_has_more_tokens():
    current = Vocab(["a", "b"])
    assert _reconstruct_checkpoint_era_vocab(current, len(current) + 1) is None


def test_reconstruct_checkpoint_era_vocab_refuses_when_gap_exceeds_specials():
    """The gap (non-special tokens missing) can't be explained by removing
    special tokens, so reconstruction must decline rather than guess."""
    current = Vocab(["a", "b", "c"])
    # Pretend the checkpoint is missing far more tokens than there are
    # specials to blame it on.
    ckpt_vocab_size = len(current) - (len(SPECIAL_TOKENS) + 1)
    assert _reconstruct_checkpoint_era_vocab(current, ckpt_vocab_size) is None


def test_load_for_inference_reconstructs_vocab_for_sos_r2l_style_mismatch(tmp_path):
    """The exact bug this change fixes: a checkpoint trained before
    `<sos_r2l>` was appended to `SPECIAL_TOKENS` should come back with a
    reconstructed vocab, not the current (shifted) one."""
    config = _tiny_config()
    non_special = ["a", "b", "+"]
    vocab_path = _write_vocab(tmp_path, non_special)
    config.data.vocab_path = vocab_path
    current_vocab = Vocab.load(vocab_path)

    # Simulate the checkpoint-era vocab: current SPECIAL_TOKENS minus the
    # last one, same non-special tokens.
    old_vocab = Vocab.__new__(Vocab)
    old_vocab.itos = SPECIAL_TOKENS[:-1] + non_special
    old_vocab.stoi = {t: i for i, t in enumerate(old_vocab.itos)}

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, old_vocab)

    model, vocab, _, info = load_for_inference(ckpt_path, torch.device("cpu"), strict=False)

    assert info.vocab_mismatch is True
    assert info.reconstructed_vocab is True
    assert info.vocab_size == len(old_vocab)
    assert len(vocab) == len(old_vocab)
    assert vocab.itos == old_vocab.itos
    assert model.decoder.embed.weight.shape[0] == len(old_vocab)
    assert "<sos_r2l>" in info.vocab_mismatch_message
    assert str(len(current_vocab)) in info.vocab_mismatch_message


class _SizedOnly:
    """Stands in for a vocab in `_write_checkpoint` -- only `len()` is used
    there (to size the model's embedding), so this lets the test build a
    checkpoint whose vocab size is smaller than any real `Vocab` of this
    many tokens could be (since every real `Vocab` carries all of
    `SPECIAL_TOKENS`), producing a gap too large for reconstruction."""

    def __init__(self, size: int):
        self._size = size

    def __len__(self) -> int:
        return self._size


def test_load_for_inference_does_not_reconstruct_when_gap_unexplainable(tmp_path):
    """If the size gap can't be attributed to a suffix of SPECIAL_TOKENS,
    the current vocab must be kept (mismatch flagged, not reconstructed)."""
    config = _tiny_config()
    vocab_path = _write_vocab(tmp_path, ["a", "b", "+"])
    config.data.vocab_path = vocab_path
    current_vocab = Vocab.load(vocab_path)
    assert len(current_vocab) == len(SPECIAL_TOKENS) + 3

    # A gap of len(SPECIAL_TOKENS) + 1 can never be explained by removing a
    # (non-empty) suffix of SPECIAL_TOKENS -- max explainable gap is
    # len(SPECIAL_TOKENS) - 1.
    ckpt_vocab_size = len(current_vocab) - (len(SPECIAL_TOKENS) + 1)
    assert ckpt_vocab_size >= 1
    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, _SizedOnly(ckpt_vocab_size))

    model, vocab, _, info = load_for_inference(ckpt_path, torch.device("cpu"), strict=False)

    assert info.vocab_mismatch is True
    assert info.reconstructed_vocab is False
    assert info.vocab_size == ckpt_vocab_size
    assert len(vocab) == len(current_vocab)
    assert vocab.itos == current_vocab.itos
    assert "may not align" in info.vocab_mismatch_message


def test_checkpoint_metadata_new_keys_on_unloadable_checkpoint(tmp_path):
    """checkpoint_metadata's four new keys (encoder, vocab_mismatch,
    vocab_mismatch_message, vocab_size) must be present -- and the function
    must still never raise -- even for a file that isn't a checkpoint."""
    path = tmp_path / "junk.pt"
    path.write_bytes(b"definitely not a torch checkpoint")

    meta = checkpoint_metadata(path)

    assert meta["loadable"] is False
    assert meta["encoder"] is None
    assert meta["vocab_mismatch"] is False
    assert meta["vocab_mismatch_message"] is None
    assert meta["vocab_size"] is None


def test_checkpoint_metadata_reports_encoder_and_vocab_mismatch(tmp_path):
    config = _tiny_config()
    non_special = ["a", "b", "+"]
    vocab_path = _write_vocab(tmp_path, non_special)
    config.data.vocab_path = vocab_path

    old_vocab = Vocab.__new__(Vocab)
    old_vocab.itos = SPECIAL_TOKENS[:-1] + non_special
    old_vocab.stoi = {t: i for i, t in enumerate(old_vocab.itos)}

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, old_vocab)

    meta = checkpoint_metadata(ckpt_path)

    assert meta["loadable"] is True
    assert meta["encoder"] == "simple"
    assert meta["vocab_mismatch"] is True
    assert meta["vocab_mismatch_message"] is not None
    assert meta["vocab_size"] == len(old_vocab)


def test_checkpoint_metadata_never_raises_on_none_model_config(tmp_path):
    """`config` present but `config["model"]` is None -- e.g. a checkpoint
    saved with a half-populated config -- must not raise out of the
    unguarded `encoder` lookup (previously `.get("model", {})` returned the
    stored `None`, not the `{}` default, since the key was present)."""
    path = tmp_path / "ckpt.pt"
    torch.save({"config": {"model": None}, "model": {}}, path)

    meta = checkpoint_metadata(path)

    assert meta["encoder"] is None


def test_checkpoint_metadata_never_raises_on_non_dict_config(tmp_path):
    """`config` present but not a dict at all must also not raise."""
    path = tmp_path / "ckpt.pt"
    torch.save({"config": "not-a-dict", "model": {}}, path)

    meta = checkpoint_metadata(path)

    assert meta["encoder"] is None


_REAL_CHECKPOINT = Path("checkpoints/row_lstm_run1_12507084/best.pt")


@pytest.mark.skipif(
    not _REAL_CHECKPOINT.exists(),
    reason="real checkpoint not present (gitignored, not expected in CI)",
)
def test_load_for_inference_reconstructs_real_row_lstm_checkpoint():
    model, vocab, _, info = load_for_inference(
        _REAL_CHECKPOINT, torch.device("cpu"), strict=False
    )

    assert info.reconstructed_vocab is True
    assert info.vocab_size == 138
    assert len(vocab) == 138
    assert vocab.itos[1] == "<sos>"
    assert vocab.itos[2] == "<eos>"
