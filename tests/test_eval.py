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
    """An older, smaller-vocab checkpoint (simulating a pre-SOS_R2L vocab)
    against today's on-disk vocab file: there is no reconstruction fallback
    any more, so `vocab_size` reflects the vocab file actually loaded, not
    the checkpoint's own (smaller) embedding size -- that size is
    `checkpoint_vocab_size`, and the two disagreeing is exactly what
    `vocab_mismatch` means."""
    config = _tiny_config()
    non_special = ["a", "b", "+"]
    vocab_path = _write_vocab(tmp_path, non_special)
    config.data.vocab_path = vocab_path
    on_disk_vocab = Vocab.load(vocab_path)

    old_vocab = Vocab.__new__(Vocab)
    old_vocab.itos = SPECIAL_TOKENS[:-1] + non_special
    old_vocab.stoi = {t: i for i, t in enumerate(old_vocab.itos)}

    ckpt_path = _write_checkpoint(tmp_path, "ckpt.pt", config, old_vocab)

    meta = checkpoint_metadata(ckpt_path)

    assert meta["loadable"] is True
    assert meta["encoder"] == "simple"
    assert meta["vocab_mismatch"] is True
    assert meta["vocab_mismatch_message"] is not None
    assert meta["vocab_size"] == len(on_disk_vocab)
    assert meta["checkpoint_vocab_size"] == len(old_vocab)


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


def test_load_for_inference_loads_real_row_lstm_checkpoint_at_138():
    """`row_lstm_run1` is a real 138-token checkpoint. Once it's repointed
    at the on-disk `vocab_pre_bttr.json` (Slice 3's
    scripts/repoint_checkpoint_vocab.py --write), it should load cleanly at
    138 tokens with no vocab mismatch -- no reconstruction shim needed.

    Until that repoint happens, this checkpoint still stores
    `vocab_path = data/processed/vocab.json`, which is now the 117-token
    canonical vocab (Slice 1), so loading it here would just report a
    (different, unrelated) mismatch. Skip rather than assert on that
    transitional state."""
    if not _REAL_CHECKPOINT.exists():
        pytest.skip("real checkpoint not present (gitignored, not expected in CI)")

    blob = torch.load(_REAL_CHECKPOINT, map_location="cpu", weights_only=False)
    stored_vocab_path = blob.get("vocab_path") or ""
    if Path(stored_vocab_path).name != "vocab_pre_bttr.json":
        pytest.skip(
            "checkpoint not yet repointed at vocab_pre_bttr.json -- that "
            "repoint is Slice 3's scripts/repoint_checkpoint_vocab.py "
            f"--write; until then it stores vocab_path={stored_vocab_path!r}"
        )

    model, vocab, _, info = load_for_inference(
        _REAL_CHECKPOINT, torch.device("cpu"), strict=False
    )

    assert info.vocab_mismatch is False
    assert info.vocab_size == 138
    assert len(vocab) == 138
    assert vocab.itos[1] == "<sos>"
    assert vocab.itos[2] == "<eos>"
