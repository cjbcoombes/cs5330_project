"""Scoring a model against a split: ExpRate plus symbol-level error rate.

Called from train.py each epoch and at the end of a run, and importable
into a notebook:

    from hmer_latex.data.loaders import test_loader
    from hmer_latex.eval import load_for_inference, evaluate, format_metrics

    model, vocab, config, info = load_for_inference("checkpoints/run/best.pt", device)
    metrics, samples = evaluate(model, test_loader(config, vocab), vocab, device)
    print(format_metrics(metrics))
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.vocab import EOS, PAD, SOS, SOS_R2L, SPECIAL_TOKENS, Vocab
from hmer_latex.metrics import expression_metrics
from hmer_latex.models.model import HMERModel

# The state_dict key whose first dimension is vocab-sized -- the thing that
# breaks when `data/vocab.py`'s SPECIAL_TOKENS grows (e.g. the `<sos_r2l>`
# addition) and an older checkpoint's embedding no longer matches
# `len(vocab)`. build_model's constructor arg is the only other place this
# number has to agree.
_VOCAB_SIZED_KEY = "decoder.embed.weight"


@dataclass
class LoadInfo:
    """What, if anything, went sideways while loading a checkpoint.

    Returned alongside the model/vocab/config from `load_for_inference` so
    callers (and `checkpoint_metadata`) can surface a human-readable warning
    instead of either an opaque crash or silent wrongness.
    """

    unknown_config_keys: list[str] = field(default_factory=list)
    vocab_mismatch: bool = False
    vocab_mismatch_message: str | None = None
    vocab_size: int | None = None
    reconstructed_vocab: bool = False


def amp_dtype(device: torch.device) -> torch.dtype | None:
    """Autocast dtype for `device`, or None for plain fp32.

    bf16 needs tensor-core support that only exists from Ampere on (SM
    8.0+) -- older cards like a V100 (Volta, SM 7.0) don't have it, and
    `torch.cuda.is_bf16_supported()` is what actually knows that, rather
    than guessing from the device name. Volta's tensor cores do accelerate
    fp16, but fp16's narrow exponent range can underflow small gradients,
    so fp16 training needs a GradScaler (see train.py) -- bf16 keeps fp32's
    exponent range and needs no scaler. MPS's autocast support is patchy
    and CPU gets no speedup from it, so neither opts in.
    """
    if device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def amp_ctx(device: torch.device):
    dtype = amp_dtype(device)
    if dtype is None:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def build_model(config: ExperimentConfig, vocab_size: int) -> HMERModel:
    """The one place that maps ModelConfig onto HMERModel's constructor."""
    return HMERModel(
        vocab_size=vocab_size,
        encoder=config.model.encoder,
        d_model=config.model.d_model,
        nhead=config.model.nhead,
        num_decoder_layers=config.model.num_decoder_layers,
        dim_feedforward=config.model.dim_feedforward,
        dropout=config.model.dropout,
        max_seq_len=config.model.max_seq_len,
        growth_rate=config.model.growth_rate,
        encoder_layers=config.model.encoder_layers,
    )


def _reconstruct_checkpoint_era_vocab(current: Vocab, ckpt_vocab_size: int) -> Vocab | None:
    """Try to rebuild the vocab an older, smaller-vocab checkpoint actually
    used, when the size gap is explained entirely by `SPECIAL_TOKENS` having
    grown (e.g. `<sos_r2l>` being appended) since that checkpoint was saved.

    Only ever returns a vocab when the arithmetic works out exactly:
    `n = len(current) - ckpt_vocab_size` special tokens must have been
    *appended* to `SPECIAL_TOKENS` (so the checkpoint-era specials were
    `SPECIAL_TOKENS[:-n]`), and dropping them from the front must land on
    `ckpt_vocab_size` precisely. Anything else (checkpoint has *more* tokens,
    the gap is bigger than the special list can explain, or the arithmetic
    just doesn't land exactly) returns None and the caller keeps the current
    vocab with a plain mismatch warning instead of guessing.

    Does not go through `Vocab(...)`/`Vocab.load(...)` -- both unconditionally
    re-prepend the *current* `SPECIAL_TOKENS`, which would silently undo this.
    """
    n = len(current) - ckpt_vocab_size
    if n < 1:
        return None
    if len(SPECIAL_TOKENS) - n < 1:
        return None

    reconstructed_specials = SPECIAL_TOKENS[: len(SPECIAL_TOKENS) - n]
    non_special = [t for t in current.itos if t not in SPECIAL_TOKENS]
    itos = reconstructed_specials + non_special
    if len(itos) != ckpt_vocab_size:
        return None

    vocab = Vocab.__new__(Vocab)
    vocab.itos = itos
    vocab.stoi = {tok: i for i, tok in enumerate(itos)}
    return vocab


def load_for_inference(
    checkpoint_path: str | Path,
    device: torch.device,
    strict: bool = True,
    vocab_path: str | Path | None = None,
) -> tuple[HMERModel, Vocab, ExperimentConfig, LoadInfo]:
    """Rebuild a model from a checkpoint written by train.save_checkpoint.

    The stored config is what makes this possible: d_model/nhead/layers are
    needed to *construct* the model before weights will load, and the stored
    vocab_path because token id 47 means nothing on its own.

    Two things can go wrong with an older checkpoint, both recoverable:

    - Its saved config carries a `section.field` key that no longer exists
      (a dataclass field renamed/removed since -- e.g. `data.image_size`,
      `data.mode`). `ExperimentConfig.override` raises `KeyError` for that.
      With `strict=True` (the default) that KeyError propagates, matching
      the old behavior. With `strict=False` the offending key is skipped
      and recorded in `LoadInfo.unknown_config_keys` instead of crashing.
      `LoadInfo.vocab_mismatch` is set. If the size gap is explained
      *exactly* by `SPECIAL_TOKENS` having grown a suffix since (see
      `_reconstruct_checkpoint_era_vocab`), the checkpoint-era vocab is
      reconstructed and returned instead of the current one -- restoring
      correct id->token decoding -- and `LoadInfo.reconstructed_vocab` is
      set. Otherwise the current vocab is returned as before, with
      `vocab_mismatch_message` warning that token ids may not align.

    `vocab_path`, when given, overrides both `blob["vocab_path"]` and
    `config.data.vocab_path`. The checkpoint stores that path as whatever the
    training run happened to pass on the command line, almost always relative
    -- fine for train.py and evaluate.py, which are run from the repo root,
    but not for a caller like the viz registry that doesn't control the
    process cwd. Such a caller already knows its own repo root and can
    resolve the stored (possibly relative) path itself; this parameter lets
    it hand over that resolved, cwd-independent path instead.
    """
    blob = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = ExperimentConfig()
    info = LoadInfo()
    for section, fields in blob["config"].items():
        for name, value in fields.items():
            key = f"{section}.{name}"
            try:
                config.override(key, value)
            except KeyError:
                if strict:
                    raise
                info.unknown_config_keys.append(key)

    if vocab_path is None:
        vocab_path = blob.get("vocab_path", config.data.vocab_path)
    vocab = Vocab.load(vocab_path)

    state = blob["model"]
    vocab_size = len(vocab)
    ckpt_vocab_size = state[_VOCAB_SIZED_KEY].shape[0] if _VOCAB_SIZED_KEY in state else vocab_size
    if ckpt_vocab_size != vocab_size:
        info.vocab_mismatch = True
        reconstructed = _reconstruct_checkpoint_era_vocab(vocab, ckpt_vocab_size)
        if reconstructed is not None:
            removed = SPECIAL_TOKENS[len(SPECIAL_TOKENS) - (len(vocab) - ckpt_vocab_size) :]
            info.reconstructed_vocab = True
            info.vocab_mismatch_message = (
                f"checkpoint '{checkpoint_path}' was trained with a "
                f"{ckpt_vocab_size}-token vocab, but '{vocab_path}' currently has "
                f"{vocab_size} tokens. Loaded against a reconstructed "
                f"{ckpt_vocab_size}-token vocab (current specials minus the "
                f"{len(removed)} added since: {', '.join(removed)}), so token ids "
                "decode correctly."
            )
            vocab = reconstructed
        else:
            info.vocab_mismatch_message = (
                f"checkpoint '{checkpoint_path}' was trained with a "
                f"{ckpt_vocab_size}-token vocab, but '{vocab_path}' currently has "
                f"{vocab_size} tokens. Loading at the checkpoint's own vocab size "
                "so the weights load -- token ids from this model may not align "
                "with the current vocab."
            )
        vocab_size = ckpt_vocab_size

    model = build_model(config, vocab_size).to(device)
    model.load_state_dict(state)
    model.eval()
    info.vocab_size = vocab_size

    return model, vocab, config, info


def _tokens_up_to_eos(ids: list[int], eos_id: int, special: set[int]) -> list[str]:
    """Token ids -> symbols, stopping at the first eos and dropping specials.

    Greedy decoding keeps emitting past a row's eos (every row in the batch
    runs until the whole batch is done), so the tail has to be cut here or
    the junk counts against every metric.
    """
    out = []
    for i in ids:
        if i == eos_id:
            break
        if i not in special:
            out.append(i)
    return out


@torch.no_grad()
def evaluate(
    model: HMERModel,
    loader: DataLoader,
    vocab: Vocab,
    device: torch.device,
    beam_width: int = 1,
    bidirectional: bool = False,
) -> tuple[dict, list[tuple[str, str]]]:
    """Decode every batch in `loader` and score the predictions.

    beam_width=1 (default) is plain greedy decoding, as before.
    bidirectional=True additionally fuses an R2L decode per BTTR -- see
    HMERModel.generate -- and needs `<sos_r2l>` in `vocab`.

    References come from `tgt_out`, i.e. the ids the model was trained to
    produce. Out-of-vocabulary tokens are therefore scored as the <unk> the
    model actually sees, not as the original symbol -- which flatters the
    number slightly, but keeps this consistent with the training loss. The
    <unk> rate is 0.02% on val and 0.10% on test (scripts/prepare_data.py
    prints it), so the difference is well below the noise.

    Returns (metrics, samples) where samples is a few (ref, pred) pairs for
    eyeballing.
    """
    pad_id, sos_id, eos_id = vocab.stoi[PAD], vocab.stoi[SOS], vocab.stoi[EOS]
    sos_r2l_id = vocab.stoi[SOS_R2L] if bidirectional else None
    special = {pad_id, sos_id}

    model.eval()
    preds: list[list[str]] = []
    refs: list[list[str]] = []
    for images, img_pad_mask, _, tgt_out, _ in loader:
        with amp_ctx(device):
            out = model.generate(
                images.to(device),
                img_pad_mask.to(device),
                sos_id,
                eos_id,
                beam_width=beam_width,
                bidirectional=bidirectional,
                sos_r2l_id=sos_r2l_id,
            )
        for row in out.cpu():
            ids = _tokens_up_to_eos(row.tolist(), eos_id, special)
            preds.append([vocab.itos[i] for i in ids])
        for row in tgt_out:
            ids = _tokens_up_to_eos(row.tolist(), eos_id, special)
            refs.append([vocab.itos[i] for i in ids])

    samples = [(" ".join(r), " ".join(p)) for r, p in list(zip(refs, preds))[:8]]
    return expression_metrics(preds, refs), samples


def checkpoint_metadata(path: str | Path, vocab_path: str | Path | None = None) -> dict:
    """Summarize a checkpoint without necessarily being able to load it.

    Meant for a "which checkpoint is this, and will it even load" view (the
    viz tool's checkpoint picker) -- it never raises, even for a checkpoint
    that `load_for_inference` can't build a model from: whatever `torch.load`
    gives up is reported with `loadable=False` and `load_error` set, rather
    than propagating. `vocab_path` passes through to `load_for_inference`
    unchanged -- see that function's docstring for why a caller would want
    to override the checkpoint's stored (possibly relative) path.

    Best-metric keys vary across checkpoint generations (`best_exprate` is
    current; older runs may only have `best_val_loss` or `best_loss`), so
    they're read with `.get()` rather than assumed present.

    `loadable` keeps its original, narrower meaning -- "a model can be
    constructed from this at all" -- because evaluate.py and
    train.load_init_weights key hard-fail decisions off it and must not
    change behavior. `usable` is the new, stricter signal (`loadable and not
    vocab_mismatch`) the viz picker should actually gate on: a checkpoint
    that loads cleanly but can only do so by silently decoding through the
    wrong vocab (see the CROHME-era checkpoints vs. the post-canonicalization
    vocab.json) is not something the viz should offer without a loud warning.

    `encoder` is read defensively too (`config.model.encoder`, or None if
    `config` is missing or shaped unexpectedly -- e.g. `baseline_0`, which
    has no `config` at all). `vocab_mismatch`/`vocab_mismatch_message`/
    `vocab_size` mirror the `LoadInfo` from the internal trial
    `load_for_inference` call (never surfaced before this), so callers can
    tell a checkpoint that loads cleanly from one that loaded against a
    reconstructed or merely size-mismatched vocab.
    """
    result: dict = {
        "epoch": None,
        "best_exprate": None,
        "best_val_loss": None,
        "best_loss": None,
        "config": None,
        "vocab_path": None,
        "loadable": False,
        "load_error": None,
        "encoder": None,
        "vocab_size": None,
        "checkpoint_vocab_size": None,
        "vocab_mismatch": False,
        "vocab_mismatch_message": None,
        "unknown_config_keys": [],
        "usable": False,
    }

    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001 -- deliberately broad, see docstring
        result["load_error"] = f"{type(e).__name__}: {e}"
        return result

    result["epoch"] = blob.get("epoch")
    for key in ("best_exprate", "best_val_loss", "best_loss"):
        result[key] = blob.get(key)
    result["config"] = blob.get("config")
    result["vocab_path"] = blob.get("vocab_path")
    try:
        model_cfg = blob.get("config")
        model_cfg = model_cfg.get("model") if isinstance(model_cfg, dict) else None
        result["encoder"] = model_cfg.get("encoder") if isinstance(model_cfg, dict) else None
    except Exception:  # noqa: BLE001 -- deliberately broad, see docstring
        result["encoder"] = None

    try:
        _model, vocab, _config, info = load_for_inference(
            path, torch.device("cpu"), strict=False, vocab_path=vocab_path
        )
        result["loadable"] = True
        result["vocab_size"] = len(vocab)
        # The model is always constructed at the embedding size that let its
        # weights load -- len(vocab) when sizes agree, the checkpoint's own
        # (smaller) size when `info.vocab_mismatch` rescued the load.
        result["checkpoint_vocab_size"] = _model.decoder.embed.weight.shape[0]
        result["vocab_mismatch"] = info.vocab_mismatch
        result["vocab_mismatch_message"] = info.vocab_mismatch_message
        result["unknown_config_keys"] = info.unknown_config_keys
        result["usable"] = result["loadable"] and not info.vocab_mismatch
    except Exception as e:  # noqa: BLE001 -- deliberately broad, see docstring
        result["loadable"] = False
        result["usable"] = False
        result["load_error"] = f"{type(e).__name__}: {e}"

    return result


def format_metrics(metrics: dict) -> str:
    return (
        f"ExpRate {metrics['exprate'] * 100:5.2f}%  "
        f"@1 {metrics['exprate_leq1'] * 100:5.2f}%  "
        f"@2 {metrics['exprate_leq2'] * 100:5.2f}%  "
        f"SER {metrics['symbol_error_rate'] * 100:5.2f}%  "
        f"(n={metrics['n']})"
    )
