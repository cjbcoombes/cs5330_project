"""Checkpoint discovery + lazy, cached model loading for the viz app.

Scanning (`list_checkpoints`) is cheap and safe -- it never raises, courtesy
of `eval.checkpoint_metadata` -- so it happens eagerly at construction.
Actually loading weights into a `HMERModel` is comparatively expensive and
can fail outright (stale config, mismatched vocab), so that only happens the
first time a given checkpoint is requested via `get_model`, and the result
is cached.

`get_model` additionally rejects (raises, doesn't cache) a checkpoint whose
vocab doesn't match its embedding size -- see `_resolve_vocab_path` and
`eval.LoadInfo.vocab_mismatch`. That's a hard error, with no fallback,
because the on-disk vocab files (`data/processed/vocab.json`,
`vocab_old.json`, `vocab_pre_bttr.json`, `vocab_union.json`) are the single
source of truth for what a checkpoint's token ids mean. A size mismatch
means the checkpoint's stored `vocab_path` points at the wrong one of those
files -- that is a bug in the checkpoint's metadata, to be fixed by
repointing it at the correct file, not something to paper over at load time.
Loading anyway would decode through an `itos` whose ids don't line up with
the ones the model was trained on, producing plausible-looking garbage LaTeX
with no signal anything is wrong -- worse than refusing to load at all.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

from hmer_latex.data.vocab import SOS_R2L
from hmer_latex.eval import checkpoint_metadata, load_for_inference

# Default beam width offered by the viz UI -- see the plan's measured-facts
# table: beam 5 recovers correct-in-beam on a meaningfully larger fraction
# of curated samples than greedy, at ~2x the latency (0.19s vs 0.10s on the
# longest curated sample), well within the viz's "instant" budget. 10 is
# the UI's max, not the default -- see decode_defaults/`_coerce_beam_width`.
_DEFAULT_BEAM_WIDTH = 5

# The real checkpoints/ layout (see checkpoints/*/{best,last}.pt locally)
# names the checkpoint actually worth showing by default "best.pt" --
# "last.pt" is the most recent epoch, not necessarily the best one. Both are
# registered (as separate ids, see `__init__`) so the viz tool can compare
# them; "best" is listed first in each run so it stays the natural default.
_CHECKPOINT_VARIANTS = [("best", "best.pt"), ("last", "last.pt")]


def _resolve_vocab_path(stored: str | None, data_root: Path) -> str | None:
    """Turn a checkpoint's stored `vocab_path` into something that works
    regardless of the viz process's cwd.

    `train.py` writes this path exactly as passed on the command line --
    almost always relative to the repo root, since that's where training
    runs are launched from. The viz app is not guaranteed to share that cwd
    (see `viz/__main__.py`'s `_REPO_ROOT`, derived from `__file__` for
    exactly this reason), so a relative path is resolved against
    `data_root` instead of the process cwd. An absolute path that already
    exists is left alone. If neither resolves to a real file, the raw
    stored value is returned unchanged -- `Vocab.load` will then raise with
    that same path in its error, which is more useful for debugging than a
    path this function silently invented.
    """
    if not stored:
        return stored
    stored_path = Path(stored)
    if stored_path.is_absolute():
        return stored
    resolved = data_root / stored_path
    if resolved.exists():
        return str(resolved)
    return stored


def _vocab_has_sos_r2l(vocab_path: str | None) -> bool:
    """Whether the vocab file at `vocab_path` contains `SOS_R2L`, read
    directly off disk rather than by loading a model -- this runs once per
    checkpoint at scan time (`ModelRegistry.__init__`), and scanning must
    stay cheap and never raise (see module docstring). A missing/unreadable/
    malformed vocab file degrades to False rather than propagating; a
    checkpoint whose vocab can't even be read this way is already going to
    be reported unloadable elsewhere.
    """
    if not vocab_path:
        return False
    try:
        itos = json.loads(Path(vocab_path).read_text())
    except Exception:  # noqa: BLE001 -- see docstring
        return False
    return isinstance(itos, list) and SOS_R2L in itos


def _json_safe(value):
    """Recursively strip non-JSON-serializable values out of checkpoint
    metadata (notably `Path` objects and dataclass config instances) so
    `list_checkpoints()` can be handed straight to `jsonify`."""
    if is_dataclass(value) and not isinstance(value, type):
        return _json_safe(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


class ModelRegistry:
    """Scans a checkpoint root once, then lazily loads/caches models on demand."""

    def __init__(
        self,
        checkpoint_root: str | Path,
        device: str = "cpu",
        data_root: str | Path | None = None,
    ):
        self.checkpoint_root = Path(checkpoint_root)
        self.device = torch.device(device)
        # Default matches viz/__main__.py's `_REPO_ROOT`: this file lives at
        # src/hmer_latex/viz/registry.py, three parents up from the repo
        # root. Needed to resolve a checkpoint's stored (relative) vocab_path
        # without depending on the viz process's cwd.
        self.data_root = Path(data_root) if data_root is not None else Path(__file__).resolve().parents[3]

        # {checkpoint_id: {"path": Path, "metadata": dict}}, built once at
        # construction. Scanning calls checkpoint_metadata (torch.load +
        # a trial load_for_inference), which never raises, so this is safe
        # even when most checkpoints are stale/unloadable.
        self._entries: dict[str, dict] = {}
        if self.checkpoint_root.is_dir():
            for run_dir in sorted(self.checkpoint_root.iterdir()):
                for variant, filename in _CHECKPOINT_VARIANTS:
                    ckpt_path = run_dir / filename
                    if not ckpt_path.is_file():
                        continue
                    checkpoint_id = f"{run_dir.name}:{variant}"
                    # Peek at the stored vocab_path with a raw torch.load
                    # rather than calling checkpoint_metadata twice (it
                    # already does one internally, plus a trial
                    # load_for_inference -- that's expensive enough per
                    # checkpoint without doubling it here).
                    try:
                        stored_vocab_path = torch.load(
                            ckpt_path, map_location="cpu", weights_only=False
                        ).get("vocab_path")
                    except Exception:  # noqa: BLE001 -- checkpoint_metadata below handles reporting
                        stored_vocab_path = None
                    resolved_vocab_path = _resolve_vocab_path(stored_vocab_path, self.data_root)
                    metadata = _json_safe(
                        checkpoint_metadata(ckpt_path, vocab_path=resolved_vocab_path)
                    )
                    # Decode-control defaults/capabilities, computed once at
                    # scan time (not per /api/infer call) and folded into the
                    # same metadata dict /api/checkpoints already exposes --
                    # see decode_defaults()'s docstring for what each field
                    # means and why `bidirectional` must come from the
                    # checkpoint's own stored config, never the run name.
                    metadata.update(self._decode_defaults_from_metadata(metadata, resolved_vocab_path))
                    self._entries[checkpoint_id] = {
                        "path": ckpt_path,
                        "metadata": metadata,
                    }

        # Simple dict cache, no eviction -- fine for a handful of local
        # checkpoints at a time. An LRU-style eviction policy can be added
        # later if memory becomes a problem with many large models loaded.
        self._model_cache: dict[str, tuple] = {}

        # Guards actual inference calls (forward/generate), not cache
        # lookups: Flask's dev server is threaded by default, and nothing
        # in HMERModel/inspect_image is thread-safe to run concurrently on
        # the same model instance (shared buffers, non-reentrant state).
        self.inference_lock = threading.Lock()

    def list_checkpoints(self) -> list[dict]:
        """JSON-serializable list of `{id, metadata}` for every scanned
        checkpoint, in sorted-by-id order."""
        return [
            {"id": checkpoint_id, "metadata": entry["metadata"]}
            for checkpoint_id, entry in self._entries.items()
        ]

    def get_model(self, checkpoint_id: str):
        """Lazily load (and cache) the model/vocab for `checkpoint_id`.

        Returns (model, vocab, device, info), where `info` is the
        `eval.LoadInfo` returned by `load_for_inference` -- surfaces things
        like vocab staleness (`vocab_mismatch`/`vocab_mismatch_message`) so
        callers (the Flask layer) can pass that along to the UI instead of
        silently discarding it. Raises `KeyError` for an unknown id and
        `RuntimeError` (wrapping the original load error, or -- for a
        vocab-size mismatch -- `LoadInfo.vocab_mismatch_message`) for a
        checkpoint that exists but won't load or can't be trusted to decode
        correctly; callers (the Flask layer) turn both into clean 4xx
        responses rather than letting them become 500 tracebacks. A
        mismatched checkpoint is never written into `_model_cache`: letting
        it load is "usable" in neither this call nor any later one.
        """
        if checkpoint_id not in self._entries:
            raise KeyError(f"unknown checkpoint id: {checkpoint_id!r}")

        if checkpoint_id in self._model_cache:
            return self._model_cache[checkpoint_id]

        entry = self._entries[checkpoint_id]
        path = entry["path"]
        vocab_path = _resolve_vocab_path(entry["metadata"].get("vocab_path"), self.data_root)
        try:
            model, vocab, _config, info = load_for_inference(
                path, self.device, strict=False, vocab_path=vocab_path
            )
        except Exception as e:  # noqa: BLE001 -- turned into a clean error for the caller
            raise RuntimeError(f"checkpoint '{checkpoint_id}' failed to load: {e}") from e

        if info.vocab_mismatch:
            raise RuntimeError(info.vocab_mismatch_message)

        entry["load_info"] = info
        self._model_cache[checkpoint_id] = (model, vocab, self.device, info)
        return self._model_cache[checkpoint_id]

    @staticmethod
    def _decode_defaults_from_metadata(metadata: dict, resolved_vocab_path: str | None) -> dict:
        """Shared by the `__init__` scan loop and `decode_defaults()` --
        computes the three decode-control fields from an already-scanned
        metadata dict plus the checkpoint's resolved vocab path, so the two
        call sites can't drift apart on how `bidirectional` is read.

        `bidirectional` is read defensively out of the checkpoint's *stored*
        config (`config.train.bidirectional`), chained `.get()`s in the same
        style `checkpoint_metadata` already uses for `encoder` -- never from
        the run name. This matters concretely: every `xfer_pre_*`/`xfer_ft_*`
        run name suggests bidirectional training but is actually trained
        `bidirectional=False`; the genuinely bidirectional runs are
        `xfer2_pre_*`, `bttr_run2_12626306`, and the `zz_timing_*` smoke
        runs. A missing or non-dict config degrades to False, matching
        `train.py`'s own default.
        """
        config = metadata.get("config")
        train_cfg = config.get("train") if isinstance(config, dict) else None
        bidirectional = bool(train_cfg.get("bidirectional")) if isinstance(train_cfg, dict) else False
        return {
            "beam_width": _DEFAULT_BEAM_WIDTH,
            "bidirectional": bidirectional,
            "supports_bidirectional": _vocab_has_sos_r2l(resolved_vocab_path),
        }

    def decode_defaults(self, checkpoint_id: str) -> dict:
        """`{beam_width, bidirectional, supports_bidirectional}` for
        `checkpoint_id` -- the viz UI's per-checkpoint starting point for
        the beam-width input and bidirectional checkbox (see
        `_decode_defaults_from_metadata`'s docstring for the `bidirectional`
        contract). These are also folded into `list_checkpoints()`'s
        per-entry metadata at scan time, so the frontend doesn't need a
        second request just to read them. Raises `KeyError` for an unknown
        id, same as `get_model`/`metadata`.
        """
        if checkpoint_id not in self._entries:
            raise KeyError(f"unknown checkpoint id: {checkpoint_id!r}")
        metadata = self._entries[checkpoint_id]["metadata"]
        return {
            "beam_width": metadata.get("beam_width", _DEFAULT_BEAM_WIDTH),
            "bidirectional": metadata.get("bidirectional", False),
            "supports_bidirectional": metadata.get("supports_bidirectional", False),
        }

    def metadata(self, checkpoint_id: str) -> dict:
        """The scanned `checkpoint_metadata(...)` dict for `checkpoint_id`
        (same object `list_checkpoints()` exposes), e.g. for pulling the
        `encoder` name without a second model load. Raises `KeyError` for
        an unknown id, same as `get_model`."""
        if checkpoint_id not in self._entries:
            raise KeyError(f"unknown checkpoint id: {checkpoint_id!r}")
        return self._entries[checkpoint_id]["metadata"]
