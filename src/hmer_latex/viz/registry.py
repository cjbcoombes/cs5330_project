"""Checkpoint discovery + lazy, cached model loading for the viz app.

Scanning (`list_checkpoints`) is cheap and safe -- it never raises, courtesy
of `eval.checkpoint_metadata` -- so it happens eagerly at construction.
Actually loading weights into a `HMERModel` is comparatively expensive and
can fail outright (stale config, mismatched vocab), so that only happens the
first time a given checkpoint is requested via `get_model`, and the result
is cached.

`get_model` additionally rejects (raises, doesn't cache) a checkpoint whose
vocab doesn't match its embedding size -- see `_resolve_vocab_path` and
`eval.LoadInfo.vocab_mismatch`. That's a hard error rather than a warning
because the mismatch is silent and catastrophic if missed: the model still
loads and still decodes, just through an `itos` whose ids no longer line up
with the ones it was trained on, producing plausible-looking garbage LaTeX
with no signal anything is wrong. A handful of CROHME-era checkpoints
(baseline_*, bttr_run1_scratch*, probe_10, real3_densenet_small) are 138/139
tokens against the current 117-token vocab.json -- this is not a hypothetical.
"""

from __future__ import annotations

import threading
from dataclasses import asdict, is_dataclass
from pathlib import Path

import torch

from hmer_latex.eval import checkpoint_metadata, load_for_inference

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
                    self._entries[checkpoint_id] = {
                        "path": ckpt_path,
                        "metadata": _json_safe(
                            checkpoint_metadata(ckpt_path, vocab_path=resolved_vocab_path)
                        ),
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
        like vocab staleness (`vocab_mismatch`/`vocab_mismatch_message`) and
        whether the checkpoint-era vocab was reconstructed
        (`reconstructed_vocab`) so callers (the Flask layer) can pass that
        along to the UI instead of silently discarding it. Raises `KeyError`
        for an unknown id and `RuntimeError` (wrapping the original load
        error, or -- for a vocab-size mismatch that couldn't be
        reconstructed -- `LoadInfo.vocab_mismatch_message`) for a checkpoint
        that exists but won't load or can't be trusted to decode correctly;
        callers (the Flask layer) turn both into clean 4xx responses rather
        than letting them become 500 tracebacks. A mismatched checkpoint
        that couldn't be reconstructed is never written into
        `_model_cache`: letting it load is "usable" in neither this call nor
        any later one.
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

        if info.vocab_mismatch and not info.reconstructed_vocab:
            raise RuntimeError(info.vocab_mismatch_message)

        entry["load_info"] = info
        self._model_cache[checkpoint_id] = (model, vocab, self.device, info)
        return self._model_cache[checkpoint_id]

    def metadata(self, checkpoint_id: str) -> dict:
        """The scanned `checkpoint_metadata(...)` dict for `checkpoint_id`
        (same object `list_checkpoints()` exposes), e.g. for pulling the
        `encoder` name without a second model load. Raises `KeyError` for
        an unknown id, same as `get_model`."""
        if checkpoint_id not in self._entries:
            raise KeyError(f"unknown checkpoint id: {checkpoint_id!r}")
        return self._entries[checkpoint_id]["metadata"]
