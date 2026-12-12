"""Debug/inspection utility: capture per-layer decoder attention weights.

`nn.TransformerDecoderLayer._sa_block` / `_mha_block` call
`self.self_attn(...)` / `self.multihead_attn(...)` with `need_weights=False`
and discard the weights (keeping only `out[0]`), so there is normally no way
to recover attention weights from a plain forward pass through
`nn.TransformerDecoder`. `capture_attention` monkeypatches each decoder
layer's `self_attn.forward` / `multihead_attn.forward` for the duration of a
`with` block, forcing `need_weights=True` so the weights get computed, and
stashes a copy of them before returning the original `(attn_output,
attn_weights)` tuple unchanged -- so the decoder's own `out[0]` indexing
inside `_sa_block`/`_mha_block` is completely unaffected.

Usage::

    with capture_attention(model) as cap:
        model(images, img_pad_mask, target_ids, target_ids_mask)
    cap.self_attn[0]   # (B, nhead, T, T) for decoder layer 0
    cap.cross_attn[0]  # (B, nhead, T, S) for decoder layer 0

IMPORTANT CAVEATS:

1. Performance: `need_weights=True` forces `nn.MultiheadAttention` off of
   PyTorch's fused/fast-path attention kernels (e.g. scaled_dot_product_
   attention) and onto the slower, explicit-weights code path. This context
   manager must only be used transiently, for eval-time inspection/
   visualization -- never left wrapped around a training step.

2. Concurrency: the patch is applied in place to the actual `nn.
   MultiheadAttention` instances living on `model.decoder.trans.layers`, not
   to a copy. A given `model` must not be inside two overlapping
   `capture_attention(model)` contexts at once (e.g. from concurrent
   requests sharing one loaded model) -- the second context's teardown would
   restore the first context's already-unpatched `forward`, and the two
   collectors would both be fed from (or starved of) the same calls. Give
   each concurrent user its own model instance, or serialize access, until/
   unless this is made reentrant.
"""

from __future__ import annotations

import functools
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import torch
from torch import nn


@dataclass
class AttentionCapture:
    """Collector populated during a `capture_attention` `with` block.

    self_attn[i]:  (B, nhead, T, T) self-attention weights for decoder
                   layer i (T = target sequence length).
    cross_attn[i]: (B, nhead, T, S) cross-attention weights for decoder
                   layer i (T = target sequence length, S = flattened
                   encoder memory length, i.e. H'*W').

    Both are softmax outputs: each row (fixed batch/head/query-position)
    sums to ~1 over the key axis. Self-attention weights are additionally
    causal: entries for key positions after the query position are ~0
    (the decoder's causal mask forces this).

    Populated fresh on every patched forward call made inside the `with`
    block; if the wrapped model is called more than once, later calls
    overwrite earlier entries for the same layer index.
    """

    self_attn: dict[int, torch.Tensor] = field(default_factory=dict)
    cross_attn: dict[int, torch.Tensor] = field(default_factory=dict)


def _wrap(
    mha: nn.MultiheadAttention,
    store: dict[int, torch.Tensor],
    layer_idx: int,
):
    """Build a replacement bound `forward` for `mha` that forces
    `need_weights=True`/`average_attn_weights=False`, records the returned
    per-head weights into `store[layer_idx]`, and returns the original
    `(attn_output, attn_weights)` tuple unchanged.
    """
    original_forward = mha.forward

    @functools.wraps(original_forward)
    def patched_forward(*args, **kwargs):
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False
        result = original_forward(*args, **kwargs)
        store[layer_idx] = result[1]
        return result

    return patched_forward, original_forward


@contextmanager
def capture_attention(model: nn.Module) -> Iterator[AttentionCapture]:
    """Monkeypatch `model.decoder.trans.layers[*].{self_attn,multihead_attn}`
    to record their attention weights for the duration of the `with` block.

    Yields an `AttentionCapture` whose `self_attn`/`cross_attn` dicts get
    filled in as the wrapped model's forward pass runs *inside* the `with`
    block -- read them after calling the model, not before. Patches are
    restored (even on exception) before the `with` block exits.
    """
    capture = AttentionCapture()
    restores: list[tuple[nn.MultiheadAttention, object]] = []

    try:
        for i, layer in enumerate(model.decoder.trans.layers):
            patched, original = _wrap(layer.self_attn, capture.self_attn, i)
            layer.self_attn.forward = patched
            restores.append((layer.self_attn, original))

            patched, original = _wrap(layer.multihead_attn, capture.cross_attn, i)
            layer.multihead_attn.forward = patched
            restores.append((layer.multihead_attn, original))

        yield capture
    finally:
        for mha, original_forward in restores:
            mha.forward = original_forward
