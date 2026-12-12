"""Single-image inspection: decode one image and expose everything a
visualization tool would want to show about that decode -- the predicted
LaTeX, per-position top-k alternatives, and per-layer/per-head attention
maps (self- and cross-attention), with cross-attention reshaped back onto
the encoder's actual feature grid.

Pure PyTorch; no Flask or other web-framework imports here. This module is
meant to be shared by the (future) Flask viz app, `notebooks/
inspect_generate.ipynb`, and tests -- a single place owning the "run one
image through the model and explain the decode" logic, so those three
callers can't drift apart on it.

LOAD-BEARING LIMITATION -- teacher-forced replay, not the search distribution:

`inspect_image` gets its token ids from a real decode (`model.generate`),
then replays that exact sequence through one more teacher-forced forward
pass (wrapped in `capture_attention`) to recover per-position logits and
attention weights that a plain `generate()` call doesn't expose. For
**greedy decoding** (`beam_width=1, bidirectional=False`) this replay is
*exactly* equivalent to the real decode: the decoder is causal, so step i's
output never depends on anything after position i, and `generate`'s
step-by-step greedy loop computes precisely the same per-step logits a full
teacher-forced pass would (see `test_inspect.py`'s replay-equivalence test,
which pins this down as logits.argmax() reproducing the decoded sequence
exactly).

That equivalence does **not** hold for `beam_width > 1` or
`bidirectional=True`: beam search and L2R/R2L fusion choose a final
sequence by comparing *whole-sequence* scores, not by greedily trusting
each step's argmax, so the winning sequence may contain a token that was
not the top candidate at its step. The attention maps from the replay are
still meaningful -- they're the decoder's real attention over the actual
final sequence -- but the per-position `topk`/confidence values in that
case describe "teacher-forced replay of the winning sequence", **not**
the actual search distribution that produced it. A UI built on this must
label that distinction rather than presenting `topk` as "the model's
confidence at decode time" when beam search or bidirectional fusion was
used.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image

from hmer_latex.data.datasets import default_transform
from hmer_latex.data.vocab import EOS, PAD, SOS, Vocab
from hmer_latex.models.attention_capture import capture_attention
from hmer_latex.models.model import HMERModel

# _tokens_up_to_eos is prefixed private in eval.py, but it's the one place
# the eos-truncation / special-token-stripping convention lives, and
# duplicating it here would just be a second place for that convention to
# drift out of sync. Importing the "private" function beats reimplementing
# its logic -- Python doesn't enforce the underscore, and eval.py's
# docstring describes it as shared convention, not an internal detail.
from hmer_latex.eval import _tokens_up_to_eos


def prepare_image(pil_image: Image.Image) -> torch.Tensor:
    """PIL image -> (1, 1, H, W) tensor, ready to feed `HMERModel` directly.

    Matches `data/datasets.py::default_transform` exactly (grayscale
    convert, ToTensor, polarity inversion so ink=1/background=0) -- the
    same per-image preprocessing the training pipeline applies, just
    without `collate_batch`'s batch padding. Single-image inference needs
    no padding (there's nothing else in the "batch" to pad to), and staying
    unpadded keeps later attention-overlay pixel math exact: passing
    `img_pad_mask=None` with an unpadded tensor produces identical
    predictions to the padded path, since the encoders use stride/
    ceil-mode pooling that tolerates arbitrary H/W.
    """
    tensor = default_transform()(pil_image.convert("L"))  # (1, H, W)
    return tensor.unsqueeze(0)  # (1, 1, H, W)


@dataclass
class InspectionResult:
    """Everything a viz tool needs about one image's decode.

    token_ids: predicted token ids, truncated at (not including) the first
        eos. Nothing beyond that truncation is stripped -- in particular
        the leading <sos> stays in place -- so this is exactly the sequence
        fed to the teacher-forced replay pass (`target_ids` below), and its
        length matches `self_attn.shape[2]` / `cross_attn.shape[2]` (T).
        Built directly from ids, never from `vocab.decode`'s string (which
        drops special tokens and would desync string position from
        token-id position).
    tokens: `vocab.itos[i]` for each id in `token_ids` (so `tokens[0]`
        is the SOS token's string).
    latex: `" ".join(tokens)`, matching the vocab's whitespace-joined
        token convention (see data/vocab.py).
    topk: one entry per position t in `token_ids` (so `len(topk) ==
        len(token_ids)`), each a list of up to `top_k`
        `{"token", "id", "prob"}` dicts sorted by probability descending.
        topk[t] is the softmax distribution the decoder produced after
        seeing `token_ids[0 .. t]` -- i.e. it is the distribution that
        *produced* `token_ids[t + 1]` (or, for the last t, the
        continuation beyond the decoded sequence -- typically eos). Mind
        that +1 offset: topk[t] is not "the candidates for token_ids[t]
        itself", it's what came after it.
    self_attn: (L, nhead, T, T), stacked across decoder layers in layer
        order from `AttentionCapture.self_attn`.
    cross_attn: (L, nhead, T, H', W'), stacked the same way from
        `AttentionCapture.cross_attn` and reshaped from flat (T, S) using
        `grid` -- row-major, matching `HMERModel.encode`'s
        `features.flatten(2)`.
    grid: (H', W'), the encoder feature-grid shape actually produced for
        this image.
    stride: `model.encoder.total_stride`.
    image_size: (H, W) of the tensor actually fed to the model (post-
        `prepare_image`, and there is no padding to be "pre" of).
    """

    token_ids: list[int]
    tokens: list[str]
    latex: str
    topk: list[list[dict]]
    self_attn: torch.Tensor
    cross_attn: torch.Tensor
    grid: tuple[int, int]
    stride: int
    image_size: tuple[int, int]


@torch.no_grad()
def inspect_image(
    model: HMERModel,
    vocab: Vocab,
    image: torch.Tensor,
    *,
    beam_width: int = 1,
    bidirectional: bool = False,
    sos_r2l_id: int | None = None,
    top_k: int = 5,
) -> InspectionResult:
    """Decode `image` and explain the decode -- see module docstring for the
    teacher-forced-replay caveat (only exactly equivalent to the real decode
    for greedy, non-bidirectional generation).

    `image` must be a single unpadded image, `(1, 1, H, W)` (as produced by
    `prepare_image`). Batch size is asserted to be 1: this function inspects
    one image at a time; everything below operates batched at B=1 and is
    squeezed down to plain Python / unbatched tensors only when building the
    returned `InspectionResult`.
    """
    if image.shape[0] != 1:
        raise ValueError(f"inspect_image operates on a single image, got batch size {image.shape[0]}")

    model.eval()
    device = image.device
    sos_id, eos_id, pad_id = vocab.stoi[SOS], vocab.stoi[EOS], vocab.stoi[PAD]
    special = {pad_id, sos_id}

    # Step 1: a real decode, no teacher forcing.
    generated = model.generate(
        image,
        None,
        sos_id,
        eos_id,
        beam_width=beam_width,
        bidirectional=bidirectional,
        sos_r2l_id=sos_r2l_id,
    )

    # Step 2: cut at the first eos and drop specials, via eval.py's own
    # convention, so this can never drift from what evaluate() considers
    # "the" predicted sequence.
    decoded_ids = _tokens_up_to_eos(generated[0].tolist(), eos_id, special)

    # Step 3: rebuild the sos-prefixed, eos-truncated sequence and replay it
    # teacher-forced, capturing attention along the way.
    #
    # Defensive edge case: `generate` never returns more than
    # `model.max_seq_len` decode steps, but if the (e.g. untrained/random)
    # model never emits eos within that budget, `decoded_ids` can come back
    # exactly `max_seq_len` long -- one more than `model.max_seq_len` once
    # the sos prefix is added back, which `TransformerDecoder.forward`
    # rejects outright (its causal mask and positional encoding are sized
    # to `max_seq_len`). Truncate rather than let that raise -- the
    # dropped tail was never going to be meaningful "the predicted
    # sequence" anyway, since the model ran out of budget without
    # terminating.
    max_len = getattr(model, "max_seq_len", None)
    if max_len is not None and len(decoded_ids) + 1 > max_len:
        decoded_ids = decoded_ids[: max_len - 1]
    target_ids = torch.tensor([[sos_id] + decoded_ids], dtype=torch.long, device=device)
    target_ids_mask = torch.zeros_like(target_ids, dtype=torch.bool)  # single unpadded sequence

    with capture_attention(model) as cap:
        logits = model(image, None, target_ids, target_ids_mask)  # (1, T, V)

    # Grid shape for this image -- a second, encoder-only forward pass
    # (cheap relative to the decode above) rather than threading the shape
    # out of `model.forward`'s internals.
    features = model.encoder(image)  # (1, C, H', W')
    grid = (int(features.shape[-2]), int(features.shape[-1]))

    T = target_ids.shape[1]
    token_ids = target_ids[0].tolist()
    tokens = [vocab.itos[i] for i in token_ids]
    latex = " ".join(tokens)

    # Step 5: per-position top-k, in probability (not log-prob) space.
    logprobs = logits[0].log_softmax(dim=-1)  # (T, V)
    k = min(top_k, logprobs.shape[-1])
    topk_logprobs, topk_ids = logprobs.topk(k, dim=-1)  # (T, k) each
    topk: list[list[dict]] = []
    for t in range(T):
        topk.append(
            [
                {"token": vocab.itos[i], "id": i, "prob": p}
                for i, p in zip(topk_ids[t].tolist(), topk_logprobs[t].exp().tolist())
            ]
        )

    # Step 6: stack per-layer attention in layer order, reshape cross-attn
    # onto the feature grid.
    num_layers = len(cap.self_attn)
    self_attn = torch.stack([cap.self_attn[i][0] for i in range(num_layers)], dim=0)
    cross_attn_flat = torch.stack([cap.cross_attn[i][0] for i in range(num_layers)], dim=0)
    nhead = cross_attn_flat.shape[1]
    Hp, Wp = grid
    cross_attn = cross_attn_flat.reshape(num_layers, nhead, T, Hp, Wp)

    return InspectionResult(
        token_ids=token_ids,
        tokens=tokens,
        latex=latex,
        topk=topk,
        self_attn=self_attn,
        cross_attn=cross_attn,
        grid=grid,
        stride=model.encoder.total_stride,
        image_size=(int(image.shape[-2]), int(image.shape[-1])),
    )


def reduce_attention(
    attn: torch.Tensor, layer: int | str = "mean", head: int | str = "mean"
) -> torch.Tensor:
    """Collapse the layer and head axes of an `InspectionResult` attention
    tensor -- works identically for `self_attn` ((L, nhead, T, T)) and
    `cross_attn` ((L, nhead, T, H', W')).

    `layer`/`head` are each either an int index into that axis, or the
    literal string `"mean"` to average over it. The returned tensor has
    both axes removed (reduced by mean, or indexed down to a single slice).
    """
    reduced = attn.mean(dim=0) if layer == "mean" else attn[layer]
    reduced = reduced.mean(dim=0) if head == "mean" else reduced[head]
    return reduced
