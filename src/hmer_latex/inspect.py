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

# _reverse_hypothesis is model.py's own (private-prefixed) R2L <->
# reading-order converter. Slice 7 reuses it for a second, non-obvious
# purpose beyond its original one (fusing R2L into reading order for the
# fusion card): applying it a *second* time to an already-reading-order
# R2L sequence recovers the R2L decoder's native decode order, because
# flipping the real-token span is its own inverse -- the only thing that
# changes between the two calls is which sos id gets written to column 0.
# See `_replay_decode`'s docstring below for why that native order matters.
from hmer_latex.models.model import _reverse_hypothesis

# _tokens_up_to_eos is prefixed private in eval.py, but it's the one place
# the eos-truncation / special-token-stripping convention lives, and
# duplicating it here would just be a second place for that convention to
# drift out of sync. Importing the "private" function beats reimplementing
# its logic -- Python doesn't enforce the underscore, and eval.py's
# docstring describes it as shared convention, not an internal detail.
from hmer_latex.eval import _tokens_up_to_eos

# Same rationale as _tokens_up_to_eos above: _length_to_eos is the one place
# that owns "how many decode steps until (and including) the first eos", and
# it must be the *same* quantity generate()'s L2R/R2L fusion normalizes by,
# so an n-best panel's logprob_norm figures agree with what fusion actually
# compares.
from hmer_latex.models.model import _length_to_eos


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
    nbest: the full beam, one entry per final candidate, sorted by score
        descending -- `None` when `beam_width == 1` (there is only ever one
        candidate, so a panel showing it would be noise). Each entry is
        `{"tokens": list[str], "latex": str, "logprob": float,
        "logprob_norm": float}`. `tokens`/`latex` follow the same
        eos-truncated, specials-dropped convention as `token_ids`/`tokens`
        above minus the leading sos (i.e. the same convention `app.py` uses
        for `pred_tokens`), via the same `_tokens_up_to_eos`, so an n-best
        row and the main prediction can never disagree about where a
        sequence ends. `logprob` is the beam's raw cumulative
        log-likelihood; `logprob_norm` divides it by `model._length_to_eos`
        -- the exact quantity `generate`'s L2R/R2L fusion compares, so this
        figure means the same thing there as it does in the fusion card.
    fusion: the L2R/R2L fusion detail behind `generate`'s bidirectional
        decode -- `None` when `bidirectional=False` (there is only one
        direction, so there is nothing to fuse). Built from
        `model.generate_bidirectional`'s own detail dict, so it can never
        disagree with what `generate` actually returned: `token_ids`/
        `tokens` above *are* `fusion[fusion["winner"]]["tokens"]`, modulo
        the leading sos `app.py`'s `pred_tokens` convention drops. A dict
        `{"winner": "l2r" | "r2l", "margin": float, "l2r": {...}, "r2l":
        {...}}`, where each direction's sub-dict is `{"tokens": list[str],
        "latex": str, "logprob": float, "length": float, "logprob_norm":
        float}`. `tokens` are in normal reading order for *both* directions
        (the R2L one already reversed by `generate_bidirectional`), and
        eos-truncated/specials-dropped the same way `nbest`'s are, via the
        same `_tokens_up_to_eos`. `logprob` is the beam's raw cumulative
        log-likelihood, `length` is `model._length_to_eos`, and
        `logprob_norm = logprob / length` is the exact quantity the fusion
        compares -- the same figure `nbest`'s `logprob_norm` means.
        `margin` is `abs(l2r.logprob_norm - r2l.logprob_norm)`.
    directions: per-direction attention/topk payloads -- `None` when
        `bidirectional=False`; a `{"l2r": {...}, "r2l": {...}}` dict when
        `True`. Each value is a dict with exactly the keys `token_ids`,
        `tokens`, `latex`, `topk`, `self_attn`, `cross_attn` -- the same
        shapes/conventions the top-level fields of the same names document
        above, but each built from that direction's own **native decode
        order**, independent of which direction won the fusion:
        `directions["l2r"]` is always a replay of `[sos_id] + reading-order
        tokens`, and `directions["r2l"]` is always a replay of
        `[sos_r2l_id] + tokens in reverse reading order` -- the sequence
        the R2L decoder actually produced step by step. That invariant
        holds regardless of `fusion["winner"]`: `directions["l2r"]
        ["token_ids"][0]` is always `sos_id` and `directions["r2l"]
        ["token_ids"][0]` is always `sos_r2l_id`.

        The top-level fields above are unaffected by this -- they are
        always the winning prediction replayed in reading order under
        `<sos>` (`_replay_decode(..., sos_id, decoded_ids, ...)`, Step 3
        above), never the native R2L order even when R2L wins. When L2R
        wins, its native order *is* that top-level sequence, so
        `directions["l2r"]` legitimately aliases the top-level fields
        (same tensors, not recomputed) rather than paying for a redundant
        replay. `directions["r2l"]` is never that alias -- the top level
        is never in R2L's native order -- so it always comes from its own
        teacher-forced replay (see `_replay_decode`), even when R2L wins
        the fusion. Feeding the reading-order sequence to an R2L replay
        would silently produce attention for a sequence that decoder never
        actually decoded, which is exactly the bug this invariant guards
        against.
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
    nbest: list[dict] | None = None
    fusion: dict | None = None
    directions: dict | None = None


def _replay_decode(
    model: HMERModel,
    vocab: Vocab,
    image: torch.Tensor,
    sos_tok_id: int,
    decoded_ids: list[int],
    grid: tuple[int, int],
    top_k: int,
) -> dict:
    """Teacher-forced replay of one already-decoded sequence, capturing
    attention along the way -- the one place that owns "prefix with a sos
    id, run it through `capture_attention`, stack per-layer attention in
    layer order, reshape cross-attention onto the encoder's feature grid".

    `sos_tok_id` + `decoded_ids` must already be in whatever order the
    decoder that produced `decoded_ids` actually decoded in: `sos_id` +
    reading-order tokens for an L2R sequence, or `sos_r2l_id` + tokens in
    *reverse* reading order for an R2L one. Shared by `inspect_image`'s
    winning-direction replay (Step 3 below) and Slice 7's losing-direction
    replay, so the cross-attention grid reshape -- which must match
    `HMERModel.encode`'s `features.flatten(2)` row-major order identically
    for both directions, or one direction's overlay would be subtly wrong
    -- can't drift between the two call sites.

    Returns `{"token_ids", "tokens", "latex", "topk", "self_attn",
    "cross_attn"}`, matching `InspectionResult`'s same-named fields.
    """
    device = image.device
    target_ids = torch.tensor([[sos_tok_id] + decoded_ids], dtype=torch.long, device=device)
    target_ids_mask = torch.zeros_like(target_ids, dtype=torch.bool)  # single unpadded sequence

    with capture_attention(model) as cap:
        logits = model(image, None, target_ids, target_ids_mask)  # (1, T, V)

    T = target_ids.shape[1]
    token_ids = target_ids[0].tolist()
    tokens = [vocab.itos[i] for i in token_ids]
    latex = " ".join(tokens)

    # Per-position top-k, in probability (not log-prob) space.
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

    # Stack per-layer attention in layer order, reshape cross-attn onto
    # the feature grid (row-major, matching HMERModel.encode's
    # features.flatten(2)).
    num_layers = len(cap.self_attn)
    self_attn = torch.stack([cap.self_attn[i][0] for i in range(num_layers)], dim=0)
    cross_attn_flat = torch.stack([cap.cross_attn[i][0] for i in range(num_layers)], dim=0)
    nhead = cross_attn_flat.shape[1]
    Hp, Wp = grid
    cross_attn = cross_attn_flat.reshape(num_layers, nhead, T, Hp, Wp)

    return {
        "token_ids": token_ids,
        "tokens": tokens,
        "latex": latex,
        "topk": topk,
        "self_attn": self_attn,
        "cross_attn": cross_attn,
    }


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

    # Defensive edge case (see Step 3 below for the full rationale):
    # an eos-truncated id list can come back exactly `max_seq_len` long if
    # the model never emits eos within budget, which is one token too many
    # once the sos prefix goes back on. Applied uniformly to the main
    # decoded sequence *and* both fusion directions' own sequences, so the
    # fusion card's winner can never disagree with the top-level prediction
    # merely because one used this cap and the other didn't.
    max_len = getattr(model, "max_seq_len", None)

    def _cap_ids(ids: list[int]) -> list[int]:
        if max_len is not None and len(ids) + 1 > max_len:
            return ids[: max_len - 1]
        return ids

    # Step 1: a real decode, no teacher forcing. For bidirectional decoding,
    # call generate_bidirectional directly (generate() itself now just
    # delegates to it and discards everything but the fused winner) so this
    # function also gets the losing direction's own sequence/score/length
    # for the fusion card below, without paying for the beam search twice.
    fusion_detail: dict | None = None
    if bidirectional:
        if sos_r2l_id is None:
            raise ValueError("bidirectional=True requires sos_r2l_id")
        fusion_detail = model.generate_bidirectional(
            image, None, sos_id, eos_id, sos_r2l_id, beam_width=beam_width
        )
        generated = fusion_detail["seq"]
    else:
        generated = model.generate(
            image, None, sos_id, eos_id, beam_width=beam_width, bidirectional=False
        )

    # Step 1b: the full beam, for the n-best panel -- only meaningful when
    # there's more than one final candidate. Computed from the same L2R
    # beam search `generate` itself runs (bidirectional fusion is a
    # separate concern; this panel is about beam search's own candidates).
    nbest: list[dict] | None = None
    if beam_width > 1:
        cand_seqs, cand_scores = model.beam_candidates(
            image, None, sos_id, eos_id, beam_width
        )
        cand_lens = _length_to_eos(cand_seqs[0], eos_id)
        nbest = []
        for k in range(cand_seqs.shape[1]):
            cand_ids = _tokens_up_to_eos(cand_seqs[0, k].tolist(), eos_id, special)
            cand_tokens = [vocab.itos[i] for i in cand_ids]
            logprob = cand_scores[0, k].item()
            nbest.append(
                {
                    "tokens": cand_tokens,
                    "latex": " ".join(cand_tokens),
                    "logprob": logprob,
                    "logprob_norm": logprob / cand_lens[k].item(),
                }
            )

    # Step 1c: the fusion card detail -- both directions' own hypotheses,
    # scores, and lengths, built straight from generate_bidirectional's
    # detail dict (Step 1) so it can never drift from what `generated`
    # (and hence the rest of this function's output) actually is. Both
    # token lists are already in normal reading order (the R2L one
    # reversed by generate_bidirectional), truncated with the same
    # _tokens_up_to_eos convention nbest uses above.
    fusion: dict | None = None
    if fusion_detail is not None:
        l2r_ids = _cap_ids(_tokens_up_to_eos(fusion_detail["l2r_seq"][0].tolist(), eos_id, special))
        r2l_ids = _cap_ids(
            _tokens_up_to_eos(fusion_detail["r2l_seq_reversed"][0].tolist(), eos_id, special)
        )
        l2r_tokens = [vocab.itos[i] for i in l2r_ids]
        r2l_tokens = [vocab.itos[i] for i in r2l_ids]
        l2r_logprob = fusion_detail["l2r_score"][0].item()
        r2l_logprob = fusion_detail["r2l_score"][0].item()
        l2r_len = fusion_detail["l2r_len"][0].item()
        r2l_len = fusion_detail["r2l_len"][0].item()
        l2r_norm = l2r_logprob / l2r_len
        r2l_norm = r2l_logprob / r2l_len
        winner = "r2l" if bool(fusion_detail["use_r2l"][0].item()) else "l2r"
        fusion = {
            "winner": winner,
            "margin": abs(l2r_norm - r2l_norm),
            "l2r": {
                "tokens": l2r_tokens,
                "latex": " ".join(l2r_tokens),
                "logprob": l2r_logprob,
                "length": l2r_len,
                "logprob_norm": l2r_norm,
            },
            "r2l": {
                "tokens": r2l_tokens,
                "latex": " ".join(r2l_tokens),
                "logprob": r2l_logprob,
                "length": r2l_len,
                "logprob_norm": r2l_norm,
            },
        }

    # Step 2: cut at the first eos and drop specials, via eval.py's own
    # convention, so this can never drift from what evaluate() considers
    # "the" predicted sequence.
    decoded_ids = _cap_ids(_tokens_up_to_eos(generated[0].tolist(), eos_id, special))

    # Grid shape for this image -- a second, encoder-only forward pass
    # (cheap relative to the decode above) rather than threading the shape
    # out of `model.forward`'s internals. Computed before the replay(s)
    # below since `_replay_decode` needs it to reshape cross-attention.
    features = model.encoder(image)  # (1, C, H', W')
    grid = (int(features.shape[-2]), int(features.shape[-1]))

    # Step 3: rebuild the sos-prefixed, eos-truncated sequence and replay it
    # teacher-forced, capturing attention along the way -- this is always
    # the *winning* direction's sequence (for non-bidirectional decoding,
    # the only direction there is). (`_cap_ids` above is the defensive-
    # edge-case guard: `TransformerDecoder.forward` rejects a sos-prefixed
    # sequence longer than `max_seq_len` outright, which an eos-less,
    # run-to-budget decode from an untrained/random model can otherwise
    # produce. The dropped tail was never a meaningful "predicted sequence"
    # anyway, since the model ran out of budget without terminating.)
    winner_payload = _replay_decode(model, vocab, image, sos_id, decoded_ids, grid, top_k)
    token_ids = winner_payload["token_ids"]
    tokens = winner_payload["tokens"]
    latex = winner_payload["latex"]
    topk = winner_payload["topk"]
    self_attn = winner_payload["self_attn"]
    cross_attn = winner_payload["cross_attn"]

    # Step 7 (Slice 7): per-direction replays, each in that direction's own
    # *native* decode order -- independent of which direction won the
    # fusion. `directions["l2r"]` is always `[sos_id] + reading-order
    # tokens`; `directions["r2l"]` is always `[sos_r2l_id] + tokens in
    # reverse reading order` -- the sequence that decoder actually produced
    # step by step. Only built when bidirectional (fusion_detail is not
    # None).
    #
    # When L2R is the winner, its native order *is* the top-level
    # sequence, so `directions["l2r"]` reuses `winner_payload` verbatim
    # (same tensors, not recomputed) rather than paying for a redundant
    # replay. R2L's native order is never the top-level sequence (the top
    # level is always reading-order, sos_id-prefixed -- see
    # `InspectionResult.directions` docstring), so `directions["r2l"]`
    # always gets its own replay, even when R2L wins the fusion: that's
    # the extra ~0.1s/CPU replay this slice's fix costs, deliberately not
    # cached or made lazy.
    directions: dict | None = None
    if fusion_detail is not None:
        l2r_native_seq = fusion_detail["l2r_seq"][0]
        l2r_ids = _cap_ids(_tokens_up_to_eos(l2r_native_seq.tolist(), eos_id, {pad_id, sos_id}))
        if fusion["winner"] == "l2r":
            l2r_payload = winner_payload
        else:
            l2r_payload = _replay_decode(model, vocab, image, sos_id, l2r_ids, grid, top_k)

        # `fusion_detail["r2l_seq_reversed"]` is the R2L beam's winning
        # sequence already reversed to reading order (col 0 = sos_id) for
        # the fusion card. Applying `_reverse_hypothesis` to it a *second*
        # time, with sos_r2l_id in place of sos_id, undoes that reversal --
        # flip(flip(x)) == x for the real-token span -- and recovers the
        # R2L decoder's own native decode order (col 0 = sos_r2l_id, tokens
        # in reverse reading order), which is what the model actually saw
        # step by step.
        r2l_native_seq = _reverse_hypothesis(
            fusion_detail["r2l_seq_reversed"], sos_r2l_id, eos_id
        )[0]
        r2l_ids = _cap_ids(_tokens_up_to_eos(r2l_native_seq.tolist(), eos_id, {pad_id, sos_r2l_id}))
        r2l_payload = _replay_decode(model, vocab, image, sos_r2l_id, r2l_ids, grid, top_k)

        directions = {"l2r": l2r_payload, "r2l": r2l_payload}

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
        nbest=nbest,
        fusion=fusion,
        directions=directions,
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
