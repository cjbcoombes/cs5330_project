"""Tests for hmer_latex/inspect.py: the single-image inspection API."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from hmer_latex.data.datasets import default_transform
from hmer_latex.data.vocab import PAD, SOS, EOS, Vocab
from hmer_latex.inspect import InspectionResult, inspect_image, prepare_image, reduce_attention
from hmer_latex.models.attention_capture import capture_attention
from hmer_latex.models.model import HMERModel

V, D = 24, 16
IMG_H, IMG_W = 64, 96


def tiny_vocab() -> Vocab:
    return Vocab([chr(ord("a") + i) for i in range(V - 5)])


def tiny_model(vocab: Vocab, num_decoder_layers: int = 2, **kwargs) -> HMERModel:
    return HMERModel(
        vocab_size=len(vocab),
        encoder="simple",
        d_model=D,
        nhead=2,
        num_decoder_layers=num_decoder_layers,
        dim_feedforward=32,
        max_seq_len=16,
        **kwargs,
    ).eval()


def _random_pil_image(h=IMG_H, w=IMG_W, seed=0) -> Image.Image:
    rng = np.random.RandomState(seed)
    arr = rng.randint(0, 256, size=(h, w), dtype=np.uint8)
    return Image.fromarray(arr, mode="L")


# seed 42 is pinned deliberately (found by a small offline search): with
# this (model-init, image) seed pair, the untrained MVP model happens to
# emit eos on its own within a handful of steps, with no pad_id/sos_id
# collision in the tokens before it. That real-eos, no-collision shape is
# exactly what _tokens_up_to_eos assumes about generate()'s output (pad/sos
# never appear mid-sequence for a *real* decode -- see model.py's beam
# search, which forces an all-eos tail after a beam finishes) -- an
# untrained model run to max_seq_len *without* ever emitting eos can
# violate that assumption by chance, which is a test-setup concern here,
# not a bug in inspect_image.
_DETERMINISTIC_SEED = 42


# --- prepare_image ---------------------------------------------------------


def test_prepare_image_matches_default_transform():
    pil_image = _random_pil_image()

    out = prepare_image(pil_image)
    expected = default_transform()(pil_image.convert("L")).unsqueeze(0)

    assert out.shape == (1, 1, IMG_H, IMG_W)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)
    # polarity: default_transform inverts, so values are in [0, 1]
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_prepare_image_grayscale_conversion_applies_before_transform():
    """An RGB image should be converted to grayscale first -- same result as
    manually converting then running default_transform."""
    rng = np.random.RandomState(1)
    arr = rng.randint(0, 256, size=(IMG_H, IMG_W, 3), dtype=np.uint8)
    rgb_image = Image.fromarray(arr, mode="RGB")

    out = prepare_image(rgb_image)
    expected = default_transform()(rgb_image.convert("L")).unsqueeze(0)

    torch.testing.assert_close(out, expected)


# --- inspect_image: replay-equivalence invariant ---------------------------


def test_replay_matches_greedy_decode_logits_argmax():
    """The load-bearing invariant: for greedy, non-bidirectional generation,
    teacher-forced replay of the decoded sequence reproduces that same
    sequence under argmax, offset by one position."""
    torch.manual_seed(_DETERMINISTIC_SEED)
    vocab = tiny_vocab()
    model = tiny_model(vocab)
    image = prepare_image(_random_pil_image(seed=_DETERMINISTIC_SEED))

    result = inspect_image(model, vocab, image, beam_width=1, bidirectional=False)

    sos_id, eos_id = vocab.stoi[SOS], vocab.stoi[EOS]
    target_ids = torch.tensor([result.token_ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(image, None, target_ids, torch.zeros_like(target_ids, dtype=torch.bool))

    T = target_ids.shape[1]
    assert result.token_ids[0] == sos_id
    for t in range(T - 1):
        assert logits[0, t].argmax().item() == target_ids[0, t + 1].item()


def test_inspect_image_internally_consistent_replay_logits():
    """inspect_image's own internal replay pass must match an independently
    run teacher-forced forward on the same target_ids (sanity that nothing
    inside inspect_image perturbs the model, e.g. leaves it in train mode)."""
    torch.manual_seed(1)
    vocab = tiny_vocab()
    model = tiny_model(vocab)
    image = prepare_image(_random_pil_image(seed=2))

    result = inspect_image(model, vocab, image)

    target_ids = torch.tensor([result.token_ids], dtype=torch.long)
    with torch.no_grad():
        logits = model(image, None, target_ids, torch.zeros_like(target_ids, dtype=torch.bool))
    logprobs = logits[0].log_softmax(dim=-1)

    for t, candidates in enumerate(result.topk):
        best = candidates[0]
        expected_prob = logprobs[t, best["id"]].exp().item()
        assert best["prob"] == pytest.approx(expected_prob, rel=1e-4)


# --- cross-attention grid reshape -------------------------------------------


def test_cross_attention_reshape_matches_encode_memory_ordering():
    """cross_attn's flat S axis is reshaped to (H', W') in row-major order --
    the same order HMERModel.encode flattens features in
    (`features.flatten(2)`). Verify this empirically: recompute the flat
    cross-attention independently and compare its manual reshape against
    inspect_image's.
    """
    torch.manual_seed(2)
    vocab = tiny_vocab()
    model = tiny_model(vocab)
    image = prepare_image(_random_pil_image(seed=3))

    result = inspect_image(model, vocab, image)

    sos_id = vocab.stoi[SOS]
    target_ids = torch.tensor([result.token_ids], dtype=torch.long)
    mask = torch.zeros_like(target_ids, dtype=torch.bool)

    with torch.no_grad(), capture_attention(model) as cap:
        model(image, None, target_ids, mask)
        features = model.encoder(image)

    Hp, Wp = features.shape[-2], features.shape[-1]
    assert result.grid == (Hp, Wp)

    num_layers = len(cap.cross_attn)
    for i in range(num_layers):
        flat = cap.cross_attn[i][0]  # (nhead, T, S)
        manual_reshape = flat.reshape(flat.shape[0], flat.shape[1], Hp, Wp)
        torch.testing.assert_close(result.cross_attn[i], manual_reshape)

    # Independently verify row-major semantics: a cell at flat index
    # s = r * Wp + c must land at [r, c] after reshape.
    flat0 = cap.cross_attn[0][0]  # (nhead, T, S)
    for s in [0, Wp - 1, Wp, flat0.shape[-1] - 1]:
        r, c = divmod(s, Wp)
        torch.testing.assert_close(result.cross_attn[0][:, :, r, c], flat0[:, :, s])


# --- topk position offset ---------------------------------------------------


def test_topk_offset_puts_chosen_token_at_rank_zero_with_full_vocab():
    """With top_k == vocab_size, topk is exhaustive, so by the replay
    invariant the token actually chosen at token_ids[t + 1] must be the
    rank-0 (highest-probability) candidate in topk[t]."""
    torch.manual_seed(_DETERMINISTIC_SEED)
    vocab = tiny_vocab()
    model = tiny_model(vocab)
    image = prepare_image(_random_pil_image(seed=_DETERMINISTIC_SEED))

    result = inspect_image(model, vocab, image, top_k=len(vocab))

    T = len(result.token_ids)
    for t in range(T - 1):
        chosen_id = result.token_ids[t + 1]
        chosen_token = result.tokens[t + 1]
        rank0 = result.topk[t][0]
        assert rank0["id"] == chosen_id
        assert rank0["token"] == chosen_token
        # every id appears at most once and all ids are present (exhaustive)
        ids_in_topk = {c["id"] for c in result.topk[t]}
        assert ids_in_topk == set(range(len(vocab)))
        # sorted descending by probability
        probs = [c["prob"] for c in result.topk[t]]
        assert probs == sorted(probs, reverse=True)


# --- reduce_attention --------------------------------------------------------


def test_reduce_attention_mean_over_heads_still_sums_to_one_for_self_attn():
    torch.manual_seed(4)
    vocab = tiny_vocab()
    model = tiny_model(vocab)
    image = prepare_image(_random_pil_image(seed=5))

    result = inspect_image(model, vocab, image)

    reduced = reduce_attention(result.self_attn, layer="mean", head="mean")
    T = len(result.token_ids)
    assert reduced.shape == (T, T)
    torch.testing.assert_close(reduced.sum(dim=-1), torch.ones(T))


def test_reduce_attention_indexing_returns_exact_slice():
    torch.manual_seed(5)
    vocab = tiny_vocab()
    model = tiny_model(vocab)
    image = prepare_image(_random_pil_image(seed=6))

    result = inspect_image(model, vocab, image)

    layer, head = 1, 0
    reduced = reduce_attention(result.self_attn, layer=layer, head=head)
    torch.testing.assert_close(reduced, result.self_attn[layer, head])

    reduced_cross = reduce_attention(result.cross_attn, layer="mean", head=head)
    torch.testing.assert_close(
        reduced_cross, result.cross_attn[:, head].mean(dim=0)
    )


# --- end-to-end smoke test --------------------------------------------------


def test_inspect_image_end_to_end_smoke():
    torch.manual_seed(6)
    vocab = tiny_vocab()
    model = tiny_model(vocab, num_decoder_layers=3)
    image = prepare_image(_random_pil_image(seed=7))

    result = inspect_image(model, vocab, image, top_k=3)

    assert isinstance(result, InspectionResult)
    T = len(result.token_ids)
    assert len(result.tokens) == T
    assert len(result.topk) == T
    assert result.self_attn.shape[2] == T
    assert result.self_attn.shape[0] == 3  # num_decoder_layers
    assert result.cross_attn.shape[2] == T
    assert result.cross_attn.shape[-2:] == result.grid
    assert result.token_ids[0] == vocab.stoi[SOS]
    assert result.latex == " ".join(result.tokens)
    assert result.stride == model.encoder.total_stride
    assert result.image_size == (IMG_H, IMG_W)
    for candidates in result.topk:
        assert len(candidates) <= 3
        for c in candidates:
            assert set(c.keys()) == {"token", "id", "prob"}


def test_inspect_image_rejects_batch_size_other_than_one():
    vocab = tiny_vocab()
    model = tiny_model(vocab)
    images = torch.randn(2, 1, IMG_H, IMG_W)

    with pytest.raises(ValueError):
        inspect_image(model, vocab, images)
