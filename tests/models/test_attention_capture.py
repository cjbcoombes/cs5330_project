import torch

from hmer_latex.models.attention_capture import capture_attention
from hmer_latex.models.model import HMERModel

V, D = 138, 64
IMG_H, IMG_W = 128, 384
PAD, SOS, EOS = 0, 1, 2


def mvp(**kwargs) -> HMERModel:
    """A `simple_mvp`-shaped model: the cheap one these tests run on."""
    return HMERModel(vocab_size=V, encoder="simple", d_model=D, **kwargs)


def no_pad(target_ids: torch.Tensor) -> torch.Tensor:
    """True marks a position to be ignored (matching collate_batch); an
    unpadded batch is all-False."""
    return torch.zeros(target_ids.shape, dtype=torch.bool)


def test_capture_attention_shapes():
    """Self-attn is (B, nhead, T, T); cross-attn is (B, nhead, T, S), one
    entry per decoder layer."""
    nhead, num_layers = 4, 3
    model = mvp(nhead=nhead, num_decoder_layers=num_layers).eval()
    B, T = 2, 7
    images = torch.randn(B, 1, IMG_H, IMG_W)
    target = torch.randint(0, V, (B, T))

    features = model.encoder(images)
    S = features.shape[-2] * features.shape[-1]

    with torch.no_grad(), capture_attention(model) as cap:
        model(images, None, target, no_pad(target))

    assert set(cap.self_attn.keys()) == set(range(num_layers))
    assert set(cap.cross_attn.keys()) == set(range(num_layers))
    for i in range(num_layers):
        assert cap.self_attn[i].shape == (B, nhead, T, T)
        assert cap.cross_attn[i].shape == (B, nhead, T, S)


def test_capture_attention_rows_sum_to_one():
    """Attention weights are a softmax over the key axis, so every row
    (fixed batch/head/query) sums to ~1."""
    model = mvp(nhead=2, num_decoder_layers=2).eval()
    B, T = 2, 5
    images = torch.randn(B, 1, IMG_H, IMG_W)
    target = torch.randint(0, V, (B, T))

    with torch.no_grad(), capture_attention(model) as cap:
        model(images, None, target, no_pad(target))

    for i in cap.self_attn:
        torch.testing.assert_close(
            cap.self_attn[i].sum(dim=-1), torch.ones(B, 2, T)
        )
    for i in cap.cross_attn:
        torch.testing.assert_close(
            cap.cross_attn[i].sum(dim=-1), torch.ones(B, 2, T)
        )


def test_capture_attention_self_attn_is_causal():
    """Self-attention weights for key positions after the query position
    must be ~0 -- the decoder's causal mask forces this."""
    model = mvp(nhead=2, num_decoder_layers=2).eval()
    B, T = 1, 6
    images = torch.randn(B, 1, IMG_H, IMG_W)
    target = torch.randint(0, V, (B, T))

    with torch.no_grad(), capture_attention(model) as cap:
        model(images, None, target, no_pad(target))

    future_mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    for i in cap.self_attn:
        future_weights = cap.self_attn[i][:, :, future_mask]
        torch.testing.assert_close(future_weights, torch.zeros_like(future_weights))


def test_capture_attention_restores_forward_after_context_exit():
    """After the `with` block, self_attn/multihead_attn.forward must be back
    to their original bound methods, and a plain forward call afterwards
    must work normally, match the pre-capture output, and leave the
    collector untouched."""
    model = mvp(nhead=2, num_decoder_layers=2).eval()
    B, T = 2, 5
    images = torch.randn(B, 1, IMG_H, IMG_W)
    target = torch.randint(0, V, (B, T))

    layers = list(model.decoder.trans.layers)
    original_self_attn_forwards = [layer.self_attn.forward for layer in layers]
    original_multihead_attn_forwards = [layer.multihead_attn.forward for layer in layers]

    with torch.no_grad():
        before = model(images, None, target, no_pad(target))

        with capture_attention(model) as cap:
            during = model(images, None, target, no_pad(target))

        for layer, orig_sa, orig_mha in zip(
            layers, original_self_attn_forwards, original_multihead_attn_forwards
        ):
            assert layer.self_attn.forward.__func__ is orig_sa.__func__
            assert layer.multihead_attn.forward.__func__ is orig_mha.__func__
            assert layer.self_attn.forward.__self__ is orig_sa.__self__
            assert layer.multihead_attn.forward.__self__ is orig_mha.__self__

        after = model(images, None, target, no_pad(target))

    torch.testing.assert_close(before, during)
    torch.testing.assert_close(before, after)

    # The collector is only fed by calls made inside the `with` block --
    # the post-exit call above must not have added anything further.
    assert set(cap.self_attn.keys()) == {0, 1}
    assert set(cap.cross_attn.keys()) == {0, 1}


def test_capture_attention_restores_forward_even_on_exception():
    model = mvp(nhead=2, num_decoder_layers=2).eval()
    layers = list(model.decoder.trans.layers)
    original_self_attn_forwards = [layer.self_attn.forward for layer in layers]

    class _Boom(Exception):
        pass

    try:
        with capture_attention(model):
            raise _Boom()
    except _Boom:
        pass

    for layer, orig_sa in zip(layers, original_self_attn_forwards):
        assert layer.self_attn.forward.__func__ is orig_sa.__func__
        assert layer.self_attn.forward.__self__ is orig_sa.__self__


def test_capture_attention_layers_are_not_aliased():
    """Different decoder layers must get independent entries -- not all
    pointing at the same (e.g. last-written) tensor."""
    model = mvp(nhead=2, num_decoder_layers=3).eval()
    B, T = 1, 5
    images = torch.randn(B, 1, IMG_H, IMG_W)
    target = torch.randint(0, V, (B, T))

    with torch.no_grad(), capture_attention(model) as cap:
        model(images, None, target, no_pad(target))

    assert len(cap.self_attn) == 3
    assert not torch.allclose(cap.self_attn[0], cap.self_attn[1])
    assert not torch.allclose(cap.self_attn[1], cap.self_attn[2])
    assert not torch.allclose(cap.cross_attn[0], cap.cross_attn[1])
