"""RowLSTMEncoder tests: what is specific to a BiLSTM-per-row design, plus how
it plugs into HMERModel.

Kept in its own file so tests/models/test_encoder.py and test_model.py stay
identical to master.
"""

import pytest
import torch

from hmer_latex.models.encoder import RowLSTMEncoder
from hmer_latex.models.model import HMERModel

V, D = 138, 64
PAD, SOS, EOS = 0, 1, 2


def no_pad(target_ids: torch.Tensor) -> torch.Tensor:
    return torch.zeros(target_ids.shape, dtype=torch.bool)


def lstm_model(**kwargs) -> HMERModel:
    """A small HMERModel around the row LSTM encoder."""
    return HMERModel(
        vocab_size=V, encoder="row_lstm", d_model=D, nhead=2, num_decoder_layers=1, **kwargs
    )


# --- the encoder on its own ---


def test_row_lstm_reads_both_directions():
    """The forward half of the output at step t sees only steps <= t, and the
    backward half only steps >= t. That two-way view is the point of using a
    bidirectional LSTM as the row encoder.

    Tested on the LSTM alone with a short sequence: through a long row the
    influence of a distant column fades too far to show up in float32.
    """
    enc = RowLSTMEncoder().eval()
    hidden = enc.lstm.hidden_size
    fwd, bwd = slice(0, hidden), slice(hidden, 2 * hidden)
    state = (torch.zeros(2, 1, hidden), torch.zeros(2, 1, hidden))

    x = torch.randn(1, 4, 512)
    last_changed = x.clone()
    last_changed[:, 3] += 5.0
    first_changed = x.clone()
    first_changed[:, 0] += 5.0

    with torch.no_grad():
        base, _ = enc.lstm(x, state)
        late, _ = enc.lstm(last_changed, state)
        early, _ = enc.lstm(first_changed, state)

    # Changing the last step reaches step 0 only through the backward half.
    assert not torch.allclose(base[:, 0, bwd], late[:, 0, bwd])
    torch.testing.assert_close(base[:, 0, fwd], late[:, 0, fwd])
    # Changing the first step reaches the last step only through the forward half.
    assert not torch.allclose(base[:, 3, fwd], early[:, 3, fwd])
    torch.testing.assert_close(base[:, 3, bwd], early[:, 3, bwd])


def test_row_lstm_rows_do_not_see_each_other_beyond_the_cnn():
    """The LSTM runs along each row separately, so a row can only be affected
    by pixels inside the CNN's vertical receptive field (about 54 px). Changing
    the bottom of a tall image must leave the top feature row exactly alone,
    while the bottom row does change.
    """
    enc = RowLSTMEncoder().eval()
    a = torch.randn(1, 1, 128, 64)
    b = a.clone()
    b[:, :, 96:, :] = torch.randn(1, 1, 32, 64)

    with torch.no_grad():
        out_a, out_b = enc(a), enc(b)

    torch.testing.assert_close(out_a[:, :, 0], out_b[:, :, 0])
    assert not torch.allclose(out_a[:, :, -1], out_b[:, :, -1])


def test_row_lstm_uses_a_different_initial_state_per_row():
    """The paper's trainable per-row initial state is what tells the encoder
    which row it is looking at. Rows must start from different learned states.
    """
    enc = RowLSTMEncoder()
    assert enc.init_h.shape[0] == enc.max_rows
    assert not torch.allclose(enc.init_h[0], enc.init_h[1])


# --- inside HMERModel ---


def test_row_lstm_model_forward_shape_and_backward():
    model = lstm_model()

    target = torch.randint(0, V, (2, 7))
    logits = model(torch.randn(2, 1, 64, 128), None, target, no_pad(target))
    assert logits.shape == (2, 7, V)

    logits.sum().backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


@pytest.mark.parametrize("size", [(64, 128), (128, 384), (96, 256)])
def test_row_lstm_mask_grid_matches_the_feature_grid(size):
    model = lstm_model()
    H, W = size

    features = model.encoder(torch.randn(1, 1, H, W))
    mem_mask = model.memory_pad_mask(torch.zeros(1, H, W, dtype=torch.bool), features)

    assert mem_mask.shape[1] == features.shape[-1] * features.shape[-2]
    assert mem_mask.shape[1] == (H // model.encoder.total_stride) * (
        W // model.encoder.total_stride
    )


def test_row_lstm_model_can_overfit_one_sample():
    """Same smallest-possible overfit check as test_model.py, on this encoder:
    if one (image, label) pair can't be learned, the wiring is wrong."""
    torch.manual_seed(0)
    model = lstm_model(dropout=0.0)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=PAD)

    images = torch.randn(1, 1, 64, 128)
    tgt_in = torch.tensor([[SOS, 10, 11, 12]])
    tgt_out = torch.tensor([[10, 11, 12, EOS]])

    losses = []
    for _ in range(40):
        opt.zero_grad()
        logits = model(images, None, tgt_in, tgt_in == PAD)
        loss = criterion(logits.reshape(-1, V), tgt_out.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(loss.item())

    assert losses[-1] < losses[0] / 2, f"loss went {losses[0]:.3f} -> {losses[-1]:.3f}"


# --- known limitation ---


@pytest.mark.xfail(
    strict=True,
    reason="RowLSTMEncoder ignores img_pad_mask: the backward LSTM pass starts inside "
    "the padding, so a sample's features depend on how wide its batch-mates are",
)
def test_row_lstm_image_padding_does_not_leak_across_the_batch():
    """The same check test_model.py runs for the other encoders. It is expected
    to fail until the encoder takes the padding mask (pack_padded_sequence).
    strict=True makes this test fail once it starts passing, as a reminder to
    delete the xfail marker.
    """
    model = lstm_model().eval()
    stride = model.encoder.total_stride
    h, w = 4 * stride, 8 * stride

    image = torch.randn(1, 1, h, w)
    target = torch.randint(0, V, (1, 5))

    wide = torch.zeros(2, 1, h, 2 * w)
    wide[0, :, :, :w] = image[0]
    wide[1] = torch.randn(1, h, 2 * w)
    pad_mask = torch.zeros(2, h, 2 * w, dtype=torch.bool)
    pad_mask[0, :, w:] = True
    targets = target.repeat(2, 1)

    with torch.no_grad():
        alone = model(image, torch.zeros(1, h, w, dtype=torch.bool), target, no_pad(target))
        batched = model(wide, pad_mask, targets, no_pad(targets))

    torch.testing.assert_close(alone[0], batched[0], rtol=0.001, atol=0.0001)
