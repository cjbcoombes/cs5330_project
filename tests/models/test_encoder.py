import torch

import pytest

from hmer_latex.models.encoder import (
    DenseNetEncoder,
    RowLSTMEncoder,
    RowTransformerEncoder,
    SimpleCNNEncoder,
)


def test_densenet_encoder_output_shape():
    enc = DenseNetEncoder(out_channels=256)
    out = enc(torch.randn(2, 1, 128, 256))
    assert out.shape == (2, 256, 8, 16)


@pytest.mark.parametrize("encoder_cls", [RowLSTMEncoder, RowTransformerEncoder])
def test_row_encoder_output_shape(encoder_cls):
    """8x downsampling in both directions: 128x256 -> a 16x32 grid."""
    enc = encoder_cls(out_channels=256)
    out = enc(torch.randn(2, 1, 128, 256))
    assert out.shape == (2, 256, 16, 32)


@pytest.mark.parametrize(
    "encoder_cls", [SimpleCNNEncoder, DenseNetEncoder, RowLSTMEncoder, RowTransformerEncoder]
)
def test_total_stride_matches_the_real_downsampling(encoder_cls):
    """HMERModel.memory_pad_mask trusts `total_stride`; check it against what
    the encoder actually does, for a size that is a multiple of it."""
    enc = encoder_cls(out_channels=64).eval()
    h, w = 2 * enc.total_stride, 4 * enc.total_stride
    with torch.no_grad():
        out = enc(torch.randn(1, 1, h, w))
    assert out.shape[-2:] == (2, 4)


@pytest.mark.parametrize("encoder_cls", [RowLSTMEncoder, RowTransformerEncoder])
def test_row_encoder_backward_reaches_every_parameter(encoder_cls):
    enc = encoder_cls(out_channels=64)
    enc(torch.randn(2, 1, 64, 128)).sum().backward()
    assert [n for n, p in enc.named_parameters() if p.grad is None] == []