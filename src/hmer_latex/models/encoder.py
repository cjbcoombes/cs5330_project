"""CNN encoders: image -> grid of feature vectors.

Owner: Lon ("back-half").

Two implementations, same interface (images (B, 1, H, W) -> features
(B, C, H', W')), so model.py can swap one for the other without touching
the decoder:

- SimpleCNNEncoder: MVP target -- a handful of plain conv/pool layers.
  Just enough to get a real (if weak) feature grid out, so the full
  pipeline (data -> encoder -> decoder -> loss -> decode) can be
  validated end to end on a tiny overfit subset before sinking time into
  the real architecture. See README Roadmap, Phase 1a.
- DenseNetEncoder: the architecture from the proposal, follows WAP / BTTR
  -- a few dense blocks with transition (pooling) layers between them, no
  final classification head. Build this once the MVP loop works.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class SimpleCNNEncoder(nn.Module):
    """MVP encoder: plain conv/pool stack, no dense blocks."""

    total_stride = 32

    def __init__(self, in_channels: int = 1, out_channels: int = 64):
        super().__init__()

        self.body = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, 3, 2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.MaxPool2d(3, 2, 1),

            nn.Conv2d(32, 64, 3, 2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, out_channels, 3, 2, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, 1, H, W) -> features: (B, C, H', W')"""

        return self.body(images)


class _Bottleneck(nn.Module):
    """BN-ReLU-1x1 conv -> BN-ReLU-3x3 conv, output concatenated onto the input."""

    def __init__(self, in_channels: int, growth_rate: int, dropout: float):
        super().__init__()
        inter = 4 * growth_rate
        self.body = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, inter, 1, bias=False),
            nn.BatchNorm2d(inter),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, growth_rate, 3, padding=1, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.body(x)], dim=1)


class _Transition(nn.Module):
    """BN-ReLU-1x1 conv (channel compression) -> 2x2 avg pool."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.Dropout(dropout),
            nn.AvgPool2d(2, 2, ceil_mode=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class DenseNetEncoder(nn.Module):
    """DenseNet-BC feature extractor, BTTR-style (3 dense blocks, 16x downsampling).

    With the defaults (growth_rate=24, 16 layers per block, reduction=0.5) the
    channel count goes 48 -> 432 -> 216 -> 600 -> 300 -> 684, so the natural
    output is 684 channels. If out_channels is anything else (e.g. d_model
    from HMERModel), a 1x1 conv projects to it.
    """

    total_stride = 16

    def __init__(
        self,
        in_channels: int = 1,
        growth_rate: int = 24,
        out_channels: int = 684,
        num_layers: int = 16,
        reduction: float = 0.5,
        dropout: float = 0.2,
    ):
        super().__init__()

        channels = 2 * growth_rate
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2, ceil_mode=True),
        )

        stages: list[nn.Module] = []
        for i in range(3):
            for _ in range(num_layers):
                stages.append(_Bottleneck(channels, growth_rate, dropout))
                channels += growth_rate
            if i < 2:
                compressed = int(channels * reduction)
                stages.append(_Transition(channels, compressed, dropout))
                channels = compressed
        self.stages = nn.Sequential(*stages)

        self.post_norm = nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(inplace=True))
        self.proj = nn.Identity() if out_channels == channels else nn.Conv2d(channels, out_channels, 1)
        self.out_channels = out_channels

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, 1, H, W) -> features: (B, C, H', W'), H' ~ H/16, W' ~ W/16"""
        x = self.stem(images)
        x = self.stages(x)
        x = self.post_norm(x)
        return self.proj(x)


def _sinusoidal_positions(length: int, dim: int, device: torch.device) -> torch.Tensor:
    """Standard 1D sinusoidal encoding, (length, dim). dim must be even."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


def _im2markup_cnn(in_channels: int) -> nn.Sequential:
    """Fine-feature CNN from Table 1 of Deng et al. 2017, 512 output channels.

    Table 1 is listed output-first; this is the input-first order. It doesn't
    list activations; the original model uses ReLU. Downsamples 8x in both
    directions. The paper's last conv is unpadded (p:0), which would shrink the
    grid to H/8 - 2; it's padded here so the grid is exactly H/8 x W/8 and lines
    up with HMERModel.memory_pad_mask.
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, 64, 3, 1, 1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d((2, 2), (2, 2)),

        nn.Conv2d(64, 128, 3, 1, 1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d((2, 2), (2, 2)),

        nn.Conv2d(128, 256, 3, 1, 1),
        nn.BatchNorm2d(256),
        nn.ReLU(inplace=True),

        nn.Conv2d(256, 256, 3, 1, 1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d((1, 2), (1, 2)),

        nn.Conv2d(256, 512, 3, 1, 1),
        nn.BatchNorm2d(512),
        nn.ReLU(inplace=True),
        nn.MaxPool2d((2, 1), (2, 1)),

        nn.Conv2d(512, 512, 3, 1, 1),
        nn.BatchNorm2d(512),
        nn.ReLU(inplace=True),
    )


class RowTransformerEncoder(nn.Module):
    """im2markup-style encoder (Deng et al. 2017) with a transformer as the row encoder.

    Same two stages as the paper: a plain CNN (Table 1, fine features) produces a
    grid, then a sequence model runs along each row of the grid. The paper uses a
    bidirectional LSTM per row with a trainable initial state per row; here each
    row is a sequence for a transformer encoder, with sinusoidal encodings for the
    column index and a learned embedding per row index (standing in for the
    trainable initial states).

    The CNN downsamples 8x in both directions (H' = H/8, W' = W/8). Rows never
    attend to each other here; the decoder's attention (and its 2D positional
    encoding) handles the vertical direction.
    """

    total_stride = 8

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 256,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_rows: int = 64,
    ):
        super().__init__()

        d_model = out_channels
        self.cnn = _im2markup_cnn(in_channels)

        self.proj = nn.Conv2d(512, d_model, 1)
        self.row_embed = nn.Embedding(max_rows, d_model)
        self.max_rows = max_rows

        layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True
        )
        self.row_encoder = nn.TransformerEncoder(
            layer, num_layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False
        )
        self.out_channels = out_channels

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, 1, H, W) -> features: (B, out_channels, H', W')"""
        x = self.proj(self.cnn(images))  # (B, D, H', W')
        B, D, H, W = x.shape
        assert H <= self.max_rows, f"{H} feature rows > max_rows={self.max_rows}"

        x = x.permute(0, 2, 3, 1)  # (B, H', W', D)
        x = x + _sinusoidal_positions(W, D, x.device)[None, None]
        rows = torch.arange(H, device=x.device)
        x = x + self.row_embed(rows)[None, :, None, :]

        x = self.row_encoder(x.reshape(B * H, W, D))  # each row is one sequence
        return x.reshape(B, H, W, D).permute(0, 3, 1, 2).contiguous()


class RowLSTMEncoder(nn.Module):
    """The im2markup encoder (Deng et al. 2017): CNN, then a BiLSTM along each row.

    Same CNN as RowTransformerEncoder, so the two are a drop-in swap for an
    ablation. Each row of the grid is run through a bidirectional LSTM, and the
    paper's trainable initial hidden state per row (its "positional embeddings")
    is a learned (h0, c0) for each row index and direction.

    The natural output is 2 * hidden_size channels (512 with the paper's 256).
    If out_channels is anything else (e.g. d_model from HMERModel), a 1x1 conv
    projects to it.
    """

    total_stride = 8

    def __init__(
        self,
        in_channels: int = 1,
        hidden_size: int = 256,
        out_channels: int = 512,
        num_layers: int = 1,
        dropout: float = 0.0,
        max_rows: int = 64,
    ):
        super().__init__()
        self.cnn = _im2markup_cnn(in_channels)
        self.lstm = nn.LSTM(
            512,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.num_layers = num_layers
        self.max_rows = max_rows
        shape = (max_rows, 2 * num_layers, hidden_size)
        self.init_h = nn.Parameter(torch.randn(shape) * 0.1)
        self.init_c = nn.Parameter(torch.randn(shape) * 0.1)

        natural = 2 * hidden_size
        self.proj = nn.Identity() if out_channels == natural else nn.Conv2d(natural, out_channels, 1)
        self.out_channels = out_channels

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (B, 1, H, W) -> features: (B, out_channels, H', W')"""
        x = self.cnn(images)  # (B, 512, H', W')
        B, C, H, W = x.shape
        assert H <= self.max_rows, f"{H} feature rows > max_rows={self.max_rows}"

        rows = x.permute(0, 2, 3, 1).reshape(B * H, W, C)  # each row is one sequence

        def init(p: torch.Tensor) -> torch.Tensor:
            # (H, layers*2, hid) -> (layers*2, B*H, hid)
            p = p[:H].unsqueeze(0).expand(B, -1, -1, -1).reshape(B * H, -1, p.shape[-1])
            return p.permute(1, 0, 2).contiguous()

        out, _ = self.lstm(rows, (init(self.init_h), init(self.init_c)))
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return self.proj(out)