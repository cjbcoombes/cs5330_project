"""Attention visualization: pull real attention weights out of the model and
draw them over an input image.

Works on any nn.MultiheadAttention in the model, so the same recorder covers
RowTransformerEncoder's row self-attention now and the decoder's
cross-attention once it exists.

    enc = RowTransformerEncoder().eval()
    attn, (H, W) = encoder_row_attention(enc, image)      # image: (1, 1, h, w)
    render_row_attention(image, attn, row=3, col=20).save("row3_col20.png")
    top_attended(attn, row=3, col=20, k=5)

Feature cell (i, j) is drawn on the stride x stride block at pixels
[stride*i, stride*(i+1)) x [stride*j, stride*(j+1)), with stride = 8 for the row
encoders and 16 for DenseNetEncoder (model.encoder.total_stride). That's the
cell's footprint, not its full receptive field.
"""

from __future__ import annotations

import torch
from PIL import Image, ImageDraw
from torch import nn


class AttentionRecorder:
    """Context manager that records per-head attention weights.

    Weights land in self.weights[module_name] as a list with one tensor per
    forward call, shaped (batch, heads, queries, keys). The recorder forces
    need_weights=True on every nn.MultiheadAttention and turns off PyTorch's
    fused fast path (which never returns weights) while it's active.
    """

    def __init__(self, model: nn.Module):
        self.mhas = {n: m for n, m in model.named_modules() if isinstance(m, nn.MultiheadAttention)}
        self.weights: dict[str, list[torch.Tensor]] = {}

    def __enter__(self) -> "AttentionRecorder":
        self._fastpath = torch.backends.mha.get_fastpath_enabled()
        torch.backends.mha.set_fastpath_enabled(False)
        for name, mha in self.mhas.items():
            self._patch(name, mha)
        return self

    def _patch(self, name: str, mha: nn.MultiheadAttention) -> None:
        orig = mha.forward

        def forward(*args, **kwargs):
            kwargs["need_weights"] = True
            kwargs["average_attn_weights"] = False
            out, w = orig(*args, **kwargs)
            self.weights.setdefault(name, []).append(w.detach().cpu())
            return out, w

        mha.forward = forward

    def __exit__(self, *exc) -> None:
        for mha in self.mhas.values():
            del mha.forward  # drops the instance override, class method comes back
        torch.backends.mha.set_fastpath_enabled(self._fastpath)


@torch.no_grad()
def encoder_row_attention(encoder: nn.Module, image: torch.Tensor, layer: int = -1):
    """Run the encoder on one image and return its row self-attention.

    Returns (attn, (H', W')) where attn is (H', heads, W', W'): for each feature
    row, each head's weights from every query column to every key column.
    """
    encoder.eval()
    with AttentionRecorder(encoder) as rec:
        feats = encoder(image)
    w = list(rec.weights.values())[layer][0]  # (B*H', heads, W', W') with B = 1
    return w, tuple(feats.shape[-2:])


@torch.no_grad()
def decoder_cross_attention(model: nn.Module, images, img_pad_mask, target_ids, layer: int = -1):
    """Teacher-forced decoder cross-attention of an HMERModel, any encoder.

    images: (1, 1, H, W); target_ids: (1, T). Returns (weights, (H', W')) with
    weights shaped (1, heads, T, H'*W'), ready for token_attention_map.
    """
    model.eval()
    targets_mask = torch.zeros_like(target_ids, dtype=torch.bool)
    with AttentionRecorder(model.decoder) as rec:
        model(images, img_pad_mask, target_ids, targets_mask)
    cross = [w[0] for k, w in rec.weights.items() if k.endswith("multihead_attn")]
    return cross[layer], tuple(model.encoder(images).shape[-2:])


def top_attended(attn: torch.Tensor, row: int, col: int, head: int | None = None, k: int = 5):
    """The k key columns the query at (row, col) attends to most: [(col, weight), ...]."""
    a = attn[row].mean(0) if head is None else attn[row, head]
    vals, idx = a[col].topk(min(k, a.shape[-1]))
    return [(int(i), round(float(v), 3)) for i, v in zip(idx, vals)]


def token_attention_map(weights: torch.Tensor, t: int, grid_hw: tuple[int, int], head: int | None = None):
    """Decoder cross-attention for output token t as an (H', W') map.

    weights: recorded cross-attention, (B, heads, T, H'*W'), taking batch item 0.
    """
    a = weights[0].mean(0) if head is None else weights[0, head]
    return a[t].reshape(grid_hw)


def _to_pil(image: torch.Tensor) -> Image.Image:
    t = image.detach().float().cpu()
    while t.dim() > 2:
        t = t[0]
    lo, hi = t.min(), t.max()
    t = (t - lo) / (hi - lo).clamp(min=0.000001)
    return Image.fromarray((t * 255).byte().numpy(), "L").convert("RGBA")


def render_row_attention(
    image: torch.Tensor,
    attn: torch.Tensor,
    row: int,
    col: int,
    head: int | None = None,
    stride: int = 8,
    offset: int = 0,
    scale: int = 4,
) -> Image.Image:
    """Red = how much the query block (blue box) reads from each block in its row.

    The yellow outline is the whole row, i.e. everything this query is allowed
    to see. head=None averages over heads.
    """
    base = _to_pil(image)
    a = attn[row].mean(0) if head is None else attn[row, head]
    a = a[col]
    a = a / a.max().clamp(min=0.000001)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    y0 = stride * (row + offset)
    for j, v in enumerate(a.tolist()):
        x0 = stride * (j + offset)
        draw.rectangle([x0, y0, x0 + stride - 1, y0 + stride - 1], fill=(255, 0, 0, int(200 * v)))

    out = Image.alpha_composite(base, overlay)
    out = out.resize((base.width * scale, base.height * scale), Image.NEAREST)
    d = ImageDraw.Draw(out)
    d.rectangle([0, y0 * scale, out.width - 1, (y0 + stride) * scale - 1], outline=(255, 200, 0, 255), width=1)
    qx = stride * (col + offset) * scale
    d.rectangle([qx, y0 * scale, qx + stride * scale - 1, (y0 + stride) * scale - 1], outline=(0, 90, 255, 255), width=2)
    return out.convert("RGB")


def render_grid_attention(
    image: torch.Tensor,
    weights: torch.Tensor,
    stride: int = 8,
    offset: int = 0,
    scale: int = 4,
) -> Image.Image:
    """Heatmap of an (H', W') attention map over the image (e.g. from token_attention_map)."""
    base = _to_pil(image)
    w = weights.detach().cpu().float()
    w = w / w.max().clamp(min=0.000001)
    h, wd = w.shape
    alpha = Image.fromarray((w * 200).byte().numpy(), "L").resize((wd * stride, h * stride), Image.BILINEAR)
    red = Image.new("RGBA", alpha.size, (255, 0, 0, 255))
    red.putalpha(alpha)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    overlay.paste(red, (offset * stride, offset * stride))
    out = Image.alpha_composite(base, overlay)
    return out.resize((base.width * scale, base.height * scale), Image.NEAREST).convert("RGB")