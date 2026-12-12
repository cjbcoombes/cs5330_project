"""Attention visualization: pull real attention weights out of the model and
draw them over an input image.

The row LSTM encoder has no attention of its own, so what's visualized is the
decoder's cross-attention: for each output token, which part of the image it
looked at (the same picture as Figure 1 of Deng et al. 2017). It works on any
nn.MultiheadAttention in the model, so it's independent of the encoder.

    model = ...  # an HMERModel, trained, in eval mode
    w, grid = decoder_cross_attention(model, image, img_pad_mask, target_ids)
    m = token_attention_map(w, t=5, grid_hw=grid)
    render_grid_attention(image, m, stride=model.encoder.total_stride).save("tok5.png")

Feature cell (i, j) is drawn on the stride x stride block at pixels
[stride*i, stride*(i+1)) x [stride*j, stride*(j+1)), with stride =
model.encoder.total_stride (8 for the row LSTM encoder). That's the cell's
footprint, not its full receptive field.
"""

from __future__ import annotations

import torch
from PIL import Image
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
