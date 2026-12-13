"""Full encoder-decoder HMER model, wiring together an encoder + TransformerDecoder.

The forward path is: image -> CNN encoder -> 2D positional encoding ->
flatten to a sequence of "memory" vectors -> transformer decoder -> logits
over the vocabulary.

Images in a batch have different sizes and are padded to a common one (see
data/datasets.py::collate_batch), so a mask marking the padded pixels is
carried through the encoder's downsampling and handed to cross-attention --
otherwise the decoder attends to blank padding, and a sample's output
depends on what else happens to be in its batch.

BTTR-style bidirectional (L2R+R2L) training lives in `forward_bidirectional`
(used by train.py when `train.bidirectional` is set) -- `forward` itself
stays single-direction. `generate` decodes via batched beam search
(`beam_width=1` reduces exactly to the old greedy loop) and can optionally
fuse an L2R and an R2L decode, picking whichever direction scores higher
per sample (README Roadmap, items 13-14).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from hmer_latex.models.decoder import TransformerDecoder, PositionalEncoding2D
from hmer_latex.models.encoder import DenseNetEncoder, RowLSTMEncoder, SimpleCNNEncoder


class HMERModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        encoder: str = "densenet",
        d_model: int = 128,
        nhead: int = 4,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.2,
        max_seq_len: int = 256,
        growth_rate: int = 16,
        encoder_layers: int = 8,
    ):
        super().__init__()

        if encoder == "simple":
            self.encoder: nn.Module = SimpleCNNEncoder(out_channels=d_model)
        elif encoder == "densenet":
            self.encoder = DenseNetEncoder(
                growth_rate=growth_rate,
                num_layers=encoder_layers,
                out_channels=d_model,
            )
        elif encoder == "row_lstm":
            self.encoder = RowLSTMEncoder(out_channels=d_model)
        else:
            raise ValueError(
                f"unknown encoder {encoder!r}; expected 'simple', 'densenet' or 'row_lstm'"
            )

        self.posenc2d = PositionalEncoding2D(d_model=d_model)
        self.decoder = TransformerDecoder(
            vocab_size=vocab_size,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
        self.max_seq_len = max_seq_len

    def memory_pad_mask(self, img_pad_mask: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """(B, H, W) pixel mask -> (B, H'*W') feature mask, True = padding.

        Max-pools the *valid* mask, so a feature cell counts as real if any
        pixel under it is real. Exact rather than approximate because collate
        rounds the batch up to a multiple of the encoder's stride.
        """
        stride = self.encoder.total_stride
        valid = (~img_pad_mask).unsqueeze(1).to(features.dtype)
        valid = F.max_pool2d(valid, stride, stride, ceil_mode=True).squeeze(1)
        if valid.shape[-2:] != features.shape[-2:]:
            raise RuntimeError(
                f"mask grid {tuple(valid.shape[-2:])} != feature grid "
                f"{tuple(features.shape[-2:])}; encoder.total_stride ({stride}) "
                f"disagrees with the encoder's actual pooling, or the batch was "
                f"not padded to a multiple of it"
            )
        # Flattened in the same order as the features below, so memory
        # position i and mask position i refer to the same cell.
        return valid.flatten(1) == 0

    def encode(
        self, images: torch.Tensor, img_pad_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """images -> (memory, memory_pad_mask) for the decoder's cross-attention.

        Factored out of forward()/generate_beam() since both need exactly
        this, and the image memory does not change as a generated sequence
        grows -- re-running the CNN every decode step would be pure waste.
        """
        features = self.encoder(images)  # (B, C, H', W')
        mem_pad_mask = (
            None if img_pad_mask is None else self.memory_pad_mask(img_pad_mask, features)
        )
        memory = self.posenc2d(features).flatten(2).permute(0, 2, 1)  # (B, H'*W', C)
        return memory, mem_pad_mask

    def forward(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        target_ids: torch.Tensor,
        target_ids_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        images: (B, 1, H, W)
        img_pad_mask: (B, H, W) bool, True on padded pixels (None if unpadded)
        target_ids: (B, T)
        target_ids_mask: (B, T) bool, True on padded target positions
        -> logits: (B, T, vocab_size)
        """
        memory, mem_pad_mask = self.encode(images, img_pad_mask)
        return self.decoder(memory, target_ids, target_ids_mask, mem_pad_mask)

    def forward_bidirectional(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        target_ids: torch.Tensor,
        target_ids_mask: torch.Tensor,
        target_ids_r2l: torch.Tensor,
        target_ids_mask_r2l: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """BTTR-style bidirectional training step: one image encode, two
        teacher-forced decoder passes through the *same* decoder weights --
        one on the normal (L2R) target sequence, one on the reversed (R2L)
        one. -> (logits_l2r, logits_r2l), each (B, T, vocab_size).
        """
        memory, mem_pad_mask = self.encode(images, img_pad_mask)
        logits_l2r = self.decoder(memory, target_ids, target_ids_mask, mem_pad_mask)
        logits_r2l = self.decoder(
            memory, target_ids_r2l, target_ids_mask_r2l, mem_pad_mask
        )
        return logits_l2r, logits_r2l

    def generate_beam(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        sos_id: int,
        eos_id: int,
        beam_width: int = 1,
    ) -> torch.Tensor:
        """Batched beam search decode (no teacher forcing), one direction.

        beam_width=1 reduces to argmax-greedy decoding: with a single beam
        there is never a competing candidate, so "the top-1 extension of
        the top-1 beam" is just the argmax next token at every step, same
        as the old hand-rolled greedy loop -- up to and including each
        row's first eos_id. (Past that point the two differ cosmetically:
        the old loop kept feeding a finished row's own argmax continuation,
        this one forces further eos_id; downstream code (_tokens_up_to_eos)
        truncates there anyway, so the difference is never observed.)

        -> (B, T) ids, column 0 is sos_id. A finished beam is kept alive by
        forcing its only legal continuation to be another eos_id (at zero
        additional log-prob), so the tail past a row's first eos_id is a
        run of eos_id -- the same shape _tokens_up_to_eos already expects.
        """
        seqs, scores = self._beam_search(images, img_pad_mask, sos_id, eos_id, beam_width)
        best_seqs, _ = _best_beam(seqs, scores)
        return best_seqs

    def beam_candidates(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        sos_id: int,
        eos_id: int,
        beam_width: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """All K final beams, not just the winner -- for an n-best panel.

        -> (seqs (B, K, T), scores (B, K)), each row's K candidates sorted
        by score descending (so column 0 is what generate_beam would have
        returned).
        """
        seqs, scores = self._beam_search(images, img_pad_mask, sos_id, eos_id, beam_width)
        scores, order = scores.sort(dim=1, descending=True)
        T = seqs.shape[-1]
        seqs = torch.gather(seqs, 1, order.unsqueeze(-1).expand(-1, -1, T))
        return seqs, scores

    def _beam_search(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        sos_id: int,
        eos_id: int,
        beam_width: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched beam search, returning every final beam (not just the
        winner) -- `seqs` (B, K, T) and `scores` (B, K). generate_beam() and
        beam_candidates() both call this and then pick/sort; generate()'s
        bidirectional fusion also needs the winning score per direction, via
        _best_beam below.
        """
        B = images.shape[0]
        V = self.decoder.vocab_size
        device = images.device
        K = beam_width

        memory, mem_pad_mask = self.encode(images, img_pad_mask)
        # Repeat each image's memory K times so beam k of image b lives at
        # flat index b*K + k; the decoder then just sees an ordinary
        # (B*K, ...) batch.
        memory = memory.repeat_interleave(K, dim=0)
        if mem_pad_mask is not None:
            mem_pad_mask = mem_pad_mask.repeat_interleave(K, dim=0)

        seqs = torch.full((B, K, 1), sos_id, dtype=torch.long, device=device)
        # Beam 0 starts at score 0, the rest at -inf, so the first step
        # doesn't pick K identical copies of the single best first token.
        scores = torch.full((B, K), float("-inf"), device=device)
        scores[:, 0] = 0.0
        finished = torch.zeros((B, K), dtype=torch.bool, device=device)

        for i in range(self.max_seq_len):
            T = seqs.shape[-1]
            flat_seqs = seqs.reshape(B * K, T)
            flat_mask = torch.zeros((B * K, T), dtype=torch.bool, device=device)

            logits = self.decoder(memory, flat_seqs, flat_mask, mem_pad_mask)
            assert logits.shape == (B * K, T, V)
            logprobs = torch.log_softmax(logits[:, -1, :], dim=-1).reshape(B, K, V)

            # A finished beam's only allowed continuation is eos_id at zero
            # cost, so it stays alive without branching or losing score.
            if finished.any():
                stay = torch.full((V,), float("-inf"), device=device)
                stay[eos_id] = 0.0
                logprobs = torch.where(finished.unsqueeze(-1), stay, logprobs)

            candidates = (scores.unsqueeze(-1) + logprobs).reshape(B, K * V)
            scores, flat_idx = candidates.topk(K, dim=1)
            src_beam, token = flat_idx // V, flat_idx % V

            seqs = torch.gather(
                seqs, 1, src_beam.unsqueeze(-1).expand(B, K, T)
            )
            seqs = torch.cat([seqs, token.unsqueeze(-1)], dim=-1)
            finished = torch.gather(finished, 1, src_beam) | (token == eos_id)

            if finished.all():
                break

        return seqs, scores

    def generate_greedy(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        sos_id: int,
        eos_id: int,
    ) -> torch.Tensor:
        """Greedy decode -- kept as a thin alias for existing call sites.
        Identical to generate_beam(..., beam_width=1); see its docstring."""
        return self.generate_beam(images, img_pad_mask, sos_id, eos_id, beam_width=1)

    def generate(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        sos_id: int,
        eos_id: int,
        *,
        beam_width: int = 1,
        bidirectional: bool = False,
        sos_r2l_id: int | None = None,
    ) -> torch.Tensor:
        """Decode at inference time (no teacher forcing).

        beam_width=1 (default) is greedy, matching the original MVP
        behavior exactly. bidirectional=True additionally decodes R2L (from
        sos_r2l_id) and, per sample, keeps whichever direction's hypothesis
        has the higher length-normalized log-likelihood -- BTTR's L2R/R2L
        fusion.

        Signature and return value are unchanged by the existence of
        `generate_bidirectional` below -- `eval.evaluate` calls this on the
        hot path for whole-split scoring, so the bidirectional branch here
        is now just a thin delegate to it (`detail["seq"]` is exactly what
        this used to compute inline).
        """
        with torch.no_grad():
            if not bidirectional:
                return self.generate_beam(images, img_pad_mask, sos_id, eos_id, beam_width)

            if sos_r2l_id is None:
                raise ValueError("bidirectional=True requires sos_r2l_id")

            detail = self.generate_bidirectional(
                images, img_pad_mask, sos_id, eos_id, sos_r2l_id, beam_width=beam_width
            )
            return detail["seq"]

    def generate_bidirectional(
        self,
        images: torch.Tensor,
        img_pad_mask: torch.Tensor | None,
        sos_id: int,
        eos_id: int,
        sos_r2l_id: int,
        *,
        beam_width: int = 1,
    ) -> dict:
        """Decode both L2R and R2L and fuse them -- the full detail behind
        `generate(..., bidirectional=True)`'s fusion decision, exposed so a
        caller (the viz tool's fusion card, via `inspect.py`) can see the
        *losing* hypothesis too, not just the winner `generate` returns.

        -> a dict:
            "seq": (B, T) the fused winning sequence -- bit-identical to
                what `generate(..., bidirectional=True, beam_width=
                beam_width)` returns for the same inputs.
            "l2r_seq": (B, T) the L2R beam's own winning sequence (not
                padded to "seq"'s T -- whatever `_beam_search` produced for
                that direction).
            "l2r_score": (B,) its raw cumulative log-likelihood.
            "l2r_len": (B,) `_length_to_eos` for `l2r_seq`.
            "r2l_seq_reversed": (B, T) the R2L beam's winning sequence,
                reversed back to normal (L2R) reading order via
                `_reverse_hypothesis` -- column 0 is sos_id, directly
                comparable to `l2r_seq`.
            "r2l_score": (B,) its raw cumulative log-likelihood (reversing
                doesn't change the score -- it's the same beam, re-ordered).
            "r2l_len": (B,) `_length_to_eos` for `r2l_seq_reversed`.
            "use_r2l": (B,) bool, True wherever the R2L hypothesis won the
                length-normalized comparison.
        """
        with torch.no_grad():
            l2r_seqs, l2r_scores = _best_beam(
                *self._beam_search(images, img_pad_mask, sos_id, eos_id, beam_width)
            )
            r2l_seqs, r2l_scores = _best_beam(
                *self._beam_search(images, img_pad_mask, sos_r2l_id, eos_id, beam_width)
            )
            r2l_seqs_reversed = _reverse_hypothesis(r2l_seqs, sos_id, eos_id)

            l2r_len = _length_to_eos(l2r_seqs, eos_id)
            r2l_len = _length_to_eos(r2l_seqs_reversed, eos_id)
            # Length-normalized, so a short confident hypothesis in one
            # direction isn't unfairly penalized against a long one in the
            # other -- raw cumulative log-probs aren't comparable across
            # sequences of different length.
            use_r2l = (r2l_scores / r2l_len) > (l2r_scores / l2r_len)

            T = max(l2r_seqs.shape[1], r2l_seqs_reversed.shape[1])
            l2r_padded = _pad_with_eos(l2r_seqs, eos_id, T)
            r2l_padded = _pad_with_eos(r2l_seqs_reversed, eos_id, T)
            seq = torch.where(use_r2l.unsqueeze(-1), r2l_padded, l2r_padded)

            return {
                "seq": seq,
                "l2r_seq": l2r_seqs,
                "l2r_score": l2r_scores,
                "l2r_len": l2r_len,
                "r2l_seq_reversed": r2l_seqs_reversed,
                "r2l_score": r2l_scores,
                "r2l_len": r2l_len,
                "use_r2l": use_r2l,
            }


def _best_beam(seqs: torch.Tensor, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Collapse _beam_search's full (B, K, T) seqs / (B, K) scores to each
    row's single winning beam -- (B, T), (B,). Shared by generate_beam() and
    generate()'s bidirectional fusion, both of which only ever want the top
    beam per direction.
    """
    best = scores.argmax(dim=1)
    best_seqs = torch.gather(
        seqs, 1, best.view(-1, 1, 1).expand(-1, 1, seqs.shape[-1])
    ).squeeze(1)
    best_scores = torch.gather(scores, 1, best.view(-1, 1)).squeeze(1)
    return best_seqs, best_scores


def _length_to_eos(seqs: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Number of decode steps up to and including each row's first eos_id
    (column 0 is sos, not counted as a step) -- the length to normalize a
    beam's cumulative log-likelihood by before comparing across hypotheses
    of different length (e.g. an L2R vs an R2L decode).
    """
    B, T = seqs.shape
    is_eos = seqs[:, 1:] == eos_id
    has_eos = is_eos.any(dim=1)
    first_eos_step = torch.where(
        has_eos,
        is_eos.float().argmax(dim=1) + 1,
        torch.full((B,), T - 1, device=seqs.device, dtype=torch.long),
    )
    return first_eos_step.clamp(min=1).float()


def _reverse_hypothesis(seqs: torch.Tensor, sos_id: int, eos_id: int) -> torch.Tensor:
    """An R2L beam's output (column 0 = sos_r2l_id, then the real tokens in
    reverse order, then a run of eos_id) -> normal reading order (column 0
    = sos_id), so it's directly comparable to -- and fuseable with -- an
    L2R hypothesis.
    """
    B, T = seqs.shape
    out = torch.full_like(seqs, eos_id)
    out[:, 0] = sos_id
    for b in range(B):
        row = seqs[b]
        eos_matches = (row == eos_id).nonzero(as_tuple=True)[0]
        eos_pos = eos_matches[0].item() if len(eos_matches) else T
        real = row[1:eos_pos].flip(0)
        out[b, 1 : 1 + real.numel()] = real
    return out


def _pad_with_eos(seqs: torch.Tensor, eos_id: int, length: int) -> torch.Tensor:
    """Right-pad (B, T) with eos_id out to (B, length) -- T <= length."""
    if seqs.shape[1] >= length:
        return seqs
    pad = torch.full(
        (seqs.shape[0], length - seqs.shape[1]), eos_id, dtype=seqs.dtype, device=seqs.device
    )
    return torch.cat([seqs, pad], dim=1)
