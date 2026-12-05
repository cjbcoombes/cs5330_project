"""PyTorch Dataset classes for CROHME / HME100K (+ synthetic augmented) data.

Expects data/processed/<split>/ to contain rendered images plus a
labels.tsv (filename<TAB>latex) produced by render_inkml.render_dataset
(for CROHME) or an equivalent prep step for HME100K.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from hmer_latex.data.stroke_cache import StrokeCache
from hmer_latex.data.variations import VariationConfig, render_variant
from hmer_latex.data.vocab import Vocab


def _invert(x: torch.Tensor) -> torch.Tensor:
    """Flip polarity: black-ink-on-white PNG -> ink=1, background=0.

    A module-level function rather than a lambda so that the transforms are
    picklable, which is what `num_workers > 0` requires: DataLoader workers
    are spawned, not forked, on macOS.
    """
    return 1.0 - x


def default_transform():
    """PIL grayscale image -> float tensor (1, H, W) with ink=1, background=0.

    The renderer writes black ink on white so the PNGs stay human-readable,
    but the model wants the opposite polarity: the encoder's convs use
    `padding=1`, i.e. *zero* padding, so background-as-zero means the
    implicit border matches real background instead of reading as ink.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),  # (1, H, W) float32 in [0, 1]
            transforms.Lambda(_invert),
        ]
    )


def train_transform(degrees: float = 2.0, scale: tuple[float, float] = (0.9, 1.1)):
    """default_transform plus light affine jitter, for training only.

    Deliberately small: the render leaves only a few pixels of margin
    around the ink, so a large rotation or zoom pushes strokes off
    the canvas. `fill=255` is white because the affine runs on the PIL image,
    before the polarity inversion.
    """
    return transforms.Compose(
        [
            transforms.RandomAffine(degrees=degrees, scale=scale, fill=255),
            transforms.ToTensor(),
            transforms.Lambda(_invert),
        ]
    )


class HMEDataset(Dataset):
    """A directory of (image, LaTeX label) pairs."""

    def __init__(
        self, data_dir: Path, vocab: Vocab, transform=None, labels_file: str = "labels.tsv"
    ):
        self.data_dir = Path(data_dir)
        self.vocab = vocab
        self.transform = transform
        # Lets a split dir hold several label files over the same images
        # (e.g. hme100k_test/{labels,labels_easy,labels_medium,labels_hard}.tsv)
        # without duplicating PNGs per subset.
        self.samples: list[tuple[str, str]] = self._load_labels(self.data_dir / labels_file)

    @staticmethod
    def _load_labels(labels_path: Path) -> list[tuple[str, str]]:
        with open(labels_path, newline="") as f:
            return [(row[0], row[1]) for row in csv.reader(f, delimiter="\t") if row]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        filename, latex = self.samples[idx]
        image = Image.open(self.data_dir / filename).convert("L")
        if self.transform is not None:
            image = self.transform(image)
        token_ids = self.vocab.encode(latex)
        return image, token_ids


class StrokeVariationDataset(Dataset):
    """CROHME ink, re-rendered on the fly with synthetic "photographic"
    variation (see data/variations.py), for the pretrain stage of the
    CROHME -> HME100K transfer experiment (plan doc, Stage 3).

    Same `__getitem__` contract as `HMEDataset` (-> (image_tensor,
    token_ids)), so `collate_batch` and `loaders.make_loader` need no
    further changes once a dataset of this type is constructed.

    Two requirements that aren't obvious from the contract alone:

    - `.samples` exposes `(id, latex)` pairs, parallel to `HMEDataset`,
      because `loaders.label_lengths` and `train.check_label_lengths` read
      `dataset.samples` at startup.
    - Seeding is derived from `(epoch, idx)` via `set_epoch`, not from
      worker-local state, so that `persistent_workers=True` (loaders.py)
      still gives every epoch a genuinely different draw: the worker pool
      is never torn down between epochs, so anything seeded once at worker
      start would repeat the same variation forever.
    """

    def __init__(
        self,
        cache: StrokeCache,
        vocab: Vocab,
        variation: VariationConfig,
        transform=None,
        seed: int = 0,
    ):
        self.cache = cache
        self.vocab = vocab
        self.variation = variation
        self.transform = transform
        self.seed = seed
        self.epoch = 0
        self.samples: list[tuple[str, str]] = cache.samples

    def set_epoch(self, epoch: int) -> None:
        """Call once per epoch (e.g. from the train loop) so every epoch's
        draw of variation parameters differs, reproducibly."""
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.cache)

    def __getitem__(self, idx: int):
        strokes, latex = self.cache[idx]
        # Deterministic in (seed, epoch, idx) -- NOT in worker-local state,
        # so persistent_workers (which keeps a worker process, and whatever
        # it has mutated, alive across epochs) can't make this dataset
        # synchronize to one fixed draw per sample.
        rng = np.random.default_rng((self.seed, self.epoch, idx))
        image = render_variant(strokes, self.variation, rng)
        if self.transform is not None:
            image = self.transform(image)
        token_ids = self.vocab.encode(latex)
        return image, token_ids


def _fill_targets(
    token_lists: list[list[int]], sos_id: int, eos_id: int, pad_id: int, max_len: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """token_lists -> (tgt_in, tgt_out), both (B, max_len), pad-filled.

    tgt_in = [sos] + ids + pad..., tgt_out = ids + [eos] + pad.... Shared by
    collate_batch's L2R and (optional) R2L passes so the convention can't
    drift between the two directions.
    """
    tgt_in = torch.full((len(token_lists), max_len), pad_id, dtype=torch.long)
    tgt_out = torch.full((len(token_lists), max_len), pad_id, dtype=torch.long)
    for i, ids in enumerate(token_lists):
        tgt_in[i, 0] = sos_id
        if ids:
            seq = torch.tensor(ids, dtype=torch.long)
            tgt_in[i, 1 : len(ids) + 1] = seq
            tgt_out[i, : len(ids)] = seq
        tgt_out[i, len(ids)] = eos_id
    return tgt_in, tgt_out


def collate_batch(
    batch,
    pad_id: int,
    sos_id: int,
    eos_id: int,
    size_multiple: int = 32,
    sos_r2l_id: int | None = None,
):
    """Stack a list of (image, token_ids) samples into padded batch tensors.

    Returns (images, img_pad_mask, tgt_in, tgt_out, tgt_pad_mask):

        images        (B, 1, H, W)  float32
        img_pad_mask  (B, H, W)     bool    True where the image is padding
        tgt_in        (B, T)        int64   [sos] + ids, pad-filled
        tgt_out       (B, T)        int64   ids + [eos], pad-filled
        tgt_pad_mask  (B, T)        bool    True where tgt_in is padding

    If `sos_r2l_id` is given, three more tensors are appended --
    `tgt_in_r2l, tgt_out_r2l, tgt_pad_mask_r2l` -- built the same way but
    from each sample's token ids *reversed*, with `sos_r2l_id` in place of
    `sos_id` (BTTR-style bidirectional training target). `eos_id` is shared
    by both directions, since it's just a "stop" signal. Left `None` (the
    default), behavior and return shape are unchanged, so existing
    single-direction callers don't need to change.

    `tgt_in` and `tgt_out` are the same ids offset by one position -- that
    offset *is* teacher forcing. Position t of tgt_in is the input the
    decoder conditions on to predict position t of tgt_out.

    The sos/eos convention lives here rather than in Vocab.encode (which
    adds neither) or in the training loop, so that one function owns it.
    `model.generate` has to agree with it; nothing enforces that statically.

    Each rendered image has its own size, so images are padded on the right
    and bottom up to the batch maximum, rounded up to a multiple of
    `size_multiple`. Both `H, W` and `T` are per-batch, not global.

    Padding with zero is not arbitrary: `default_transform` inverts polarity,
    so background really is 0, and the encoder's convs pad with zeros too --
    a padded region is therefore indistinguishable from blank page rather
    than reading as ink. Rounding up to `size_multiple` (>= the encoder's
    total stride) is what lets HMERModel.memory_pad_mask downsample
    `img_pad_mask` onto the feature grid exactly, with no partial windows.

    `tgt_pad_mask` is passed straight through to the model as
    `target_ids_mask` and ends up as the decoder's `tgt_key_padding_mask`
    (True = ignore, which is why the mask is `tgt_in == pad_id` rather than
    its negation). It is what keeps padded positions out of *attention*;
    CrossEntropyLoss(ignore_index=pad_id) separately keeps them out of the
    loss. Both are needed -- without the mask, padded positions still take
    part in attention normalization, so a sample's activations depend
    slightly on what else happens to be in its batch.
    """
    images, token_lists = zip(*batch)

    def round_up(n: int) -> int:
        return -(-n // size_multiple) * size_multiple

    H = round_up(max(image.shape[-2] for image in images))
    W = round_up(max(image.shape[-1] for image in images))

    image_batch = images[0].new_zeros((len(images), 1, H, W))
    img_pad_mask = torch.ones((len(images), H, W), dtype=torch.bool)
    for i, image in enumerate(images):
        h, w = image.shape[-2:]
        image_batch[i, :, :h, :w] = image
        img_pad_mask[i, :h, :w] = False

    max_len = max(len(ids) for ids in token_lists) + 1
    tgt_in, tgt_out = _fill_targets(token_lists, sos_id, eos_id, pad_id, max_len)
    tgt_pad_mask = tgt_in == pad_id

    if sos_r2l_id is None:
        return image_batch, img_pad_mask, tgt_in, tgt_out, tgt_pad_mask

    reversed_lists = [list(reversed(ids)) for ids in token_lists]
    tgt_in_r2l, tgt_out_r2l = _fill_targets(
        reversed_lists, sos_r2l_id, eos_id, pad_id, max_len
    )
    tgt_pad_mask_r2l = tgt_in_r2l == pad_id

    return (
        image_batch,
        img_pad_mask,
        tgt_in,
        tgt_out,
        tgt_pad_mask,
        tgt_in_r2l,
        tgt_out_r2l,
        tgt_pad_mask_r2l,
    )
