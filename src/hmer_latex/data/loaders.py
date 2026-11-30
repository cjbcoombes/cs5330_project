"""DataLoader construction for the CROHME splits, in one place.

Training, per-epoch validation and final scoring all need loaders built the
same way -- same collate function, same sos/eos convention, same padding
multiple. Building them here rather than in each caller is what keeps the
train and eval paths from drifting apart: a loader whose `size_multiple`
disagrees with the encoder's stride fails with a shape error deep inside the
model, and one that shuffles silently misaligns predictions from labels.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from hmer_latex.config import ExperimentConfig
from hmer_latex.data.datasets import (
    HMEDataset,
    collate_batch,
    default_transform,
    train_transform,
)
from hmer_latex.data.vocab import EOS, PAD, SOS, SOS_R2L, Vocab


def make_loader(
    data_dir: str | Path,
    vocab: Vocab,
    config: ExperimentConfig,
    shuffle: bool = False,
    augment: bool = False,
    limit: int | None = None,
    bidirectional: bool = False,
) -> DataLoader:
    """One split -> a DataLoader of 5-tuples, or 8-tuples if `bidirectional`
    (see datasets.collate_batch).

    `limit` takes the first N samples, for the per-epoch ExpRate estimate:
    greedy-decoding the whole val split every epoch costs more than the
    epoch itself. The *first* N rather than a random N so the number is
    comparable across epochs and across runs.
    """
    dataset = HMEDataset(
        data_dir=data_dir,
        vocab=vocab,
        transform=train_transform() if augment else default_transform(),
    )
    if limit is not None and limit < len(dataset):
        dataset = Subset(dataset, range(limit))

    # functools.partial rather than a closure: DataLoader workers are spawned
    # on macOS, so collate_fn has to be picklable.
    collate = partial(
        collate_batch,
        pad_id=vocab.stoi[PAD],
        sos_id=vocab.stoi[SOS],
        eos_id=vocab.stoi[EOS],
        size_multiple=config.data.size_multiple,
        sos_r2l_id=vocab.stoi[SOS_R2L] if bidirectional else None,
    )
    # persistent_workers: without it, the whole worker pool is torn down and
    # respawned every epoch (DataLoader.__iter__ is called once per epoch),
    # which showed up as training getting slower epoch over epoch (CPU
    # pegged, GPU idle) on the real GPU node -- confirmed by the slowdown
    # disappearing at num_workers=0. Only valid when num_workers > 0.
    # pin_memory speeds up the host->device copy; only worth the pinned
    # host RAM when there's a CUDA device to copy to.
    return DataLoader(
        dataset,
        batch_size=config.data.batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        num_workers=config.data.num_workers,
        persistent_workers=config.data.num_workers > 0,
        pin_memory=torch.cuda.is_available(),
    )


def train_loader(config: ExperimentConfig, vocab: Vocab) -> DataLoader:
    return make_loader(
        config.data.train_dir,
        vocab,
        config,
        shuffle=True,
        augment=config.data.augment,
        bidirectional=config.train.bidirectional,
    )


def val_loader(
    config: ExperimentConfig, vocab: Vocab, limit: int | None = None
) -> DataLoader:
    return make_loader(config.data.val_dir, vocab, config, limit=limit)


def test_loader(config: ExperimentConfig, vocab: Vocab) -> DataLoader:
    return make_loader(config.data.test_dir, vocab, config)


def label_lengths(loader: DataLoader) -> list[tuple[int, str]]:
    """(token count, label) for every sample behind `loader`, longest first."""
    dataset = loader.dataset
    if isinstance(dataset, Subset):
        samples = [dataset.dataset.samples[i] for i in dataset.indices]
    else:
        samples = dataset.samples
    return sorted(((len(latex.split()), latex) for _, latex in samples), reverse=True)
