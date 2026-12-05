"""Experiment configuration.

Plain dataclasses with defaults, plus `--preset` / `--set` overrides so a run
can be described entirely by its command line:

    uv run python -m hmer_latex.train --preset densenet_small
    uv run python -m hmer_latex.train --preset simple_mvp \
        --set data.train_dir=data/processed/crohme_tiny data.augment=false

The preset is applied first, then `--set` on top. Both use dotted
`section.field` keys matching the dataclasses below.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict, dataclass, field


@dataclass
class DataConfig:
    train_dir: str = "data/processed/crohme_train"
    val_dir: str = "data/processed/crohme_val"
    test_dir: str = "data/processed/crohme_test"
    tiny_dir: str = "data/processed/crohme_tiny"  # 64-sample overfit slice
    vocab_path: str = "data/processed/vocab.json"

    # collate_batch pads each batch up to a multiple of this. 32 satisfies
    # both encoders (SimpleCNN downsamples by 32, DenseNet by 16), which is
    # what makes the feature-mask arithmetic in HMERModel exact.
    size_multiple: int = 32

    augment: bool = True
    batch_size: int = 16
    num_workers: int = 0

    # -- CROHME -> HME100K transfer experiment (see the plan doc) --
    train_source: str = "images"  # "images" (HMEDataset) | "strokes" (StrokeVariationDataset)
    variation_level: str = "none"  # "none" | "small" | "large"; see data/variations.py
    stroke_cache: str = "data/processed/crohme_strokes_train.npz"
    train_limit: int = 0  # 0 = use all; else a seeded random subsample (train_limit_seed)
    train_limit_seed: int = 1234  # fixed, independent of train.seed, so every arm sees the same subsample
    labels_file: str = "labels.tsv"  # which labels.tsv variant a split dir serves (e.g. labels_hard.tsv)
    photo_mode: str = "stretch"  # "stretch" | "sauvola"; see data/preprocess_photo.py


@dataclass
class ModelConfig:
    encoder: str = "densenet"  # "densenet" | "simple"
    d_model: int = 128
    nhead: int = 4
    num_decoder_layers: int = 3
    dim_feedforward: int = 512
    dropout: float = 0.2

    # DenseNet encoder only.
    growth_rate: int = 16
    encoder_layers: int = 8  # per dense block, of which there are 3

    # Caps the causal mask and the decoder's positional encoding. The longest
    # real training label is 204 tokens, so this has to clear that.
    max_seq_len: int = 256


@dataclass
class TrainConfig:
    epochs: int = 80
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    device: str = "auto"  # "auto" picks cuda > mps > cpu
    seed: int = 0
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "runs"
    run_name: str = "densenet_small"

    # Greedy decoding the whole val split every epoch is slow; score the
    # first this-many samples each epoch and the full split once at the end.
    # The *first* N rather than a random N so the per-epoch number is
    # comparable across epochs and across runs.
    val_exprate_samples: int = 512

    # BTTR-style bidirectional (L2R+R2L) training. Off by default -- opt in
    # with --set train.bidirectional=true. Per-epoch ExpRate always decodes
    # greedy/L2R regardless (cheap, comparable across epochs); beam_width
    # and bidirectional fusion only apply to the final val/test scoring
    # pass in train.py::score_best_checkpoint.
    bidirectional: bool = False
    beam_width: int = 1  # 1 == greedy

    # Finetune-init: load only blob["model"] from this checkpoint, with a
    # fresh optimizer/scheduler/start_epoch (unlike --resume, which restores
    # all of those too -- see the plan doc's "Two sharp constraints"). Empty
    # means ordinary from-scratch training.
    init_from: str = ""


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    @classmethod
    def from_cli(cls, argv: list[str] | None = None) -> tuple["ExperimentConfig", str | None]:
        """-> (config, resume_checkpoint_path).

        `resume` is returned alongside rather than folded into the config: it
        names an action (continue this run), not a hyperparameter, so it
        shouldn't be part of the run's hparam-logged description.
        """
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--preset", default="densenet_small", choices=sorted(PRESETS))
        parser.add_argument(
            "--set",
            nargs="*",
            default=[],
            metavar="section.field=value",
            help="override any config field, e.g. --set train.lr=1e-4 data.batch_size=8",
        )
        parser.add_argument(
            "--resume",
            default=None,
            metavar="CKPT",
            help="resume training from a checkpoint written by train.save_checkpoint "
            "(e.g. checkpoints/<run_name>/last.pt)",
        )
        parser.add_argument(
            "--append-job-id",
            action="store_true",
            help="append $SLURM_JOB_ID to train.run_name, so concurrent/requeued "
            "jobs on the same preset don't share a checkpoint/log directory",
        )
        args = parser.parse_args(argv)

        config = cls()
        for key, value in PRESETS[args.preset].items():
            config.override(key, value)
        for pair in args.set:
            key, sep, value = pair.partition("=")
            if not sep:
                parser.error(f"--set expects section.field=value, got {pair!r}")
            config.override(key, value)

        if args.append_job_id:
            job_id = os.environ.get("SLURM_JOB_ID")
            if not job_id:
                parser.error("--append-job-id was set but $SLURM_JOB_ID is not in the environment")
            config.train.run_name = f"{config.train.run_name}_{job_id}"

        return config, args.resume

    def override(self, dotted_key: str, value) -> None:
        """Set one field by "section.field" name, casting to the field's type."""
        section_name, _, field_name = dotted_key.partition(".")
        section = getattr(self, section_name, None)
        if section is None or not hasattr(section, field_name):
            raise KeyError(f"no config field {dotted_key!r}")
        setattr(section, field_name, _cast(value, getattr(section, field_name)))

    def flat(self) -> dict:
        """Flattened "section.field" -> value, for TensorBoard add_hparams."""
        return {
            f"{section}.{name}": v
            for section, fields in asdict(self).items()
            for name, v in fields.items()
        }


def _cast(value, current):
    """Cast a command-line string to the type of the value it replaces."""
    if not isinstance(value, str):
        return value
    if isinstance(current, bool):
        if value.lower() not in {"true", "false", "1", "0"}:
            raise ValueError(f"expected a boolean, got {value!r}")
        return value.lower() in {"true", "1"}
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


# Starting points, as flat dotted-key overrides on the defaults above.
#
# `densenet_small` is sized for MPS. `densenet_bttr` is BTTR's configuration
# (Zhao et al. 2021) -- worth re-checking against the paper before the first
# CUDA run. Both use AdamW + warmup + cosine rather than BTTR's Adadelta at
# lr=1.0; if the big config plateaus well below ~50% ExpRate, their optimizer
# is the first thing to try.
PRESETS: dict[str, dict] = {
    # The Phase 1a MVP: tiny model, tiny decoder. Fast enough to debug the
    # training loop itself on.
    "simple_mvp": {
        "data.batch_size": 32,
        "model.encoder": "simple",
        "model.d_model": 64,
        "model.nhead": 1,
        "model.num_decoder_layers": 1,
        "model.dim_feedforward": 256,
        "model.dropout": 0.1,
        "train.warmup_steps": 0,
        "train.run_name": "simple_mvp",
    },
    "densenet_small": {},  # the dataclass defaults
    "densenet_bttr": {
        "data.batch_size": 32,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.epochs": 200,
        "train.run_name": "densenet_bttr",
    },
    # --- First real HPC run, staged in three steps. All three share
    # densenet_bttr's architecture/dataloader settings (presets here don't
    # compose, so it's duplicated rather than inherited) and differ only in
    # split and duration, so a result from one predicts the others. ---
    "bttr_tiny_sanity": {
        # Step 1: a few epochs on the 64-sample overfit slice, at the real
        # architecture size, to catch environment problems cheaply (AMP
        # over/underflow, OOM, dataloader worker spawn, checkpoint paths)
        # before committing a 2-hour block. Not meant to converge or to
        # mean anything metric-wise.
        "data.train_dir": "data/processed/crohme_tiny",
        "data.augment": False,
        "data.batch_size": 32,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.epochs": 3,
        "train.val_exprate_samples": 32,
        "train.run_name": "bttr_tiny_sanity",
    },
    "bttr_epoch_timing": {
        # Step 2: exactly one epoch over the real training split, at the
        # real batch size. Read its wall-clock off the epoch's log line (or
        # the TensorBoard run) and use that to size bttr_run1's
        # train.epochs for a ~2 hour training budget.
        "data.batch_size": 32,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.epochs": 1,
        "train.run_name": "bttr_epoch_timing",
    },
    "bttr_run1": {
        # Step 3: the first real run. train.epochs=60 is a placeholder --
        # recompute it from bttr_epoch_timing's measured epoch time for a
        # ~2 hour *training* budget; the final val/test scoring pass after
        # the last epoch is allowed to run past that, so it doesn't need to
        # be budgeted in. Override once you know the number, e.g.:
        #   --preset bttr_run1 --set train.epochs=85 train.run_name=bttr_run1_85ep
        #
        # batch_size bumped to 256 after the H200 throughput check (flat
        # time/batch vs. 128, GPU memory still <40%) -- lr and warmup_steps
        # scaled to match, since both assume densenet_bttr's batch_size=32:
        #   lr: sqrt(256/32) ~= 2.83x -> 3e-4 -> ~8.5e-4
        #   warmup_steps: crohme_train has 12024 samples -> ~47 batches/epoch
        #   at this batch size (was ~376 at 32), so 500 warmup steps would
        #   eat over 10 epochs before the schedule ever reaches full lr.
        #   Scaled down to keep ~the same ~1.3-epoch warmup.
        "data.batch_size": 256,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 8.5e-4,
        "train.warmup_steps": 64,
        "train.epochs": 60,
        "train.run_name": "bttr_run1",
    },
    # --- CROHME -> HME100K transfer experiment (see the plan doc). Four
    # arms that differ only in pretrain initialization, with an identical
    # finetune phase. All seven presets below use the union vocab (187
    # tokens after Stage 1.5 canonicalization -- verify against
    # data/processed/vocab_union.json before relying on this number) rather
    # than data/processed/vocab.json, since the finetune target (HME100K)
    # uses tokens CROHME-only vocab doesn't have. Presets don't compose, so
    # architecture settings are duplicated per the existing convention
    # (identical to densenet_bttr/bttr_run1). ---
    #
    # Pretrain presets: CROHME stroke-rendered images, on-the-fly variation
    # per data/variations.py. 12017 crohme_train samples at batch_size=256
    # -> ~47 batches/epoch, so lr/warmup_steps are carried over unchanged
    # from bttr_run1 (same batch size, same effective dataset size).
    "xfer_pre_plain": {
        "data.vocab_path": "data/processed/vocab_union.json",
        "data.train_source": "strokes",
        "data.stroke_cache": "data/processed/crohme_strokes_train.npz",
        "data.variation_level": "none",
        "data.val_dir": "data/processed/crohme_val",
        "data.test_dir": "data/processed/crohme_test",
        "data.batch_size": 256,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 8.5e-4,
        "train.warmup_steps": 64,
        "train.epochs": 60,
        "train.run_name": "xfer_pre_plain",
    },
    "xfer_pre_small": {
        "data.vocab_path": "data/processed/vocab_union.json",
        "data.train_source": "strokes",
        "data.stroke_cache": "data/processed/crohme_strokes_train.npz",
        "data.variation_level": "small",
        "data.val_dir": "data/processed/crohme_val",
        "data.test_dir": "data/processed/crohme_test",
        "data.batch_size": 256,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 8.5e-4,
        "train.warmup_steps": 64,
        "train.epochs": 60,
        "train.run_name": "xfer_pre_small",
    },
    "xfer_pre_large": {
        "data.vocab_path": "data/processed/vocab_union.json",
        "data.train_source": "strokes",
        "data.stroke_cache": "data/processed/crohme_strokes_train.npz",
        "data.variation_level": "large",
        "data.val_dir": "data/processed/crohme_val",
        "data.test_dir": "data/processed/crohme_test",
        "data.batch_size": 256,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 8.5e-4,
        "train.warmup_steps": 64,
        "train.epochs": 60,
        "train.run_name": "xfer_pre_large",
    },
    # Finetune presets: identical HME100K subsample (5000 of 71993 train
    # samples, seeded by data.train_limit_seed -- independent of train.seed,
    # so all four arms see the exact same subsample) and sizing across all
    # four arms, differing only in train.init_from. Sizing must match
    # exactly or the comparison is confounded: total_steps = epochs *
    # len(train_dl), and the cosine schedule anneals to zero over it.
    #   batch_size=64 -> 5000/64 ~= 78 batches/epoch (256 would give only 20)
    #   epochs=100 -> ~7.8k total steps
    #   lr = 3e-4 * sqrt(64/32) ~= 4.2e-4 (bttr_run1's batch-size scaling rule)
    #   warmup_steps=100 ~= 1.3 epochs, matching densenet_bttr's warmup
    #     fraction of an epoch's batches
    # Re-derive epochs/lr/warmup from a measured epoch time before relying
    # on these -- they're placeholders, exactly as bttr_run1's were.
    "xfer_ft_scratch": {
        "data.vocab_path": "data/processed/vocab_union.json",
        "data.train_source": "images",
        "data.train_dir": "data/processed/hme100k_train",
        "data.val_dir": "data/processed/hme100k_val",
        "data.test_dir": "data/processed/hme100k_test",
        "data.train_limit": 5000,
        "data.augment": True,
        "data.batch_size": 64,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 4.2e-4,
        "train.warmup_steps": 100,
        "train.epochs": 100,
        "train.init_from": "",
        "train.run_name": "xfer_ft_scratch",
    },
    "xfer_ft_plain": {
        "data.vocab_path": "data/processed/vocab_union.json",
        "data.train_source": "images",
        "data.train_dir": "data/processed/hme100k_train",
        "data.val_dir": "data/processed/hme100k_val",
        "data.test_dir": "data/processed/hme100k_test",
        "data.train_limit": 5000,
        "data.augment": True,
        "data.batch_size": 64,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 4.2e-4,
        "train.warmup_steps": 100,
        "train.epochs": 100,
        "train.init_from": "checkpoints/xfer_pre_plain/best.pt",
        "train.run_name": "xfer_ft_plain",
    },
    "xfer_ft_small": {
        "data.vocab_path": "data/processed/vocab_union.json",
        "data.train_source": "images",
        "data.train_dir": "data/processed/hme100k_train",
        "data.val_dir": "data/processed/hme100k_val",
        "data.test_dir": "data/processed/hme100k_test",
        "data.train_limit": 5000,
        "data.augment": True,
        "data.batch_size": 64,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 4.2e-4,
        "train.warmup_steps": 100,
        "train.epochs": 100,
        "train.init_from": "checkpoints/xfer_pre_small/best.pt",
        "train.run_name": "xfer_ft_small",
    },
    "xfer_ft_large": {
        "data.vocab_path": "data/processed/vocab_union.json",
        "data.train_source": "images",
        "data.train_dir": "data/processed/hme100k_train",
        "data.val_dir": "data/processed/hme100k_val",
        "data.test_dir": "data/processed/hme100k_test",
        "data.train_limit": 5000,
        "data.augment": True,
        "data.batch_size": 64,
        "data.num_workers": 8,
        "model.growth_rate": 24,
        "model.encoder_layers": 16,
        "model.d_model": 256,
        "model.nhead": 8,
        "model.num_decoder_layers": 3,
        "model.dim_feedforward": 1024,
        "model.dropout": 0.3,
        "train.lr": 4.2e-4,
        "train.warmup_steps": 100,
        "train.epochs": 100,
        "train.init_from": "checkpoints/xfer_pre_large/best.pt",
        "train.run_name": "xfer_ft_large",
    },
}
