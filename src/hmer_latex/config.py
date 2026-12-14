"""Experiment configuration.

Plain dataclasses with defaults, plus `--preset` / `--set` overrides so a run
can be described entirely by its command line:

    uv run python -m hmer_latex.train --preset bttr_run1
    uv run python -m hmer_latex.train --preset bttr_run1 \
        --set model.encoder=row_lstm train.run_name=row_lstm_run1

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
    # every encoder (SimpleCNN downsamples by 32, DenseNet by 16, the row
    # LSTM by 8), which is what makes the feature-mask arithmetic in HMERModel exact.
    size_multiple: int = 32

    augment: bool = True
    batch_size: int = 16
    num_workers: int = 0

    # -- CROHME -> HME100K transfer experiment --
    train_source: str = "images"  # "images" (HMEDataset) | "strokes" (StrokeVariationDataset)
    variation_level: str = "none"  # "none" | "small" | "large"; see data/variations.py
    stroke_cache: str = "data/processed/crohme_strokes_train.npz"
    train_limit: int = 0  # 0 = use all; else a seeded random subsample (train_limit_seed)
    train_limit_seed: int = 1234  # fixed, independent of train.seed, so every arm sees the same subsample
    labels_file: str = "labels.tsv"  # which labels.tsv variant a split dir serves (e.g. labels_hard.tsv)
    photo_mode: str = "stretch"  # "stretch" | "sauvola"; see data/preprocess_photo.py


@dataclass
class ModelConfig:
    encoder: str = "densenet"  # "densenet" | "simple" | "row_lstm"
    d_model: int = 128
    nhead: int = 4
    num_decoder_layers: int = 3
    dim_feedforward: int = 512
    dropout: float = 0.2

    # DenseNet encoder only (row_lstm has a fixed 512-channel CNN).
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
    run_name: str = "bttr_run1"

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
    # all of those too). Empty means ordinary from-scratch training.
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
        parser.add_argument("--preset", default="bttr_run1", choices=sorted(PRESETS))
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
PRESETS: dict[str, dict] = {
    "bttr_run1": {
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
        "train.epochs": 60, # Adjust to match requested time on cluster
        "train.run_name": "bttr_run1",
    },
    # Pretrain, no augmentation
    "xfer2_pre_plain": {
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
        "train.epochs": 80,
        "train.val_exprate_samples": 1702,
        "train.bidirectional": True,
        "train.beam_width": 5,
        "train.run_name": "xfer2_pre_plain",
    },
    # Pretrain, small augmentation
    "xfer2_pre_small": {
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
        "train.epochs": 80,
        "train.val_exprate_samples": 1702,
        "train.bidirectional": True,
        "train.beam_width": 5,
        "train.run_name": "xfer2_pre_small",
    },
    # Finetune, but with no pretrained checkpoint
    "xfer2_ft_scratch": {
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
        "train.val_exprate_samples": 2000,
        "train.init_from": "",
        "train.bidirectional": True,
        "train.beam_width": 5,
        "train.run_name": "xfer2_ft_scratch",
    },
    # Finetune from xfer2_pre_plain
    "xfer2_ft_plain": {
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
        "train.val_exprate_samples": 2000,
        "train.init_from": "checkpoints/xfer2_pre_plain_s0/last.pt",
        "train.bidirectional": True,
        "train.beam_width": 5,
        "train.run_name": "xfer2_ft_plain",
    },
    # Finetune from xfer2_pre_small
    "xfer2_ft_small": {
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
        "train.val_exprate_samples": 2000,
        "train.init_from": "checkpoints/xfer2_pre_small_s0/last.pt",
        "train.bidirectional": True,
        "train.beam_width": 5,
        "train.run_name": "xfer2_ft_small",
    },
}
