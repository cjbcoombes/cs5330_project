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
    # every encoder (SimpleCNN downsamples by 32, DenseNet by 16, the row
    # LSTM by 8), which is what makes the feature-mask arithmetic in HMERModel exact.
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
    # The im2markup encoder (Deng et al. 2017): CNN + a BiLSTM along each row.
    # Same decoder as densenet_small, so only the encoder differs.
    "row_lstm_small": {
        "model.encoder": "row_lstm",
        "train.run_name": "row_lstm_small",
    },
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
    "bttr_run2": {
        # bttr_run1 corrected: that run was named after BTTR but never set
        # train.bidirectional (see the long comment above the xfer2_* block
        # for how that was discovered). This preset is identical to
        # bttr_run1 in every other respect -- same architecture, same
        # batch_size/lr/warmup_steps, same CROHME split, same vocab.json
        # (which already has <sos_r2l>, checked) -- so a scratch3-vs-run2
        # delta isolates the bidirectional decoder's contribution rather
        # than confounding it with an architecture or data change.
        #
        # beam_width is left at 1 (greedy) here, deliberately not 5: per the
        # cost note above the xfer2_* block, bidirectional *training* is
        # cheap (~1.07x) but beam_width only affects the final scoring pass
        # inside train.py, not training itself, so it has no reason to
        # differ from bttr_run1's implicit default. scripts/bttr_eval.sbatch
        # is what applies beam_width=5 to both checkpoints afterward, so the
        # beam-5 comparison happens at eval time under identical settings
        # rather than being baked into training.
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
        "train.bidirectional": True,
        "train.beam_width": 1,
        "train.run_name": "bttr_run2",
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
    # --- Round 2 of the CROHME -> HME100K transfer experiment. Drops the
    # "large" arm (its pretrain never fit its own task -- train token_acc
    # capped at 82% because `large`'s per-stroke dropout_prob=0.08 /
    # truncate_prob=0.12 damage the ink of ~83% of samples while leaving
    # the label unchanged, which is label noise, not regularization) and
    # spends the freed budget on three paired seeds instead.
    #
    # Round 1 measured timings (logs/xfer_{pretrain_12448538,finetune_12448539}.log,
    # per-epoch from TensorBoard wall_time deltas) replace the smoke-test
    # projections that sized round 1, which were 1.8-4.4x too pessimistic:
    #   pretrain epoch   plain 11.8s   small 17.0s   (at batch_size=256, 47 batches)
    #   finetune epoch   scratch 12.3s plain 11.0s   small 11.5s  (64, 79 batches)
    #   startup 20s warm / 200s on the first arm of a job (cold OS page cache)
    #   full val+test scoring   CROHME 40s   HME100K 90s
    #
    # Two deliberate changes from round 1, both about the checkpoint
    # selector (see the plan doc):
    #
    # 1. train.val_exprate_samples is raised from the 512 default to each
    #    split's full size (CROHME val 1702, HME100K val 2000). At 512 the
    #    per-epoch ExpRate has a binomial SE of ~2.2pp, which is larger
    #    than the between-arm differences being measured (round 1's spread
    #    was 2.3pp) -- the per-epoch curves were almost pure noise, and
    #    `best.pt` was effectively chosen at random from a ~30-epoch
    #    plateau whose top 10 epochs spanned only 0.4-0.6pp. Costs ~4s and
    #    ~3.9s per epoch respectively.
    #
    # 2. The finetune arms init from the pretrain run's **last.pt**, not
    #    best.pt. Pretrain best.pt is selected on *clean* CROHME val
    #    ExpRate, which is the wrong distribution for judging a transfer
    #    init (and for the varied arms it isn't even the training
    #    distribution); round 1's picks were epoch 46/60 and 40/60. With
    #    the cosine annealed to zero, last.pt is a well-defined endpoint
    #    with no selection bias. Do NOT "fix" these back to best.pt.
    #
    # train.epochs: pretrain 60 -> 80, finetune held at 100. The finetune
    # budget is deliberately NOT raised -- round 1 ended every arm at train
    # token_acc >= 98.9% / train loss <= 0.035 on 5000 samples, i.e. fully
    # memorized, with best val ExpRate at epochs 57-97 and endpoints equal
    # or slightly worse. More finetune epochs only deepen that. Pretrain
    # 150 is motivated for the `small` arm specifically, which redraws its
    # on-the-fly variation every epoch (so extra epochs are genuinely new
    # data) and sat at 92.7% train token_acc against a ~97% label-noise
    # ceiling; for `plain` (variation_level=none, byte-identical images
    # every epoch) the extra epochs are expected to do little. 80 rather
    # than the 150 first drafted: both arms' CROHME val loss was already
    # flat over round 1's last 10 epochs, so the evidence for a big bump is
    # weak, and the ~2.2h reclaimed across three seeds buys the
    # train_limit data-scaling curve instead. Note this
    # makes round 2's pretrain arms NOT comparable to round 1's -- the
    # cosine anneals over epochs * len(train_dl), so changing epochs
    # changes the whole LR trajectory. Round 2 is a self-contained
    # replacement, not an extension.
    #
    # 3. train.bidirectional=True and train.beam_width=5. Both were OFF for
    #    every run in rounds 0-1 -- no preset had ever set either, including
    #    bttr_run1, which is named after a method whose defining
    #    contribution is the bidirectional decoder. So every number from
    #    those rounds is greedy, unidirectional, which is part of why they
    #    sit low against published HME100K results.
    #
    #    Cost, measured: bidirectional *training* is nearly free (1.07x on
    #    the images path, 1.04x on strokes -- one shared image encode plus a
    #    second pass through a 3-layer d_model=256 decoder, trivial beside
    #    the 16-layer DenseNet encoder). Beam search is not: relative to
    #    greedy, eval costs 1.9x at beam 3, 3.0x at beam 5, and 5.8x at
    #    beam 5 + bidirectional fusion (generate() runs _beam_search twice).
    #    beam_width affects ONLY train.py::score_best_checkpoint's final
    #    val/test pass -- the per-epoch ExpRate is hardcoded greedy/L2R --
    #    so raising it costs nothing per epoch.
    #
    #    Consequence to keep in mind: checkpoint selection still happens on
    #    greedy quick-val while the reported number is beam-5 fused, so the
    #    selector and the headline metric disagree on decode strategy. That
    #    is harmless here only because round 2 reports last.pt (see 2).
    #
    #    This makes round 2 non-comparable to round 1 and to bttr_run1, and
    #    not only cosmetically: a stronger decoder may absorb some of what
    #    the pretrained encoder was contributing, so the pretraining gap
    #    could legitimately shrink. Round 1's corrected last.pt table
    #    (scratch 43.30 / plain 46.73 / small 45.99 / large 43.09 on
    #    HME100K test, greedy, n=1 seed) stands as the unidirectional
    #    result; do not pool the two rounds.
    #
    # Per-seed runs come from --set at submit time, not from more presets:
    #   --preset xfer2_pre_small --set train.seed=$S \
    #       train.run_name=xfer2_pre_small_s$S
    #   --preset xfer2_ft_small  --set train.seed=$S \
    #       train.run_name=xfer2_ft_small_s$S \
    #       train.init_from=checkpoints/xfer2_pre_small_s$S/last.pt
    # The init_from paths below name the _s0 run so that a bare
    # `--preset xfer2_ft_small` is still a valid seed-0 run rather than
    # silently training from scratch; scripts/xfer2_finetune.sbatch
    # overrides them for every seed. data.train_limit_seed stays at its
    # 1234 default (independent of train.seed) so all arms and all seeds
    # score the same 5000-sample HME100K subsample.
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
