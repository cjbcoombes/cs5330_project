#!/bin/bash
# Step 2: one epoch of the row LSTM encoder over the real training split, at
# bttr_epoch_timing's settings, to measure how long an epoch takes before
# sizing the real run. Not meant to produce a useful model.
#
# Submit from the project root:  mkdir -p logs && sbatch scripts/row_lstm_epoch_timing.sbatch

#SBATCH --job-name=row_lstm_timing
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

# Slurm runs a copy of this file from a spool folder, so $0 doesn't point at
# the repo; the directory you ran sbatch from does.
cd "$SLURM_SUBMIT_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# --no-sync: a plain `uv run` re-syncs the environment and can replace the
# GPU-compatible torch that was installed by hand.
uv run --no-sync python -m hmer_latex.train --preset bttr_epoch_timing \
    --set model.encoder=row_lstm train.run_name=row_lstm_epoch_timing \
    --append-job-id
