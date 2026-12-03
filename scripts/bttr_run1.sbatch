#!/bin/bash
# First real training run (README Roadmap, "Phase 2 -- full CROHME training
# run, baseline numbers"), at bttr_run1's batch_size=256.
#
# train.epochs=7 assumes ~20s/batch (training + its share of per-epoch
# validation overhead) and crohme_train's 12024 samples -> 47 batches/epoch:
#   47 batches * 20s = 940s/epoch; 7 * 940s =~ 6580s =~ 1h50m of training,
#   under the ~2h training budget (8 epochs would be ~2h05m, just over).
# Re-derive this from bttr_epoch_timing's actual measured time at batch
# 256, not this placeholder, before relying on it.
#
# Submit with: sbatch scripts/bttr_run1.sbatch
# If preempted/timed out, resubmit pointing --resume at
# checkpoints/bttr_run1_<jobid>/last.pt instead of relying on --append-job-id.

#SBATCH --job-name=bttr_run1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=bttr_run1_%j.log

cd "$SLURM_SUBMIT_DIR"
uv run python -m hmer_latex.train --preset bttr_run1 \
    --set train.epochs=500 \
    --append-job-id
