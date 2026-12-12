#!/bin/bash
# Step 3: the real run with the row LSTM encoder, using bttr_run1's settings
# (batch 256, scaled lr and warmup).
#
# train.epochs comes from the timing run, not from a guess. Work it out from
# row_lstm_timing's measured epoch time for about 2 hours of training, then:
#
#   mkdir -p logs && EPOCHS=30 sbatch scripts/row_lstm_run1.sbatch
#
# If the job is preempted or hits the time limit, resubmit pointing --resume at
# checkpoints/row_lstm_run1_<jobid>/last.pt (edit the python line below).

#SBATCH --job-name=row_lstm_run1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log

: "${EPOCHS:?set EPOCHS from the timing run, e.g. EPOCHS=30 sbatch ...}"

cd "$SLURM_SUBMIT_DIR"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

uv run --no-sync python -m hmer_latex.train --preset bttr_run1 \
    --set model.encoder=row_lstm train.run_name=row_lstm_run1 train.epochs="$EPOCHS" \
    --append-job-id
