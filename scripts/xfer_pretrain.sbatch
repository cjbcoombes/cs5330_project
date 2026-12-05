#!/bin/bash
# CROHME pretrain arm of the CROHME -> HME100K transfer experiment (see the
# plan doc). One of three arms (plain/small/large variation); arm A
# (scratch) needs no pretrain job at all.
#
# Submit one of plain/small/large via --export, e.g.:
#   sbatch --export=ARM=plain  scripts/xfer_pretrain.sbatch
#   sbatch --export=ARM=small  scripts/xfer_pretrain.sbatch
#   sbatch --export=ARM=large  scripts/xfer_pretrain.sbatch
#
# train.epochs=60 is bttr_run1's placeholder, carried over unchanged since
# this preset shares bttr_run1's batch_size=256 and crohme_train's ~47
# batches/epoch (12017 samples). Re-derive it from a measured epoch time
# (bttr_epoch_timing-style) before relying on it for a real budget.
#
# Deliberately **no --append-job-id**: the four finetune jobs need a fixed
# checkpoint path to point train.init_from at (checkpoints/xfer_pre_<arm>/
# best.pt), and --append-job-id would make that path unpredictable ahead of
# submission. Each arm's run_name is already unique, so this is safe.
#
# If preempted/timed out, resubmit with --resume pointing at
# checkpoints/xfer_pre_<arm>/last.pt instead of resubmitting fresh -- a
# fresh resubmit would silently retrain from scratch into the same
# directory.

#SBATCH --job-name=xfer_pretrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=xfer_pretrain_%j.log

cd "$SLURM_SUBMIT_DIR"

ARM="${ARM:-plain}"
case "$ARM" in
    plain|small|large) ;;
    *) echo "ARM must be one of plain, small, large (got '$ARM')" >&2; exit 1 ;;
esac

uv run python -m hmer_latex.train --preset "xfer_pre_${ARM}"
