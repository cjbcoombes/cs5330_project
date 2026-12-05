#!/bin/bash
# HME100K finetune arm of the CROHME -> HME100K transfer experiment (see the
# plan doc). Four arms -- scratch/plain/small/large -- share an identical
# finetune phase and differ only in train.init_from, which the matching
# xfer_pre_<arm> preset's fixed checkpoint path satisfies (scratch has none).
#
# Submit one of scratch/plain/small/large via --export, e.g.:
#   sbatch --export=ARM=scratch scripts/xfer_finetune.sbatch
#
# Chain a non-scratch arm after its pretrain job so init_from's checkpoint
# exists before this job starts:
#   PRE=$(sbatch --parsable --export=ARM=plain scripts/xfer_pretrain.sbatch)
#   sbatch --dependency=afterok:$PRE --export=ARM=plain scripts/xfer_finetune.sbatch
# (scratch has no pretrain dependency -- submit it directly.)
#
# train.epochs=100 / lr=4.2e-4 / warmup_steps=100 are placeholders sized for
# 5,000 samples at batch_size=64 (~78 batches/epoch -> ~7.8k total steps,
# matching densenet_bttr's ~1.3-epoch warmup fraction and the sqrt-scaled lr
# rule bttr_run1 used). Re-derive from a measured epoch time before relying
# on them for a real budget. All four arms MUST share these exactly -- the
# cosine schedule anneals to zero over total_steps = epochs * len(train_dl),
# so changing epochs/batch_size per arm would silently confound the
# comparison.
#
# Deliberately no --append-job-id, matching xfer_pretrain.sbatch, so a
# resubmit can --resume a fixed checkpoints/xfer_ft_<arm>/last.pt path.

#SBATCH --job-name=xfer_finetune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=xfer_finetune_%j.log

cd "$SLURM_SUBMIT_DIR"

ARM="${ARM:-scratch}"
case "$ARM" in
    scratch|plain|small|large) ;;
    *) echo "ARM must be one of scratch, plain, small, large (got '$ARM')" >&2; exit 1 ;;
esac

uv run python -m hmer_latex.train --preset "xfer_ft_${ARM}"
