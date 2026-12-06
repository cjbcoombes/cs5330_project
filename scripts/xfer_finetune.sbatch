#!/bin/bash
# HME100K finetune phase of the CROHME -> HME100K transfer experiment (see
# the plan doc): all four finetune arms -- scratch/plain/small/large --
# sequentially, in one allocation. They share an identical finetune phase
# and differ only in train.init_from, which the matching xfer_pre_<arm>
# preset's fixed checkpoint path satisfies (scratch has none).
#
# Split from the combined xfer_pipeline.sbatch into its own job (and
# scripts/xfer_pretrain.sbatch into a first, upstream one) because the
# combined job's total ~9h request was a much bigger ask than this
# cluster's priority appears to tolerate quickly. Chain this after the
# pretrain job so every non-scratch arm's init_from checkpoint exists
# before this one starts:
#   PRE=$(sbatch --parsable scripts/xfer_pretrain.sbatch)
#   sbatch --dependency=afterok:$PRE scripts/xfer_finetune.sbatch
# (Submitting this alone only works if checkpoints/xfer_pre_{plain,small,large}/
# best.pt already exist from a prior xfer_pretrain.sbatch run.)
#
# train.epochs=100 / lr=4.2e-4 / warmup_steps=100 are sized for 5,000
# samples at batch_size=64 (~78 batches/epoch -> ~7.8k total steps,
# matching densenet_bttr's ~1.3-epoch warmup fraction and the sqrt-scaled lr
# rule bttr_run1 used). All four arms MUST share these exactly -- the
# cosine schedule anneals to zero over total_steps = epochs * len(train_dl),
# so changing epochs/batch_size per arm would silently confound the
# comparison.
#
# Deliberately no --append-job-id, matching xfer_pretrain.sbatch, so a
# resubmit can --resume a fixed checkpoints/xfer_ft_<arm>/last.pt path.
#
# If preempted/timed out partway, resubmit a trimmed copy of this script
# (comment out completed arms) rather than rerunning from the top -- or
# --resume the cut-off arm instead of letting a fresh resubmit silently
# retrain it from scratch.
#
# --- Timing, measured from job 12438189 (srun smoke test, 2026-12-06) ---
# Read off TensorBoard event timestamps for epoch 2 (clean -- epoch 1 and
# the very first invocation of that session ate a one-time OS-page-cache
# warmup cost of ~400s that does NOT recur once the cache is warm). If this
# job runs on a fresh node (e.g. submitted without the pretrain job just
# having warmed the same node's cache), expect that tax on the first arm
# below -- not a regression.
#
#   scratch/plain/small averaged (arm-independent -- finetune uses images,
#   not the on-the-fly stroke variation pretrain uses, so there's no
#   per-arm compute difference the way there is for pretrain):
#   ~43s/epoch avg (train 31-43s + quick-val ~7s, n=512). No "large" sample
#   exists (that arm was never run in the smoke test), assumed identical.
#   Fixed per-arm overhead (warm cache): ~30s startup + ~310s final full
#   val+test scoring (val 2000 + test 24607 -- HME100K's test split is ~7x
#   CROHME's, so this dominates the per-arm fixed cost).
#
#   Projected: 100 epochs/arm -> ~78min/arm x 4 arms -> ~5.2h total, before
#   margin. --time=07:00:00 below covers that plus the possible cold-cache
#   tax on the first arm and normal noise.
#
# Nothing in the 2-epoch smoke curves (loss falling, token_acc rising,
# ExpRate ~0 as expected this early) argues for changing train.epochs=100
# from what's already in the presets -- too little data either way to
# judge convergence, so time budget is padded rather than epoch count
# changed.

#SBATCH --job-name=xfer_finetune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=07:00:00
#SBATCH --output=xfer_finetune_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

JOB_START=$(date +%s)

log() {
    printf '[%s] [+%6ds elapsed] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$(( $(date +%s) - JOB_START ))" "$1"
}

run_phase() {
    local name="$1"; shift
    log "START  ${name}"
    local t0=$(date +%s)
    "$@"
    local t1=$(date +%s)
    log "DONE   ${name}  (phase wall time: $(( t1 - t0 ))s)"
}

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname)"
log "NOTE: the first arm below may run anomalously slow (cold OS page cache on a fresh node) -- see header comment, not a regression."

run_phase "finetune scratch" uv run python -m hmer_latex.train --preset xfer_ft_scratch
run_phase "finetune plain"   uv run python -m hmer_latex.train --preset xfer_ft_plain
run_phase "finetune small"   uv run python -m hmer_latex.train --preset xfer_ft_small
run_phase "finetune large"   uv run python -m hmer_latex.train --preset xfer_ft_large

log "All four finetune arms complete. Total elapsed: $(( $(date +%s) - JOB_START ))s"
