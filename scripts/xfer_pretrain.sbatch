#!/bin/bash
# CROHME pretrain phase of the CROHME -> HME100K transfer experiment (see
# the plan doc): all three pretrain arms (plain/small/large variation),
# sequentially, in one allocation. Arm "scratch" needs no pretrain job --
# it's finetune-only, in scripts/xfer_finetune.sbatch.
#
# Split from the combined xfer_pipeline.sbatch into its own job (and
# scripts/xfer_finetune.sbatch into a second, dependent one) because the
# combined job's total ~9h request was a much bigger ask than this
# cluster's priority appears to tolerate quickly. Submit this one alone, or
# chain the finetune job after it:
#   PRE=$(sbatch --parsable scripts/xfer_pretrain.sbatch)
#   sbatch --dependency=afterok:$PRE scripts/xfer_finetune.sbatch
#
# Deliberately **no --append-job-id**: the finetune job needs a fixed
# checkpoint path to point train.init_from at (checkpoints/xfer_pre_<arm>/
# best.pt), and --append-job-id would make that path unpredictable ahead of
# submission. Each arm's run_name is already unique, so this is safe.
#
# If preempted/timed out partway, resubmit a trimmed copy of this script
# (comment out completed arms) rather than rerunning from the top -- or
# --resume the cut-off arm against checkpoints/xfer_pre_<arm>/last.pt
# instead of letting a fresh resubmit silently retrain it from scratch.
#
# --- Timing, measured from job 12438189 (srun smoke test, 2026-12-06) ---
# Read off TensorBoard event timestamps for epoch 2 (clean -- epoch 1 and
# the very first invocation of that session ate a one-time OS-page-cache
# warmup cost of ~400s that does NOT recur once the cache is warm). Expect
# that same one-time tax on THIS job's first arm (plain, below) since it
# lands on a fresh node with a cold cache -- it's not a regression.
#
#   plain (variation_level=none):  21.2s/epoch (14.95s train + 6.26s quick-val, n=512)
#   large (variation_level=large): 38.9s/epoch (29.76s train + 9.14s quick-val)
#   small (variation_level=small): 57.2s/epoch -- UNRELIABLE: this was also
#     the cold-cache run, and being slower than "large" is backwards for a
#     smaller perturbation; treated as a padded upper bound, not a trusted
#     measurement.
#   Fixed per-arm overhead (warm cache): ~30s startup + ~61s final full
#     val+test scoring (val 1702 + test 3499).
#
#   Projected: 60 epochs/arm -> plain ~22.7min, large ~40.4min, small ~58.7min
#   (padded) -> ~2.0h total, before margin. --time=03:00:00 below covers
#   that plus the expected cold-cache tax on the first arm and normal noise.
#
# Nothing in the 2-epoch smoke curves (loss falling, token_acc rising,
# ExpRate ~0 as expected this early) argues for changing train.epochs=60
# from what's already in the presets -- too little data either way to
# judge convergence, so time budget is padded rather than epoch count
# changed.

#SBATCH --job-name=xfer_pretrain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=xfer_pretrain_%j.log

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

run_phase "pretrain plain" uv run python -m hmer_latex.train --preset xfer_pre_plain
run_phase "pretrain small" uv run python -m hmer_latex.train --preset xfer_pre_small
run_phase "pretrain large" uv run python -m hmer_latex.train --preset xfer_pre_large

log "All three pretrain arms complete. Total elapsed: $(( $(date +%s) - JOB_START ))s"
