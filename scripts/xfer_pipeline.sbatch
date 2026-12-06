#!/bin/bash
# Full CROHME -> HME100K transfer pipeline, all seven phases sequentially in
# one allocation: three pretrain arms (plain/small/large) followed by four
# finetune arms (scratch/plain/small/large). See the plan doc.
#
# Combined into one job rather than seven separate submissions because each
# phase only ever uses 1 GPU anyway (no parallelism to gain by splitting),
# and this cluster's queue wait appears to be priority-driven rather than
# favoring short jobs -- seven separate multi-day queue waits is worse than
# one. Submit with: sbatch scripts/xfer_pipeline.sbatch
#
# Running in-order (all pretrain, then all finetune) means each finetune
# arm's train.init_from checkpoint (checkpoints/xfer_pre_<arm>/best.pt)
# already exists by the time that arm's finetune phase starts -- no
# --dependency needed, it's the same script.
#
# --- Timing, measured from job 12438189 (srun smoke test, 2026-12-06) ---
# Read off TensorBoard event timestamps for epoch 2 (clean -- epoch 1 and
# the very first invocation of that session ate a one-time OS-page-cache
# warmup cost of ~400s that does NOT recur once the cache is warm). Expect
# that same one-time tax on THIS job's first phase (pretrain plain, below)
# since it lands on a fresh node with a cold cache -- it's not a regression.
#
#   pretrain plain (variation_level=none):  21.2s/epoch (14.95s train + 6.26s quick-val, n=512)
#   pretrain large (variation_level=large): 38.9s/epoch (29.76s train + 9.14s quick-val)
#   pretrain small (variation_level=small): 57.2s/epoch -- UNRELIABLE: this was also
#     the cold-cache run, and being slower than "large" is backwards for a smaller
#     perturbation; treated as a padded upper bound, not a trusted measurement.
#   finetune (scratch/plain/small averaged, arm-independent since finetune
#     uses images not on-the-fly stroke variation): ~43s/epoch avg
#     (train 31-43s + quick-val ~7s, n=512)
#   Fixed per-invocation overhead (warm cache): ~30s startup +
#     ~61s final full val+test scoring for pretrain (val 1702 + test 3499) or
#     ~310s for finetune (val 2000 + test 24607 -- HME100K's test split is
#     ~7x CROHME's, so this is the dominant fixed cost per finetune arm).
#
#   Projected: pretrain (60 epochs/arm) ~2.2h total, finetune (100
#   epochs/arm) ~5.2h total (4 arms x ~78min each) -> ~7.4h, before margin.
#   --time=09:00:00 below covers that plus the expected cold-cache tax on
#   the first phase and normal noise.
#
# Nothing in the 2-epoch smoke curves (loss falling, token_acc rising,
# ExpRate ~0 as expected this early) argues for changing train.epochs=60/100
# from what's already in the presets -- too little data either way to judge
# convergence, so time budget is padded rather than epoch counts changed.
#
# If preempted/timed out partway, resubmit a trimmed copy of this script
# (comment out completed phases) rather than rerunning from the top --
# --resume against checkpoints/<run_name>/last.pt per phase if a specific
# phase itself got cut off mid-training.

#SBATCH --job-name=xfer_pipeline
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=09:00:00
#SBATCH --output=xfer_pipeline_%j.log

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
log "NOTE: the first phase below may run anomalously slow (cold OS page cache on a fresh node) -- see header comment, not a regression."

run_phase "pretrain plain" uv run python -m hmer_latex.train --preset xfer_pre_plain
run_phase "pretrain small" uv run python -m hmer_latex.train --preset xfer_pre_small
run_phase "pretrain large" uv run python -m hmer_latex.train --preset xfer_pre_large

run_phase "finetune scratch" uv run python -m hmer_latex.train --preset xfer_ft_scratch
run_phase "finetune plain"   uv run python -m hmer_latex.train --preset xfer_ft_plain
run_phase "finetune small"   uv run python -m hmer_latex.train --preset xfer_ft_small
run_phase "finetune large"   uv run python -m hmer_latex.train --preset xfer_ft_large

log "All seven phases complete. Total elapsed: $(( $(date +%s) - JOB_START ))s"
