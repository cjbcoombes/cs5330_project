#!/bin/bash
# Round-2 CROHME pretrain phase: the plain and small arms (the "large" arm
# is dropped -- see the xfer2_* preset block in src/hmer_latex/config.py for
# why), at train.epochs=80, for ONE seed per job.
#
# Submit one job per seed, then chain the matching finetune job:
#   for S in 0 1 2; do
#     PRE=$(sbatch --parsable scripts/xfer2_pretrain.sbatch $S)
#     sbatch --dependency=afterok:$PRE scripts/xfer2_finetune.sbatch $S
#   done
# The seed is $1 (sbatch forwards trailing args to the script), or the SEED
# env var; it defaults to 0. Each seed is an independent job rather than a
# third loop inside one job, because round 1's experience was that this
# cluster's priority tolerates ~1.5h asks far better than ~9h ones, and
# because a seed that dies then costs one seed instead of the whole round.
#
# Deliberately no --append-job-id, matching round 1: the finetune job needs
# a checkpoint path it can predict before submission
# (checkpoints/xfer2_pre_<arm>_s<seed>/last.pt). The run_name carries the
# seed instead, which is what keeps seed 1 from overwriting seed 0 -- the
# round-1 scripts had no seed in the path at all, so this is the one new
# footgun this round introduces. Do not drop the _s$SEED suffixes.
#
# If preempted/timed out partway, resubmit with the completed arm commented
# out, or --resume the cut-off arm against
# checkpoints/xfer2_pre_<arm>_s<seed>/last.pt -- a plain resubmit silently
# retrains from scratch.
#
# --- Timing, MEASURED from round 1 (job 12448538, logs/xfer_pretrain_12448538.log;
# per-epoch from TensorBoard wall_time deltas, not from the log) ---
# Round 1's own estimates came from a 2-epoch smoke test and were 1.8-3.4x
# too pessimistic (3h requested, 0.91h used), so these are measurements:
#
#   plain  11.8s/epoch   small  17.0s/epoch   (batch_size=256, 47 batches)
#   + ~4.2s/epoch for the raised train.val_exprate_samples=1702 (up from
#     512; 1190 extra samples at the ~3.5ms/sample CROHME decode rate)
#   -> plain 16.0s/epoch, small 21.2s/epoch
#   startup: 20s warm, but ~200s on the FIRST arm of a job -- a cold OS
#     page cache on a fresh node. Round 1 measured exactly this (195s on
#     its first arm, 14-20s on every later one). Not a regression.
#   full CROHME val+test scoring (1702 + 3499): ~40s, x2 because this
#     script scores last.pt as well as train.py's own best.pt.
#
#   plain: 200 + 80*16.0 + 40 + 40 = 1560s
#   small:  20 + 80*21.2 + 40 + 40 = 1796s
#   total ~3356s = 0.93h; --time=01:30:00 below is ~1.6x that.

#SBATCH --job-name=xfer2_pre
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=01:30:00
#SBATCH --output=xfer2_pretrain_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

SEED="${SEED:-${1:-0}}"
VOCAB=data/processed/vocab_union.json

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

# train.py's score_best_checkpoint only ever scores best.pt. Round 2 treats
# last.pt as the headline checkpoint (cosine annealed to zero -> a
# selection-bias-free endpoint), so score it explicitly here. Both numbers
# get reported; neither is thrown away.
score_last() {
    local arm="$1"
    for split in crohme_val crohme_test; do
        run_phase "score ${arm} last.pt on ${split}" \
            uv run python -m hmer_latex.evaluate \
                --checkpoint "checkpoints/${arm}/last.pt" \
                --vocab "$VOCAB" \
                --data-dir "data/processed/${split}" \
                --json "runs/${arm}/final_last_${split}.json"
    done
}

pretrain_arm() {
    local arm="$1"            # plain | small
    local run="xfer2_pre_${arm}_s${SEED}"
    run_phase "pretrain ${arm} (seed ${SEED})" \
        uv run python -m hmer_latex.train \
            --preset "xfer2_pre_${arm}" \
            --set "train.seed=${SEED}" "train.run_name=${run}"
    score_last "$run"
}

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname), SEED=${SEED}"
log "NOTE: the first arm below may run anomalously slow (cold OS page cache on a fresh node) -- see header, not a regression."

pretrain_arm plain
pretrain_arm small

log "Both pretrain arms complete for seed ${SEED}. Total elapsed: $(( $(date +%s) - JOB_START ))s"
