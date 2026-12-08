#!/bin/bash
# Round-2 CROHME pretrain: the plain and small arms, bidirectional, for ONE
# seed per job. (The "large" arm is dropped -- see the xfer2_* preset block
# in src/hmer_latex/config.py.)
#
# Submit one job per seed, then chain the matching finetune job:
#   for S in 0 1 2; do
#     PRE=$(sbatch --parsable scripts/xfer2_pretrain.sbatch $S)
#     sbatch --dependency=afterok:$PRE scripts/xfer2_finetune.sbatch $S
#   done
# The seed is $1 (sbatch forwards trailing args) or $SEED; it defaults to 0.
# One job per seed rather than a loop inside one job: round 1's experience
# was that this cluster's priority tolerates ~1.5h asks far better than ~9h
# ones, and a job that dies then costs one seed instead of the round.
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

#SBATCH --job-name=xfer2_pre
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=01:45:00
#SBATCH --output=xfer2_pretrain_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# ===========================================================================
# Sized from scripts/xfer2_timing.sbatch (job 12501486, 2026-12-08).
#
# MEASURED, bidirectional, per-epoch medians off TensorBoard wall_time
# deltas under runs/zz_timing_pre_* (3 clean deltas each, 4-epoch runs):
#   plain  15.4s/epoch   small  24.2s/epoch   (bs=256, 47 batches,
#                                              val_exprate_samples=1702)
# Round 1's unidirectional equivalents were 11.8s and 17.0s at
# val_exprate_samples=512, so these fold in BOTH the bidirectional cost and
# the larger quick-val -- the probe cannot separate them (it changed both at
# once). Treat them as conservative upper bounds: they come from 4-epoch
# models, whose decoder rarely emits EOS, so the per-epoch greedy quick-val
# runs closer to max_seq_len=256 steps than a converged model's ~25. A
# converged run's later epochs should be faster than this, not slower.
#
# CROHME val+test (1702 + 3499) final scoring measured 52s and 61s at
# beam=1+bidirectional on those same undertrained models; budgeted at 80s
# here for beam=5+bidirectional on a converged one.
#
#   plain: 200 (cold start) + 80 * 15.4 + 2 * 80 = 1592s
#   small:  20              + 80 * 24.2 + 2 * 80 = 2116s
#   total ~3708s = 1.03h; --time=01:45:00 is ~1.7x that.
#
# PRE_EPOCHS stays at 80. Round 1 ran 60 with both arms' CROHME val loss
# already flat over its last 10 epochs, so the evidence for a large bump is
# weak; 80 is a modest hedge for `small`, which redraws its on-the-fly
# variation every epoch and so gains genuinely new data from extra epochs
# (unlike `plain`, whose images are byte-identical each epoch).
# ===========================================================================
: "${PRE_EPOCHS:=80}"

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
# selection-bias-free endpoint; round 1's plain arm lost 2.04pp of test
# ExpRate to a best.pt selected 42 epochs early on a 512-sample quick-val
# spike), so score it explicitly here at the same beam-5 + bidirectional
# settings the preset uses for best.pt. Both numbers are kept.
#
# This doubles per-arm scoring cost. To halve it, set train.beam_width=1 in
# the --set below so the automatic best.pt pass is cheap, and let these
# explicit calls produce the only beam-5 numbers.
score_last() {
    local arm="$1"
    for split in crohme_val crohme_test; do
        run_phase "score ${arm} last.pt on ${split} (beam5+bidir)" \
            uv run python -m hmer_latex.evaluate \
                --checkpoint "checkpoints/${arm}/last.pt" \
                --vocab "$VOCAB" \
                --data-dir "data/processed/${split}" \
                --beam-width 5 --bidirectional \
                --json "runs/${arm}/final_last_${split}.json"
    done
}

pretrain_arm() {
    local arm="$1"            # plain | small
    local run="xfer2_pre_${arm}_s${SEED}"
    run_phase "pretrain ${arm} (seed ${SEED}, ${PRE_EPOCHS} epochs)" \
        uv run python -m hmer_latex.train \
            --preset "xfer2_pre_${arm}" \
            --set "train.seed=${SEED}" "train.run_name=${run}" \
                  "train.epochs=${PRE_EPOCHS}"
    score_last "$run"
}

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname)"
log "SEED=${SEED}  PRE_EPOCHS=${PRE_EPOCHS}  (bidirectional, beam-5 final scoring)"
log "NOTE: the first arm below may run anomalously slow (cold OS page cache on a fresh node) -- not a regression."

pretrain_arm plain
pretrain_arm small

log "Both pretrain arms complete for seed ${SEED}. Total elapsed: $(( $(date +%s) - JOB_START ))s"
