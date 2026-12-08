#!/bin/bash
# Round-2 data-efficiency curve: scratch vs plain at L=1000 and L=2000
# HME100K finetune samples, bidirectional, ONE seed. Combined with the
# L=5000 arms from scripts/xfer2_finetune.sbatch this gives a 3-point curve
# per arm.
#
# What this measures, and why it is not the same as round 1's
# convergence-speed result:
#   - Convergence speed at L=5000 (already in hand, free, from round 1's
#     logs: epochs to reach 20% val ExpRate were 15/1/2/7 for
#     scratch/plain/small/large, and to reach 40% were 51/27/33/49) measures
#     OPTIMIZATION efficiency -- same endpoint, reached sooner.
#   - This curve measures LABEL efficiency -- "CROHME pretraining is worth
#     N x labeled HME100K samples". The first cannot substitute for the
#     second, because at L=5000 every arm converges to within ~3.4pp, which
#     is exactly what made round 1 look like pretraining had done nothing.
#
# Arms are scratch and plain, not scratch and small: round 1's corrected
# last.pt table has plain (46.73%) nominally ahead of small (45.99%) on
# HME100K test, and plain is also cheaper to pretrain (11.8 vs 17.0 s/epoch
# unidirectional). That ordering is only 1.65 sigma on one seed, so it is
# provisional -- scripts/xfer2_finetune.sbatch settles plain-vs-small with
# three seeds at L=5000. If it flips, rerun this against small; the contrast
# this job needs is pretrained-vs-not, so either arm serves.
#
# Needs seed 0's pretrain checkpoint:
#   sbatch scripts/xfer2_pretrain.sbatch 0      # if not already run
#   sbatch scripts/xfer2_datascale.sbatch 0
#
# One seed is deliberate. Expand seeds only at whichever L turns out to show
# the widest scratch-vs-plain gap -- sequential beats factorial when you do
# not yet know where the signal is.

#SBATCH --job-name=xfer2_ds
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --output=xfer2_datascale_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# ===========================================================================
# Sized from scripts/xfer2_timing.sbatch (job 12501486, 2026-12-08).
#
# FT_STEPS must match scripts/xfer2_finetune.sbatch exactly. Holding steps
# (not epochs) constant is what makes the three data sizes comparable: the
# cosine anneals over total_steps = epochs * len(train_dl), so equal steps
# means an identical LR trajectory at every L, and the only thing that
# varies is how many distinct samples those steps see.
#   7900 -> L=1000: 16 batches x 494 epochs
#           L=2000: 32 batches x 247 epochs
#           L=5000: 79 batches x 100 epochs  (the main round)
#
# Caveat to carry into the writeup: equal steps means L=1000 makes 494
# passes over each sample against L=5000's 100, so it overfits far harder.
# That is a real property of the small-data regime, and it does NOT confound
# the comparison, because within each L both arms get the identical recipe
# and the claim is about the scratch-vs-plain gap at that L. What it could
# do is FLOOR both arms at L=1000 and compress the gap, which would
# under-measure the effect. That is checkable rather than hypothetical:
# watch train/val divergence in the logged curves. If L=1000 looks floored,
# the fix is fewer steps at small L, not added regularization -- changing
# regularization per L would break comparability with the L=5000 arms.
#
# TIMING. The probe showed per-epoch cost at small L is dominated by the
# quick-val, not training: 22.2s/epoch at L=1000 (16 batches) against
# 23.6s at L=5000 (79 batches) -- 63 fewer batches bought 1.4s. With
# QUICK_VAL=0 below, an epoch here is just training plus the full-val
# teacher-forced val_loss pass (~1.5s), both of which scale predictably:
#   L=1000: 16 batches * ~0.16s (bidirectional) + 1.5 = ~4.1s/epoch
#   L=2000: 32 batches * ~0.16s + 1.5             = ~6.6s/epoch
# (0.16s/batch is round 1's measured 0.139s/batch at bs=64 times the 1.15x
# bidirectional budget. The probe could not refine it -- see the note in
# xfer2_finetune.sbatch -- so this is the one inherited estimate here.)
#
#   L=1000: 20 + 494 * 4.1 + 2 * 150 = 2345s
#   L=2000: 20 + 247 * 6.6 + 2 * 150 = 1950s
#   4 arms + 180s extra cold start = 8770s = 2.44h
#   --time=03:30:00 is ~1.4x that.
#
# Turning the quick-val off also removes the round's least certain number:
# the previous sizing assumed a 512-sample quick-val cost inferred from
# round 1 rather than measured. Nothing per-epoch is left to mis-estimate
# now except training itself.
#
# The `val_every` idea flagged earlier no longer applies to THIS job --
# QUICK_VAL=0 already removes the cost it would have saved. It is still
# worth ~1.9h on the L=5000 main round, which does want its per-epoch
# curves and so cannot simply switch them off.
#
# ===========================================================================
: "${FT_STEPS:=7900}"

SEED="${SEED:-${1:-0}}"
VOCAB=data/processed/vocab_union.json
BATCH_SIZE=64

# Per-epoch quick-val is turned OFF entirely here. 0 produces an empty
# Subset in make_loader (`limit < len(dataset)`), which train.py handles
# cleanly and reports as "n=0" -- verified, not assumed.
#
# Since only last.pt is reported, a per-epoch ExpRate estimate at these
# sizes buys nothing: the curve is not a deliverable for the datascale arms
# the way it is for the L=5000 main round, where epochs-to-threshold IS a
# result.
#
# What survives: train loss/token_acc, and val_loss on the FULL 2000-sample
# val split -- a separate teacher-forced pass (one parallel forward,
# ~1.5s/epoch), not part of the quick-val. So the train/val divergence check
# that the floor-effect caveat above depends on is unaffected.
#
# One side effect to be aware of: with exprate pinned at 0.0 every epoch,
# train.py's is_best tie-break falls through to val_loss, so best.pt in
# these runs silently becomes the argmin-val-loss checkpoint. Round 1
# measured val_loss to be a poor selector (argmin landed 20-50 epochs early
# and cost 1.8-3.3pp), so best.pt from these arms must NOT be reported or
# compared against best.pt from the main round. Only last.pt, scored
# explicitly by score_last below, is a valid number from this job.
# (train.py still spends one automatic beam-5 pass on that degenerate
# best.pt, ~150s/arm. Left in rather than special-cased: it is a useful
# sanity reference, and the alternative is a per-arm beam_width override
# that invites exactly the mix-up warned about above.)
QUICK_VAL=0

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

score_last() {
    local arm="$1"
    for split in hme100k_val hme100k_test; do
        run_phase "score ${arm} last.pt on ${split} (beam5+bidir)" \
            uv run python -m hmer_latex.evaluate \
                --checkpoint "checkpoints/${arm}/last.pt" \
                --vocab "$VOCAB" \
                --data-dir "data/processed/${split}" \
                --beam-width 5 --bidirectional \
                --json "runs/${arm}/final_last_${split}.json"
    done
}

init="checkpoints/xfer2_pre_plain_s${SEED}/last.pt"
if [[ ! -f "$init" ]]; then
    echo "FATAL: missing '$init' -- run scripts/xfer2_pretrain.sbatch ${SEED} first." >&2
    exit 1
fi

datascale_arm() {
    local arm="$1" limit="$2"
    local run="xfer2_ds_${arm}_L${limit}_s${SEED}"
    local batches=$(( (limit + BATCH_SIZE - 1) / BATCH_SIZE ))
    local epochs=$(( (FT_STEPS + batches / 2) / batches ))
    local extra=()
    if [[ "$arm" != "scratch" ]]; then
        extra=("train.init_from=checkpoints/xfer2_pre_${arm}_s${SEED}/last.pt")
    fi
    run_phase "datascale ${arm} L=${limit} (seed ${SEED}, ${batches}x${epochs})" \
        uv run python -m hmer_latex.train \
            --preset "xfer2_ft_${arm}" \
            --set "train.seed=${SEED}" "train.run_name=${run}" \
                  "train.epochs=${epochs}" "data.train_limit=${limit}" \
                  "train.val_exprate_samples=${QUICK_VAL}" \
                  ${extra[@]+"${extra[@]}"}
    score_last "$run"
}

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname)"
log "SEED=${SEED}  FT_STEPS=${FT_STEPS}  QUICK_VAL=${QUICK_VAL}"
log "NOTE: the first arm below may run anomalously slow (cold OS page cache on a fresh node) -- not a regression."

# Smallest L first: it is the arm the hypothesis predicts the largest gap
# for, so if the job is preempted the most informative pair is already done.
datascale_arm scratch 1000
datascale_arm plain   1000
datascale_arm scratch 2000
datascale_arm plain   2000

log "Data-scaling curve complete for seed ${SEED}. Total elapsed: $(( $(date +%s) - JOB_START ))s"
