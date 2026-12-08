#!/bin/bash
# Round-2 HME100K finetune phase: scratch / plain / small, at
# train.epochs=100, for ONE seed per job. Chain after the matching-seed
# pretrain job so both init_from checkpoints exist:
#   for S in 0 1 2; do
#     PRE=$(sbatch --parsable scripts/xfer2_pretrain.sbatch $S)
#     sbatch --dependency=afterok:$PRE scripts/xfer2_finetune.sbatch $S
#   done
# The seed is $1 or the SEED env var, defaulting to 0, and MUST match the
# pretrain job's -- it selects the init_from checkpoints below as well as
# train.seed. Submitting this alone only works if
# checkpoints/xfer2_pre_{plain,small}_s<seed>/last.pt already exist.
#
# init_from points at the pretrain run's **last.pt**, not best.pt. Pretrain
# best.pt is selected on clean CROHME val ExpRate, which is the wrong
# distribution for judging a transfer init -- and for the `small` arm it
# isn't even the training distribution. Round 1's picks landed at epoch
# 46/60 and 40/60 on that basis. Don't change these to best.pt.
#
# train.epochs=100 / lr=4.2e-4 / warmup_steps=100 / batch_size=64 are held
# EXACTLY as in round 1 and are identical across all three arms. The cosine
# anneals to zero over total_steps = epochs * len(train_dl), so a per-arm
# change to epochs or batch_size would silently confound the comparison.
# Round 1 evidence against raising epochs: every arm finished at train
# token_acc >= 98.9% and train loss <= 0.035 on 5000 samples -- fully
# memorized -- with best val ExpRate at epochs 57-97 and endpoint values
# equal or slightly worse. Longer finetuning buys more overfitting, which is
# why the freed budget went to seeds instead.
#
# Deliberately no --append-job-id; the seed lives in run_name instead, which
# is what keeps seed 1 from overwriting seed 0's checkpoints.
#
# If preempted/timed out partway, resubmit with completed arms commented
# out, or --resume against checkpoints/xfer2_ft_<arm>_s<seed>/last.pt.
#
# --- Timing, MEASURED from round 1 (job 12448539, logs/xfer_finetune_12448539.log;
# per-epoch from TensorBoard wall_time deltas) ---
# Round 1 requested 7h and used 1.43h: its smoke-test projection of
# ~43s/epoch was 3.8x too slow and its ~310s full-scoring estimate 4.4x.
#
#   scratch 12.3s/epoch   plain 11.0s   small 11.5s  (batch_size=64, 79 batches)
#   + ~3.9s/epoch for train.val_exprate_samples=2000 (up from 512; 1488
#     extra samples at the ~2.6ms/sample HME100K decode rate)
#   -> scratch 16.2, plain 14.9, small 15.4 s/epoch
#   startup: 20s warm, ~200s on the FIRST arm of a job (cold page cache).
#   full HME100K val+test scoring (2000 + 24607): ~90s, x2 because this
#     script scores last.pt as well as train.py's own best.pt. The 24607
#     test split dominates this cost.
#
#   scratch: 200 + 100*16.2 + 90 + 90 = 2000s
#   plain:    20 + 100*14.9 + 90 + 90 = 1690s
#   small:    20 + 100*15.4 + 90 + 90 = 1740s
#   total ~5430s = 1.51h; --time=02:30:00 below is ~1.65x that.

#SBATCH --job-name=xfer2_ft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=02:30:00
#SBATCH --output=xfer2_finetune_%j.log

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

# See the matching comment in xfer2_pretrain.sbatch: train.py only scores
# best.pt, and round 2 treats last.pt as the headline checkpoint.
score_last() {
    local arm="$1"
    for split in hme100k_val hme100k_test; do
        run_phase "score ${arm} last.pt on ${split}" \
            uv run python -m hmer_latex.evaluate \
                --checkpoint "checkpoints/${arm}/last.pt" \
                --vocab "$VOCAB" \
                --data-dir "data/processed/${split}" \
                --json "runs/${arm}/final_last_${split}.json"
    done
}

# Fail before burning an allocation if a chained dependency didn't produce
# what this job needs -- a missing init_from would otherwise train a
# silently-from-scratch arm mislabelled as plain or small.
for arm in plain small; do
    init="checkpoints/xfer2_pre_${arm}_s${SEED}/last.pt"
    if [[ ! -f "$init" ]]; then
        echo "FATAL: missing '$init' -- run scripts/xfer2_pretrain.sbatch ${SEED} first." >&2
        exit 1
    fi
done

finetune_arm() {
    local arm="$1"            # scratch | plain | small
    local run="xfer2_ft_${arm}_s${SEED}"
    local extra=()
    if [[ "$arm" != "scratch" ]]; then
        extra=("train.init_from=checkpoints/xfer2_pre_${arm}_s${SEED}/last.pt")
    fi
    run_phase "finetune ${arm} (seed ${SEED})" \
        uv run python -m hmer_latex.train \
            --preset "xfer2_ft_${arm}" \
            --set "train.seed=${SEED}" "train.run_name=${run}" ${extra[@]+"${extra[@]}"}
    score_last "$run"
}

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname), SEED=${SEED}"
log "NOTE: the first arm below may run anomalously slow (cold OS page cache on a fresh node) -- see header, not a regression."

finetune_arm scratch
finetune_arm plain
finetune_arm small

log "All three finetune arms complete for seed ${SEED}. Total elapsed: $(( $(date +%s) - JOB_START ))s"
