#!/bin/bash
# Round-2 HME100K finetune, MAIN ROUND: scratch / plain / small at the full
# L=5000 subsample, bidirectional, for ONE seed per job. This is the arm set
# that carries the headline claim and its across-seed error bars.
#
# The data-efficiency curve at L=1000/2000 is a separate, single-seed job --
# scripts/xfer2_datascale.sbatch. Splitting them is deliberate: the curve's
# *shape* needs one seed, while the error bars only matter at the headline
# data size, so the full 3-arms x 3-seeds x 3-sizes factorial (27 runs,
# ~20h) buys little over this staging (13 runs, ~13h). Add seeds at
# whichever L shows the widest gap, once the curve says which that is.
#
# Chain after the matching-seed pretrain job:
#   for S in 0 1 2; do
#     PRE=$(sbatch --parsable scripts/xfer2_pretrain.sbatch $S)
#     sbatch --dependency=afterok:$PRE scripts/xfer2_finetune.sbatch $S
#   done
# The seed is $1 or $SEED (default 0) and MUST match the pretrain job's --
# it selects the init_from checkpoints as well as train.seed.
#
# init_from points at the pretrain run's **last.pt**, not best.pt. Pretrain
# best.pt is selected on clean CROHME val ExpRate, the wrong distribution
# for judging a transfer init -- and for `small` it isn't even the training
# distribution. Round 1's picks landed at epoch 46/60 and 40/60 on that
# basis. Don't change these to best.pt.
#
# lr=4.2e-4 / warmup_steps=100 / batch_size=64 are held exactly as in round
# 1 and are identical across all three arms. The cosine anneals to zero over
# total_steps = epochs * len(train_dl), so a per-arm change to epochs or
# batch_size would silently confound the comparison.
#
# Deliberately no --append-job-id; the seed lives in run_name instead.
#
# If preempted/timed out partway, resubmit with completed arms commented
# out, or --resume against checkpoints/xfer2_ft_<arm>_s<seed>/last.pt.

#SBATCH --job-name=xfer2_ft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --output=xfer2_finetune_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

# ===========================================================================
# Sized from scripts/xfer2_timing.sbatch (job 12501486, 2026-12-08).
#
# FT_STEPS is the finetune budget in optimizer steps, and it is the ONLY
# epoch-ish knob in this round. Epochs are derived from it, so the L=5000
# arms here and the L=1000/2000 arms in xfer2_datascale.sbatch all get the
# same step count and therefore an identical cosine trajectory -- which is
# the thing that must not differ between arms being compared.
#   7900 reproduces round 1 exactly: 100 epochs x 79 batches at L=5000.
#
# Round 1 evidence against raising it: every arm finished at train
# token_acc >= 98.9% and train loss <= 0.035 on 5000 samples -- fully
# memorized -- with best val ExpRate at epochs 57-97. Longer finetuning
# buys more overfitting. The reason last.pt still beat an epoch-57 best.pt
# by 2.04pp is the cosine anneal settling into a flatter minimum, not
# undertraining, so extending FT_STEPS would likely just relocate that
# end-of-schedule effect rather than add to it.
#
# MEASURED, bidirectional, val_exprate_samples=2000, per-epoch median off
# runs/zz_timing_ft_scratch_5k:  23.6s/epoch at 79 batches.
#
# That number is a conservative upper bound, and the probe could NOT
# isolate the bidirectional training cost from it. The reason is visible in
# the probe itself: the L=1000 arm (16 batches) measured 22.2s/epoch
# against this arm's 23.6s at 79 batches. If training dominated, 63 fewer
# batches would have cut ~8s; it cut 1.4s. So per-epoch time here is
# dominated by a fixed cost that does not scale with batches -- the
# per-epoch greedy quick-val, inflated because a 4-epoch model's decoder
# rarely emits EOS and the decode loop therefore runs toward
# max_seq_len=256 instead of stopping near ~25 tokens. Corroborating: the
# in-run final scoring took ~504s on these undertrained models, while the
# probe's eval phase scored a *converged* round-1 checkpoint over 24607
# test samples in 60s.
#   => Early epochs of the real run will cost ~23.6s; later ones should
#      fall toward ~17s as EOS prediction sharpens. Budgeted at 23.6s
#      throughout, so this job should finish early rather than time out.
#   => The bidirectional training multiplier remains the local measurement
#      (1.07x images / 1.04x strokes), not a cluster number.
#
# HME100K val+test (2000 + 24607) final scoring budgeted at 150s for
# beam=5+bidirectional on a converged model, from the probe's 60s greedy
# 24607 pass (bidirectional ~2x; beam width is ~free -- see below).
#
#   per arm: 20 + 100 * 23.6 + 2 * 150 = 2680s
#   3 arms + 180s extra cold start on the first = 8220s = 2.28h
#   --time=03:30:00 is ~1.5x that.
# ===========================================================================
: "${FT_STEPS:=7900}"

SEED="${SEED:-${1:-0}}"
VOCAB=data/processed/vocab_union.json
TRAIN_LIMIT=5000
BATCH_SIZE=64

# ceil(TRAIN_LIMIT / BATCH_SIZE), matching DataLoader's default drop_last=False.
BATCHES=$(( (TRAIN_LIMIT + BATCH_SIZE - 1) / BATCH_SIZE ))
EPOCHS=$(( (FT_STEPS + BATCHES / 2) / BATCHES ))   # round to nearest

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
        run_phase "score ${arm} last.pt on ${split} (beam5+bidir)" \
            uv run python -m hmer_latex.evaluate \
                --checkpoint "checkpoints/${arm}/last.pt" \
                --vocab "$VOCAB" \
                --data-dir "data/processed/${split}" \
                --beam-width 5 --bidirectional \
                --json "runs/${arm}/final_last_${split}.json"
    done
}

# Fail before burning an allocation if a chained dependency didn't produce
# what this job needs -- a missing init_from would otherwise train a
# silently-from-scratch arm mislabelled as plain or small, which looks like
# a result rather than an error.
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
    run_phase "finetune ${arm} (seed ${SEED}, L=${TRAIN_LIMIT}, ${EPOCHS} epochs)" \
        uv run python -m hmer_latex.train \
            --preset "xfer2_ft_${arm}" \
            --set "train.seed=${SEED}" "train.run_name=${run}" \
                  "train.epochs=${EPOCHS}" "data.train_limit=${TRAIN_LIMIT}" \
                  ${extra[@]+"${extra[@]}"}
    score_last "$run"
}

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname)"
log "SEED=${SEED}  L=${TRAIN_LIMIT}  FT_STEPS=${FT_STEPS} -> ${BATCHES} batches x ${EPOCHS} epochs"
log "NOTE: the first arm below may run anomalously slow (cold OS page cache on a fresh node) -- not a regression."

finetune_arm scratch
finetune_arm plain
finetune_arm small

log "All three finetune arms complete for seed ${SEED}. Total elapsed: $(( $(date +%s) - JOB_START ))s"
