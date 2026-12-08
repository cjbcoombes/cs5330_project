#!/bin/bash
# Timing probe for the two settings that were off in rounds 0-1 and are
# candidates for round 2: train.bidirectional (BTTR L2R+R2L training) and
# train.beam_width > 1 (final val/test scoring only -- the per-epoch ExpRate
# is hardcoded greedy/L2R in train.py and is NOT affected by beam_width).
#
# Measures, on the actual H200, the two multipliers needed to budget round 2:
#   (1) bidirectional training cost per epoch, vs round 1's measured
#       unidirectional epoch times, on BOTH paths (strokes/CROHME at bs=256
#       and images/HME100K at bs=64 -- the encoder/decoder cost balance
#       differs, so one number does not cover both).
#   (2) eval cost at beam_width 1/3/5 and at 5+bidirectional, on both val
#       splits plus one full HME100K test pass for the absolute constant.
#
# This job has NO prerequisites -- it never needs a pretrain checkpoint
# (both training probes use xfer2_ft_scratch / the xfer2_pre_* presets,
# none of which set init_from) and the eval probes reuse a round-1
# checkpoint that is already on disk. Submit it immediately:
#   sbatch scripts/xfer2_timing.sbatch
#
# Everything it writes is named zz_timing_* and is disposable:
#   rm -rf checkpoints/zz_timing_* runs/zz_timing_*
#
# Accuracy from this job is MEANINGLESS and must not be reported. The
# training probes run 4 epochs, and the eval probes score a checkpoint that
# was trained unidirectionally -- so its R2L head is untrained and the
# --bidirectional fusion will produce garbage predictions. That is fine and
# deliberate: the decode *work* (two batched beam searches over a B*K
# batch) is identical regardless of whether the weights are any good, so
# the timing transfers even though the ExpRate does not.
#
# --- Budget (local MPS measurements, scaled by round 1's H200 numbers) ---
# Measured locally, bidirectional vs unidirectional train_one_epoch:
#   finetune/images  1.07x     pretrain/strokes  1.04x
# One image encode is shared and the second pass is through a 3-layer
# d_model=256 decoder, which is tiny next to the 16-layer DenseNet encoder
# -- hence nearly free. Budgeted at 1.15x here to be conservative; the H200
# ratio is the thing this job exists to confirm.
# Measured locally, eval cost relative to greedy (256 HME100K val samples):
#   beam=3 1.9x    beam=5 3.0x    beam=5+bidir 5.8x
# (5+bidir is ~2x beam=5, as expected: generate() runs _beam_search twice.)
#
#   cold-cache startup (first arm, fresh node)            ~200s
#   pre_plain  4 epochs @ ~17.5s + greedy CROHME scoring   ~110s
#   pre_small  4 epochs @ ~23.5s + greedy CROHME scoring   ~154s
#   ft_scratch L=5000 4 epochs @ ~17.1s + greedy scoring   ~178s
#   ft_scratch L=1000 4 epochs @  ~7.6s + greedy scoring   ~140s
#   eval sweep (incl. one full 24607 greedy test pass)     ~300s
#   total ~1080s = 18min; --time=00:45:00 is ~2.5x that, covering the
#   possibility that the H200 bidirectional ratio is worse than 1.15x or
#   that beam search scales worse than the local 3.0x/5.8x.
#
# 4 epochs, not 2: epoch 1 carries optimizer/cudnn warmup, so three clean
# epoch-to-epoch deltas are needed for a median. Read them off the
# TensorBoard event wall_times (as round 1's real per-epoch numbers were),
# NOT off this log -- the log has no per-epoch timestamps.

#SBATCH --job-name=xfer2_timing
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=00:45:00
#SBATCH --output=xfer2_timing_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

VOCAB=data/processed/vocab_union.json
# Any round-1 checkpoint works -- only the decode cost is being measured.
EVAL_CKPT=checkpoints/xfer_ft_plain/last.pt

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

if [[ ! -f "$EVAL_CKPT" ]]; then
    echo "FATAL: missing '$EVAL_CKPT' -- the eval probes need any existing checkpoint." >&2
    exit 1
fi

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname)"
log "NOTE: first phase pays a cold OS page cache (~200s in round 1). Not a regression."
log "NOTE: all accuracy numbers below are MEANINGLESS -- 4-epoch runs, and an"
log "      untrained R2L head in the --bidirectional eval probes. Timing only."

# -- (1) bidirectional training cost, both data paths -----------------------
# beam_width left at 1 so each run's own end-of-run score_best_checkpoint
# stays cheap; beam cost is measured separately in (2).
train_probe() {
    local name="$1" preset="$2"; shift 2
    run_phase "train ${name}" \
        uv run python -m hmer_latex.train \
            --preset "$preset" \
            --set train.bidirectional=true train.beam_width=1 train.epochs=4 \
                  "train.run_name=zz_timing_${name}" "$@"
}

train_probe pre_plain      xfer2_pre_plain
train_probe pre_small      xfer2_pre_small
train_probe ft_scratch_5k  xfer2_ft_scratch
# L=1000 at the same 4 epochs: isolates the per-epoch cost at 16 batches,
# where round 2's constant-step design would run ~494 epochs and the
# per-epoch greedy quick-val (2000 samples) dominates training compute.
train_probe ft_scratch_1k  xfer2_ft_scratch data.train_limit=1000

# -- (2) eval cost vs beam width and bidirectional fusion -------------------
eval_probe() {
    local name="$1" dir="$2" width="$3" bidir="$4"
    local flags=(--beam-width "$width")
    [[ "$bidir" == "yes" ]] && flags+=(--bidirectional)
    run_phase "eval ${name} ${dir##*/} beam=${width} bidir=${bidir}" \
        uv run python -m hmer_latex.evaluate \
            --checkpoint "$EVAL_CKPT" --vocab "$VOCAB" --data-dir "$dir" \
            "${flags[@]}"
}

# HME100K val (2000): the finetune-side sweep.
eval_probe ft data/processed/hme100k_val 1 no
eval_probe ft data/processed/hme100k_val 3 no
eval_probe ft data/processed/hme100k_val 5 no
eval_probe ft data/processed/hme100k_val 5 yes

# CROHME val (1702): the pretrain-side constant, greedy and worst-case.
eval_probe pre data/processed/crohme_val 1 no
eval_probe pre data/processed/crohme_val 5 yes

# One full HME100K test pass (24607), greedy. Round 2's per-arm final
# scoring cost is this number times the beam/bidir factor measured above --
# cheaper to measure the base constant once than to run 24607 at beam 5.
eval_probe ft data/processed/hme100k_test 1 no

log "Timing probe complete. Total elapsed: $(( $(date +%s) - JOB_START ))s"
log "Per-epoch times: read TensorBoard wall_time deltas under runs/zz_timing_*,"
log "  not this log. Then: rm -rf checkpoints/zz_timing_* runs/zz_timing_*"
