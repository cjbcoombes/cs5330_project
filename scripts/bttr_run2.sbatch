#!/bin/bash
# bttr_run1 corrected: bttr_run1 (see scripts/bttr_run1.sbatch and the
# bttr_run2 preset comment in src/hmer_latex/config.py) was never actually
# bidirectional despite the name -- no preset in rounds 0-1 set
# train.bidirectional. This run uses the bttr_run2 preset, which is
# identical to bttr_run1 except train.bidirectional=true, so that a
# bttr_run1_scratch3-vs-bttr_run2 comparison isolates the BTTR decoder's
# contribution rather than confounding it with an architecture or data
# change.
#
# beam_width is left at 1 (greedy) here on purpose -- per the cost note in
# config.py, bidirectional *training* is cheap (~1.07x) but beam_width only
# matters for the final scoring pass, so there's no reason to pay beam-5
# cost during training. scripts/bttr_eval.sbatch applies beam_width=5 to
# both this checkpoint and bttr_run1_scratch3's afterward, so the beam-5
# comparison happens at eval time, under identical settings for both runs.
#
# train.epochs=500 matches bttr_run1_scratch3's actual epoch count (read off
# its log's "epoch N/500" lines), not bttr_run1's preset default of 60 --
# epoch count is a training-budget confound just like architecture, so it
# has to match for the comparison to mean anything.
#
# Submit with: sbatch scripts/bttr_run2.sbatch
# If preempted/timed out, resubmit pointing --resume at
# checkpoints/bttr_run2_<jobid>/last.pt instead of relying on --append-job-id.

#SBATCH --job-name=bttr_run2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=bttr_run2_%j.log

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
log "preset=bttr_run2 (bidirectional=true, beam_width=1), train.epochs=500"

run_phase "train bttr_run2" \
    uv run python -m hmer_latex.train --preset bttr_run2 \
        --set train.epochs=500 \
        --append-job-id

log "bttr_run2 complete. Total elapsed: $(( $(date +%s) - JOB_START ))s"
