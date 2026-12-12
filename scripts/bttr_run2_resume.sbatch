#!/bin/bash
# Resumes bttr_run2_12626306, which was submitted on a GPU too slow to
# finish train.epochs=500 within the 04:00:00 time limit. Same sbatch
# config as scripts/bttr_run2.sbatch (see that file for the preset
# rationale); the only difference is --resume plus pinning
# train.run_name to the original job's run name instead of
# --append-job-id, so this job continues writing to
# checkpoints/bttr_run2_12626306/ and runs/bttr_run2_12626306/ rather
# than starting a fresh checkpoint/log directory.
#
# Submit with: sbatch scripts/bttr_run2_resume.sbatch
# If this one also gets preempted/times out before finishing, resubmit
# again pointing --resume at checkpoints/bttr_run2_12626306/last.pt
# (it's overwritten in place by save_checkpoint, so the path doesn't
# change between resumes).

#SBATCH --job-name=bttr_run2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=bttr_run2_resume_%j.log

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
log "resuming run bttr_run2_12626306 from checkpoints/bttr_run2_12626306/last.pt"

run_phase "resume bttr_run2" \
    uv run python -m hmer_latex.train --preset bttr_run2 \
        --set train.epochs=500 train.run_name=bttr_run2_12626306 \
        --resume checkpoints/bttr_run2_12626306/last.pt

log "bttr_run2 complete. Total elapsed: $(( $(date +%s) - JOB_START ))s"
