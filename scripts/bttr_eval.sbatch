#!/bin/bash
# Comparable eval of bttr_run1_scratch3 (unidirectional, despite the name --
# see src/hmer_latex/config.py's bttr_run2 preset comment) against
# bttr_run2 (actually bidirectional), both at beam_width=5 on CROHME
# val+test, so the two numbers differ only in the thing being tested (the
# BTTR decoder), not in decode budget.
#
# IMPORTANT asymmetry, intentional: --bidirectional is passed for bttr_run2
# only, not for bttr_run1_scratch3. bttr_run1_scratch3 was trained with
# train.bidirectional=false, so it never learned an R2L decoding direction
# -- its <sos_r2l> path exists in the vocab but was never trained on (see
# HMERModel.forward_bidirectional vs. the plain forward() bttr_run1 used).
# Fusing that untrained path at eval time would not measure "bttr_run1_scratch3
# with bidirectional fusion"; it would measure noise from a random decoder
# head, which is a worse number for a reason that has nothing to do with the
# comparison this eval is for. beam_width=5 is still applied to both, since
# that part (how much search effort per decode) is decode budget and is
# comparable regardless of direction.
#
# Usage:
#   sbatch scripts/bttr_eval.sbatch <bttr_run2_checkpoint_dir>
# e.g., after scripts/bttr_run2.sbatch finishes as job 12345678:
#   sbatch scripts/bttr_eval.sbatch bttr_run2_12345678
# RUN2 (env var) works the same as the positional arg.
#
# bttr_run1_scratch3's checkpoint dir is hardcoded below since that run
# already exists and its name is fixed -- see checkpoints/bttr_run1_scratch3_12368262.

#SBATCH --job-name=bttr_eval
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=bttr_eval_%j.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

RUN1=bttr_run1_scratch3_12368262
RUN2="${RUN2:-${1:-}}"
VOCAB=data/processed/vocab.json

if [[ -z "$RUN2" ]]; then
    echo "FATAL: need the bttr_run2 checkpoint dir name, e.g.:" >&2
    echo "  sbatch scripts/bttr_eval.sbatch bttr_run2_<jobid>" >&2
    exit 1
fi
for run in "$RUN1" "$RUN2"; do
    if [[ ! -f "checkpoints/${run}/best.pt" ]]; then
        echo "FATAL: missing checkpoints/${run}/best.pt" >&2
        exit 1
    fi
done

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

# $1 = checkpoint run dir, $2 = "true"/"false" for --bidirectional
score() {
    local run="$1" bidir="$2"
    local extra=()
    local tag="beam5"
    if [[ "$bidir" == "true" ]]; then
        extra=(--bidirectional)
        tag="beam5+bidir"
    fi
    for split in crohme_val crohme_test; do
        run_phase "score ${run} best.pt on ${split} (${tag})" \
            uv run python -m hmer_latex.evaluate \
                --checkpoint "checkpoints/${run}/best.pt" \
                --vocab "$VOCAB" \
                --data-dir "data/processed/${split}" \
                --beam-width 5 "${extra[@]}" \
                --json "runs/${run}/final_best_${split}.json"
    done
}

log "Job ${SLURM_JOB_ID:-local} starting on $(hostname)"
log "RUN1=${RUN1} (unidirectional, beam5 only)  RUN2=${RUN2} (bidirectional, beam5+bidir)"

score "$RUN1" false
score "$RUN2" true

log "Both evals complete. Total elapsed: $(( $(date +%s) - JOB_START ))s"
