#!/bin/bash
# Stage 6: fold each target+binder complex with AF3. GPU, one task per candidate.
# This stage dominates the cost of the whole pipeline.
source "$(dirname "$0")/_common.sh"
bf_load screen.env
bf_core_python
bf_trap fold
bf_mark fold running
bf_load_af3

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
JOB_JSON="$(bf_py -m binderforge.fold.screen_cli path --run-dir "$RUN_DIR" --index "$TASK_ID")"
bf_log "folding task ${TASK_ID}: ${JOB_JSON}"

run_alphafold.py \
    --json_path="${JOB_JSON}" \
    --output_dir="$RUN_DIR/fold" \
    --db_dir="${AF3_DB_DIR}" \
    --model_dir="${AF3_MODEL_DIR}" \
    --norun_data_pipeline

if [[ "${TASK_ID}" == "${SLURM_ARRAY_TASK_MAX:-$TASK_ID}" ]]; then
    bf_mark fold ok
fi
trap - EXIT
