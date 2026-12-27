#!/bin/bash
# Stage 6: fold each target+binder complex with AF3. GPU, one task per candidate.
# This stage dominates the cost of the whole pipeline.
source "$(dirname "$0")/_common.sh"
bf_load screen.env
bf_core_python
bf_trap fold
bf_mark fold running
bf_load_af3

TASK_ID="${BF_TASK_ID:-0}"
# The whole stage's task count, not this submission's: a resumed array covers
# only the indices that were missing, so BF_TASK_COUNT would be smaller and no
# task would ever conclude the stage was done.
N_CANDIDATES="$(bf_py -m binderforge.fold.screen_cli count --run-dir "$RUN_DIR")"
JOB_JSON="$(bf_py -m binderforge.fold.screen_cli path --run-dir "$RUN_DIR" --index "$TASK_ID")"

# No candidate for this task. The array size is fixed at submit time, before
# triage has run, so it is an upper bound -- min(screen_top, n_designs) -- and
# the surplus tasks are the last ones. This is the normal result of triage
# filtering anything, not a failure: treating it as one marked the whole run
# FAILED after every real candidate had folded and scored. An absent or empty
# joblist still fails, inside screen_cli.
if [[ -z "$JOB_JSON" ]]; then
    bf_log "task ${TASK_ID}: no candidate at this index (triage kept fewer than the array was sized for); nothing to fold"
    # Marked ok, not skipped: there is nothing here for a resume to retry, and
    # a surplus index left unmarked would be re-queued on every resume forever.
    bf_mark_task ok "no candidate at this index"
    bf_stage_done_when_all_tasks_are "$N_CANDIDATES"
    trap - EXIT
    exit 0
fi

bf_log "folding task ${TASK_ID}: ${JOB_JSON}"

bf_run_af3 \
    --json_path="${JOB_JSON}" \
    --output_dir="$RUN_DIR/fold" \
    --db_dir="${AF3_DB_DIR}" \
    --model_dir="${AF3_MODEL_DIR}" \
    --norun_data_pipeline

bf_mark_task ok
bf_stage_done_when_all_tasks_are "$N_CANDIDATES"
trap - EXIT
