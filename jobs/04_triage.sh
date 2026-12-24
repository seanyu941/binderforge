#!/bin/bash
# Stage 4: score every design and keep the best SCREEN_TOP.
#
# CPU only, seconds. Runs in the CORE environment -- triage is pure pandas and
# must never need a GPU, because it is the part you will re-run most while
# tuning selection.
source "$(dirname "$0")/_common.sh"
bf_load design.env
bf_core_python
bf_trap triage
bf_mark triage running

bf_log "triage: selecting up to ${SCREEN_TOP} candidates"
# The count is read from the contract by triage_cli itself -- this line only
# puts it in the log, so an operator can see the arm was asked for.
if [[ "${N_CONTROLS:-0}" != "0" ]]; then
    bf_log "triage: plus ${N_CONTROLS} scrambled controls"
fi
bf_py -m binderforge.design.triage_cli --run-dir "$RUN_DIR"

bf_mark triage ok
trap - EXIT
