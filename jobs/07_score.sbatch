#!/bin/bash
# Stage 7: collect confidence metrics, join to the ledger, write ranked output.
#
# Depends on stage 6 with afterany, not afterok: at 128 array tasks a couple
# will die to node problems, and two dead tasks must not hide 126 good results.
source "$(dirname "$0")/_common.sh"
bf_load screen.env
bf_core_python
bf_trap score
bf_mark score running

bf_py -m binderforge.fold.score_cli --run-dir "$RUN_DIR"

bf_mark score ok
trap - EXIT
