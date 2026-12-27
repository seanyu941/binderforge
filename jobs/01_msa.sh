#!/bin/bash
# Stage 1: build the target's multiple sequence alignment.
#
# CPU, hours. Checks the content-addressed cache first: an alignment depends
# only on the sequence and the database version, never on who asked or which
# run wanted it, so a repeat lookup is a symlink instead of a multi-hour job.
source "$(dirname "$0")/_common.sh"
bf_load run.env
bf_core_python
bf_trap msa
bf_mark msa running

KEY="$(bf_py -m binderforge.fold.msa_cli key --run-dir "$RUN_DIR")"
CACHE="${MSA_CACHE_DIR}/${KEY}"
bf_log "msa cache key ${KEY}"

if [[ -f "${CACHE}/DONE" ]]; then
    bf_log "cache hit; restoring from cache instead of aligning"
    bf_py -m binderforge.fold.msa_cli restore --run-dir "$RUN_DIR" --key "$KEY"
    bf_mark msa ok
    trap - EXIT
    exit 0
fi

bf_load_af3
mkdir -p "$RUN_DIR/msa"
bf_py -m binderforge.fold.msa_cli input --run-dir "$RUN_DIR" > "$RUN_DIR/input/target.json"

bf_run_af3 \
    --json_path="$RUN_DIR/input/target.json" \
    --output_dir="$RUN_DIR/msa" \
    --db_dir="${AF3_DB_DIR}" \
    --norun_inference

bf_py -m binderforge.fold.msa_cli store --run-dir "$RUN_DIR" --key "$KEY"
bf_mark msa ok
trap - EXIT
