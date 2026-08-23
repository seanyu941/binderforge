#!/bin/bash
# Stage 2: fold the target alone. Optional, and a sibling of stage 3 rather
# than a link in the chain -- the screen needs the MSA, not the apo structure.
source "$(dirname "$0")/_common.sh"
bf_load run.env
bf_trap apo
bf_mark apo running
bf_load_af3

run_alphafold.py \
    --json_path="$RUN_DIR/msa/${BINDERFORGE_RUN_ID}/${BINDERFORGE_RUN_ID}_data.json" \
    --output_dir="$RUN_DIR/predict" \
    --db_dir="${AF3_DB_DIR}" \
    --model_dir="${AF3_MODEL_DIR}" \
    --norun_data_pipeline

bf_mark apo ok
trap - EXIT
