#!/bin/bash
# Stage 3: generate binders. One array task = one batch of designs.
#
# Runs in the DESIGN environment (torch/flash-attn), which is why this is the
# only job script that activates a conda env or an Apptainer image.
#
# Model loading is the dominant per-task overhead on Slurm -- a fresh process
# reloads several GB every task, where Modal would reuse a warm container. That
# is why batch_size matters more here than it does on Modal.
source "$(dirname "$0")/_common.sh"
bf_load design.env
bf_trap design
bf_mark design running

TASK_ID="${BF_TASK_ID:-0}"
bf_log "design task ${TASK_ID} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

export HF_HOME
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ "${DESIGN_DETERMINISTIC:-0}" == 1 ]]; then
    # Python's hash seed is fixed before the interpreter starts, so it cannot
    # be set from inside it -- and set ordering follows from it.
    export PYTHONHASHSEED=0
    bf_log "deterministic run: PYTHONHASHSEED=0, deterministic kernels demanded"
fi
export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
export TORCHINDUCTOR_SHAPE_PADDING=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${BF_CPUS:-1}"

bf_activate_design_env

if ! bf_python -m binderforge.design.worker \
        --run-dir "$RUN_DIR" \
        --task-id "$TASK_ID"; then
    bf_fail design "design worker failed on task ${TASK_ID} ($(hostname)). log: $(bf_logfile)"
fi

# This task is done. Per-index, so `binderforge resume` can re-queue the
# tasks that are missing and only those.
bf_mark_task ok

# Only the last task marks the stage complete; the scheduler's afterok on the
# array already means "every task succeeded", so this is for `status`.
if (( TASK_ID + 1 == ${BF_TASK_COUNT:-$((TASK_ID + 1))} )); then
    bf_mark design ok
fi
trap - EXIT
