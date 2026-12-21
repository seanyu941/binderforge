#!/bin/bash
# Stage 3, Modal variant: a 1-CPU proxy job that spawns Modal work and waits.
#
# Why a proxy rather than a Modal "scheduler": Modal has no afterok. Wrapping
# it in a Slurm job keeps the dependency graph identical, so stage 4 still
# depends on stage 3 and the pipeline is still submit-and-log-off.
#
# REQUIRES outbound network from compute nodes. Check before relying on it:
#   srun --partition devel --time 5:00 curl -sS -o /dev/null -w '%{http_code}\n' \
#        https://api.modal.com
source "$(dirname "$0")/_common.sh"
bf_load design.env
bf_core_python
bf_trap design
bf_mark design running

if [[ "${DESIGN_BACKEND}" != "modal" ]]; then
    echo "design.env says backend=${DESIGN_BACKEND}, but this is the Modal script" >&2
    exit 78
fi

bf_log "modal proxy: spawning design work for run ${BINDERFORGE_RUN_ID}"
bf_py -m binderforge.design.modal_proxy --run-dir "$RUN_DIR"

bf_mark design ok
trap - EXIT
