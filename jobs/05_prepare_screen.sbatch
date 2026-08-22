#!/bin/bash
# Stage 5: turn the candidate FASTAs into one AF3 complex JSON per candidate.
#
# Planned and materialised separately on purpose: Slurm needs the array size at
# submit time, but the complex JSONs need the target's MSA, which stage 1 has
# not produced yet. The candidate COUNT is known immediately; only the file
# CONTENTS are blocked.
source "$(dirname "$0")/_common.sh"
bf_load screen.env
bf_core_python
bf_trap prepare
bf_mark prepare running

bf_py -m binderforge.fold.screen_cli materialize --run-dir "$RUN_DIR"

bf_mark prepare ok
trap - EXIT
