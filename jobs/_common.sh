# Sourced by every job script. Not executable, not a stage.
#
# The contract: a job script takes ONE argument, a run directory, and reads its
# settings from a .env file inside it. It never looks at $PWD, never scans for
# "the latest" anything, and never has a protein name typed into it.
#
# It also never trusts $PATH to find Python. Slurm exports the submitting
# environment by default, so every module loaded on the login node follows the
# job to the compute node -- and an EasyBuild Python module will happily win
# over your conda env, producing:
#
#   /apps/software/2024a/.../Python/3.12.3/bin/python: Error while finding
#   module specification for 'binderforge.design.worker'
#   (ModuleNotFoundError: No module named 'binderforge')
#
# So interpreters are resolved to absolute paths: the core one is recorded at
# submit time by the process that knows which it is (BINDERFORGE_PYTHON), and
# the design one comes from $CONDA_PREFIX after activation.
set -euo pipefail

RUN_DIR="${1:-}"
if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
    echo "usage: $0 <run_dir>" >&2
    exit 64
fi
RUN_DIR="$(cd "$RUN_DIR" && pwd)"

# Repo root from this file's own location, not $PWD or $0 -- this file is
# sourced, so $0 is the calling script.
BF_JOBS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BF_REPO="$(cd "$BF_JOBS_DIR/.." && pwd)"
BF_PY=""

# Exit codes, following sysexits.h so `sacct ... ExitCode` alone is
# informative. Previously everything non-obvious was 78, which made an
# xformers crash and a missing conda env indistinguishable from a job table.
readonly BF_EX_USAGE=64        # wrong arguments to the job script
readonly BF_EX_DATAERR=65      # a contract file is missing or unreadable
readonly BF_EX_UNAVAILABLE=69  # a module, env or interpreter could not be loaded
readonly BF_EX_SOFTWARE=70     # the stage's own program failed (see the log)
readonly BF_EX_CONFIG=78       # the run is configured inconsistently

# ------------------------------------------------------------ where am I?
# Each scheduler backend exports these before running a stage, and stage
# scripts read nothing scheduler-specific. Array tasks only: BF_TASK_ID (the
# 0-based index) and BF_TASK_COUNT (tasks in the array).
#   BF_SCHEDULER  slurm | local          BF_JOB_ID    the job's id (the array's)
#   BF_CPUS       CPUs for this task     BF_LOG_FILE  where its stderr is going
# One fallback, for a stage started under Slurm by anything but binderforge's
# own wrapper: without it every array task would silently run as task 0.
if [[ -z "${BF_TASK_ID:-}" && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    BF_TASK_ID="$SLURM_ARRAY_TASK_ID"
    BF_TASK_COUNT="${SLURM_ARRAY_TASK_COUNT:-}"
fi

# `-Iseconds`, not `-Is`: GNU date accepts both, BSD date (macOS) only the
# long form, and every marker write goes through here.
bf_log() { echo "[binderforge $(date -Iseconds)] $*"; }

bf_load() {
    # Load one contract file. `set -u` is safe: write_env_file always emits a
    # value, using '' for None.
    local f="$RUN_DIR/$1"
    [[ -f "$f" ]] || { echo "missing contract: $f" >&2; exit "$BF_EX_DATAERR"; }
    # shellcheck disable=SC1090
    source "$f"
}

bf_mark() {
    # bf_mark <stage> <ok|failed|running> [reason...]
    # The reason is written into the marker so `binderforge status` can show
    # it. Without it a failure is a bare marker file and the user has to go
    # hunting through per-task logs for a message the job already had.
    local d="$RUN_DIR/status" stage="$1" state="$2"
    shift 2 || true
    mkdir -p "$d"

    # FAILURE IS STICKY. Every task of an array writes to the same marker, so
    # without this, task 6 starting up erases the failure task 5 just recorded,
    # and the "last" task marking ok erases everything. A 500-design run
    # reported "design RUNNING" while its tasks were dying.
    #   failed  -> always wins
    #   ok      -> only if nothing has failed
    #   running -> only if the stage has not already finished either way
    case "$state" in
        failed) : ;;
        ok)      [[ -e "$d/$stage.failed" ]] && return 0 ;;
        running) [[ -e "$d/$stage.failed" || -e "$d/$stage.ok" ]] && return 0 ;;
    esac

    rm -f "$d/$stage.ok" "$d/$stage.failed" "$d/$stage.running"
    {
        date -Iseconds
        # An `if`, NOT `[[ ... ]] && printf`. With no reason the test is false,
        # the && short-circuits, and the compound command returns 1 -- which
        # under `set -e` silently kills the caller on its second line, with an
        # empty .err because set -e prints nothing. Every stage calls
        # `bf_mark <stage> running`, so that bug took out the whole pipeline.
        if [[ $# -gt 0 ]]; then
            printf '%s\n' "$*"
        fi
    } > "$d/$stage.$state"
    return 0
}

bf_mark_task() {
    # bf_mark_task <ok|failed> [reason...]
    # Per-ARRAY-TASK marker: status/tasks/<stage>/<index>.<ok|failed>, where
    # <stage> is BF_STAGE and <index> is BF_TASK_ID. A no-op outside an array.
    #
    # This is what `binderforge resume` reads. The stage marker cannot serve:
    # it is one file for the whole array, so it says "something failed", never
    # which index -- and re-queueing a 128-task fold because one task died is
    # the expense resume exists to avoid.
    #
    # NOT STICKY, unlike bf_mark, and the inversion is deliberate. bf_mark is
    # sticky because every task of an array writes to the SAME file, so a late
    # task marking ok would erase an earlier task's failure. Here each index
    # has its own file with one writer per attempt, so stickiness buys nothing
    # and costs the whole feature: a task re-queued by resume could never
    # record the success that clears it.
    local state="$1" idx="${BF_TASK_ID:-}" stage="${BF_STAGE:-}"
    shift || true
    [[ -n "$idx" && -n "$stage" ]] || return 0
    local d="$RUN_DIR/status/tasks/$stage"
    mkdir -p "$d"
    local other
    for other in ok failed; do
        [[ "$other" == "$state" ]] || rm -f "$d/$idx.$other"
    done
    {
        date -Iseconds
        if [[ $# -gt 0 ]]; then
            printf '%s\n' "$*"
        fi
    } > "$d/$idx.$state"
    return 0
}

bf_stage_done_when_all_tasks_are() {
    # bf_stage_done_when_all_tasks_are <expected>
    # Mark the stage ok once every one of <expected> indices has recorded ok.
    #
    # This replaces "the highest index marks the stage complete". That was
    # index arithmetic -- TASK_ID + 1 == BF_TASK_COUNT -- and a RESUMED array
    # breaks it twice over: --array=3,17,90 has a count of 3 and no index 2,
    # so no task ever satisfies it, and the stage would stay failed forever
    # after a successful resume. Counting markers works for a dense array, a
    # sparse one, and tasks finishing in any order.
    #
    # <expected> is the whole stage's task count, which is not BF_TASK_COUNT
    # on a resume: that is how many tasks THIS submission has.
    local expected="$1" stage="${BF_STAGE:-}" d
    [[ -n "$stage" && -n "$expected" ]] || return 0
    d="$RUN_DIR/status/tasks/$stage"
    local have
    have="$(find "$d" -maxdepth 1 -name '*.ok' 2>/dev/null | wc -l | tr -d ' ')"
    if (( have >= expected )); then
        bf_log "stage ${stage}: ${have} of ${expected} tasks ok"
        bf_mark "$stage" ok
    fi
    return 0
}

bf_fail() {
    # bf_fail <stage> <message...>  -- record, print, and exit non-zero.
    local stage="$1"; shift
    bf_mark "$stage" failed "$*"
    bf_mark_task failed "$*"
    echo "[binderforge] $*" >&2
    # Always EX_SOFTWARE: bf_fail means the stage's own program failed. ($2 is
    # the second WORD of the message, not a code -- do not read it as one.)
    exit "$BF_EX_SOFTWARE"
}

bf_explain_exit() {
    # Turn an exit code into a cause. A job killed by the OOM killer or by
    # Slurm leaves no traceback at all -- the log simply stops mid-line -- so
    # "exit 137" on its own sends you looking for a bug that is not there.
    case "$1" in
        0)   echo "" ;;
        69)  echo "an environment could not be loaded (conda env, cluster \
module, or interpreter) -- see the message above in the log" ;;
        70)  echo "the stage's own program failed -- the traceback is above in \
this log, not in the scheduler's accounting" ;;
        137) echo "killed (SIGKILL) -- almost always out of MEMORY, or a cancel. \
$( [[ "${BF_SCHEDULER:-}" == slurm ]] && echo "Check 'sacct -j ${BF_JOB_ID:-<job>} \
--format=JobID,State,MaxRSS,ReqMem'. ")Raise BINDERFORGE_DESIGN_MEM, or set \
BINDERFORGE_DESIGN_USE_SCALING_CRITICS=0." ;;
        143) echo "terminated (SIGTERM) -- usually the scheduler's time limit. \
Raise BINDERFORGE_DESIGN_TIME." ;;
        124) echo "timed out" ;;
        64)  echo "bad arguments to the job script" ;;
        65)  echo "a contract file was missing from the run directory" ;;
        78)  echo "the run is configured inconsistently -- see the message \
above in the log" ;;
        *)   echo "" ;;
    esac
}

bf_logfile() {
    # Where this task's stderr is going, so a marker can point at it precisely
    # instead of saying "check the logs". The backend names the log file, so
    # the backend says where it is.
    echo "${BF_LOG_FILE:-}"
}

bf_trap() {
    # Mark the stage failed on any unexpected exit, so `status` shows the truth
    # instead of a stage stuck at "running" forever. Records the exit code, the
    # host, and the log path -- enough to act on without opening anything.
    #
    # EXCEPT when the job was told to stop. A preempted task (Slurm requeue,
    # a Kubernetes eviction) gets SIGTERM and runs again later; marking the
    # stage failed would be STICKY, so the rerun's success could never clear
    # it and a run that finished would report failed forever. From in here a
    # preemption, a time limit and a cancel all look the same -- SIGTERM --
    # and only the scheduler knows whether the task will run again. So a
    # signal is recorded as an interruption, not a failure, and `binderforge
    # status` asks the scheduler how the job actually ended.
    local stage="$1"
    # Every stage script calls bf_trap as one of its first lines, so this is
    # where BF_STAGE comes from: bf_mark_task can then take the stage from the
    # environment instead of from an argument each call site has to remember.
    BF_STAGE="$stage"
    export BF_STAGE
    BF_INTERRUPTED=""
    local sig
    for sig in TERM INT HUP; do
        # shellcheck disable=SC2064  # expand stage and sig now
        trap "bf_interrupted '$stage' $sig" "$sig"
    done
    trap 'rc=$?; if [[ $rc -ne 0 && -z "${BF_INTERRUPTED:-}" ]]; then
              # The per-task marker: THIS index failed whatever its
              # siblings did, and resume needs to know precisely that.
              # Guarded the same way as the stage marker below, and for the
              # same reason -- bf_fail has already recorded why, and "exit 70"
              # is a worse answer than "design worker failed on task 4".
              if [[ ! -s "$RUN_DIR/status/tasks/'"$stage"'/${BF_TASK_ID:-none}.failed" ]]; then
                  bf_mark_task failed "exit $rc on $(hostname). log: $(bf_logfile)"
              fi
              if [[ ! -s "$RUN_DIR/status/'"$stage"'.failed" ]]; then
                  bf_mark '"$stage"' failed                       "exit $rc on $(hostname)${BF_TASK_ID:+ (task $BF_TASK_ID)}. log: $(bf_logfile)"
              fi
          fi; exit $rc' EXIT
}

bf_interrupted() {
    # bf_interrupted <stage> <signal> -- record that this task was stopped,
    # and exit 128+signal. Appended, one line per interruption, to
    # status/<stage>.interrupted: informational, never sticky, and invisible
    # to the ok/failed/running markers (runs.py reads only those three).
    local stage="$1" sig="$2" code
    BF_INTERRUPTED="$sig"
    case "$sig" in TERM) code=143 ;; INT) code=130 ;; HUP) code=129 ;; *) code=143 ;; esac
    mkdir -p "$RUN_DIR/status"
    printf '%s %s task=%s host=%s attempt=%s log=%s\n' \
        "$(date -Iseconds)" "SIG$sig" "${BF_TASK_ID:-none}" "$(hostname)" \
        "${SLURM_RESTART_COUNT:-0}" "$(bf_logfile)" \
        >> "$RUN_DIR/status/$stage.interrupted"
    echo "[binderforge] SIG$sig: stopping. Recorded as an interruption, not a" \
         "failure: the scheduler decides whether this task runs again." >&2
    exit "$code"
}

# --------------------------------------------------------------- interpreters

bf_verify_import() {
    # bf_verify_import <python> <label>
    # Fail here, loudly, rather than three lines later with a bare
    # ModuleNotFoundError that does not say which environment was wrong.
    local py="$1" label="$2"
    if ! "$py" -c "import binderforge" 2>/dev/null; then
        cat >&2 <<MSG
[binderforge] cannot import binderforge with the ${label} interpreter:
    ${py}
    PYTHONPATH=${PYTHONPATH:-<unset>}

Usually one of:
  * binderforge is not installed in that environment:
        conda activate <env> && pip install -e "${BF_REPO}"
  * a module loaded on the login node followed the job here and shadowed it.
    Slurm exports the submitting environment by default; try 'module purge'
    before submitting, or sbatch --export=NONE.
MSG
        exit "$BF_EX_UNAVAILABLE"
    fi
}

bf_core_python() {
    # The interpreter that queued this run, recorded at submit time. Absolute,
    # so nothing on the compute node can redirect it.
    local py="${BINDERFORGE_PYTHON:-}"
    if [[ -z "$py" || ! -x "$py" ]]; then
        py="$(command -v python3 || command -v python || true)"
        [[ -n "$py" ]] || { echo "[binderforge] no python found" >&2; exit "$BF_EX_UNAVAILABLE"; }
        bf_log "BINDERFORGE_PYTHON unset or missing; falling back to $py"
    fi
    # REPLACE PYTHONPATH, do not extend it. An inherited PYTHONPATH from a
    # cluster module splices a read-only /apps site-packages onto sys.path, so
    # imports silently resolve to whatever version that tree happens to hold
    # instead of the environment we chose. The core stages need only
    # binderforge and its own dependencies, all of which live in the
    # interpreter's own prefix.
    if [[ -n "${PYTHONPATH:-}" ]]; then
        bf_log "dropping inherited PYTHONPATH: ${PYTHONPATH}"
    fi
    export PYTHONPATH="${BF_REPO}/src"
    export PYTHONNOUSERSITE=1
    bf_verify_import "$py" "core"
    BF_PY="$py"
    bf_log "core interpreter: $BF_PY"
}

bf_use_provider() {
    # How this site makes software available -- environment modules, a plain
    # PATH -- lives in jobs/providers/<name>.sh, never here. A contract written
    # before providers existed has no BF_PROVIDER; every such run used modules.
    local name="${BF_PROVIDER:-lmod}"
    local file="${BF_JOBS_DIR}/providers/${name}.sh"
    [[ -f "$file" ]] || {
        echo "[binderforge] unknown provider '${name}'. Available:" \
             "$(cd "${BF_JOBS_DIR}/providers" && ls -- *.sh | sed 's/\.sh$//' | tr '\n' ' ')" >&2
        echo "  Set BINDERFORGE_CLUSTER_PROVIDER (see jobs/providers/README.md)." >&2
        exit "$BF_EX_CONFIG"; }
    # shellcheck source=/dev/null
    source "$file"
}

bf_activate_design_env() {
    # The design environment is separate from everything else: torch 2.8 +
    # cu128 + compiled flash-attn cannot share an environment with AF3's JAX.
    #
    # The provider goes first: it makes the tool for DESIGN_ENV_MODE reachable
    # and clears whatever the submitting shell left behind that could shadow
    # the environment. Everything after it is the same on every site.
    bf_use_provider
    bf_provider_activate_design

    case "${DESIGN_ENV_MODE:-conda}" in
        conda)
            command -v conda >/dev/null 2>&1 || {
                echo "[binderforge] conda not found on PATH after the '${BF_PROVIDER:-lmod}'" \
                     "provider prepared the environment." >&2
                echo "  Set BINDERFORGE_DESIGN_ENV_MODE=apptainer, or fix the provider." >&2
                exit "$BF_EX_UNAVAILABLE"
            }
            eval "$(conda shell.bash hook)"
            # activate.d hooks are not written with `set -u` in mind: the
            # conda-forge cuda-nvcc hook appends to NVCC_PREPEND_FLAGS without
            # defaulting it, which is fatal under nounset.
            export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
            export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
            set +u
            conda activate "${DESIGN_CONDA_ENV}" || {
                echo "[binderforge] could not activate '${DESIGN_CONDA_ENV}'." >&2
                echo "  Build it first; see docs/installation.md." >&2
                exit "$BF_EX_UNAVAILABLE"
            }
            set -u
            [[ -n "${CONDA_PREFIX:-}" ]] || {
                echo "[binderforge] conda activate left CONDA_PREFIX unset" >&2
                exit "$BF_EX_UNAVAILABLE"; }
            BF_PY="${CONDA_PREFIX}/bin/python"
            [[ -x "$BF_PY" ]] || { echo "[binderforge] no interpreter at $BF_PY" >&2
                exit "$BF_EX_UNAVAILABLE"; }
            ;;
        apptainer)
            command -v apptainer >/dev/null 2>&1 || {
                echo "[binderforge] apptainer not found on PATH after the" \
                     "'${BF_PROVIDER:-lmod}' provider prepared the environment." >&2
                exit "$BF_EX_UNAVAILABLE"; }
            [[ -f "${DESIGN_SIF}" ]] || {
                echo "[binderforge] container image not found: ${DESIGN_SIF}" >&2
                exit "$BF_EX_UNAVAILABLE"; }
            BF_PY=""   # bf_python dispatches through apptainer instead
            ;;
        none)
            BF_PY="$(command -v python3 || command -v python)"
            ;;
        *) echo "unknown DESIGN_ENV_MODE: ${DESIGN_ENV_MODE}" >&2
           exit "$BF_EX_CONFIG" ;;
    esac

    export PYTHONNOUSERSITE=1
    # Same reasoning as bf_core_python: replace, never extend. The provider
    # may already have cleared most of it, but conda activate does not touch
    # PYTHONPATH and an inherited one would outrank the design environment.
    export PYTHONPATH="${BF_REPO}/src"
    if [[ -n "$BF_PY" ]]; then
        bf_log "design interpreter: $BF_PY"
        bf_verify_import "$BF_PY" "design"
    fi
}

bf_step() {
    # Run a stage's program as its own Slurm job step, so that a time limit
    # (or a cancel) reaches the PROGRAM. Measured on a Slurm 25.11.9 site
    # (docs/hpc.md, docs/sites/):
    # at a time limit Slurm signals a step's own process, and the batch
    # script's foreground child is not signalled at all. Bash defers its trap
    # until that child exits, so the stage ran on until SIGKILL, 30 s later,
    # and recorded nothing. As a step, the program gets SIGTERM, ends, and
    # the stage's trap runs within KillWait. Wrapping the whole stage
    # script in srun instead was also measured, and does not work: the step's
    # process is then the stage's bash, and its foreground program is again
    # left unsignalled.
    #
    # --cpus-per-task is passed explicitly: srun's inheritance of it from the
    # allocation has changed between Slurm releases (it inherits on 25.11).
    # GPUs need nothing -- a step sees the job's GPU (measured: same UUID).
    #
    # Off outside Slurm, and off for a contract written before this existed
    # (BF_SRUN unset): such a run was queued expecting the old behaviour.
    if [[ "${BF_SCHEDULER:-}" == slurm && "${BF_SRUN:-0}" == 1 ]] \
            && command -v srun >/dev/null 2>&1; then
        srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-1}" "$@"
    else
        "$@"
    fi
}

bf_python() {
    # Run python in the DESIGN environment.
    if [[ "${DESIGN_ENV_MODE:-conda}" == "apptainer" ]]; then
        bf_step apptainer exec --nv --bind "${BF_REPO}","${RUN_DIR}" "${DESIGN_SIF}" python "$@"
    else
        bf_step "$BF_PY" "$@"
    fi
}

bf_py() {
    # Run python in the CORE environment. Call bf_core_python first.
    [[ -n "$BF_PY" ]] || { echo "[binderforge] bf_core_python was not called" >&2; exit 70; }
    bf_step "$BF_PY" "$@"
}

bf_load_af3() {
    # The provider makes AF3 runnable and fills AF3_DB_DIR if it can discover
    # it; whatever it is, the databases must be known by now.
    bf_use_provider
    bf_provider_load_af3
    [[ -n "${AF3_DB_DIR:-}" ]] || { echo "no AF3 database directory" >&2
        exit "$BF_EX_CONFIG"; }
    export AF3_DB_DIR
}

bf_count_af3_load() {
    # One file per AF3 process that loads the model parameters, so stage 7 can
    # report how many times a run paid that cost. A file rather than a line in
    # a shared log: fold tasks run concurrently, and ten of them appending to
    # one file is a question nobody should have to think about. A file rather
    # than counting lines in the stage logs: the backend names those files, so
    # only the backend knows where they are.
    #
    # Not a marker -- nothing reads it to decide anything. It is a tally.
    local stage="${BF_STAGE:-unknown}" d
    d="$RUN_DIR/status/af3_loads"
    mkdir -p "$d" 2>/dev/null || return 0
    : > "$d/${stage}.${BF_TASK_ID:-0}.$$" 2>/dev/null || return 0
}

bf_run_af3() {
    # Stage scripts call this, never run_alphafold.py by name, so a site that
    # reaches AF3 some other way -- an apptainer exec line, a wrapper script --
    # sets BINDERFORGE_FOLD_AF3_EXEC (AF3_EXEC in the contract) and nothing
    # else changes. Words are split on whitespace: no quoted arguments.
    local -a cmd
    read -r -a cmd <<< "${AF3_EXEC:-run_alphafold.py}"
    bf_log "AF3: ${cmd[*]}"
    # --norun_inference is stage 1: it builds an alignment and never touches
    # the parameters, so counting it would overstate the thing being measured.
    if [[ " $* " != *" --norun_inference "* ]]; then
        bf_log "af3 weight load: stage=${BF_STAGE:-unknown} task=${BF_TASK_ID:-0}"
        bf_count_af3_load
    fi
    bf_step "${cmd[@]}" "$@"
}
