# Sourced by every job script. Not executable, not a stage.
#
# The contract: a job script takes ONE argument, a run directory, and reads
# its settings from a .env file inside it. It never looks at $PWD, never scans
# for "the latest" anything, and never has a protein name typed into it.
set -euo pipefail

RUN_DIR="${1:-}"
if [[ -z "$RUN_DIR" || ! -d "$RUN_DIR" ]]; then
    echo "usage: $0 <run_dir>" >&2
    exit 64
fi
RUN_DIR="$(cd "$RUN_DIR" && pwd)"

bf_load() {
    # Load one contract file. `set -u` is fine here: write_env_file always
    # emits a value, using '' for None.
    local f="$RUN_DIR/$1"
    [[ -f "$f" ]] || { echo "missing contract: $f" >&2; exit 65; }
    # shellcheck disable=SC1090
    source "$f"
}

bf_mark() {
    # bf_mark <stage> <ok|failed|running>
    local d="$RUN_DIR/status"
    mkdir -p "$d"
    rm -f "$d/$1.ok" "$d/$1.failed" "$d/$1.running"
    date -Is > "$d/$1.$2"
}

bf_log() { echo "[binderforge $(date -Is)] $*"; }

bf_trap() {
    # Mark the stage failed on any unexpected exit, so `status` shows the truth
    # rather than a stage stuck at "running" forever.
    local stage="$1"
    trap 'rc=$?; [[ $rc -ne 0 ]] && bf_mark '"$stage"' failed; exit $rc' EXIT
}

bf_activate_design_env() {
    # The design environment is separate from everything else: torch 2.8 +
    # cu128 + compiled flash-attn cannot share an environment with AF3's JAX.
    case "${DESIGN_ENV_MODE:-conda}" in
        conda)
            module load miniconda 2>/dev/null || true
            eval "$(conda shell.bash hook)"
            # activate.d hooks are not written with `set -u` in mind; the
            # conda-forge cuda-nvcc hook appends to NVCC_PREPEND_FLAGS without
            # defaulting it, which is fatal under nounset.
            export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
            export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
            set +u; conda activate "${DESIGN_CONDA_ENV}"; set -u
            ;;
        apptainer)
            module load Apptainer 2>/dev/null || true
            ;;
        none) : ;;
        *) echo "unknown DESIGN_ENV_MODE: ${DESIGN_ENV_MODE}" >&2; exit 78 ;;
    esac
    export PYTHONNOUSERSITE=1
}

bf_python() {
    # Run python inside whichever design environment was selected.
    if [[ "${DESIGN_ENV_MODE:-conda}" == "apptainer" ]]; then
        apptainer exec --nv "${DESIGN_SIF}" python "$@"
    else
        python "$@"
    fi
}

bf_load_af3() {
    module load "${AF3_MODULE}" || {
        echo "could not load ${AF3_MODULE}; check 'module avail AlphaFold'" >&2
        exit 78
    }
    if [[ -z "${AF3_DB_DIR}" ]]; then
        AF3_DB_DIR="${DB_DIR:-}"
    fi
    [[ -n "${AF3_DB_DIR}" ]] || { echo "no AF3 database directory" >&2; exit 78; }
    export AF3_DB_DIR
}
