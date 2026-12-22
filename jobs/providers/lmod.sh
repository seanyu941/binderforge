# shellcheck shell=bash
# Provider: environment modules (Lmod or Tcl modules), as at most HPC
# centres. Selected by BINDERFORGE_CLUSTER_PROVIDER=lmod, written into each
# run's contracts as BF_PROVIDER. Sourced by jobs/_common.sh; see
# jobs/providers/README.md for the contract every provider meets.

bf_provider_activate_design() {
    # Inherited modules are the most common cause of the wrong Python being
    # found in a design job: Slurm exports the submitting environment by
    # default, so a module loaded on the login node follows the job. Purge
    # before loading anything.
    module purge 2>/dev/null || true
    case "${DESIGN_ENV_MODE:-conda}" in
        conda)     module load miniconda 2>/dev/null || true ;;
        apptainer) module load Apptainer 2>/dev/null || true ;;
    esac
}

bf_provider_load_af3() {
    [[ -n "${AF3_MODULE:-}" ]] || {
        echo "[binderforge] no AF3 module named. Set BINDERFORGE_FOLD_AF3_MODULE" \
             "(see 'module avail AlphaFold'), or use another provider." >&2
        exit "$BF_EX_CONFIG"; }
    module load "${AF3_MODULE}" || {
        echo "could not load ${AF3_MODULE}; check 'module avail AlphaFold'" >&2
        exit "$BF_EX_UNAVAILABLE"
    }
    # Centrally staged databases are exported by the module as $DB_DIR.
    if [[ -z "${AF3_DB_DIR:-}" ]]; then
        AF3_DB_DIR="${DB_DIR:-}"
    fi
}
