# shellcheck shell=bash
# Provider: container images. Selected by BINDERFORGE_CLUSTER_PROVIDER=container,
# written into each run's contracts as BF_PROVIDER. Sourced by jobs/_common.sh;
# see jobs/providers/README.md for the contract every provider meets.
#
# What this provider is for is AlphaFold 3. Reaching AF3 through a container
# already worked -- BINDERFORGE_FOLD_AF3_EXEC takes an `apptainer exec` line --
# but every user had to write that line themselves, get the --nv flag right, and
# remember that --model_dir and --db_dir are HOST paths that must therefore be
# bound at the same paths inside. Getting one bind wrong produces an AF3 run
# that cannot find its databases after the queue wait. This builds the line from
# the image path and the directories the contract already carries.
#
# Apptainer, not Docker: compute nodes do not grant the daemon access Docker
# needs, and Apptainer runs the container as the invoking user, which is what
# makes a bind-mounted run directory come out owned by the right person.
# Kubernetes needs none of this -- the kubelet runs the image directly, and the
# images are the same ones. See containers/README.md.

bf_provider_activate_design() {
    # The image is the environment, so there is nothing to purge and nothing to
    # load -- but DESIGN_ENV_MODE must actually say apptainer, or _common.sh
    # would go looking for conda. This provider does not quietly rewrite it:
    # provider and env mode disagreeing is a configuration mistake, and a loud
    # one here is cheaper than a conda error on a GPU node after a queue wait.
    case "${DESIGN_ENV_MODE:-conda}" in
        apptainer) ;;
        *)
            echo "[binderforge] provider 'container' needs the design environment to be" \
                 "an image, but DESIGN_ENV_MODE is '${DESIGN_ENV_MODE:-conda}'." >&2
            echo "  Set BINDERFORGE_DESIGN_ENV_MODE=apptainer (or [design] env_mode =" \
                 "\"apptainer\" in the site profile) and point" \
                 "BINDERFORGE_DESIGN_SIF_PATH at the design image." >&2
            echo "  Building it: containers/README.md" >&2
            exit "$BF_EX_CONFIG"
            ;;
    esac
    command -v apptainer >/dev/null 2>&1 || {
        echo "[binderforge] provider 'container' needs apptainer on PATH, and it is not." >&2
        echo "  On a site with modules, use BINDERFORGE_CLUSTER_PROVIDER=lmod, which" \
             "loads Apptainer and supports the same DESIGN_ENV_MODE=apptainer." >&2
        exit "$BF_EX_UNAVAILABLE"; }
}

bf_provider_load_af3() {
    # An explicit AF3_EXEC always wins: a site that has already worked out its
    # own invocation should not have it rewritten, and tests/test_fold_pilot.py
    # points it at the AF3 stub.
    if [[ -n "${AF3_EXEC:-}" ]]; then
        return 0
    fi

    [[ -n "${FOLD_SIF:-}" ]] || {
        echo "[binderforge] provider 'container' has no fold image to run AlphaFold 3 in." >&2
        echo "  Set BINDERFORGE_FOLD_SIF_PATH to the image built from" \
             "containers/fold.Dockerfile, or set BINDERFORGE_FOLD_AF3_EXEC to the" \
             "command that runs AF3 at this site." >&2
        exit "$BF_EX_CONFIG"; }
    [[ -f "$FOLD_SIF" ]] || {
        echo "[binderforge] fold image not found at: $FOLD_SIF" >&2
        exit "$BF_EX_UNAVAILABLE"; }
    [[ -n "${AF3_DB_DIR:-}" ]] || {
        echo "[binderforge] AF3 database directory unknown. Set" \
             "BINDERFORGE_PATHS_AF3_DB_DIR to the staged databases." >&2
        exit "$BF_EX_CONFIG"; }

    # Each directory is bound to ITSELF. jobs/06_fold_array.sh passes
    # --model_dir and --db_dir as host paths, so a bind that renamed them would
    # make AF3 look for its databases at a path that does not exist in the
    # container. Binding path:path means the flags are true on both sides.
    #
    # The databases are read-only and large; :ro says so, and stops a wrong
    # --output_dir from writing into a shared, centrally staged copy.
    local -a binds=(
        "--bind" "${AF3_DB_DIR}:${AF3_DB_DIR}:ro"
        "--bind" "${AF3_MODEL_DIR}:${AF3_MODEL_DIR}:ro"
        "--bind" "${RUN_DIR}:${RUN_DIR}"
    )

    # --cleanenv: the submitting environment follows a Slurm job, and an
    # inherited PYTHONPATH or XLA_FLAGS would reach inside the container and
    # change what AF3 does. The image sets what AF3 needs.
    # --nv: the GPU. Without it AF3 runs on the CPU and the stage takes days.
    #
    # bf_run_af3 splits AF3_EXEC on whitespace and cannot carry quoted
    # arguments, so a path with a space in it breaks here. That is checked
    # rather than left to produce a baffling apptainer error.
    local p
    for p in "$FOLD_SIF" "$AF3_DB_DIR" "$AF3_MODEL_DIR" "$RUN_DIR"; do
        case "$p" in
            *[[:space:]]*)
                echo "[binderforge] path contains a space, which AF3_EXEC cannot carry: $p" >&2
                echo "  Move it, or set BINDERFORGE_FOLD_AF3_EXEC to a wrapper script." >&2
                exit "$BF_EX_CONFIG" ;;
        esac
    done

    AF3_EXEC="apptainer exec --nv --cleanenv ${binds[*]} ${FOLD_SIF} run_alphafold.py"
    export AF3_EXEC
    bf_log "AF3 runs in ${FOLD_SIF}"
}
