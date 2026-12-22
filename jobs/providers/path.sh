# shellcheck shell=bash
# Provider: no module system. conda, apptainer and run_alphafold.py are
# already on PATH -- or AF3 is reached through BINDERFORGE_FOLD_AF3_EXEC, such
# as an `apptainer exec` line. Selected by BINDERFORGE_CLUSTER_PROVIDER=path,
# the site-neutral default. See jobs/providers/README.md.

bf_provider_activate_design() {
    :   # PATH is the environment; there is nothing to load or purge.
}

bf_provider_load_af3() {
    # Without a module system nothing can tell us where the databases are.
    [[ -n "${AF3_DB_DIR:-}" ]] || {
        echo "[binderforge] AF3 database directory unknown. Set" \
             "BINDERFORGE_PATHS_AF3_DB_DIR to the staged databases." >&2
        exit "$BF_EX_CONFIG"; }
}
