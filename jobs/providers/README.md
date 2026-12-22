# Providers

A provider is how a site makes software available inside a job: environment
modules, a plain `PATH`, or a container image. `jobs/_common.sh` sources
`providers/$BF_PROVIDER.sh` and calls two functions. Nothing else in the job
layer knows which provider is in use.

| file | for |
|---|---|
| `lmod.sh` | environment modules (Lmod, Tcl modules), as at most HPC centres |
| `path.sh` | no module system; tools already on `PATH`. The site-neutral default |
| `container.sh` | container images, through Apptainer. See [containers/README.md](../../containers/README.md) |

`BINDERFORGE_CLUSTER_PROVIDER` chooses one, usually from a site profile
(`[cluster] provider = "lmod"`), and the run's contracts record it as
`BF_PROVIDER`. A contract written before providers existed has no
`BF_PROVIDER`; the job layer then uses `lmod`, which is what every such run
used.

## The contract

**`bf_provider_activate_design`** runs first in `bf_activate_design_env`,
with `DESIGN_ENV_MODE` set (`conda`, `apptainer` or `none`). It must leave the
tool that mode needs reachable -- `conda` on `PATH` for `conda`, `apptainer`
for `apptainer` -- and should clear anything inherited from the submitting
shell that could shadow the design environment. `_common.sh` then activates the
environment the same way for every provider.

**`bf_provider_load_af3`** runs in `bf_load_af3`. It must leave AlphaFold 3
runnable -- `run_alphafold.py` on `PATH`, unless `AF3_EXEC` names another
command -- and set `AF3_DB_DIR` if the provider can discover it.
`_common.sh` then fails with `EX_CONFIG` if `AF3_DB_DIR` is still empty.

Both may exit with the `BF_EX_*` codes from `_common.sh`. Neither may assume
it runs under Slurm: `local` runs every stage as `bash <script>`.

Stage scripts never call `run_alphafold.py` directly; they call `bf_run_af3`,
which runs `AF3_EXEC` (from `BINDERFORGE_FOLD_AF3_EXEC`) when it is set. Its
words are split on whitespace, so it cannot contain quoted arguments.

## Adding one

Copy `path.sh`, implement both functions, and add a test beside
`tests/test_providers.py`. `binderforge doctor` reports a provider name with
no file here before anything is queued.

`container.sh` is the one that does real work in `bf_provider_load_af3`: it
builds the `apptainer exec` line for AF3 from the fold image and the directories
the contract carries, binding each host path to itself because stage 6 passes
`--model_dir` and `--db_dir` as host paths. An explicit `AF3_EXEC` still wins,
which is how `tests/test_fold_pilot.py` points it at the AF3 stub.
