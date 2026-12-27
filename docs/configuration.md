# Configuration

Every setting has a default and an environment variable. `binderforge
settings` prints the whole table with current values marked where they differ
from the default.

```bash
binderforge settings
binderforge settings --json
```

Variables are named `BINDERFORGE_<SECTION>_<FIELD>`. Booleans accept
`1/0`, `true/false`, `yes/no`, `on/off`.

## Site profiles

What is true of one cluster -- partition names, GPU types, where project
storage lives, how to find your account -- lives in a **site profile**, not in
the code. The code's own defaults are site-neutral.

```bash
export BINDERFORGE_SITE=generic-slurm        # a built-in profile, by name
export BINDERFORGE_SITE=~/mysite.toml        # or your own, by path
binderforge settings                         # shows which profile is active
```

Precedence, lowest to highest: built-in defaults, the site profile,
`BINDERFORGE_*` environment variables, command-line flags. When
`BINDERFORGE_SITE` is unset, `config/default-site` names the profile
(`bouchet` today).

| profile | for |
|---|---|
| `bouchet` | Yale Bouchet; the default |
| `generic-slurm` | any Slurm cluster -- a template to copy and fill in |
| `local` | one machine, no scheduler; development and tests |

A profile's tables mirror the settings sections (`[paths]`, `[cluster]`,
`[design]`, `[modal]`, `[fold]`, `[triage]`), so any key in one is a field you
could also set with `BINDERFORGE_<SECTION>_<FIELD>`. Its `[site]` table holds
the site's name and the site-specific wording added to `doctor`'s advice --
how to log in, how to find an account, the scratch policy. A misspelled table
or key is an error, not a silently ignored line. Each run's manifest records
`site.name` and `site.profile`. See `config/sites/generic-slurm.toml` for an
annotated template.

### How jobs get their software

`BINDERFORGE_CLUSTER_PROVIDER` says how a job finds conda, Apptainer and
AlphaFold 3: `lmod` loads environment modules (`AF3_MODULE` names AlphaFold's,
which also exports the database location), `path` -- the default -- expects
them on `PATH` already, and `container` runs design and AlphaFold from the
images in `containers/`. The default profile chooses `lmod`.

With `container`, set `BINDERFORGE_DESIGN_ENV_MODE=apptainer`,
`BINDERFORGE_DESIGN_SIF_PATH` and `BINDERFORGE_FOLD_SIF_PATH`; the provider
builds AlphaFold's `apptainer exec` line, binding the model and database
directories to themselves. If AlphaFold is reached some other way,
`BINDERFORGE_FOLD_AF3_EXEC` gives the command outright -- a wrapper script, for
instance -- and wins over the image. A hand-written `apptainer exec` line there
must bind those directories itself, and AF3's own image keeps the script at
`/app/alphafold/run_alphafold.py`. See
[containers/README.md](../containers/README.md), and
`jobs/providers/README.md` to add a provider.

`BINDERFORGE_FOLD_DB_VERSION` decides what the MSA cache keys on besides the
sequence. `auto` (the default) derives it from the AlphaFold 3 databases: a
sha256 over their sorted (relative path, size), so restaging them invalidates
the cache by itself. Sizes rather than mtimes, because an rsync rewrites every
mtime while the content is identical. Any other value is used literally --
the escape hatch for databases too slow to walk, or for making two staging
paths share one cache deliberately.

A cache hit is served by **symlink**, not a copy. An alignment for a large
target is gigabytes, and a complete entry can never change, so copying it only
writes a second copy of the same bytes onto the same shared filesystem. Not a
hard link: the cache and `BINDERFORGE_PATHS_ROOT` are routinely on different
filesystems, and a hard link cannot cross one.

Files are linked; directories are recreated. `rglob` and `os.walk` do not
descend into a symlinked directory, so a linked `msa/<run_id>/` would hide the
alignment from every path walk over the run. A directory entry costs nothing.

The cost is that the run directory now *refers* to the cache: deleting a cache
entry breaks any run still reading it, and archiving `runs/<id>/` alone copies
the links rather than the alignment. Set
`BINDERFORGE_FOLD_MSA_CACHE_LINK=0` for a run that has to stand on its own and
the copy comes back. A platform that refuses symlinks falls back to copying
without being asked, so nothing has to be set for one.

`config/sites/site-profile.schema.json` describes every table and key, and
each built-in profile points at it on its first line, so an editor with TOML
schema support (Taplo, Even Better TOML) flags a misspelling as you type.
It is generated from the settings themselves -- `make schema`, or
`binderforge settings --schema` -- and a test fails if it is stale.

## Concurrency caps and the site's own limits

`BINDERFORGE_DESIGN_MAX_CONCURRENT` and `BINDERFORGE_FOLD_FOLD_MAX_CONCURRENT`
are the `%N` in `--array=0-N%M`: how many of an array's tasks may run at once.
The defaults (8 and 10) are ours, not any site's.

`doctor` reads the site's real limits from `sacctmgr` — the submitting user's
association under the account being charged, and the QOS that association
carries, taking the tighter of the two — and reports a cap that exceeds them.
The report is never fatal: Slurm holds the surplus tasks rather than failing
them, so an over-wide cap costs wall-clock, not the run.

Two limits matter, and they are different things:

| limit | what it bounds |
|---|---|
| `GrpTRES` / `MaxTRESPerUser` `gres/gpu=N` | GPUs in flight — compare to `max_concurrent` |
| `MaxSubmitJobs` | submitted jobs — Slurm counts an **array task** as a job, so compare to `--screen-top` |

An unset limit is reported as nothing at all, never as "unlimited": Slurm
prints an empty cell for a field a site never configured, and reading that as
permission would be the wrong way to be wrong. A site without an accounting
database, or one where the association is not readable, gets silence too.

## Storage

`BINDERFORGE_PATHS_ROOT` is the single source of truth. The runs directory,
the MSA cache, the Hugging Face cache and the AlphaFold 3 parameter directory
all derive from it:

```bash
export BINDERFORGE_PATHS_ROOT=/project/lab/user/binderforge
```

Override `BINDERFORGE_PATHS_HF_HOME` or `BINDERFORGE_PATHS_AF3_MODEL_DIR`
only to place weights somewhere deliberately different — a shared lab copy,
for instance. An explicit override always wins over the derived default.

`BINDERFORGE_PATHS_AF3_DB_DIR` is unset by default; binderforge asks the
module system for `$DB_DIR`. Set it only if that detection fails.

## Scheduler

```bash
export BINDERFORGE_CLUSTER_SCHEDULER=slurm      # auto | slurm | kubernetes | local
export BINDERFORGE_CLUSTER_ACCOUNT=<account>    # required on most sites
export BINDERFORGE_CLUSTER_MAIL_USER=you@example.edu
```

## Design stage

```bash
export BINDERFORGE_DESIGN_PARTITION=gpu
export BINDERFORGE_DESIGN_GPUS=1                # or "h200:1" to pin a type
export BINDERFORGE_DESIGN_MEM=96G               # HOST memory, not VRAM
export BINDERFORGE_DESIGN_TIME=06:00:00
export BINDERFORGE_DESIGN_MAX_CONCURRENT=8      # the %N in --array=0-N%M
export BINDERFORGE_DESIGN_BATCH_SIZE=6
export BINDERFORGE_DESIGN_USE_SCALING_CRITICS=1
export BINDERFORGE_DESIGN_COMPILE_MODEL=0
```

`MEM` is host memory and `GPUS` is VRAM; they are unrelated quantities and
sized by different things. VRAM scales with `BATCH_SIZE` — roughly 22 GiB at
1, 36 GiB at 6 on an H200 with compilation off. Host memory is dominated by
the critics and does not depend on batch size at all. If you need to fit in
less host memory, the lever is `USE_SCALING_CRITICS=0`, which loads fewer
models, rather than a smaller batch.

`COMPILE_MODEL` defaults to off; see [design-engine.md](design-engine.md).

## Folding stages

```bash
export BINDERFORGE_FOLD_AF3_MODULE=AlphaFold/3.0.1
export BINDERFORGE_FOLD_DB_VERSION=af3-db-2024a   # bump to invalidate the MSA cache
export BINDERFORGE_FOLD_MSA_PARTITION=day
export BINDERFORGE_FOLD_MSA_TIME=1-00:00:00
export BINDERFORGE_FOLD_FOLD_PARTITION=gpu
export BINDERFORGE_FOLD_FOLD_CONSTRAINT=          # e.g. a GPU feature name
export BINDERFORGE_FOLD_FOLD_MAX_CONCURRENT=10
export BINDERFORGE_FOLD_MAX_CANDIDATES=2000       # refuse larger screens
```

Set `AF3_MODULE` to the exact module name on your system. `AlphaFold/3.0.1`
will not match a module published as `AlphaFold/3.0.1-foss-2024a-CUDA-12.8.0`.

AlphaFold 3 requires compute capability 8.0 or greater. Use
`FOLD_CONSTRAINT` if your GPU partition mixes older cards.

## Triage

```bash
export BINDERFORGE_TRIAGE_SCREEN_TOP=128
export BINDERFORGE_TRIAGE_MAX_ISOELECTRIC_POINT=6.0
export BINDERFORGE_TRIAGE_APPLY_PI_FILTER=1
export BINDERFORGE_TRIAGE_IPTM_WEIGHT=0.5
export BINDERFORGE_TRIAGE_IPTM_PROXY_WEIGHT=0.5
```

The isoelectric-point filter applies to de novo minibinders only. Antibody
scaffolds bypass it: their framework fixes most of the charge, and the
published frameworks would fail a cutoff tuned for minibinders.

## Modal

Only the design stage can run on Modal. See [modal.md](modal.md).

```bash
export BINDERFORGE_DESIGN_BACKEND=modal
export BINDERFORGE_MODAL_ENVIRONMENT_NAME=<name>
export BINDERFORGE_MODAL_MAX_CONTAINERS=8
```

## Every setting

The code's own defaults, before a site profile applies. Generated from the
settings; `binderforge settings` shows the values in effect for you.

<!-- BEGIN GENERATED SETTINGS: run `make schema`, do not edit -->

### `[paths]`

| variable | type | default |
|---|---|---|
| `BINDERFORGE_PATHS_ROOT` | path | `$HOME/binderforge` |
| `BINDERFORGE_PATHS_RUNS_DIRNAME` | str | `runs` |
| `BINDERFORGE_PATHS_CACHE_DIRNAME` | str | `cache` |
| `BINDERFORGE_PATHS_INDEX_FILENAME` | str | `index.sqlite` |
| `BINDERFORGE_PATHS_HF_HOME` | path | `<root>/models/hf` |
| `BINDERFORGE_PATHS_AF3_MODEL_DIR` | path | `<root>/models/af3` |
| `BINDERFORGE_PATHS_AF3_DB_DIR` | path | `detected from the module system` |

### `[cluster]`

| variable | type | default |
|---|---|---|
| `BINDERFORGE_CLUSTER_SCHEDULER` | str | `auto` |
| `BINDERFORGE_CLUSTER_PROVIDER` | str | `path` |
| `BINDERFORGE_CLUSTER_ACCOUNT` | str | unset |
| `BINDERFORGE_CLUSTER_MAIL_USER` | str | unset |
| `BINDERFORGE_CLUSTER_MAIL_TYPE` | str | `END,FAIL` |
| `BINDERFORGE_CLUSTER_MAX_JOBS_PER_SUBMIT` | int | `12` |
| `BINDERFORGE_CLUSTER_REQUEUE` | bool | unset |
| `BINDERFORGE_CLUSTER_SRUN` | bool | `true` |
| `BINDERFORGE_CLUSTER_MAX_CPUS_PER_GPU` | str | unset |

### `[design]`

| variable | type | default |
|---|---|---|
| `BINDERFORGE_DESIGN_BACKEND` | str | `slurm` |
| `BINDERFORGE_DESIGN_PARTITION` | str | unset |
| `BINDERFORGE_DESIGN_GPUS` | str | `1` |
| `BINDERFORGE_DESIGN_TIME` | str | `06:00:00` |
| `BINDERFORGE_DESIGN_CPUS` | int | `8` |
| `BINDERFORGE_DESIGN_MEM` | str | `128G` |
| `BINDERFORGE_DESIGN_CONSTRAINT` | str | unset |
| `BINDERFORGE_DESIGN_MAX_CONCURRENT` | int | `8` |
| `BINDERFORGE_DESIGN_BATCH_SIZE` | int | `6` |
| `BINDERFORGE_DESIGN_CONDA_ENV` | str | `binderforge-design` |
| `BINDERFORGE_DESIGN_ENV_MODE` | str | `conda` |
| `BINDERFORGE_DESIGN_SIF_PATH` | path | unset |
| `BINDERFORGE_DESIGN_USE_SCALING_CRITICS` | bool | `true` |
| `BINDERFORGE_DESIGN_COMPILE_MODEL` | bool | `false` |
| `BINDERFORGE_DESIGN_DETERMINISTIC` | bool | `false` |
| `BINDERFORGE_DESIGN_STEPS` | int | `150` |
| `BINDERFORGE_DESIGN_LEARNING_RATE` | float | `0.1` |
| `BINDERFORGE_DESIGN_ENGINE_PATH` | path | unset |

### `[modal]`

| variable | type | default |
|---|---|---|
| `BINDERFORGE_MODAL_APP_NAME` | str | `binderforge-design` |
| `BINDERFORGE_MODAL_CLS_NAME` | str | `DesignService` |
| `BINDERFORGE_MODAL_ENVIRONMENT_NAME` | str | unset |
| `BINDERFORGE_MODAL_GPU` | str | `H100` |
| `BINDERFORGE_MODAL_CPU` | int | `8` |
| `BINDERFORGE_MODAL_MEMORY_MB` | int | `81920` |
| `BINDERFORGE_MODAL_TIMEOUT_S` | int | `3600` |
| `BINDERFORGE_MODAL_MAX_CONTAINERS` | int | `8` |

### `[kubernetes]`

| variable | type | default |
|---|---|---|
| `BINDERFORGE_KUBERNETES_NAMESPACE` | str | unset |
| `BINDERFORGE_KUBERNETES_IMAGE` | str | unset |
| `BINDERFORGE_KUBERNETES_DESIGN_IMAGE` | str | unset |
| `BINDERFORGE_KUBERNETES_FOLD_IMAGE` | str | unset |
| `BINDERFORGE_KUBERNETES_IMAGE_PULL_POLICY` | str | `IfNotPresent` |
| `BINDERFORGE_KUBERNETES_PVC` | str | `binderforge-data` |
| `BINDERFORGE_KUBERNETES_MOUNT_PATH` | str | `/data` |
| `BINDERFORGE_KUBERNETES_JOBS_DIR` | str | `/opt/binderforge/jobs` |
| `BINDERFORGE_KUBERNETES_AF3_DB_PVC` | str | unset |
| `BINDERFORGE_KUBERNETES_AF3_MODEL_PVC` | str | unset |
| `BINDERFORGE_KUBERNETES_API_URL` | str | unset |
| `BINDERFORGE_KUBERNETES_POLL_SECONDS` | int | `5` |

### `[fold]`

| variable | type | default |
|---|---|---|
| `BINDERFORGE_FOLD_AF3_MODULE` | str | unset |
| `BINDERFORGE_FOLD_AF3_EXEC` | str | unset |
| `BINDERFORGE_FOLD_SIF_PATH` | path | unset |
| `BINDERFORGE_FOLD_DB_VERSION` | str | `auto` |
| `BINDERFORGE_FOLD_MSA_CACHE_LINK` | bool | `true` |
| `BINDERFORGE_FOLD_MAX_CANDIDATES` | int | `2000` |
| `BINDERFORGE_FOLD_MSA_PARTITION` | str | unset |
| `BINDERFORGE_FOLD_MSA_TIME` | str | `1-00:00:00` |
| `BINDERFORGE_FOLD_MSA_CPUS` | int | `8` |
| `BINDERFORGE_FOLD_MSA_MEM` | str | `80G` |
| `BINDERFORGE_FOLD_MSA_GPUS` | str | unset |
| `BINDERFORGE_FOLD_MSA_CONSTRAINT` | str | unset |
| `BINDERFORGE_FOLD_MSA_MAX_CONCURRENT` | int | `10` |
| `BINDERFORGE_FOLD_PREDICT_PARTITION` | str | unset |
| `BINDERFORGE_FOLD_PREDICT_TIME` | str | `04:00:00` |
| `BINDERFORGE_FOLD_PREDICT_CPUS` | int | `4` |
| `BINDERFORGE_FOLD_PREDICT_MEM` | str | `64G` |
| `BINDERFORGE_FOLD_PREDICT_GPUS` | str | `1` |
| `BINDERFORGE_FOLD_PREDICT_CONSTRAINT` | str | unset |
| `BINDERFORGE_FOLD_PREDICT_MAX_CONCURRENT` | int | `10` |
| `BINDERFORGE_FOLD_PREPARE_PARTITION` | str | unset |
| `BINDERFORGE_FOLD_PREPARE_TIME` | str | `00:30:00` |
| `BINDERFORGE_FOLD_PREPARE_CPUS` | int | `1` |
| `BINDERFORGE_FOLD_PREPARE_MEM` | str | `16G` |
| `BINDERFORGE_FOLD_PREPARE_GPUS` | str | unset |
| `BINDERFORGE_FOLD_PREPARE_CONSTRAINT` | str | unset |
| `BINDERFORGE_FOLD_PREPARE_MAX_CONCURRENT` | int | `10` |
| `BINDERFORGE_FOLD_FOLD_PARTITION` | str | unset |
| `BINDERFORGE_FOLD_FOLD_TIME` | str | `04:00:00` |
| `BINDERFORGE_FOLD_FOLD_CPUS` | int | `8` |
| `BINDERFORGE_FOLD_FOLD_MEM` | str | `80G` |
| `BINDERFORGE_FOLD_FOLD_GPUS` | str | `1` |
| `BINDERFORGE_FOLD_FOLD_CONSTRAINT` | str | unset |
| `BINDERFORGE_FOLD_FOLD_MAX_CONCURRENT` | int | `10` |
| `BINDERFORGE_FOLD_SCORE_PARTITION` | str | unset |
| `BINDERFORGE_FOLD_SCORE_TIME` | str | `00:30:00` |
| `BINDERFORGE_FOLD_SCORE_CPUS` | int | `1` |
| `BINDERFORGE_FOLD_SCORE_MEM` | str | `16G` |
| `BINDERFORGE_FOLD_SCORE_GPUS` | str | unset |
| `BINDERFORGE_FOLD_SCORE_CONSTRAINT` | str | unset |
| `BINDERFORGE_FOLD_SCORE_MAX_CONCURRENT` | int | `10` |

### `[triage]`

| variable | type | default |
|---|---|---|
| `BINDERFORGE_TRIAGE_SCREEN_TOP` | int | `128` |
| `BINDERFORGE_TRIAGE_N_CONTROLS` | int | `0` |
| `BINDERFORGE_TRIAGE_MAX_ISOELECTRIC_POINT` | float | `6.0` |
| `BINDERFORGE_TRIAGE_APPLY_PI_FILTER` | bool | `true` |
| `BINDERFORGE_TRIAGE_IPTM_WEIGHT` | float | `0.5` |
| `BINDERFORGE_TRIAGE_IPTM_PROXY_WEIGHT` | float | `0.5` |
| `BINDERFORGE_TRIAGE_SCALING_CHECKPOINT_MARKER` | str | `Fast-base` |

<!-- END GENERATED SETTINGS -->
