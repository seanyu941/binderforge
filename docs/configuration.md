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

`config/sites/site-profile.schema.json` describes every table and key, and
each built-in profile points at it on its first line, so an editor with TOML
schema support (Taplo, Even Better TOML) flags a misspelling as you type.
It is generated from the settings themselves -- `make schema`, or
`binderforge settings --schema` -- and a test fails if it is stale.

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
export BINDERFORGE_CLUSTER_SCHEDULER=slurm      # slurm | local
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
