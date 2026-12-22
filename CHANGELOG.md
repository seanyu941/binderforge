# Changelog

Notable changes to binderforge. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project does not
yet publish versioned releases, so everything lands under Unreleased.

Entries record what changed for *someone running the pipeline* — a changed
default, a moved path, a new required step — not every commit.

## [Unreleased]

> **Before pulling the stage-script rename, let queued runs finish or cancel
> them.** A queued job's Slurm wrapper calls its stage script by absolute path,
> `jobs/NN_name.sbatch`, which no longer exists after the rename; such a job
> fails at start with "No such file or directory". Runs submitted after the
> pull are unaffected.

### Added

- `docs/porting.md`: the engine/adapter contract and the four `BINDERFORGE
  PATCH` fixes, previously referenced from eleven places and never written.
- `docs/vendoring.md`: the re-vendor procedure, the three properties
  `verify_layout.sh` enforces, and the autocast dtype bug.
- `docs/decisions/`, starting at 0001, with a template.
- A pull request template carrying the preserve-list.
- `.gitattributes`, pinning `*.sh` and `*.sbatch` to LF so a CRLF checkout
  cannot fail on Linux with `\r: command not found`.
- A minimal ubuntu CI job: lint, an index exec-bit check, and the suite.
- Platform capability gates and cost markers in the test suite; `-m unit`
  runs in seconds.

- `vendor/`: the design engine's upstream is pinned -- Biohub/esm
  `cookbook/tutorials/binder_design.py` at `917af90b6245` -- with a pristine copy,
  upstream's licence, and the patch series in `vendor/patches/`.
  `vendor/patches/manifest.json` is the one enumeration of what binderforge
  changed and why.
- `scripts/vendor.sh --check`, which rebuilds `design/esmfold2.py` from the
  baseline plus patches and compares byte for byte; it runs in the test suite.
  `--apply` writes the rebuilt file.

- **Site profiles.** `config/sites/{bouchet,generic-slurm,local}.toml`, chosen
  with `BINDERFORGE_SITE` (a name, or a path to your own). Precedence: built-in
  defaults, profile, `BINDERFORGE_*` env, CLI. The defaults in `settings.py`
  are now site-neutral; Bouchet's partitions, GPU type, storage root and advice
  moved into its profile. `config/default-site` keeps `bouchet` the default,
  so nothing changes for existing users. `binderforge settings` shows the
  active profile, and each run's manifest records it.
- A test that every `BINDERFORGE_*` variable reaches its field, and a sweep
  that fails if a site's name, paths or partitions appear in a value or
  user-facing string in site-neutral code.

- `config/sites/site-profile.schema.json`, generated from the settings
  (`make schema`, `binderforge settings --schema`). Each built-in profile
  points at it, so a schema-aware editor flags a misspelled key as you type.
- Ten new variables, `BINDERFORGE_FOLD_{MSA,PREDICT,PREPARE,SCORE}_*` for the
  knobs only some fold-side jobs had (gpus, constraint, max_concurrent), now
  that every job has the same shape. Every existing name still works;
  `tests/public_env_vars.txt` pins them.

- **Providers** (`jobs/providers/`): how a job gets conda, Apptainer and
  AlphaFold 3. `lmod` is the previous behaviour; `path` needs no module
  system. Chosen with `BINDERFORGE_CLUSTER_PROVIDER` (Bouchet's profile says
  `lmod`) and recorded in each run's contracts as `BF_PROVIDER`.
- `BINDERFORGE_FOLD_AF3_EXEC`: the command that runs AlphaFold 3, when it is
  not `run_alphafold.py` on `PATH` -- an `apptainer exec` line, for instance.

- `tests/stubs/af3/run_alphafold.py`: a stand-in for AlphaFold 3 that
  reproduces its output layout and flag handling (from AF3 3.0.1's source) but
  predicts nothing. With `BINDERFORGE_FOLD_AF3_EXEC` pointed at it, the real
  stage scripts run without AlphaFold, a GPU or a module system. See
  CONTRIBUTING.md.
- `tests/test_fold_pilot.py`: runs `01_msa.sh`, `05_prepare_screen.sh`,
  `06_fold_array.sh` and `07_score.sh` **as written** against that stub, to a
  ranked `scores.csv`. The existing end-to-end tests replace every stage
  script with a stub, so the scripts themselves were never executed by the
  suite.

### Changed

- `ruff` is pinned exactly. It was unpinned, so CI resolved a newer version
  than any developer had and failed a commit that changed nothing.
- The torch rule is stated once, in one wording, in all six places that state
  it. Four of them named the wrong module.
- `verify_layout.sh` permits a module-scope `import torch` in
  `design/esmfold2.py` only, down from three modules, which is the rule the
  repo documents.
- The design engine is described as what it is: `design/esmfold2.py` ships
  with binderforge, vendored under MIT. `engine.py`, its missing-engine error
  and `env/design_bouchet.sh` said it was your own code to paste in, and the
  last told you to paste it over `design/engine.py`, binderforge's adapter.
  A missing engine now reads as a damaged checkout, with the restore command.

- Prose no longer counts the vendored patches; it points at the manifest.
  `verify_layout.sh` runs `vendor.sh --check` instead of counting markers, and
  `preflight` reads the marker list from the manifest.

- `doctor`, `preflight` and the run estimate no longer give Bouchet-specific
  advice at every site: each message is site-neutral, with the active
  profile's wording appended. An empty partition now omits `--partition`, so
  the cluster's default applies.

- Settings are parsed and validated by pydantic, now a core dependency.
  Errors name the env var or profile key the bad value came from.
- An empty value unsets an optional setting. `BINDERFORGE_DESIGN_SIF_PATH=`
  used to mean `Path(".")`, the current directory; it now means unset.
- A boolean in a site profile is rejected for a numeric field rather than
  read as 0 or 1.

- `jobs/_common.sh` runs no `module` command; stage scripts call
  `bf_run_af3` rather than `run_alphafold.py`. Run directories created before
  this change have no `BF_PROVIDER` and keep using modules.
- `BINDERFORGE_FOLD_AF3_MODULE` has no built-in default; Bouchet's profile
  sets it. Only the `lmod` provider reads it, and `doctor` asks the module
  system for the AF3 databases only under `lmod`.

- Stage scripts are `jobs/NN_name.sh`, not `.sbatch`. They were never sbatch
  scripts -- they carry no `#SBATCH` lines, and binderforge submits a
  generated wrapper that calls them -- and they run under the local scheduler
  too. The generated wrappers keep the `.sbatch` name, which is now accurate.
- Stage scripts read scheduler-neutral task variables (`BF_TASK_ID`,
  `BF_TASK_COUNT`, `BF_JOB_ID`, `BF_CPUS`, `BF_LOG_FILE`, `BF_SCHEDULER`),
  set by each scheduler backend; documented at the top of `jobs/_common.sh`.
  The local scheduler no longer impersonates Slurm by exporting `SLURM_*`.

### Fixed

- `BINDERFORGE_CLUSTER_SCHEDULER` had no effect through the CLI: `run` always
  passed `auto`, while `status`, `cancel` and `doctor` used the setting's
  default of `slurm`, so on a machine without Slurm a run went local while its
  status was looked up with `sacct`. Every command now resolves `--scheduler`,
  then the setting, then auto-detection, and the default is `auto`.
- The Modal design proxy hardcoded `partition="day"`; it now runs on the
  profile's CPU partition.

- The vendored engine's change record was incomplete: a formatter pass had
  removed the blank line after 13 docstrings and was never recorded. It is now
  its own patch, so the series reproduces the shipped file exactly.

- Job and env scripts are `100755` in the index. They were `100644`, so a
  fresh clone failed `test_job_invocation.py` on any platform with permission
  bits. (#4)
- `jobs/_common.sh` is `100644`: it is sourced, never executed.
