# Changelog

Notable changes to binderforge. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project does not
yet publish versioned releases, so everything lands under Unreleased.

Entries record what changed for *someone running the pipeline* — a changed
default, a moved path, a new required step — not every commit.

## [Unreleased]

> **Rebuild the design environment.** The recipe we pinned could no longer be
> installed at all: `esm` 3.3.0 depends on
> `transformers @ git+https://github.com/Biohub/transformers.git@main`, and
> that fork now returns 404, so `pip` stops and asks for a GitHub password.
> The pin moves to esm 3.5.1, which depends on released `transformers>=5.16.0`
> instead. Rerun `bash env/design_bouchet.sh`. An environment built earlier
> still works; it just cannot be reproduced.

> **The MSA cache is keyed differently, so existing entries will not be
> reused.** The key now derives from the databases themselves instead of the
> `af3-db-2024a` label, which means the first run for each target after this
> rebuilds its alignment (CPU hours, once). That is the cost of the fix: the
> old entries were built against databases nobody recorded, and a restaging
> would have gone unnoticed. To keep the old behaviour and your cache, set
> `BINDERFORGE_FOLD_DB_VERSION=af3-db-2024a` (or any fixed label you bump
> yourself).

> **Before pulling the stage-script rename, let queued runs finish or cancel
> them.** A queued job's Slurm wrapper calls its stage script by absolute path,
> `jobs/NN_name.sbatch`, which no longer exists after the rename; such a job
> fails at start with "No such file or directory". Runs submitted after the
> pull are unaffected.

### Added


- **`binderforge resume <run_id>`.** Re-queues a run's unfinished work and
  nothing else: an array stage comes back as a sparse array over the indices
  that recorded no success, plus every stage downstream of one being redone.
  Stage 6 dominates the cost of a run, so a screen that died with 126 of 128
  folds done has already spent nearly all of its bill.

  No contract is rewritten -- a resumed stage reads the same `design.env` and
  `screen.env` its siblings read -- so resume can run a stage again but cannot
  change what it does. Resources, by contrast, come from the settings in force
  now, which is how `BINDERFORGE_FOLD_MEM=120G binderforge resume <run_id>`
  fixes an out-of-memory task.

  `--stage` forces one stage whatever its markers say; `--dry-run` prints the
  plan and the scripts and changes nothing.

- **Arrays can run a sparse set of indices.** `JobSpec.array_indices` names
  exactly which task indices to run — `--array=3,17,90%8` under Slurm — so a
  resumed array re-queues what is missing and nothing else. The indices are the
  original ones, never a renumbering: a task derives its work from its index by
  reading the ledger, so re-queueing index 7 as task 0 would fold the wrong
  candidate.

  Kubernetes needed the most care. An Indexed Job always runs completions
  `0..N-1`, so a sparse array records its mapping on the Job
  (`binderforge.io/array-indices`) and the pod resolves `BF_TASK_ID` through a
  lookup table; `task_states` reverses it. A contiguous array keeps the old
  arithmetic, so manifests stay readable.

- **Per-task status markers**, at `status/tasks/<stage>/<index>.<ok|failed>`,
  written by a new `bf_mark_task` in `jobs/_common.sh`. The stage marker is one
  file for a whole array and is sticky *because* it is shared, so it can say
  "something failed" but never which index. `binderforge resume` needs
  per-index truth to re-queue only what is missing instead of a whole
  128-task fold.

  Markers are not contracts, so this bumps no `schema_version`. Unlike the
  stage marker, a task marker is **not** sticky: each index has one writer per
  attempt, so stickiness would only stop a re-queued task from recording the
  success that clears its earlier failure.

  Read from Python with `RunDir.task_states(stage)` and
  `RunDir.unfinished_tasks(stage, n_tasks)`.

- **Four architecture decision records**, in
  [docs/decisions/](docs/decisions/), for the choices that read as mistakes
  without them: the bespoke orchestrator rather than Snakemake or Nextflow
  (0002), design not waiting for the MSA (0003), arrays rather than submit
  loops (0004), and the minted candidate id rather than a sequence match
  (0005). Each names the alternative that looks obvious from the code, and
  what it would cost. ADR 0002 states plainly what the decision costs us:
  resume is ours to build and does not exist yet.


- **`--known-binder`: a positive control arm.** `binderforge run <target>
  --known-binder <spec>` folds one sequence already known to bind this target,
  alongside the designs and the scrambles, and reports it as a third arm
  (`source=known-binder`). The scrambles answer "is this better than noise?";
  they cannot answer "could this run have recognised a binder at all?" -- and
  if AF3 scored everything on a target poorly, a design arm beating the
  scrambles looks exactly like success while the run measured nothing.

  Four routes to the sequence, resolved by the same code as a target:
  `7x9y:2` (a PDB polymer entity), `./binder.fa`, `pembro=QVQL...`, or a bare
  sequence. The PDB route records the entry, the entity and the deposition
  revision in `<run>/design/known_binder.json`, so the run says which
  deposited chain it was compared against. Costs one AF3 fold; off by default.

  `binderforge results` prints the arm beside the others and says to read it
  first: a positive control that scores badly invalidates the rest of the run.

- **A test that the fold array's surplus tasks arise the way they do in
  production.** The existing coverage hand-built a two-candidate ledger and
  passed `BF_TASK_COUNT=3`, so both numbers were the test's own. This one
  takes the array size from the real submit path and the shortfall from the
  real triage filters, with the stub design engine and the stub AF3 standing
  in for the GPU work. Verified by reverting the fix: it fails.

- **`binderforge status` says why a queued run has not started.** `sacct`
  reports `PENDING` and stops there, so a run wedged for days looked exactly
  like one submitted a minute ago. Status now reads `squeue` for each queued
  stage and reports the reason, what to do about it, and the scheduler's
  estimated start. Reasons are graded: `blocked` will not start until you
  change something, `limited` is an account or reservation cap, `waiting` is
  the system working. Best effort -- no `squeue`, or a failing one, leaves
  status exactly as it was.

- **`docs/results-schema.md`**: a data dictionary for everything a run writes
  to `results/` -- every column, its units, its direction, and the conventions
  that are easy to get wrong (ångströms and lower-is-better for
  `min_pae_interface`; why `interface_iptm` and not `iptm`; why `design_score`
  and the AF3 metrics are not comparable).

- **`scores.csv` carries `control_of`**, the design each control was scrambled
  from. It was in the ledger but not in the results table, so the paired
  comparison a composition-matched control exists for -- a design against its
  own scramble -- meant re-reading `screen/candidates.json` and joining by
  hand.

- **`BINDERFORGE_DESIGN_ENGINE_PATH`**: a Python file exposing a
  `DesignEngine`, loaded by stage 3 instead of the vendored ESMFold2 engine.
  The path travels in `design.env` as `DESIGN_ENGINE`, so a run records which
  engine produced it. Unset means the vendored engine, as before; see
  `docs/porting.md`.
- **A golden run.** `tests/test_golden_run.py` drives the shipped stage 3
  worker and stage 4 triage over a fixed input with a stub engine, and
  compares the result with the committed `tests/golden/design_triage.csv`. A
  change that moves which candidates triage selects, or their order, now fails
  a test instead of silently changing every result downstream of it. No GPU,
  no AF3, no model weights.

- The vendored design engine is re-vendored against esm 3.5.1. Upstream moved
  the ESMFold2 and ESMC API out of its `transformers` fork and back into the
  `esm` package, renaming the classes (`ESMCForMaskedLM` -> `EsmcForMaskedLM`)
  and making `model._esmc` public. All four functional patches still apply
  unchanged; only the two removal patches needed regenerating.

- `docs/configuration.md` lists every setting with its type and default,
  generated by `make schema` and checked by the repository invariants.
- **The version comes from the git tag** instead of being written in two
  files. Rerun `pip install -e .` after pulling to refresh it.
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

- **Container images**: `containers/{core,design,fold}.Dockerfile`, every base
  pinned by digest, with `containers/images.lock.json` as the one record of
  what each is built from. `core` is built in CI and published to GHCR from
  `main`; `design` and `fold` need a GPU node to build and say so in the lock.
  See `containers/README.md`.
- **AlphaFold 3's parameters are never in an image.** Its source is Apache 2.0
  and may be published; its parameters are licensed to a named requester under
  terms that forbid sharing them, and pushing an image publishes every layer.
  They are bind-mounted. `scripts/containers.sh --check` and
  `tests/test_containers.py` each fail on a `COPY`, `ADD` or download of them
  in any Dockerfile.
- `scripts/containers.sh --check`: every base pinned and matching the lock,
  every pinned version in step, the design image's `esm` commit equal to the
  vendored engine's, and no parameters in any layer. Needs no container
  runtime; runs in `verify_layout.sh` and on every PR.
- `scripts/containers.sh --digests` re-resolves base digests from the registry
  when a base is bumped, and prints them; it edits nothing.
- **`BINDERFORGE_CLUSTER_PROVIDER=container`.** Builds AlphaFold 3's
  `apptainer exec` line from `BINDERFORGE_FOLD_SIF_PATH` (new) and the
  directories the run's contract already carries, binding each host path to
  itself. Writing that line by hand through `BINDERFORGE_FOLD_AF3_EXEC` still
  works and still wins. `doctor` reports the configuration mistakes the
  provider would otherwise exit on after the queue wait.

- **`--scheduler kubernetes`.** Each stage is a Kubernetes Job and each array
  an Indexed Job, all queued at once. Jobs with dependencies are created
  suspended and released by a thin, stateless controller
  (`deploy/kubernetes/`) using Slurm's `afterok`/`afterany` rules; one failed
  array task does not stop its siblings, and nothing is retried. Resources
  are translated from the same settings Slurm uses. See `docs/kubernetes.md`.
  The `design` and `fold` images cannot run stages on Kubernetes yet; `core`
  can.
- A `kind` acceptance test in CI (`.github/workflows/kubernetes.yml`,
  `scripts/kind-acceptance.sh`): a run of the fold half, submitted from inside
  the cluster, completes through the real stage scripts with the AF3 stub.

- **The `design` and `fold` images can run stages on Kubernetes.** Each carries
  the job layer; `fold` also has binderforge in its own virtualenv, exposed at
  `/usr/local/bin/python`, leaving AlphaFold 3's environment untouched. Neither
  has been built or run on a cluster yet.
- `BINDERFORGE_KUBERNETES_AF3_DB_PVC` and `..._AF3_MODEL_PVC`: AF3's databases
  and parameters as their own claims, mounted read-only into the AF3 stages only.
- `doctor` refuses `design.env_mode` other than `none` (when design runs) and
  any provider but `path` under `--scheduler kubernetes`.

- **Preemption.** A task stopped by a signal records an interruption in
  `status/<stage>.interrupted` instead of a sticky failure, and `binderforge
  status` reconciles the markers with the scheduler's verdict.
  `BINDERFORGE_CLUSTER_REQUEUE` chooses `--requeue` or `--no-requeue` (unset:
  the site's default). On Kubernetes, evicted pods are replaced rather than
  counted as failures. See `docs/hpc.md`.

- **The local scheduler runs an array's tasks concurrently**, by what they
  need: one per visible GPU for a GPU stage, each pinned with
  `CUDA_VISIBLE_DEVICES`; up to `min(cpu_count, 4)` for a CPU stage; never
  more than the array's own cap. No GPU means one at a time, as before.

- **On Slurm, each stage's program runs as its own job step (`srun`)**, so a
  time limit or cancel reaches the program and the stage records why it
  stopped. Measured on Bouchet: without it, a time limit SIGKILLed the stage
  before its trap could run. `BINDERFORGE_CLUSTER_SRUN=false` turns it off; a
  run queued before this keeps the old behaviour.

- **Every run records what produced it.** `manifest.json` gains
  `schema_version` (1) and a `provenance` block: the binderforge version, the
  git commit and whether the tree had uncommitted changes, the Python and core
  package versions actually imported, the image, and the sha256 of `uv.lock`.
  The manifest is validated against a model on every write;
  `config/schemas/manifest.schema.json` is generated from it.
- **`uv.lock`**: the core environment's lockfile. The core image installs from
  it, hash-checked, instead of whatever PyPI served on the day; CI fails if it
  falls out of step with `pyproject.toml`. Images record the commit they were
  built from.

- **Runs record the AlphaFold 3 parameters they used, by sha256** (manifest
  schema 2, `provenance.weights`), for runs that load them. The digest is
  cached by file, size and mtime, so the ~1 GB file is not re-hashed on every
  submission. `config/weights.sha256` lists the digests a site recognises; it
  ships empty, because DeepMind publishes no checksum and there are two
  official variants. `doctor` warns, never blocks, on an unlisted copy.
- **Targets record where they came from**: an RCSB target carries the entry's
  revision and revision date, the URL it was read from, and when; every
  target carries UniProt's CRC64 of its sequence, comparable with any UniProt
  record.

- **Every run record is checked when it is written**: `target.json`,
  `design/plan.json`, `screen/candidates.json` and the three `.env` contracts,
  against models that forbid unknown keys and check what later stages rely on
  -- a design plan's task ids are 0..n-1, a screen ledger's `array_index` is
  its position and its candidate ids are unique, a target's length and crc64
  agree with its sequence. A bad record now fails at the stage that wrote it.
  JSON Schemas for all seven records are generated into `config/schemas/`.
- **`scores.csv` is checked before it is written**: the columns a reader needs,
  one row per candidate, known sources, confidences in [0, 1], and ranked by
  the sort key. By hand, in ~25 lines, rather than taking a dataframe-schema
  dependency onto a login node.

- **The MSA cache keys on the databases, not on a label.**
  `BINDERFORGE_FOLD_DB_VERSION` now defaults to `auto`, deriving the version
  from a sha256 over the databases' sorted (relative path, size) -- sizes, not
  mtimes, so an rsync does not throw away a valid cache. Restaging the
  databases now invalidates the cache without anyone having to remember.
  Recorded in the manifest (`provenance.msa_databases`, schema 3) and in a
  sidecar beside the cache; `doctor` warns if it cannot be derived.

- **A finished run records what it cost.** Stage 7 writes
  `results/resources.json`: per stage, elapsed time, peak memory against what
  was requested, and CPU efficiency (the ratio `seff` reports, computed from
  `sacct` rather than depending on a site wrapper). Best effort and written
  after the scores -- a run whose results are good is never reported as failed
  because accounting was unreachable, and the reason goes in the file.

- **`env/design_bouchet.sh` pins the esm commit** instead of following
  `main`. esm decides torch, xformers and triton, so an unpinned esm made
  every rebuild a different environment -- which is how a cluster came to have
  torch 2.11/CUDA 13 and no flash-attn while this repository described torch
  2.8/CUDA 12.8 with it. Both were "correct", three months apart.
- **`containers/design.Dockerfile` now follows that recipe instead of
  contradicting it**: esm first (it is the constraint owner), torch read back
  rather than pinned separately, and flash-attn matched to it or skipped on a
  cu13 torch -- the rule the shell recipe already had. Pinning torch and
  installing esm afterwards, which the first version did, is what leaves
  flash-attn compiled for one torch sitting on another.
- **`doctor` reports a design environment built from a different esm commit.**
  A warning, not a blocker: such an environment may work fine, but it should
  not go unnoticed, which until now it did.
- **`binderforge run --deterministic`** seeds Python, NumPy and torch and
  demands deterministic kernels, so the same design task twice on one machine
  gives the same bytes. Off by default: deterministic kernels are slower and
  `cudnn.benchmark` must be disabled. Strict -- torch raises on an operation
  with no deterministic implementation, rather than warning and carrying on.
  Recorded in the manifest (schema 4).

- **CI runs the suite on Windows as well as Linux**, with a separate fast job
  for lint, `uv lock --check`, shellcheck, an offline link check, and a gate
  that fails if mypy's error count rises above 17. macOS runs weekly in its
  own workflow rather than per PR: its runners are often unavailable here.
- `verify_layout.sh` is gone; `python tests/test_repo_invariants.py` replaces
  it and runs on every platform, with or without pytest.


- **`--controls n`: a negative control arm.** Folds `n` composition-preserving
  scrambles of the selected designs alongside the real ones -- same length,
  same amino-acid multiset, shuffled order -- so a confidence score has a null
  to be measured against. They are ordinary candidates with
  `source=control-scramble` and `control_of` naming their parent, folded and
  scored by the same code, and `binderforge results` now prints the arms side
  by side. Off by default: each control is one more AF3 fold.

### Changed


- **`doctor` reads the site's concurrency limits instead of trusting ours.**
  `design.max_concurrent = 8` and `fold.fold.max_concurrent = 10` were numbers
  someone chose; the site keeps the real ones in its accounting database.
  `doctor` now asks `sacctmgr` for the submitting user's association under the
  account being charged and for the QOS that association carries, takes the
  tighter of the two, and reports a cap that exceeds them — plus a
  `--screen-top` above `MaxSubmitJobs`, which Slurm counts per **array task**.

  Never fatal: Slurm holds surplus tasks rather than failing them, so an
  over-wide cap costs wall-clock, not the run. An unset limit is reported as
  nothing at all rather than as "unlimited", and a site with no accounting
  database, no `sacctmgr`, or an unreadable association gets silence.

- **Where stage 1's alignment is now comes from the contract.** `run.env`
  carries `MSA_DATA_JSON`, written at submit. Stage 2 and stage 5 had each
  spelled out AF3's naming convention themselves — once in shell, once in
  Python — which is two things to keep in step and two different failures if
  AF3 ever names its output differently. The fallbacks stay: the contract says
  where the file *should* land, and AF3 is the one that writes it.

- **An MSA cache hit is served by symlink, not a copy.** An alignment for a
  large target is gigabytes, and a cache entry can never change once its `DONE`
  marker is written, so the copy only wrote a second copy of the same bytes
  onto the same shared filesystem. A hard link would not do: the cache and
  `BINDERFORGE_PATHS_ROOT` are routinely on different filesystems. Files are
  linked and directories recreated, because `rglob` does not descend into a
  symlinked directory and a linked `msa/<run_id>/` would hide the alignment
  from every path walk over the run.

  What this costs you: `runs/<id>/` is no longer self-contained. Pruning a
  cache entry breaks any run still reading it, and archiving a run directory
  alone copies links rather than the alignment. Set
  `BINDERFORGE_FOLD_MSA_CACHE_LINK=0` for a run that has to stand on its own.
  A platform that refuses symlinks falls back to copying on its own.

- **`report.json` records `af3_weight_loads`.** AF3 loads about a gigabyte of
  model parameters per process, and today one fold task is one process, so a
  128-candidate screen pays that cost 128 times. The case for batching several
  complexes into one process rests on making the number smaller, and that
  claim needs a measurement rather than an argument. Counted from
  `status/af3_loads/`, one file per load, and `0` for a run submitted before
  this was recorded.

- **An array stage is complete when every task has recorded ok, counted** --
  not when the highest index finishes. The old test was `TASK_ID + 1 ==
  BF_TASK_COUNT`, which a resumed array breaks twice over: `--array=3,17,90`
  has a task count of 3 and no index 2, so no task would ever satisfy it and a
  stage that had finished would report failed forever.

- **Slurm size strings are parsed as binary, and `ReqMem`'s tag no longer
  breaks them.** `units.parse_size` read `K`/`M`/`G` as powers of 1000, so it
  understated a `G` value by 6.9% and disagreed with `accounting`, which had
  its own correct parser for the same format. It also returned `0.0` for any
  `ReqMem` carrying the per-node/per-cpu suffix (`80Gn`) that most Slurm
  versions emit -- silently, not as an error. There is now one parser;
  `accounting` delegates to it. No printed number changes: both callers used
  it for comparisons, not for display.

- **`design.mem` rises from 96G to 128G, and Bouchet's profile asks for
  192G.** A measured design task peaked at 95.94 GiB against a 96 GiB
  request -- 60 MiB from being killed after six minutes of H200 time. Its
  sibling task in the same job used 53.5 GiB, so the spread is about 2x and
  the old value had no margin for it. If you pinned `[design] mem` in your own
  profile, check it against `results/resources.json`.

- **`results/resources.json` flags a memory request that is too tight or too
  loose.** Above 90% of the request it says to raise it; below 15% it says
  lowering it would shorten the queue wait. The near-miss above was in this
  file all along, as two numbers eleven lines apart.

- **`results/resources.json` labels a stage whose accounting is partial.** The
  file is written by the score stage, so score's own row has always been
  whatever `sacct` knew while score was still running -- `State: RUNNING`, no
  `MaxRSS`, 0% CPU. It now carries an `incomplete` field saying so. The writer
  cannot outlive itself, so this is a label, not a fix; without it the row
  read as a measurement, and these numbers are what the next run is sized
  from.

- **Bouchet's MSA stage asks for 12 hours instead of 24.** The `day` partition
  has `MaxTime=1-00:00:00` and the default asked for exactly that, which made
  the job ineligible for backfill -- it could only start when a node had a full
  24-hour window free, so a one-hour alignment waited days on raw priority.
  Anything below the cap restores backfill. If you run elsewhere, check your
  partition's `MaxTime` against what your stages request.


- **The design stage writes mmCIF, not PDB.** Per-task structure archives now
  hold `<candidate_id>.cif`. AlphaFold 3 already writes its models as mmCIF,
  so a design stage emitting PDB left one run carrying two formats for the
  same kind of object, with the reader converting one of them; PDB also caps a
  file at 99,999 atoms and chain ids at one character, and the wwPDB has
  treated it as legacy since 2014.

  Whether the installed `esm` can write mmCIF depends on its version, so the
  adapter probes (`to_mmcif_string`, then `to_pdb_string`, then `to_pdb`) and
  records what it got. A PDB-only engine still works and its archive still
  says `.pdb` — the format is reported, never assumed.

  **If you wrote your own `DESIGN_ENGINE` plugin:** the dict key is now
  `structure` plus `structure_format`. The old `pdb` key is still read, as
  PDB, so nothing breaks; see [docs/porting.md](docs/porting.md).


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

- `env/design_apptainer.def` is **superseded** by `containers/design.Dockerfile`
  and now says so. It was never reproducible: it ran `apt-get update`, fetched
  the *latest* Miniforge, and installed `esm@main`, so two builds a week apart
  were different environments. It still works and is kept so instructions
  people are following do not break; `doctor` now points at the image instead.
- The no-shared-basenames check now covers `containers/` and `scripts/`, and
  exempts `README.md` alongside `__init__.py`: neither can shadow another file,
  which is what the rule exists to prevent.

### Fixed


- **`--sort-by min_pae_interface` ranked the worst candidates first.** A PAE is
  a predicted error in angstroms, where smaller is better, but `rank` sorted
  every key descending. Because `--top` keeps the head of that order, the flag
  did not merely present the table upside down: it discarded every good
  candidate. Sort direction now follows the metric. Runs that used the default
  `interface_iptm` sort were never affected.
- **`n_samples` in `scores.csv` was one too high.** AlphaFold 3 writes each
  diffusion sample's confidences and a copy of the best one at the job root,
  and the count included that copy, so a default five-sample run reported six.
  It now counts diffusion samples only. A candidate with no per-sample files on
  disk still reports 1, since AF3 wrote its top-level file from a sample.
- **A successful run was reported `FAILED` whenever triage filtered anything.**
  The fold array's size is fixed when the job is submitted -- `min(screen_top,
  n_designs)` -- which is before triage has run, so it is only ever an upper
  bound. Triage keeps however many designs pass its filters, usually fewer, and
  the surplus tasks were dying on an index past the end of the joblist. Because
  failure markers are sticky, one such task marked the whole stage failed. A
  Bouchet pilot folded and scored all three of its candidates and reported
  "fold FAILED, 1 of 4 tasks failed". A task with no candidate now logs that it
  has nothing to fold and exits 0, without calling AF3. An absent or empty
  joblist still fails.
- **Three wrong fix-hints in `binderforge doctor`.** The home-fileset blocker
  named the run root under all three findings, and offered the run-root example
  path as the value for `BINDERFORGE_PATHS_AF3_MODEL_DIR` -- following it would
  have pointed the AF3 weights at the run root. The checkout/data overlap
  blocker told you to keep `BINDERFORGE_PATHS_ROOT` at a path the fileset
  blocker had just said must move.
- **The design stage could not be submitted to `gpu_h200` at all.** That
  partition allows 6 CPUs per GPU and the stage asked for 8, so `sbatch`
  rejected it. Bouchet's profile now sets 6 and records the limit as
  `cluster.max_cpus_per_gpu`, which is checked before the first submit.
- **`LocalScheduler` could not run a stage on Windows.** It invoked
  `["bash", script]`, and `CreateProcess` searches `System32` before `PATH` --
  where `bash.exe` is the WSL launcher, which prints "...has no installed
  distributions" and exits 1 whatever you ask it. It now probes for a shell
  that actually runs. Found by the first Windows CI run, as 110 failures.
- **`date -Is` is GNU only**, so every marker write and log line failed on
  macOS. `-Iseconds`, which both accept, in thirteen places.
- **`scripts/kind-acceptance.sh` would not parse under bash 3.2**: one
  apostrophe in a comment inside `$(cat <<SH ...)`, which bash 3.2 sees
  through quotes, making the whole file "unexpected EOF".
- **`lychee.toml` had never parsed.** `include_fragments` takes a string in
  lychee 0.24, not a boolean, and the error names no key. The config had been
  committed since Phase 2 and never run. It also skipped hidden directories,
  so 13 of 35 Markdown files -- including the PR template -- went unchecked.

- **Determinism was asserted, not enforced.** Four files set
  `CUBLAS_WORKSPACE_CONFIG=:4096:8` and nothing ever called
  `torch.use_deterministic_algorithms`. That variable only changes what cuBLAS
  is permitted to do; on its own it makes nothing reproducible. Runs were
  described as deterministic and were not.

- **The MSA database fingerprint could not read AlphaFold 3's own databases.**
  It walked every file with a 10,000-file cap; the real directory holds
  `mmcif_files/` with ~196,000 entries, so it hit the cap and fell back to the
  constant it exists to replace. Measured on Bouchet. It now reads the top
  level only -- each file as (name, size), each subdirectory as (name, entry
  count) -- which is what a restaging changes, and costs ~4 seconds instead of
  stat-ing 196,000 files.

- **The documentation described AF3 parameter access wrongly.** It said they
  are granted to a named requester by a human; DeepMind now publishes a
  download link under its terms of use. What the terms require is unchanged
  -- non-commercial use, and the parameters must never be published or shared
  -- and so is everything that follows from it (never in an image, mode 400).

- **A preempted task marked its stage failed forever.** SIGTERM ran the
  stage's EXIT trap, which recorded a sticky failure, so a task Slurm requeued
  and then completed still left the stage `failed`. Now an interruption.
  (On Bouchet this needed `--requeue`: its `JobRequeue` is 0 and it cancels
  preempted jobs. On Kubernetes, eviction triggered it unconditionally.)
- **A requeued job truncated its first attempt's log.** Stages now ask for
  `--open-mode=append`.
- **`status` could say `ok` while array tasks were still running**: the last
  index marks the stage ok, but tasks finish in any order. `status` now
  defers to the scheduler.

- `containers/design.Dockerfile` did not install `pydantic`, which
  `binderforge.settings` imports, and its own build check imports settings.
  The image is not built in CI, so nothing caught it.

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

