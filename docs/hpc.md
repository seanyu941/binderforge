# Running on a shared cluster

Site-neutral guidance. For Yale Bouchet specifically, see
[sites/yale-bouchet.md](sites/yale-bouchet.md).

## Start from a clean module environment

```bash
module purge
module load miniconda
conda activate binderforge
unset PYTHONPATH
export PYTHONNOUSERSITE=1
```

Python modules built by the site (`SciPy-bundle`, `Python-bundle-PyPI`,
`AlphaFold`) set `PYTHONPATH`, and `conda activate` does not clear it. Their
read-only `site-packages` then remains on `sys.path` inside your environment,
which produces two failures that look unrelated to each other:

- `pip` resolves a dependency to the module tree and then cannot replace it:
  `Permission denied: '/apps/.../rich-13.7.1.dist-info/'`.
- Packages appear installed but are borrowed. They disappear on the next
  `module purge`, or when a job runs somewhere the module is not loaded.

Do not use pip's `--user` suggestion in response. `~/.local` is visible to
every Python of the same minor version, including future conda environments,
and shadowing is considerably harder to diagnose than a clean failure.

Job scripts replace `PYTHONPATH` rather than extending it, so a contaminated
login environment cannot follow a job to a compute node. `binderforge doctor`
reports contamination before you queue anything.

## Where to put things

```
<project>/code/binderforge/     the checkout            small, replaceable
<project>/binderforge/          BINDERFORGE_PATHS_ROOT  large, irreplaceable
  runs/                           results, ledgers, logs
  models/af3/af3.bin              the licensed parameters
  models/hf/                      downloaded checkpoints
  cache/msa/                      the alignment cache
```

`runs/` is not self-contained: a run that hit the alignment cache symlinks the
files under `msa/` into `cache/msa/` instead of copying gigabytes of them. Archive or move
the two together, or re-run the one job with
`BINDERFORGE_FOLD_MSA_CACHE_LINK=0`. Pruning `cache/msa/` while a fold is
still reading it breaks that fold.

Keep the checkout and the data root apart. `.gitignore` lists `runs/`,
`models/` and `cache/`, and `git clean -fdx` removes ignored files — a
checkout placed on top of a data root turns one routine clean into the loss of
weights you had to request by name. `doctor` treats an overlap as a blocker.

Home directories are the smallest fileset on most clusters and limit file
count as well as bytes. This workload is unusually good at exhausting both: a
single design environment is tens of gigabytes across roughly 150,000 files,
and one build downloads several gigabytes of CUDA wheels that pip caches and
never reuses.

```bash
export PIP_CACHE_DIR="${TMPDIR:-/tmp}/pip-cache-$USER"
```

`env/design_bouchet.sh` sets this itself. It also resolves a separate problem:
flash-attn's `setup.py` renames a downloaded wheel into pip's cache, and
`rename(2)` cannot cross filesystems.

`doctor` warns when the pip cache, the Hugging Face cache or a conda
environment directory is inside your home directory, and when the run root is
on the same fileset as home.

## Scheduling

binderforge submits one job per stage and expresses fan-out as job arrays.
Most sites rate-limit submission, and arrays are the supported way to run many
similar tasks. A seven-stage run costs about six submissions regardless of how
many designs it covers.

Two dependency edges are deliberate:

- The design stage depends on nothing. ESMFold2 is a language-model folder and
  uses no alignment, so design runs concurrently with the MSA rather than
  behind it. On a target whose alignment takes four hours, that is four hours
  saved. The two halves rejoin at the screen-preparation stage.
- Scoring depends on folding with `afterany`, not `afterok`. At 128 array
  tasks a few will fail to node problems, and two dead tasks must not hide 126
  good results.

## Preemption and requeue

A running task can be stopped -- by a time limit, a cancel, preemption by a
higher-priority partition -- and, if the job allows it, requeued.
`BINDERFORGE_CLUSTER_REQUEUE=true` asks for `--requeue`, `false` for
`--no-requeue`, and unset leaves the cluster's `JobRequeue` default.

Check your site's defaults with `scontrol show config | grep -E
'JobRequeue|PreemptMode|KillWait'`; a site page under `docs/sites/` records
them where they have been measured. A site with `JobRequeue = 0` does not
requeue by default, and one with `PreemptMode = CANCEL` cancels a preempted
job rather than requeueing it -- there `--requeue` matters for node failures
and a manual `scontrol requeue`. A requeued job keeps its id, gets
`SLURM_RESTART_COUNT=1`, and with `--open-mode=append` both attempts land in
one log.

What happens to a stopped task:

- **It records an interruption, not a failure.** A preemption, a time limit
  and a cancel all arrive as SIGTERM, so from inside the job they cannot be
  told apart. Failure markers are sticky -- a requeued task that then
  succeeded could never clear one -- so the job appends a line to
  `status/<stage>.interrupted` instead, and exits 143.
- **`binderforge status` asks the scheduler for the verdict.** If the job then
  ended without success (a time limit, a cancel, a requeue that failed), the
  stage is reported failed, with the interruption as the reason. If the task
  was rerun and succeeded, the stage is ok, and the interruption is listed.
- **Its log is kept.** Every stage asks for `--open-mode=append`: a requeued
  job keeps its job id, so its log has the same name, and Slurm's default
  would truncate the first attempt's.
- **Its output is all or nothing.** Design task output is written beside its
  final name and renamed into place, so a task stopped mid-write leaves no
  truncated file for its rerun or for triage.

**On Slurm, the signal has to reach the program.** Measured on a Slurm 25.11
cluster with throwaway jobs (`docs/sites/`): at a time limit, a batch script's
*foreground* program was not
signalled at all, so the script's trap was deferred until the SIGKILL 30 s
later and never ran -- the stage died recording nothing. Run as its own job
step (`srun <program>`), the program got SIGTERM, ended, and the trap ran
within `KillWait`. So each stage runs its program -- the design
worker, the core Python stages, AlphaFold 3 -- as an `srun` step (`bf_step` in
`jobs/_common.sh`; `BINDERFORGE_CLUSTER_SRUN=false` turns it off). Wrapping the
whole stage script in one step was measured too and does not work: the step's
own process is then the stage's bash, and its program is again unsignalled.
A step sees the job's CPUs and GPU (both measured; `--cpus-per-task` is still
passed explicitly, because srun's inheritance of it has changed between Slurm
releases).

**The unit of lost work is one array task.** A preempted design task restarts
from the beginning, not from where its optimisation loop had got to. Saving
the loop mid-flight would mean changing the vendored engine's inner loop --
a new entry in the patch series, against code that is not ours -- to save at
most one task's minutes. Keep `BINDERFORGE_DESIGN_BATCH_SIZE` moderate on a
preemptible partition. For the same reason there is no `--signal` warning
before the time limit: there would be nothing to save.

## What a run cost

`results/resources.json`, written by stage 7 beside the scores: per stage,
elapsed time, peak memory against what was requested, and CPU efficiency --
CPU time burned over CPU time reserved, the number that shows a stage holding
eight cores to use one. Use it to size the next run; `design.mem` and the
per-stage times are guesses until a real job has run.

It is best effort. If `sacct` is not reachable from the node that scored the
run, the file says so and the scores are unaffected.

## Interpreting a failure

`sacct` reports `ExitCode` as `<code>:<signal>`. binderforge follows
`sysexits.h`, so the code identifies the kind of failure without opening a log:

| code | meaning |
|---|---|
| 64 | bad arguments to the job script |
| 65 | a contract file was missing from the run directory |
| 69 | an environment could not be loaded (conda, module, interpreter) |
| 70 | the stage's own program failed — the traceback is in that stage's log |
| 78 | the run is configured inconsistently |
| 137 | SIGKILL — usually out of memory, or `scancel` |
| 143 | SIGTERM — usually the time limit |

70 means read the log. 137 means read `MaxRSS`. See
[troubleshooting.md](troubleshooting.md).
