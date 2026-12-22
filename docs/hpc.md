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

On a preemptible partition a running task can be stopped and requeued. Most
Slurm sites requeue batch jobs by default (`JobRequeue=1`);
`BINDERFORGE_CLUSTER_REQUEUE=true` asks for it explicitly with `--requeue`,
`false` refuses it with `--no-requeue`, and unset leaves the site's default.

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

**The unit of lost work is one array task.** A preempted design task restarts
from the beginning, not from where its optimisation loop had got to. Saving
the loop mid-flight would mean changing the vendored engine's inner loop --
a new entry in the patch series, against code that is not ours -- to save at
most one task's minutes. Keep `BINDERFORGE_DESIGN_BATCH_SIZE` moderate on a
preemptible partition. For the same reason there is no `--signal` warning
before the time limit: there would be nothing to save.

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
