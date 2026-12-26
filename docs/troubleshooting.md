# Troubleshooting

Start with `binderforge status <run_id>`. It reports each stage, what Slurm
says about the corresponding job, and — for a stage that failed — the reason,
the exit code and the log file to read.

## A stage failed

```
  design: 2 of 84 tasks have failed so far (the rest are still going)
    used only 2920K: died before loading models, so this
    is a code or environment problem, not a resource one
    exit 70:0: the stage's own program failed -- the traceback is in this stage's log
    logs: <run_dir>/logs/*design*.err
```

Exit 70 means the traceback is in the stage log, not in Slurm's accounting.
Read it:

```bash
tail -40 <run_dir>/logs/*design*_0.err
```

A `MaxRSS` in the low megabytes against a large request is not a memory
problem — it is a process that exited before loading a model.

## Nothing is running and nothing has failed

`binderforge status` says a stage is `PENDING` and nothing is moving. Run it
again and read the **queued** block: it reports each queued stage's reason
from `squeue`, what to do about it, and when Slurm expects it to start.

```
  queued: 4 stages not started yet
    msa [38383159]: Priority
      queued behind higher-priority work.
      scheduler estimates a start at 2026-12-27T02:40:00
    waiting on an earlier stage: prepare, fold, score
```

**Only the first stage competes for a slot.** Every stage is submitted at
once with Slurm dependencies, so `prepare`, `fold` and `score` waiting on a
dependency is the design working, not three problems. There is one question:
why has the head of the graph not started?

The reasons fall into three kinds.

| kind | meaning |
|---|---|
| waiting | `Priority`, `Resources`, `Dependency` — it will start |
| limited | an account, QOS or reservation limit is holding it back |
| blocked | it will not start until you change something |

A **blocked** reason is the one to act on now: `DependencyNeverSatisfied`
(an earlier stage failed, so cancel the run), `PartitionTimeLimit` (the time
limit exceeds what the partition allows), `InvalidAccount`, or a held job.

If the reason is `Priority` and the estimated start is days away, two things
are usually worth checking before you wait:

- **The time limit.** A job asking for a partition's exact `MaxTime` can
  never be backfilled, because backfill only fills a gap the job is
  guaranteed to finish inside. Compare them:
  `scontrol show partition <name> | tr ' ' '\n' | grep MaxTime`.
- **The memory request.** A large memory request is as hard to schedule as a
  long time limit. `results/resources.json` from a previous run reports what
  each stage actually used, and flags a request that is far larger than
  needed.
- **The account.** `sshare -U -u $USER` lists every account you may charge,
  with its shares. They are often not equivalent, and the default is not
  necessarily the strongest. Set `BINDERFORGE_CLUSTER_ACCOUNT`.

An unrecognised reason is shown as-is with no advice: Slurm's list grows, and
a guessed diagnosis would be worse than none.

## Out of memory

```
  design ended without reporting:
    slurm state: OUT_OF_MEMORY   tasks: {'OUT_OF_MEMORY': 3, 'COMPLETED': 81}
    peak memory: used 95000000K of 96G requested
```

`SIGKILL` cannot be trapped, so a killed stage leaves its marker at `running`
and its log stops mid-line. binderforge asks Slurm instead. Raise
`BINDERFORGE_DESIGN_MEM`, or load fewer models with
`BINDERFORGE_DESIGN_USE_SCALING_CRITICS=0`.

Note that `MEM` is host memory. VRAM is set by `BATCH_SIZE`, and the two fail
differently: a VRAM shortage raises a CUDA error inside the job, while a host
memory shortage is an untrappable kill.

## `No module named 'binderforge'` from an interpreter in /apps

A site Python module followed the job to the compute node and shadowed the
environment. Slurm exports the submitting environment by default.

binderforge records the submitting interpreter in each contract and uses that
absolute path, and `module purge`s before activating the design environment,
so this should not occur. If it does, `module purge` before submitting.

## `Permission denied` running a job script

The executable bit was lost in transfer. Job scripts are invoked through
`bash`, so this is cosmetic, but you cannot run them by hand:

```bash
binderforge doctor --fix
```

To make it permanent, the mode has to be recorded in git:

```bash
git update-index --chmod=+x jobs/[0-9][0-9]_*.sh env/*.sh
```

## `GLIBCXX_3.4.31 not found` importing pyarrow

pyarrow imports on its own but fails once torch has been imported. Importing
torch loads the system `libstdc++.so.6`, and the dynamic linker reuses it for
every later `dlopen`; on RHEL 8 that copy predates the required symbol
version.

The design environment installs an `activate.d` hook that puts
`$CONDA_PREFIX/lib` first. The design worker checks this before loading any
model, so the failure surfaces in seconds rather than after an optimisation
run.

## xFormers reports it cannot load CUDA extensions

`esm` requires both `torch>=2.11` and `xformers>=0.0.35`, and the published
xformers wheel is built for an earlier torch. The two constraints cannot both
be satisfied by released wheels.

ESMC calls `memory_efficient_attention` unconditionally, so a kernel-less
xformers raises mid-design rather than merely running slowly. binderforge
substitutes `torch.nn.functional.scaled_dot_product_attention`, which is built
into torch and dispatches to a fused kernel on recent hardware. The
substitution happens at model load, and only when a probe proves the CUDA
operators cannot dispatch:

```
[engine] xformers has no usable CUDA operators on this torch; routing
         attention through torch SDPA instead.
```

## Nothing survives triage

`design_triage.csv` holds the scores for every design; `triage_summary.json`
records how many were expected, how many were found, and which array tasks
produced nothing.

The isoelectric-point filter is the usual cause for de novo minibinders.
Confirm with `BINDERFORGE_TRIAGE_APPLY_PI_FILTER=0` before changing anything
else.

## Fewer results than candidates

`failures.csv` lists candidates the ledger expected but for which no
AlphaFold 3 output was found. Some attrition is normal at scale. A large
fraction usually means the fold stage hit a resource limit; check
`status` and `sacct`.

## Scores look uniformly mediocre

Check the MSA depth reported by the fold stage. A short or unusual target
gives a shallow alignment, and shallow alignments produce weak predictions
regardless of the binders. `binderforge target <spec>` warns when a target is
short enough for this to be likely.
