# 4. Fan-out is a job array, never a submit loop

Date: 2026-12-26

## Status

Accepted

## Context

Two stages fan out: design (stage 3) over N batches of candidates, and fold
(stage 6) over M target–binder complexes. A 500-design screen folding its top
128 is 84 design tasks (at the default `batch_size` of 6) and 128 fold
tasks: 212 units of work.

The obvious implementation is a loop: build each task's command, call the
scheduler once per task, collect the ids. It is shorter than array handling,
it needs no index-to-work mapping, and every task can carry its own resource
request. Most example code for Slurm submission looks like this.

It does not survive contact with a shared cluster:

* **Submission is rate-limited.** YCRC caps submissions at roughly 190 per
  hour and explicitly asks users to use job arrays or Dead Simple Queue
  instead of looping over `sbatch`. The 212 units above exceed that on their
  own, so a single run would start failing partway through submission — and
  the half already queued would still run.
* **Partial submission has no good recovery.** A loop that dies at task 60 of
  84 has created 60 jobs that will run, consume GPU time and write output for
  a run whose later stages do not exist. An array is one submission: it either
  exists or it does not.
* **Dependencies multiply.** Stage 4 depends on stage 3. With a loop that is
  84 dependency entries to track and pass on; with an array it is one job id.

## Decision

Every fan-out stage is submitted as exactly one array job. `JobSpec.array` is
`(first, last, max_concurrent)` and renders as `--array=first-last%conc`;
array handling lives in the backend, not in the pipeline.

A whole seven-stage pipeline therefore costs about **seven submissions**,
regardless of how many designs or complexes it covers.

Each array task derives its work from its index alone, by reading the ledger.
The task is a pure function of its index and the contract; nothing is passed
per task.

The index reaches the script as `BF_TASK_ID` on every backend — Kubernetes
derives it from `JOB_COMPLETION_INDEX`, which always counts from zero whereas
a `JobSpec` array may not. The job script does not know which scheduler it is
under, which is "Python decides, Bash obeys" applied to fan-out.

Where the platform has no arrays, the backend supplies them rather than the
pipeline giving them up: Kubernetes uses an Indexed Job, and the local
scheduler runs the indices itself.

Because the array size is an `sbatch` argument, N must be known **before** any
task runs. This is why the design plan is written at submit time, and why the
fold array is sized from `min(screen_top, n_designs) + n_controls + n_known`
before triage has selected anything — an upper bound, with surplus tasks
exiting cleanly rather than an array too small for its work.

## Consequences

**Easier.** Submission cost is constant in the size of the screen. Raising
`--n` from 100 to 5000 changes the array range, not the number of `sbatch`
calls.

**Easier.** One job id per stage, so dependencies and `binderforge status`
stay simple.

**Harder.** Every task in an array shares one resource request, so the request
must cover the *worst* task. The design stage's 128 GiB is one task's 95.94 GiB
peak plus headroom, paid by every task including the ones that used 53 GiB.

**Harder.** The array is sized against an upper bound, so some tasks have
nothing to do. They must exit success with a log line saying so, and the
surplus path needs its own test — `tests/test_surplus_fold_tasks.py` — because
a surplus task that exits non-zero would mark a healthy run failed.

**Harder.** Reading array state means expanding collapsed ranges. `sacct`
prints `12345_[3-31%8]` for pending tasks rather than one row each, and emits
`.batch`/`.extern` sub-steps that must be filtered. `expand_job_id` exists for
this and is the difference between "5 of 32 done" and "5 done, 27 missing".

**What a reviewer should check.** This is the seventh item on the
preserve-list. Any new fan-out stage, or any code path calling `submit()` from
inside a loop over work items, breaks it. The Slurm backend's `sbatch` failure
message already names the likely cause, but by then the jobs are queued.
