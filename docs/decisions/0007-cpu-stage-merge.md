# 7. Whether the cheap CPU stages are merged into their neighbours

Date: 2026-12-27

## Status

Proposed — blocked on queue-latency data this repository does not yet have.

As with [ADR 0006](0006-af3-batching.md), the Proposed state is the record: the
question is real, the threshold that settles it is written down, and **"merge
nothing" is a valid outcome** rather than a failure to decide.

## Decision

Nothing is merged. A stage is merged into its neighbour only when **the median
queue latency for that stage exceeds its own median runtime, over at least 20
submissions** drawn from real `sacct` data. Below that line the separate stage
is free in wall-clock terms and the merge costs clarity for nothing.

## Context

Four of the seven stages are small CPU jobs: triage (stage 4), prepare (stage
5), score (stage 7), and the MSA's own bookkeeping. Each is minutes of work.
Each is also a separate scheduler submission, and a submission waits.

If a two-minute job waits eight minutes for a slot, five such jobs have added
forty minutes of waiting to a run for ten minutes of work, and merging them
into the GPU stage that precedes or follows would recover most of it. That is
the case for merging, and it is a good one *if the latency is real*.

What argues the other way is everything the separate stages buy:

- **A stage is the unit of restart.** `binderforge resume` re-queues stages; a
  triage merged into the design array cannot be re-run without re-running
  design, which is the expensive half.
- **A stage is the unit of resources.** Triage needs 1 CPU and 16 GiB; the
  fold it feeds needs a GPU and 80 GiB. Merging them means the cheap work
  holds a GPU allocation while it runs.
- **A stage is the unit of blame.** `status` names the stage that failed. A
  merged stage reports its neighbour's name.

And one stage cannot merge upward at all: **`prepare` needs the MSA.** It
builds the complex inputs from stage 1's alignment, so it cannot join the
design array that runs concurrently with stage 1 — that concurrency is
[ADR 0003](0003-design-does-not-wait-for-the-msa.md), and it is worth more
than a merge.

## Consequences

Blocked, specifically, on data: the Phase 6 `sacct` capture exists but has
nowhere near 20 submissions of these stages, and the pilots so far were small
and queued at quiet times. Guessing from three submissions is how a repository
acquires an optimisation that made things worse at a busy hour.

The measurement is cheap once runs accumulate: `results/resources.json` already
records per-stage submit, start and end times, so the median latency and the
median runtime are a query over the run directories rather than new
instrumentation. Whoever has 20 submissions should run it and record the
outcome here — including, and especially, "merge nothing".

If a merge is later accepted, a reviewer should check that the merged stage
still writes its own marker under `status/`. The preserve-list keeps stage
markers sticky and per-stage; a merge that leaves one stage's success
unrecorded would make `resume` re-run work that had finished.
