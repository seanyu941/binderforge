# 2. Keep a bespoke orchestrator rather than Snakemake or Nextflow

Date: 2026-12-26

## Status

Accepted

## Context

binderforge schedules a seven-stage pipeline with its own code: a stage graph
in `stages.py`, a `JobSpec`/`Dependency` protocol in `schedulers/protocol.py`,
and three backends behind it (Slurm, local, Kubernetes). Snakemake and
Nextflow both exist, both run on Slurm, both are standard in computational
biology, and both would have supplied the dependency handling. A reader who
opens `schedulers/` sees several hundred lines doing something two mature
tools do already, and reasonably asks why.

The question is not whether those tools work. It is what binderforge would
gain and lose by porting to one.

What a workflow engine supplies that we wrote ourselves: dependency
resolution, retries, and — the real prize — **file-DAG-driven resume**. Ask
for a target, and it reruns only the steps whose inputs changed.

What it does not supply, and what this pipeline is mostly made of:

* **Contracts.** Every stage reads a `.env` file written once at submit time
  and never edited (`records.py`, with generated JSON Schemas under
  `config/schemas/`). A rule's `params:` block is not that: it is recomputed
  per invocation from the config in force at the time, so a reran stage can
  silently use different settings than its siblings did.
* **Ledgers that record what was *expected*.** `design/plan.json` and
  `screen/candidates.json` say how many candidates there should be, which is
  the only way to notice that 2 of 128 array tasks produced nothing. A
  file-driven DAG can only ever see what succeeded; missing outputs look like
  work still to do, not like a loss to report.
* **A minted identity carried across the whole run** (ADR 0005). Both engines
  thread identity through *filenames*. That is precisely the join binderforge
  refuses.
* **One array per fan-out stage** (ADR 0004). Both engines submit one job per
  sample by default. On the target cluster that is a rate-limit violation, and
  getting an array out of either means stepping outside the idiomatic path.
* **Domain preflight.** `binderforge doctor` checks AF3 weights, the database
  directory, the design environment and the Slurm account *before* anything is
  queued, and `--pilot` exercises every stage in one queue cycle. These are the
  commands people actually use first, and neither engine has a place to put
  them.

The AF3 half also constrains the container story that Nextflow is strongest
at: AlphaFold 3's model parameters are non-redistributable, so they can never
be baked into an image and must be bind-mounted wherever the fold stage runs.
A per-process container model does not remove that work.

## Decision

We keep the bespoke orchestrator.

The stage graph stays data (`EDGES` in `stages.py`), so it can be printed by
`--dry-run`, rendered by a front end, and tested without a scheduler. New
execution targets are added as a backend implementing the `Scheduler`
protocol, not by changing the graph.

We revisit this if a second site appears whose scheduler cannot be expressed
as a backend, or if resume (see Consequences) turns out to need more machinery
than an engine would have given us for free.

## Consequences

**Harder.** Resume is ours to build and does not exist yet. A run that dies at
stage 6 is restarted by hand; the AF3 fold stage, which dominates the bill, is
exactly where that hurts most. This is the strongest argument against this
decision and it should be stated plainly rather than argued away — a workflow
engine would have given it free. It is the open item this ADR is most likely
to be revisited over.

**Harder.** Nobody arrives already knowing this orchestrator. A Nextflow user
can read a Nextflow pipeline on day one; here they read `stages.py` and
`docs/architecture.md` first.

**Easier.** The graph, the contracts and the ledgers are testable without a
cluster, which is why the suite runs on a laptop and in CI on kind.

**Easier.** Adding Kubernetes meant writing one backend
(`schedulers/k8s_sched.py`) against a protocol that already existed, rather
than finding out how a given engine expresses `afterany` on a platform with no
such concept.

**What a reviewer should check.** A change that moves dependency logic out of
`stages.py` and into a job script, or that makes the graph depend on run-time
state, breaks "the stage graph stays data, not control flow" — the second item
on the preserve-list. Say so, and link an ADR superseding this one.
