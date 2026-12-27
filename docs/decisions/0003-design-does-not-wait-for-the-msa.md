# 3. Design does not wait for the MSA

Date: 2026-12-26

## Status

Accepted

## Context

A run has two halves. The AlphaFold 3 half needs a multiple sequence alignment
for the target, built by stage 1, which takes CPU hours — on a cold target,
several. The design half (stage 3) generates candidate binders on GPUs.

Read the stage list in order and stage 3 looks like it belongs after stage 1:
they are numbered 1 and 3, they both concern the same target, and every other
edge in the graph runs downstream-after-upstream. Adding `Edge(Stage.MSA,
Stage.DESIGN)` would make the graph uniform and is a one-line change. It has
been added, in good faith, more than once.

It is wrong because **ESMFold2 and ESMC use no alignment at all.** They are
language-model folders: they take a single sequence. The design stage reads
`target.json` — written by the pipeline at submit time, before anything is
queued — and nothing else from the AF3 half. The alignment it would be waiting
for is not an input to it.

So the edge costs the alignment's whole wall-clock time and buys nothing. On a
target whose MSA takes four hours, that is four hours of idle GPU reservation
per run.

## Decision

There is no edge from `msa` to `design`. The two halves run concurrently and
rejoin at `prepare` (stage 5), which needs both: the alignment and the triaged
candidates.

The absence is written into the graph as a comment at the point where the edge
would go, because an absent edge cannot otherwise be distinguished from an
oversight:

```python
EDGES: tuple[Edge, ...] = (
    Edge(Stage.MSA, Stage.APO),
    # NO edge from MSA to DESIGN: ESMFold2 uses no alignment. The two halves
    # run concurrently and rejoin at PREPARE, which needs both.
    Edge(Stage.DESIGN, Stage.TRIAGE, require_success=False),
    Edge(Stage.MSA, Stage.PREPARE),
    Edge(Stage.TRIAGE, Stage.PREPARE),
    ...
)
```

Stage 1 stays in the graph even on a cache hit (`build_plan(have_msa=True)`
makes it a no-op rather than removing it), so `prepare`'s dependency on it
remains expressible and the bypass logic in `Plan.dependencies` has one fewer
special case.

## Consequences

**Easier.** The wall clock of a run is roughly `max(MSA, design)` rather than
`MSA + design`. On a cold target that is the single largest saving in the
pipeline, and it costs nothing — the two halves use different resources
(stage 1 is CPU, stage 3 is GPU) and different environments.

**Harder.** The graph is not a chain, so it cannot be read as one. Anyone
reasoning about "what runs after stage 1" has to consult `EDGES`, not the
stage numbers. The numbers are an execution *order* for reading `ls jobs/`,
not a dependency order.

**Harder.** A design-stage failure is visible before the MSA has finished,
which looks alarming in `binderforge status` the first time: the run is not
broken, the other half simply has not started yet.

**What a reviewer should check.** This is the ninth item on the preserve-list.
A change that introduces a dependency from the AF3 half into stage 3 — an MSA,
a template, a database path reaching the design environment — breaks it.

The contract enforces this independently: `design.env` carries no `AF3_*` key
at all (they live in `screen.env` and `run.env`), so a design stage that wanted
an alignment could not name where to find one without changing the contract
schema, which is a reviewable event rather than a quiet one.
