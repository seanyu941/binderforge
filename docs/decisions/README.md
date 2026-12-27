# Architecture decisions

Numbered records of choices that are not visible in the code — what was
decided, what the obvious alternative was, and why it was rejected. The format
is [0000-template.md](0000-template.md); the practice is
[ADR 0001](0001-record-architecture-decisions.md).

| # | Decision | Preserve-list item it defends |
|---|---|---|
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions | — |
| [0002](0002-keep-a-bespoke-orchestrator.md) | Keep a bespoke orchestrator rather than Snakemake or Nextflow | the stage graph stays data, not control flow |
| [0003](0003-design-does-not-wait-for-the-msa.md) | Design does not wait for the MSA | design does not wait for the MSA; the halves rejoin at prepare |
| [0004](0004-fan-out-is-an-array-never-a-submit-loop.md) | Fan-out is a job array, never a submit loop | fan-out is an array, never a submit loop |
| [0005](0005-candidate-identity-is-a-minted-id.md) | Candidate identity is a minted id, never a sequence match | ledgers stay keyed on a minted candidate id; no join matches on sequence |
| [0006](0006-af3-batching.md) | *Proposed.* Whether several complexes share one AF3 process | fan-out is an array; indices are the original ones |
| [0007](0007-cpu-stage-merge.md) | *Proposed.* Whether the cheap CPU stages are merged | sticky per-stage markers; design does not wait for the MSA |

Two records are **Proposed**, not Accepted, and stay that way on purpose. Each
states the measurement that would settle it and what blocks that measurement —
a cluster for 0006, twenty submissions of `sacct` data for 0007. A question
whose answer is not yet known is better recorded as an open question with a
stated test than left for the next reader to rediscover. Neither is a licence
to implement the thing it discusses.

The remaining preserve-list items are recorded where they are enforced rather
than here, because the code says why: contracts in
[`records.py`](../../src/binderforge/records.py), markers and exit codes in
[`jobs/_common.sh`](../../jobs/_common.sh), the `afterany` fold→score edge in
[`stages.py`](../../src/binderforge/stages.py).

Write a new one when a change contradicts a record above, or when the obvious
alternative is rejected for a reason a reader cannot see. Keep superseded
records and mark them `Superseded by NNNN`.
