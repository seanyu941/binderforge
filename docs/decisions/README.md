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

The remaining preserve-list items are recorded where they are enforced rather
than here, because the code says why: contracts in
[`records.py`](../../src/binderforge/records.py), markers and exit codes in
[`jobs/_common.sh`](../../jobs/_common.sh), the `afterany` fold→score edge in
[`stages.py`](../../src/binderforge/stages.py).

Write a new one when a change contradicts a record above, or when the obvious
alternative is rejected for a reason a reader cannot see. Keep superseded
records and mark them `Superseded by NNNN`.
