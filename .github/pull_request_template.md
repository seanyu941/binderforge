## What this changes

<!-- One paragraph. What a reviewer needs before reading the diff. -->

## Why

<!-- The problem, not the patch. Link the issue or ADR. -->

## Preserve-list

These are the architecture invariants. Tick each one this PR leaves intact; for
any you are deliberately breaking, delete the tick and link the ADR that says
why. See [docs/decisions/](../docs/decisions/).

- [ ] "Python decides, Bash obeys" — job scripts stay pure functions of one argument
- [ ] the stage graph stays data, not control flow
- [ ] contracts are written once at submit time and never edited
- [ ] ledgers stay keyed on a minted candidate id; no join matches on sequence
- [ ] failure markers stay sticky (`failed` wins; `ok` only if nothing failed)
- [ ] `afterany` from fold to score
- [ ] fan-out is an array, never a submit loop
- [ ] `sysexits.h` exit codes
- [ ] design does not wait for the MSA; the halves rejoin at prepare
- [ ] no two files share a basename; nothing durable defaults to scratch

Markers under `status/` are not contracts and may be written per task.

## Verification

<!-- What you ran, and what it said. Numbers, not adjectives. -->

- [ ] `python tests/test_repo_invariants.py`
- [ ] `ruff check src tests`
- [ ] `pytest -q` — paste the counts
- [ ] docs updated, or no doc states anything this change makes untrue

## Reproducibility

- [ ] no new unpinned dependency
- [ ] no new site-specific path, partition or module name outside `config/sites/`
- [ ] contract schema unchanged, or `schema_version` bumped
