# 5. Candidate identity is a minted id, never a sequence match

Date: 2026-12-26

## Status

Accepted

## Context

A candidate has to be followed from the GPU that generated it, through triage,
through AlphaFold 3, to a row in `scores.csv`. Something has to be the join
key.

The sequence is sitting right there. It is already in every one of those
places, it needs no bookkeeping, and a run that loses its id mapping could be
reconstructed from it. Joining on sequence — or on a hash of it — is the
obvious thing, and it is what an earlier version of the scoring stage did.

It is wrong because **a sequence is not unique within a run.** Two design
tasks, with different seeds, can legitimately converge on the same binder.
That is not a bug: it is a weak signal that the sequence is a good one. Under
a sequence join those two candidates become one row. The loss is silent — the
table is still well-formed, still sorted, still has a plausible row count —
and it removes exactly the duplicates that were worth looking at.

Control arms make it worse. A composition-preserving scramble has the same
length and the same residue multiset as its parent, and nothing stops a
scramble from colliding with another design. A sequence join would then file a
control's score under a design, which is the one error that invalidates the
whole comparison the controls exist to support.

## Decision

Identity is minted once, at generation, and carried forward. Never re-derived.

`ids.new_candidate_id(run_id, seed, index)` produces
`d_<run suffix>_s<seed>_<index>`, written into the FASTA header, the design
ledger (`design/plan.json`), the screen ledger
(`screen/candidates.json`) and every results table. Scoring joins on that
string.

The other arms mint ids in the same shape and for the same reason, not merely
for tidiness: `scoring._candidate_id_for` locates a candidate id inside an AF3
output path **by substring**, so an id derived from a human-readable label
could contain, or be contained by, another arm's id. Controls are
`c_<suffix>_<nnn>`; the positive control is `k_<suffix>_000`.

The no-substring property is asserted, not assumed:
`tests/test_known_binder.py::test_the_candidate_id_cannot_be_confused_with_any_other_arm`
builds real designs, real controls and a real positive control, and checks that
no id contains another.

A ledger also records what was **expected**. That is what makes a missing
candidate reportable: walking an output directory can only show what succeeded,
so `failures.csv` exists because the expected set was written down before the
work ran.

## Consequences

**Easier.** Duplicate sequences survive as distinct rows, which is the
information a screen is trying to produce.

**Easier.** Arms stay separable. `source` is trustworthy because no join ever
had to guess which arm a fold belonged to.

**Easier.** Losses are visible. `n_candidates_expected` minus what scoring
produced is the number of candidates that died, reported rather than inferred.

**Harder.** The id has to be threaded everywhere, including into AF3's job
names, and the id's *shape* is now load-bearing — a change to the format has to
preserve the no-substring property, not just stay unique.

**Harder.** Nothing can be reconstructed from the outputs alone. If a ledger
is lost, the candidates in that run cannot be re-identified from their
sequences, by design. Ledgers are written atomically for this reason.

**What a reviewer should check.** This is the fourth item on the preserve-list:
*ledgers stay keyed on a minted candidate id; no join matches on sequence*. In
practice the thing to grep for is a `merge`, `join` or dictionary keyed on
`sequence` or `binder_sequence` anywhere in `fold/` or `design/triage*`. This
decision has been reversed once already — that is why ADR 0001 exists.
