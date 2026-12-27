# 6. Whether several complexes share one AlphaFold 3 process

Date: 2026-12-27

## Status

Proposed — blocked on a measurement that needs the cluster.

This record exists in the Proposed state on purpose. The question is open, the
experiment that closes it is specified below, and writing that down is worth
more than leaving a reader to rediscover both. Do not implement batching
against this record as it stands.

## Context

Stage 6 dominates the cost of a run. Every other stage together is minutes;
one fold is tens of GPU-minutes, and a default screen folds 128 of them.

Today the fold stage is a job array of one task per candidate, and each task
runs `run_alphafold.py` once. That means each task loads the AlphaFold 3 model
parameters from scratch — roughly a gigabyte off a shared filesystem, then onto
the GPU — before it predicts anything. A 128-candidate screen pays that cost
128 times. The parameters are identical every time.

The obvious thing from the code is to batch: hand AF3 several complexes in one
invocation, pay the load once per batch, and let `fold_batch_size` be a
setting. AF3's own input format is a JSON *document*, and its CLI has
accepted a directory of them (`--input_dir`) since some version — which
version, and whether that path shares the loaded parameters across inputs
rather than re-initialising per input, is exactly what is not known here.

Two reasons not to assume the win:

1. **It may already be shared.** If the site's `run_alphafold.py` keeps the
   parameters resident across inputs in a directory run, the saving is
   available without any change to binderforge, and the right fix is a flag,
   not a batching layer.
2. **Batching widens the blast radius.** One array task today is one
   candidate: a task that dies loses one fold, and `resume` re-queues that one
   index. Under a batch of K, a task that dies loses K folds, and the ledger —
   which is keyed on array index — would have to learn that an index stands
   for a range of candidates rather than one. That is a change to the join
   between the ledger and `scores.csv`, which [ADR
   0005](0005-candidate-identity-is-a-minted-id.md) is about keeping simple.

## Decision

Nothing is decided. The spike that decides it:

- On the target site, establish **which AF3 version is installed** and
  **whether a multi-input invocation loads the parameters once or once per
  input.** The second half is the question; the first is only how the answer
  is cited. Measure it, do not read it: run the same N complexes as N single
  invocations and as one multi-input invocation, and compare wall-clock and
  the `af3_weight_loads` tally.
- If parameters are loaded once per input regardless, this ADR is
  **cancelled** and says so: the saving does not exist at this AF3 version and
  a batching layer would add the blast radius for nothing.
- If they are shared, record the measured saving here, then add
  `fold_batch_size` with the blast radius stated in its own docstring: **one
  failed task costs K candidates, not one.**

`report.json` already records `af3_weight_loads`, counted from
`status/af3_loads/` — one file per AF3 process that loaded the weights, with
`--norun_inference` excluded because stage 1 never touches them. That counter
was added ahead of this decision deliberately: the acceptance test for
batching is *a 128-candidate screen reporting fewer weight loads than
candidates*, and a claim about cost that is not measured is an argument.

## Consequences

While this is Proposed, the fold stage keeps one candidate per task, and
`resume` keeps its current guarantee: a failed fold re-queues exactly one
index. Anyone raising `--screen-top` is paying one weight load per candidate
and should know it — the number is in `report.json`.

If batching is later accepted, a reviewer should check that the screen ledger
still maps **array index → candidate** unambiguously. The cheapest way to keep
that true is for a batch to be a contiguous run of indices recorded at submit,
so index arithmetic still answers "which candidates was this task responsible
for" without a second ledger. A scheme that renumbers candidates to pack
batches would break
[ADR 0004](0004-fan-out-is-an-array-never-a-submit-loop.md)'s rule that the
indices are the original ones.
