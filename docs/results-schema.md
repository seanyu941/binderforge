# Results schema

What a finished run leaves in `runs/<run_id>/results/`, column by column, with
units and the conventions that are easy to get wrong. This is the reference
for reading a run you did not submit — or one you submitted months ago.

For the inputs to a run rather than its outputs (`manifest.json`, `target.json`,
the three `*.env` contracts, `design/plan.json`), see
[architecture.md](architecture.md); their shapes are also pinned as JSON Schema
under [`config/schemas/`](../config/schemas/).

## Conventions that apply everywhere

**Identity is the candidate id, never the sequence.** Two design tasks can
legitimately converge on the same sequence, and matching on sequence would
silently merge them. Every table joins on `candidate_id`.

```
d_94de72cc_s00_003      design      d_<run suffix>_s<seed>_<index>
c_94de72cc_000          control     c_<run suffix>_<index>
```

The run suffix is the eight random hex characters of the run id, so a
candidate id names its run. A control id is deliberately *not* derived from
its parent's id: AF3 output paths are matched against known candidate ids by
substring, and `d_..._000_ctrl` would be attributed to `d_..._000`.

**Timestamps are UTC**, including the one inside a run id. Your scheduler
almost certainly reports local time; see
[sites/yale-bouchet.md](sites/yale-bouchet.md) for the five-hour trap that
causes.

**Missing is empty, not zero.** A metric AF3 did not emit is an empty CSV
cell and `null` in JSON. Nothing is filled with `0`, which would read as a
measured value — with one documented exception, `n_samples`, below.

**Sort direction is per metric.** Confidences (`iptm`, `ptm`,
`interface_iptm`, `ranking_score`) are better when larger. Predicted errors
(`min_pae_interface`) are better when *smaller*, and are in **ångströms**.
`scores.csv` is always written best-first for whichever key it was sorted by,
so row 0 is the best candidate regardless of the metric.

---

## `scores.csv`

**One row per candidate** — the best diffusion sample, not one row per
sample. AF3 writes five samples per seed by default and a copy of the best at
the job root; keeping them all would multiply-count every binder in any
downstream ranking.

Sorted best-first by `--sort-by` (default `interface_iptm`).

### Identity and provenance

| column | type | notes |
|---|---|---|
| `candidate_id` | string | the join key; unique in this file |
| `sequence` | string | the binder only, not the target |
| `length` | int | residues in `sequence` |
| `source` | enum | `design`, `byo`, `control-scramble` (negative arm), or `known-binder` (positive arm) |
| `control_of` | string \| empty | for a control, the `candidate_id` it was scrambled from; empty for everything else |
| `seed` | int \| empty | the design task's seed |
| `design_score` | float \| empty | the stage-4 `selection_score` that got it here — **not** an AF3 number. Empty for `byo` and `known-binder`, which were never triaged |
| `is_antibody` | bool | affects which triage filters applied upstream |
| `sample` | string | which diffusion sample this row is, e.g. `seed-1_sample-3`, or `top` for AF3's copy of the best |
| `n_samples` | int | how many diffusion samples the candidate was scored from |

### AF3 confidence metrics

All from AF3's `*_summary_confidences.json`. Any of them may be empty if that
version of AF3 did not emit it.

| column | range | direction | notes |
|---|---|---|---|
| `interface_iptm` | 0–1 | higher better | **the default sort key.** The A–B chain pair specifically, read from `chain_pair_iptm[0][1]` |
| `iptm` | 0–1 | higher better | global, all chains. Skewed by size asymmetry — see below |
| `ptm` | 0–1 | higher better | global predicted TM |
| `ranking_score` | unbounded | higher better | AF3's own overall ranking. **Not** bounded to 0–1: clashes subtract |
| `min_pae_interface` | ångströms, ≥ 0 | **lower better** | lowest predicted aligned error across the interface, from `chain_pair_pae_min[0][1]` |
| `fraction_disordered` | 0–1 | lower better | |
| `has_clash` | bool | false better | steric clash flag |
| `num_recycles` | int | — | how many recycles AF3 ran |

**Why `interface_iptm` and not `iptm`.** Global ipTM is influenced by the
relative size of the chains, and a designed minibinder against a larger target
is exactly the asymmetric case — the number would flatter or punish a design
for its length rather than for its binding. Use `interface_iptm` as the
headline and glance at `min_pae_interface`, which catches the failure ipTM
misses: a binder confidently *placed* but barely touching.

**`n_samples` counts diffusion samples only.** AF3 writes each sample's
confidences *and* a copy of the best one at the job root, so counting files
overcounts by exactly one in the normal case. The floor is 1, not 0, for a
candidate whose per-sample files are absent: AF3 still wrote that file from a
sample, and 0 would read as "scored from nothing".

**`design_score` and the AF3 metrics are not comparable.** `design_score` is
the cheap ESMFold2-critic score triage ranked on; the AF3 columns are the
expensive orthogonal check. The orthogonality is the entire reason to spend
GPU hours on stage 6 — collapsing them into one number would throw away what
the run was for.

### Guarantees

`check_scores` runs before the file is written, so a `scores.csv` that exists
satisfies all of:

- `candidate_id`, `sequence`, `source` and `n_samples` are present;
- one row per `candidate_id`;
- every `source` is a known one;
- `iptm`, `ptm` and `interface_iptm` are within [0, 1];
- rows are ordered best-first for the sort key.

An **empty** `scores.csv` is valid and means every candidate failed. That is a
result, recorded in `failures.csv` — not a malformed file.

---

## `failures.csv`

Candidates the ledger expected and AF3 did not produce. Derived by comparing
the ledger against what is on disk, because a directory walk can only show
successes — silent losses would otherwise be invisible.

| column | notes |
|---|---|
| `candidate_id` | |
| `sequence` | |
| `source` | |
| `reason` | currently always `no confidence output found` |

Empty file, zero rows: nothing was lost.

---

## `report.json`

The run's headline, and what `binderforge results` reads.

| field | notes |
|---|---|
| `run_id` | |
| `n_expected` | candidates in the screen ledger |
| `n_scored` | candidates AF3 produced output for |
| `n_failed` | rows in `failures.csv` |
| `af3_weight_loads` | AF3 processes that loaded the model parameters |
| `sort_by` | which metric ordered the table |
| `top` | the first 10 rows of `scores.csv`, inline |
| `resources` | path to `resources.json`, absent if accounting could not be read |

`n_expected == n_scored + n_failed` always: every ledger entry either produced
output or is a failure.

**`n_scored` is not necessarily the row count of `scores.csv`.** It counts what
was scored, before `--top` and `--min-ranking-score` trim the table. With
neither flag — the default — the two agree.

**`af3_weight_loads` is the cost metric, not a result.** AF3 loads about a
gigabyte of parameters per process, and today one fold task is one process, so
this equals `n_expected` on a healthy run and exceeds it after a resume (a
retried task loads them again). It is here because the case for batching
several complexes into one AF3 process rests on making this number smaller,
and that claim needs a measurement. Counted from `status/af3_loads/`, one file
per load; `0` for a run submitted before this was recorded, which is why it is
read beside `n_scored` rather than on its own.

---

## `design_triage.csv`

Stage 4's output: which designs were selected for AF3, best first. Written
before any folding, so it exists even for a run that stopped after triage.

| column | notes |
|---|---|
| `candidate_id` | |
| `binder_sequence` | |
| `selection_score` | `iptm_weight x iptm_score + iptm_proxy_weight x iptm_proxy_score` |
| `iptm_score` | mean ipTM over the *hero* critics |
| `iptm_proxy_score` | mean distogram proxy over the *scaling* critics |
| `n_critics` | distinct critics that scored this design |
| `seed`, `task_id` | which design task produced it |
| `isoelectric_point` | present when the pI filter ran |

**`fillna(0)` is deliberate but blunt**: a design no critic of one family saw
scores 0 for that half rather than being dropped. That penalises partial
critic coverage, which is the safe direction, and `n_critics` is carried so
the penalty is visible rather than silent.

Controls do **not** appear here. They are built from this selection, so they
exist only downstream of it.

---

## `triage_summary.json`

| field | notes |
|---|---|
| `n_designs_found` | distinct candidates across the task parquets |
| `n_designs_expected` | what the plan asked for |
| `dead_tasks` | design array tasks that produced nothing |
| `n_selected` | designs that passed filters and the `screen_top` cap |
| `n_controls_requested` | what `--controls` asked for |
| `n_controls` | what was actually built |
| `n_known` | 1 if a positive control was folded, 0 otherwise. Counted apart from `n_controls`: it is the opposite arm |
| `control_notes` | why any control could not be built |
| `fasta_files` | the per-candidate FASTA files written for stage 5 |

`n_controls` can be below `n_controls_requested`: a sequence of one repeated
residue has no distinct permutation, and carrying the original would be a
"control" that scores like a design. Such a parent is skipped and said so in
`control_notes` rather than silently substituted.

`dead_tasks` being non-empty is not a failure — a couple of dead array tasks
is normal at scale — but it means `n_designs_found < n_designs_expected`.

---

## `resources.json`

What the run cost, from `sacct`. Written by the score stage.

Top level is `available` (bool), `reason` (why not, if unavailable), and
`stages`. Each stage carries:

| field | units | notes |
|---|---|---|
| `job_id` | | scheduler id |
| `n_tasks` | | array tasks rolled up here |
| `states` | | distinct Slurm states across tasks |
| `elapsed_seconds_max` / `_total` | seconds | max is wall clock for the stage; total is the sum across tasks |
| `max_rss_bytes` | **bytes** | peak across tasks |
| `req_mem_bytes` | **bytes** | what was requested |
| `cpu_efficiency_mean` | 0–1 | `TotalCPU / CPUTimeRAW` |
| `memory_note` | | present only when the request is too tight (≥ 90% used) or too loose (≤ 15%) |
| `incomplete` | | present when the stage had not finished when this was written |
| `tasks` | | the raw `sacct` row per task, field names as `sacct` spells them |

**Byte fields are bytes**, converted from Slurm's binary suffixes
(`96G` = 96 × 1024³). The raw strings inside `tasks` are as `sacct` printed
them.

**The score stage's own row always carries `incomplete`.** This file is
written *by* the score stage, so `sacct` is asked while scoring is still
running: `State: RUNNING`, a few seconds elapsed, and no `MaxRSS` because
Slurm records it when the step ends. The writer cannot outlive itself. For any
*other* stage, `incomplete` means accounting was read early, which is worth
investigating.

**Accounting is best effort and never blocks results.** A run whose science is
good is not reported as failed because the accounting database was briefly
unreachable; the failure is recorded here as `reason` and nowhere else.

---

## `top_hits.fasta`

The top 50 rows of `scores.csv` (or `--top`, if smaller), for pasting into an
order form.

```
>d_94de72cc_s00_003 interface_iptm=0.5400 ranking_score=0.6100 min_pae_interface=3.8600
MKTVRQERLK...
```

The id is the candidate id; the description carries whichever of those three
metrics were present. Controls are included if they ranked — check `source` in
`scores.csv` before ordering anything.

---

## Reading a run with controls

A run submitted with `--controls n`, `--known-binder`, or both has several arms
in one `scores.csv`, distinguished by `source`. `binderforge results` prints the arm comparison
above the per-candidate table, because with controls present that comparison
*is* the headline:

```
arm                   n     best   median   (interface_iptm)
control-scramble      2   0.0800   0.0650
design                4   0.5400   0.2700
known-binder          1   0.7100   0.7100
```

A control holds length and amino-acid composition fixed and varies only the
residue order. So:

- **A design arm that does not beat `control-scramble` has not been shown to
  bind.** Its scores are what this target and this length score at, for any
  sequence.
- The **paired** comparison is stronger than the arm medians: `control_of`
  links each control to the design it was scrambled from, so a design can be
  compared with its own composition-matched null rather than with the other
  arm's average.

`known-binder` is the positive arm: one sequence already shown to bind this
target, folded in the same batch under the same settings. Read it **first**:

- If the positive control scores **badly**, this run could not recognise a
  binder for this target, and no other arm in it means anything — including a
  design arm that beats the scrambles. A negative arm alone cannot detect this,
  because a pipeline that scores everything poorly still scores scrambles
  poorly.
- If it scores **well**, the assay works here, and a design arm below it is a
  statement about the designs rather than about the method.

Its `design_score` is empty by construction, and `control_of` does not apply:
it is nobody's scramble. Provenance for where the sequence came from — the PDB
entry, the entity and the deposition revision — is in
`<run>/design/known_binder.json`, not in `scores.csv`.

Both arms cost AF3 time, which dominates the run, which is why they are off by
default.
