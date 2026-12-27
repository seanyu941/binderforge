# Usage

## Commands

| command | cost | purpose |
|---|---|---|
`--deterministic` makes a design task repeat itself: the same task, twice, on
one machine, gives the same bytes. It does **not** make output identical across
machines, drivers or GPU models -- ESMFold2 and AlphaFold 3 are not
reproducible across those, and no flag changes that. It costs speed, and it is
strict: if an operation has no deterministic implementation, the run fails
naming it rather than quietly producing a different answer.

| `doctor` | none | check the environment; `--fix` applies safe local fixes |
| `target <spec>` | one HTTP request | resolve a target and show what would be designed against |
| `scaffold <spec>` | none | resolve a scaffold phrase to its canonical form |
| `vocab` | none | list built-in target aliases and scaffold kinds |
| `settings` | none | every setting, its current value and its environment variable |
| `run <target>` | GPU hours | queue a pipeline |
| `runs` | none | list recent runs |
| `status <run_id>` | one `sacct` call | stage states, and why a stage failed |
| `results <run_id>` | none | ranked hits |
| `resume <run_id>` | GPU hours, but only for what is missing | re-queue a run's unfinished work |
| `cancel <run_id>` | none | cancel every queued job for a run |

The first five spend nothing. Use them before committing GPU time.

## Targets

```
1mkc                          a PDB identifier
1mkc:2                        polymer entity 2
1mkc@A56,A121                 restrict design to an epitope
pd-l1                         a built-in alias, which resolves to a PDB id
myAg=MKTVRQERLK...            a literal sequence
./antigen.fasta               a sequence from a file
```

Aliases resolve to PDB identifiers rather than to stored sequences, so presets
and typed input follow one code path and receive the same validation.

Check what a target actually resolves to before spending anything:

```bash
$ binderforge target 1mkc
1mkc · entity 1 · 43 aa · RCSB 1mkc · P21741 · residues 84-126
! This is a FRAGMENT: residues 84-126 of P21741, not the whole protein.
```

A PDB entry is frequently a single domain. Designing several hundred binders
against the wrong one wastes an entire run, so the resolver reports the
entity, the length and the residue range.

## Scaffolds

Plain language in; a canonical form recorded.

```
--scaffold "90aa minibinder"        minibinder:len=90
--scaffold "60-120aa minibinder"    minibinder:len=60-120
--scaffold nanobody                 vhh:cdr=default
--scaffold "18-22aa nanobody"       vhh:cdr3=18-22
--scaffold scfv                     scfv:framework=trastuzumab
--scaffold "scfv from atezolizumab" scfv:framework=atezolizumab
--scaffold "15aa peptide"           peptide:len=15
```

This is a controlled vocabulary, not free-text parsing. The canonical form is
echoed back and written to `design.env` and `manifest.json`, so a run is
reproducible from its own record.

For scaffolds the vocabulary cannot express, supply a template directly. `#`
marks a designable position:

```
--scaffold "template=EVQLV###...WGQGTLVTVSS"
--scaffold @my_scaffold.txt
```

Variable-length regions are sampled on the submitting host, so the exact
prompt for every task is recorded before any GPU work starts.

## Running

```bash
binderforge run 1mkc --pilot                    # 8 designs, 4 folded
binderforge run 1mkc --dry-run                  # build the run directory, submit nothing
binderforge run 1mkc --n 500 --screen-top 128
binderforge run 1mkc --scaffold nanobody --design-on modal
binderforge run 1mkc --stop-after triage        # skip AlphaFold 3
binderforge run 1mkc -c ./my_fastas             # supply your own binders
```

`--n` controls how many binders are generated; `--screen-top` how many are
folded. They are separate numbers because the two scoring systems answer
different questions. The ESMFold2 critics are cheap and correlated with the
generator that produced the designs; AlphaFold 3 is expensive and orthogonal,
and that orthogonality is the reason to spend on it. Folding everything would
be the largest available waste of GPU time.

## Resuming a run

Stage 6 dominates the cost of a run. A screen that died with 126 of 128 folds
done has already spent nearly all of its bill, and re-running it from the top
spends that bill again to recompute results that are sitting in the run
directory.

```bash
binderforge resume <run_id>
```

It prints what it intends to do before asking:

```
msa      skip      already ok
design   skip      already ok
triage   skip      already ok
prepare  skip      already ok
fold     2 of 128 tasks  37,91
score    rerun     an upstream stage is being redone
```

Three rules decide that list:

- a stage marked `ok` is not re-queued;
- an array stage is re-queued as a **sparse array** over the indices that
  recorded no success -- `--array=37,91` under Slurm. Both a failed index and
  an index that never started count as missing: after a cancel, most indices
  have no marker at all;
- every stage **downstream** of one being redone runs again, because its input
  is about to change. `score` above has to re-read a fold directory that is
  gaining two more results.

The indices are the original ones, never renumbered. A task reads its work
from the joblist by position, so task 37 must stay task 37 or it would fold a
different candidate.

**Contracts are not rewritten.** `design.env` and `screen.env` are written once
at submit time and never edited, and a resumed stage reads the same file its
siblings read. Resume can only run a stage again -- it cannot change what the
stage does.

**Resources come from the settings in force now**, not from the manifest. That
is deliberate and usually the point: the common reason a fold task dies is
memory, so

```bash
BINDERFORGE_FOLD_MEM=120G binderforge resume <run_id>
```

is how that gets fixed. The resubmitted jobs ask for the new figure.

`--stage <name>` forces one stage to run again whatever its markers say, for
the cases the markers cannot see -- a corrupted output that still exited zero,
say. `--dry-run` prints the plan and the generated scripts and submits
nothing; it also makes no repair (below).

### Stale markers

A stage marker is a summary of its tasks, and it is **sticky**: `failed` wins,
so that one array task starting up cannot erase a sibling's failure. The side
effect is that after a successful resume the stage marker can still read
`failed` when every task has since succeeded.

Resume repairs that rather than recomputing it:

```
fold     repair    all 128 tasks succeeded; the stage marker says failed
```

Nothing is re-queued. Re-running 128 folds to rewrite one marker file is the
expense `resume` exists to avoid.

## Run directories

```
runs/1mkc_20260822_141203_a3f21b9c/
├── manifest.json         the request, and every setting used
├── target.json           the resolved target; read by every stage after the first
├── run.env               contract for stages 1–2   ─┐ written once at submit,
├── design.env            contract for stages 3–4    ├ never edited afterwards
├── screen.env            contract for stages 5–7   ─┘
├── design/
│   ├── plan.json         task → seed, scaffold, prompt
│   ├── known_binder.json the positive control and its provenance (if asked for)
│   ├── tasks/            one parquet per array task
│   ├── structures/       one archive per array task; mmCIF, named for the candidate
│   └── candidates/       FASTA; the input to the folding half
├── screen/
│   ├── candidates.json   array index → candidate identifier
│   └── jobs/             one AlphaFold 3 input per candidate
├── results/
│   ├── design_triage.csv   cheap scores for every design
│   ├── triage_summary.json what triage selected, and what it skipped
│   ├── scores.csv          AlphaFold 3 scores, ranked, with sequences
│   ├── failures.csv        candidates that produced no output
│   ├── report.json         the headline: counts, sort key, top 10
│   ├── resources.json      what each stage cost, from sacct
│   └── top_hits.fasta
├── logs/
└── status/               msa.ok, fold.failed, score.running, …
```

Every column of every one of those files, with its units and the conventions
that are easy to get wrong, is in
[docs/results-schema.md](results-schema.md).

Design output is aggregated per array task rather than per candidate. Shared
filesystems penalise large file counts, and a 500-design run writing per-design
files would create thousands.

## Negative controls

`--controls n` folds `n` scrambled designs alongside the real ones. Each is a
permutation of a selected design's own residues, so it has the same length and
the same amino-acid composition -- identical pI, net charge and hydrophobic
fraction -- and differs only in the order those residues appear in. A random
sequence of the same length would not do: a score difference could then be
explained by composition rather than by the design.

```bash
binderforge run 1mkc --n 500 --screen-top 128 --controls 16
```

Controls are ordinary candidates. They are folded, scored and ranked by the
same code, with `source=control-scramble` in `scores.csv` and `control_of`
naming the design each came from. `binderforge results` prints the arms side by
side when both are present.

They are not free: each control is one more AF3 fold, which is the dominant
cost of a run, so `--controls` is off by default. Sixteen against a 128-design
screen is a reasonable starting ratio -- enough to see where the null sits
without materially changing the bill.

**Why it matters.** A design arm that does not beat its controls has not been
shown to bind. Without a null arm there is nothing to compare a confidence
score against, and AF3 will report a number for any pair of chains you hand it.

## Positive control

`--known-binder` folds one sequence that is already known to bind this target,
as a third arm:

```bash
binderforge run 1mkc --n 500 --screen-top 128 --controls 16 \
  --known-binder 7x9y:2
```

The scrambles answer "is this score better than noise?". They cannot answer
"could this run have recognised a binder at all?" -- and if the answer to the
second question is no, the first one is meaningless. If AF3 scored *everything*
on this target poorly, a design arm beating the scrambles looks exactly like
success while the run measured nothing.

Both readings are useful:

* the positive control scores **well** -- the assay works on this target, so a
  design arm below it is a statement about the designs;
* the positive control scores **badly** -- this pipeline could not recognise a
  binder for this target, and no other arm in the run means anything. That is a
  result about the method, and it is the one you would otherwise miss.

Four routes to the sequence, resolved by the same code as a target, because a
known binder is just a protein sequence from one of the places targets come
from:

| spec | what it is |
|---|---|
| `--known-binder 7x9y:2` | polymer entity 2 of PDB entry 7x9y |
| `--known-binder ./binder.fa` | a FASTA file |
| `--known-binder pembro=QVQL...` | a labelled sequence |
| `--known-binder QVQLVQSGAE...` | a bare sequence |

The PDB route is the one with provenance worth having. It records the entry,
the entity and the deposition revision in
`<run>/design/known_binder.json`, so the run says exactly which deposited chain
it was compared against rather than "some sequence someone pasted". The bare
sequence is tried last, after aliases, PDB ids and paths, because several of
those are spellable in residue letters.

It costs one AF3 fold. The arm appears as `source=known-binder` in
`scores.csv`, with no `design_score` -- it was never triaged, and a number
there would invite a comparison with the designs' selection scores that means
nothing. `binderforge results` prints it beside the other arms.

Two things are checked before the run is queued, because both are easy to get
wrong and expensive to notice later: a binder under 20 aa is a peptide rather
than a miniprotein, which AF3 treats differently; and a "binder" longer than
the target is usually entity 1 of a complex, which is the target itself.

## Reading the results

`scores.csv` is sorted by `interface_iptm`, not by global ipTM. Global ipTM is
influenced by chain-size asymmetry, and a small designed binder against a small
target is exactly that case; it would reward or penalise designs for their
length rather than their binding.

`min_pae_interface` is worth reading alongside it. It catches the failure ipTM
misses: a binder confidently placed but barely in contact.

Sort direction follows the metric, so the best candidate is always the first
row. `interface_iptm`, `ranking_score`, `iptm` and `ptm` are confidences and
sort descending; `min_pae_interface` and the other PAE columns are predicted
errors in angstroms and sort ascending. This matters beyond presentation:
`--top` keeps the head of that order, so a wrong direction would discard the
candidates you want.

`n_samples` records how many AlphaFold 3 diffusion samples contributed to a
row. A candidate scored from one sample is weaker evidence than one scored
from five. It counts diffusion samples only: AlphaFold 3 also writes a copy of
the best sample at the job root, and that copy is not counted.
