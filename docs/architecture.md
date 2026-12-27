# Architecture

## Layers

```
cli/           formats. No logic.
api/service    every operation, framework-free. dict in, dict out.
pipeline       allocate, decide, write contracts, queue. "Python decides."
stages         the graph as data, not control flow
schedulers/    slurm | local | kubernetes. Arrays and dependencies.
runs, ledger,  shared state: run dirs, .env contracts, identity
ids, settings
targets/       PDB id | FASTA | sequence | alias  ->  one Target
design/        generation + triage         (only esmfold2.py imports torch)
fold/          MSA, screening, scoring     (AF3 via a provider: module, PATH, image)
jobs/NN_*.sh   "Bash obeys." One argument: a run directory.
```

Arrows point downward only. `design/` and `fold/` never import each other;
they meet at two files inside a run directory, and at runtime they execute
concurrently -- design uses no alignment, so it does not wait for the MSA.

## Schedulers

The pipeline queues every stage at once, with dependencies, and never learns
which backend it got. Each backend expresses an array and a dependency in its
own terms:

| | array | `afterok` / `afterany` | stopped task |
|---|---|---|---|
| **slurm** | `--array=0-N%M` | `--dependency` | requeued per the site's `JobRequeue`, or `cluster.requeue` |
| **kubernetes** | an Indexed Job | Jobs created suspended; a stateless controller releases them ([kubernetes.md](kubernetes.md)) | evicted pods are replaced |
| **local** | the tasks, concurrently (below) | stages run in order; a failed `afterok` cancels the rest | -- |

**local** runs each job to completion before the next, so stages are in
order and dependencies need no bookkeeping. Within an array, tasks run
concurrently by what they need: a GPU array runs one task per visible GPU,
each pinned with `CUDA_VISIBLE_DEVICES` (and one at a time where there is no
GPU), a CPU array up to `min(cpu_count, 4)`, and never more than the array's
own cap. Every array in this pipeline is a GPU stage, so a CPU-count bound
would put several AlphaFold processes on one GPU.

In every backend a task stopped by a signal records an interruption, not a
failure, and `binderforge status` takes the verdict from the scheduler; see
[hpc.md](hpc.md#preemption-and-requeue).

## Run records

Every file a run is made of has a model in `src/binderforge/records.py`
(`manifest.json` has its own, in `manifest.py`), checked when written and
published as JSON Schema in `config/schemas/`:

| file | written by | what the model also checks |
|---|---|---|
| `manifest.json` | submit | schema version; the provenance block |
| `target.json` | submit | `length` and `crc64` agree with the sequence |
| `design/plan.json` | submit | task ids are 0..n-1 -- the array is sized from `n_tasks` |
| `screen/candidates.json` | stage 4 | `array_index` is the entry's position; ids unique |
| `run.env`, `design.env`, `screen.env` | submit | the keys the job scripts read |
| `results/scores.csv` | stage 7 | one row per candidate, ranked, confidences in [0, 1] |

These are hand-offs between halves that never import each other, so the
invariant is not visible from either side alone. Checking at the writer means
a bad record fails at the stage that made it, not three stages later.

## The two seams

**`target.json`** — written at stage 1, read by every stage after. This is the
whole answer to "make the target known to both halves". No shared database, no
API, one file.

**`design/candidates/*.fasta`** — written by stage 4, read by stage 5. The
fold half already accepted "a plain folder of FASTA files, whatever your
design pipeline emits", so the design half writes exactly that.

If wiring the halves together ever requires changing the screening contract,
something has gone wrong.

## Identity

One string, minted once, carried everywhere:

```
d_a3f21b9c_s07_003
  |        |   |
  |        |   index within the batch
  |        seed (= array task)
  run suffix
```

It appears in the design parquet, the FASTA header, the complex JSON `name`,
the AF3 output path, and `scores.csv`. Every join is a dict lookup on this
string. Nothing anywhere matches on sequence — two design tasks can converge
on the same sequence, and a sequence join would silently merge them.

Zero-padding makes lexical order equal numeric order, so `sort` and `ls` agree
with the ledger.

## State

| Where | What | Written by |
|---|---|---|
| `manifest.json` | the request and every setting used | pipeline |
| `target.json` | the resolved target | pipeline |
| `run.env` / `design.env` / `screen.env` | stage contracts | pipeline |
| `design/plan.json` | task -> seed, prompt | pipeline (submit time) |
| `design/known_binder.json` | the positive control, with provenance | pipeline (submit time) |
| `screen/candidates.json` | array index -> candidate | stage 4 |
| `status/<stage>.<state>` | progress markers | job scripts |
| `results/*.csv`, `report.json` | output | stages 4 and 7 |

Contracts are written once at submit time and never edited. Markers are
exclusive — writing `.ok` removes `.running`.

## Failure model

- **Fatal preflight** blocks submission. Non-fatal warns and proceeds.
- **Partial array failure** is expected. Stage 4 and stage 7 depend with
  `afterany`, and the ledgers report what is missing by comparing expectations
  against outputs.
- **Job scripts trap EXIT** and mark the stage failed, so `status` never shows
  a stage stuck at "running" after the job has died. The marker carries the
  *reason* -- an explicit message where the script knew one, otherwise the exit
  code, host and log path -- so `status` can answer "why" without the user
  opening a per-task log. An explicit reason is never overwritten by the trap.
- **Preflight checks the design engine source**, not just the design
  environment. A missing or unpatched `esmfold2.py` is a file stat on the login
  node; without that check it becomes a queue wait plus N array tasks failing
  identically.
- **Guard rails** refuse rather than warn: `--n` above 20,000, candidates
  above `max_candidates`, more than 12 jobs per submit. All overridable with
  `--force` except the job count, which indicates a bug rather than intent.

## Extending it

**A third scheduler** is one class satisfying `schedulers/protocol.py`, plus a
branch in `get_scheduler`.

**A web front-end** is a formatter over `api.Service`. Every method already
returns plain dicts and raises `BinderforgeError` subclasses carrying
`http_status`. Nothing prints; nothing prompts; nothing depends on the working
directory.

**A new stage** is an entry in `stages.py` (`Stage`, `SCRIPTS`, `ENVIRONMENT`,
`EDGES`), a job script, and a branch in `build_job_specs`. The graph is data,
so `--dry-run` and `status` pick it up without changes.

## Shell hazards this codebase has already been bitten by

Job scripts run under `set -euo pipefail`, which makes a function's *return
status* load-bearing. Two rules follow:

1. **No helper may end in `[[ test ]] && command`.** When the test is false the
   compound returns 1, the function returns 1, and `set -e` kills the caller --
   printing nothing, so the log is empty. This took out every stage of a real
   run via `bf_mark <stage> running`. Use an explicit `if`, and end helpers
   with `return 0`. `tests/test_job_preamble.py` asserts the shape.
2. **Every directory a job redirects into must be created at allocation.** A
   shell redirect opens its target before the command runs, so a `mkdir` inside
   the Python that writes the file is too late.

More generally: test the scripts, not only the helpers. The helper tests passed
throughout, because they always supplied the optional argument whose absence
was the bug.

## Constraints that are not negotiable

1. Module-scope `import torch` is permitted only in `src/binderforge/design/esmfold2.py`; imports inside functions are unrestricted. `tests/test_repo_invariants.py` enforces it.
2. No two files share a basename, except `__init__.py`.
3. Nothing durable defaults to scratch.
4. Fan-out is always an array, never a submit loop.
5. Design output aggregates per array task, never per candidate.

Why each of these, and what the obvious alternative was, is in
[docs/decisions/](decisions/). Four of them have their own record: the bespoke
orchestrator, design not waiting for the MSA, arrays over submit loops, and
the minted candidate id. Two further records are **Proposed** rather than
Accepted — AF3 batching and merging the cheap CPU stages — because each waits
on a measurement rather than on an opinion; each names the measurement.
