# Contributing

## Running the tests

```bash
pip install -e '.[dev]'
pytest -q
```

The suite needs no cluster and no GPU. The end-to-end tests run all seven
stages through the local scheduler with stubbed model calls, which is enough to
catch a stage writing where the next stage does not look.

### What costs what

Every test carries exactly one of two kind markers, checked at collection time
by `tests/test_markers.py`:

| Marker | Meaning |
|---|---|
| `unit` | pure in-process Python; no subprocess, no scheduler |
| `integration` | spawns a real `bash` or a second interpreter, or drives a scheduler end to end |

`slurm`, `gpu` and `slow` are additive and name a resource rather than a kind.
Nothing needs Slurm or a GPU today; the markers exist so the first test that
does cannot be mistaken for a free one.

```bash
pytest -q -m unit       # the inner loop: a few seconds
pytest -q               # everything except `slow`
pytest -q --runslow     # everything, which is what CI runs
```

`slow` is applied on *measurement*, never on suspicion, and names the measured
cost where it is applied.

### The golden run

`tests/test_golden_run.py` runs the shipped stage 3 worker and stage 4 triage
over a fixed input and compares the result with `tests/golden/design_triage.csv`,
which is committed. It is the gate on **which candidates triage selects and in
what order** — the decision that spends the AF3 budget, and the one no other
test would notice moving.

It needs no GPU, no AF3 and no model weights: the design engine is the stub at
`tests/stubs/design/stub_engine.py`, reached through the `DESIGN_ENGINE`
contract value (see [docs/porting.md](docs/porting.md)).

If a change to triage moves the table, the test fails with the two lists side
by side. When the move is intended:

```bash
pytest tests/test_golden_run.py --regenerate-golden
```

Regenerate it **in the commit that caused the move**, and say in the message
why the selection changed. A golden table regenerated on its own is a review
with the evidence deleted.

### Running off POSIX

Most of the suite drives `jobs/_common.sh` through a real `bash`, deliberately:
the historical bugs in this project lived in shell, and only a test that *runs
the script* would have caught them. Git Bash satisfies that on Windows, so
those tests do run there — `tests/_platform.py` converts each path at the point
it is handed to the shell, because a Windows path inside a shell word loses its
backslashes to escape processing.

Three capabilities cannot be borrowed, and the tests that need them skip with
the capability named in the skip reason: POSIX permission bits, `os.sep == "/"`,
and the privilege to create symlinks. Use `pytest -rs` to see them. Anything
skipped locally is covered by the ubuntu CI job.

Before opening a pull request:

```bash
git add -A                        # see the note below
python tests/test_repo_invariants.py
```

**Stage new files before running the suite.** `tests/test_site_tokens.py`
enumerates what to scan with `git ls-files`, which lists *tracked* files only.
A brand-new doc or module is therefore invisible to it until you `git add` it
— the suite passes locally and CI fails on the same commit. Staging costs
nothing and removes the whole class of surprise.

## Changing a dependency

`uv.lock` is the core environment's exact resolution: the published core image
installs from it, hash-checked, and every run's manifest records its digest.
After editing dependencies in `pyproject.toml`, re-lock with the `uv` pinned in
the `dev` extra and commit both files:

```bash
pip install -e '.[dev]'
uv lock
```

CI runs `uv lock --check` and fails if the two disagree.

## Running the pipeline without AlphaFold 3

`tests/stubs/af3/run_alphafold.py` stands in for AF3. It predicts nothing, but
it reproduces the output layout and flag handling binderforge depends on, taken
from AF3 3.0.1's own source. Point `BINDERFORGE_FOLD_AF3_EXEC` at it and the
real stage scripts run with no AlphaFold, no GPU and no module system:

```bash
export BINDERFORGE_CLUSTER_PROVIDER=path
export BINDERFORGE_FOLD_AF3_EXEC="python $PWD/tests/stubs/af3/run_alphafold.py"
export BINDERFORGE_PATHS_AF3_DB_DIR=/tmp/fake-db      # must exist
export BINDERFORGE_PATHS_AF3_MODEL_DIR=/tmp/fake-model # must exist
```

Its confidences are a deterministic function of the sequences, seed and
sample, so runs are reproducible and candidates rank differently. Numbers out
of it mean nothing biologically. `tests/test_fold_pilot.py` drives the real
fold-side scripts this way; if AF3 changes its output naming, the stub and
`tests/test_af3_stub.py` change together.

## Conventions the layout script enforces

**No two files share a basename**, `__init__.py` excepted. A file copied into
the wrong package would otherwise shadow another silently, and the resulting
`AttributeError` names the importing module rather than the broken one.

**Module-scope `import torch` is permitted only in `src/binderforge/design/esmfold2.py`; imports inside functions are unrestricted.**
Everything else must import on a login node without a scientific stack
present, which is the property this rule protects.

**The vendored engine keeps its upstream copyright notice** and all four
`BINDERFORGE PATCH` markers. See [docs/design-engine.md](docs/design-engine.md).

## Shell in `jobs/`

Job scripts run under `set -euo pipefail`, which makes a function's return
status load-bearing.

- No helper may end in `[[ test ]] && command`. When the test is false the
  compound returns 1, the function returns 1, and `set -e` terminates the
  caller while printing nothing. End helpers with an explicit `return 0`.
- A failing pipeline before an error message swallows the message for the same
  reason; append `|| true` where the failure is expected.
- Every directory a job redirects into must be created at run-directory
  allocation. A shell redirect opens its target before the command runs, so a
  `mkdir` inside the program that writes the file is too late.

`tests/test_job_preamble.py` executes each job script's preamble under
`set -euo pipefail` and asserts these hold.

## Adding a stage

A stage is an entry in `stages.py` (`Stage`, `SCRIPTS`, `ENVIRONMENT`,
`EDGES`), a job script in `jobs/`, and a branch in `pipeline.build_job_specs`.
The graph is data rather than control flow, so `--dry-run` and `status` pick up
a new stage without further changes.

## Adding a scheduler

Implement the four methods in `schedulers/protocol.py` and add a branch to
`get_scheduler`. Nothing above that layer knows which backend it received.

## Releasing

The version is the git tag; no file holds it. To release `X.Y.Z`:

1. In `CHANGELOG.md`, rename `[Unreleased]` to `[X.Y.Z] - YYYY-MM-DD` and add
   an empty `[Unreleased]` above it. Merge that.
2. On the merge commit: `git tag -a vX.Y.Z -m "binderforge X.Y.Z"`, then
   `git push origin vX.Y.Z`.
3. `gh release create vX.Y.Z --verify-tag`, with the changelog section as notes.

Do not attach a wheel: `config/` and `jobs/` are not package data yet, so only
an editable install from a checkout works.
