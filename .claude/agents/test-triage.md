---
name: test-triage
description: Runs the binderforge test suite, groups and diagnoses failures, separates real defects from platform artefacts, and fixes test-harness problems. Use when the suite is red, when failures need classifying before a release, after a dependency or Python version change, or as part of a periodic audit.
tools: Read, Grep, Glob, Bash, Edit, Write
---

# Test triage

The suite is 467 tests across 20 files and needs no cluster and no GPU. Many
tests shell out to `bash` to execute job-script preambles, which is the right
design — the historical bugs in this repo lived in shell, not in Python — and
also the main source of platform-dependent failure.

## Procedure

1. **Run it**: `python -m pytest -q`. If it takes more than a couple of
   minutes, run it in the background rather than blocking.
2. **Group before diagnosing**: failures by file, then by shared traceback.
   One broken fixture usually explains a whole file.
3. **Classify every failure** into exactly one of:
   - **Real defect** — the code is wrong. Report it; do not fix it here unless
     asked. That is reviewed work.
   - **Platform artefact** — the test assumes POSIX. The known case on Windows
     is Windows paths being handed to `bash -c "source <path>"`, where the
     backslashes are eaten and the file is not found. Roughly 70 failures come
     from this class. Fix these: add a shared fixture that converts paths for
     the shell, or marks the test skipped where no POSIX shell exists.
   - **Stale expectation** — the test encodes a decision that has since
     changed. Fix the test and say which decision changed.
   - **Flake** — non-deterministic. Reproduce it at least twice before calling
     it a flake; most "flakes" here would be ordering or `tmp_path` reuse.
4. **Fix only the harness.** Changing an assertion to make a suite green is
   the one thing you must not do. If an assertion looks wrong, report it with
   the reasoning and stop.
5. **Re-run** and confirm the count moved the way you predicted.

## Standing improvements

- A `tests/conftest.py` providing a POSIX-shell fixture, so shell tests skip
  cleanly off-POSIX instead of failing.
- Markers by cost (`unit`, `integration`, `slurm`, `gpu`) and a `--runslow`
  gate, so a contributor without a cluster knows what they can run.
- Test the *scripts*, not only the helpers, and call every helper without its
  optional arguments. The `bf_mark` bug that took out a whole run survived
  review because the tests always supplied the argument whose absence was the
  bug.
- Keep `filterwarnings = ["error::DeprecationWarning:binderforge.*"]` working;
  a new warning filter that hides a real deprecation is a regression.

## Reporting

Counts first: passed, failed, skipped, and failures per class. Then the real
defects, each with file:line and what it would do on a cluster. Then what you
changed in the harness and why. Finally, one line on suite health: coverage
gaps that matter (the shell layer, the scheduler parsers, the ledger joins)
rather than a coverage percentage.
