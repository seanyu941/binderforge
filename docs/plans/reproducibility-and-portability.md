# binderforge: reproducibility, portability, and structure work plan

**Revision 5.** Four cold reads by plan auditors with no context: NOT READY
(12 blockers), NOT READY (6), then READY WITH NOTES twice (11 notes, then 12).
Every correction verified against the repo and applied. The loop is closed;
execution begins at Phase 1. Three statements this plan previously made about
current code were false and are retracted in place rather than quietly fixed —
see the Key specifications section and the audit history at the end.

## Scope

Bouchet is the only target site today. Kubernetes is the cloud target. No
published results depend on current run directories, so schemas change freely
now and carry `schema_version` from first write.

## What I read

All tracked files (96 at audit time, 109 now that the agents and this plan are committed): `src/binderforge/**` (47 `.py`, 40 excluding
`__init__.py`), `jobs/`, `env/`, `docs/`, `tests/` (20 files, **494
collected**), `pyproject.toml`, `verify_layout.sh`.

## What must not be lost

Every phase rewrites something. These are correct and load-bearing, and
**each phase's pull request ticks this list** via the PR template added in
Phase 2:

- "Python decides, Bash obeys": job scripts are pure functions of one argument
- the stage graph as data, not control flow
- contracts written once at submit time, never edited
- ledgers keyed on a minted candidate id; no join matches on sequence
- sticky failure markers (`failed` wins; `ok` only if nothing failed)
- `afterany` from fold to score (`stages.py:26`, `jobs/07_score.sbatch:4`)
- fan-out is always an array, never a submit loop
- `sysexits.h` exit codes (`_common.sh:34-40`)
- design does not wait for the MSA; the halves rejoin at prepare
- no two files share a basename; nothing durable defaults to scratch

**Contracts are immutable; markers under `status/` are not contracts** and may
be written per task. Phase 8's resume depends on this distinction.

## What "reproducible" means here

- **Tier 1 — provenance (required, all stages).** Any run traces to the
  commit, lockfiles, container digests, weights and settings that made it.
- **Tier 2 — stable selection (required, triage and score).** Re-running on
  the same artefacts yields the same top-N and ranking order.
  `design/triage.py:111` already sorts on `["selection_score",
  "candidate_id"]`, so this is partly satisfied today.
- **Tier 3 — bit-identical structures (opt-in, `--deterministic`).** ESMFold2
  and AF3 are not bit-reproducible across driver or hardware changes, and the
  docs say so rather than implying otherwise. **Acceptance:** a CPU-only
  design task under `--deterministic` yields byte-identical output across two
  runs on one machine. (Revision 3 left Tier 3 unfalsifiable.)

---

## Defects

### A. Reproducibility

1. **Nothing is pinned.** `env/design_bouchet.sh:179` installs
   `esm@git+https://github.com/Biohub/esm.git@main`; `:165` comments "Nothing
   below pins a torch version. Upstream moves; we follow."
2. **The freeze file leaves the repo** (`env/design_bouchet.sh:379`).
3. **No `.gitignore`**, though `docs/hpc.md:45`, `preflight.py:447` and
   `tests/test_resource_limits.py:515` depend on one. Eight untracked
   `__pycache__/` directories sit in the tree today.
4. **No CI.** **70 of 494 tests fail** and nothing noticed.
5. **`manifest.json` records settings but not code** (`pipeline.py:156–170`).
6. **Version hardcoded `0.1.0`** (`pyproject.toml:3`, `__init__.py:12`).
7. **Determinism asserted, not enforced:** `CUBLAS_WORKSPACE_CONFIG` in three
   code locations, **zero** calls to `use_deterministic_algorithms`.
8. **MSA cache key is a hand-edited string** (`settings.py:268`).
9. **Weights checked by size, not digest** (`fold/weights.py:23`).
10. **Targets have no retrieval provenance** (`targets/resolver.py:45–58`).
11. **13 dangling references across NINE files** — not eight, as revision 3
    said; its own enumeration lists nine. `docs/porting.md`:
    `env/design_bouchet.sh:389`, `design/engine.py:4` and `:52`,
    `design/worker.py:8`, `preflight.py:524,541,547`,
    `tests/test_engine_adapter.py:159`, `tests/test_failure_visibility.py:39`
    and `:145`, `verify_layout.sh:68` (7 files, 11 refs). `PATCHES.md`:
    `settings.py:223`, `tests/test_settings.py:29` (2 files, 2 refs).
    `test_failure_visibility.py:39` is an **assertion**.
12. **The engine contradiction is in two places.** `design/engine.py:49–51`
    and `docs/design-engine.md:117`. `preflight.py:524` is already correct.
13. **`py.typed` ships with no `[tool.mypy]`.**

### B. Portability

14. **No config file.** `env_var_table()` returns **exactly 70** names.
15. **Nine `src/` files carry site tokens.** Beyond `settings.py` (`:146`,
    `:208`, `:270–298`), `preflight.py`, `schedulers/slurm_sched.py` and
    `design/worker.py`: `design/planner.py:99`, `design/emit.py:12`,
    `design/modal_proxy.py:5`, `fold/lmod.py:4`, `runs.py:43`. **Four are
    module docstrings** — not five, as revision 3 said, which contradicted
    itself by one. **`design/planner.py:99` is a user-facing value**: the
    `"note"` key of the estimate dict, reading "Bouchet standard-tier GPU
    hours are free…".
16. **Lmod assumed by every job script** (`_common.sh:203,207`, and the
    Apptainer load nearby), no-opping via `|| true` where absent.
17. **AF3 is a cluster module only.** `bf_load_af3` is called by exactly
    `jobs/01_msa.sbatch:25`, `jobs/02_apo_predict.sbatch:8`,
    `jobs/06_fold_array.sbatch:9`; stage 5 depends on their output.
18. **One of three environments is containerised.**
19. **The scheduler abstraction is inverted:** `_common.sh:129–143` reads
    `SLURM_ARRAY_*`; `local_sched.py:54–56` fabricates them.
20. **Modal is the only cloud backend, stage 3 only.**
21. **No preemption story.**

### C. Structure

22. **The vendored engine carries SEVEN changes, not four or five.** Revision
    3 said five and was still wrong: `esmfold2.py:30–40` lists four
    `BINDERFORGE PATCH` markers **plus three named removals** — the
    `# ---- Modal ----` section, the PEP 723 script header, and
    `import modal`. `verify_layout.sh:71–73` enforces only the last.
    `esmfold2.py:43` adds a "KEPT BUT UNUSED" annotation that is not a change.
    **Phase 3 re-derives this count from the file's own REMOVED list before
    writing any patch**, because its acceptance is byte-exact.
23. **`settings.py` hand-rolls configuration** (423 lines); `:73–77` has
    `"str | None": str`, discarding optionality.
24. **`FoldStage` repeats one shape five times** (`:270–298`) plus five
    `*_resources()` methods (`:307–329`).
25. **The sacct range expander exists twice**, `slurm_sched.py:74–86` and
    `:270–283`.
26. **`verify_layout.sh` hardcodes a 73-entry manifest**, mutates the tree
    (`chmod +x`, `:90–91`) from a command named "verify", and omits exactly
    three tracked files: `CONTRIBUTING.md`, `design/attention.py`,
    `py.typed`. **Nine files reference the script by name** and will go stale
    when it is deleted — `CONTRIBUTING.md:17`, `docs/architecture.md:124`,
    `docs/design-engine.md:24,119`, `docs/installation.md:14,25`,
    `docs/sites/yale-bouchet.md:634`, `docs/troubleshooting.md:65`,
    `preflight.py:415`, `pyproject.toml:73`. These are shell command lines and
    prose, **not Markdown links, so no link checker catches them**.
    `docs/installation.md:25` is the documented install procedure.
27. **Four inconsistent statements of the torch rule; module-scope
    `import torch` exists in exactly ONE file.** `esmfold2.py:69–71` is the
    only one; `engine.py:99` and `attention.py:51` are in-function, which the
    rule permits; **`worker.py` imports torch nowhere** while `worker.py:3`
    declares "This is the only module in the project that imports torch".
    `engine.py:18–19` states a two-module rule. `architecture.md:14,124` says
    `worker.py` only. `CONTRIBUTING.md:26` and `verify_layout.sh:101` allow
    three.
28. **The patch count "four" appears in EIGHT places**, two of which revision
    3 missed entirely: `engine.py:4`, `engine.py:52`, `esmfold2.py:51`,
    `preflight.py:543`, `preflight.py:547`, **`tests/test_engine_adapter.py:249`**,
    **`tests/test_failure_visibility.py:380`**, `docs/design-engine.md:118`,
    `verify_layout.sh:63,67`. All become wrong the day the count is corrected.
29. **`docs/configuration.md` is 103 lines of prose with zero table rows**,
    covering **31** distinct `BINDERFORGE_*` names of 70 — a partial
    hand-written subset.

### D. Efficiency

30. **Stage 6 reloads AF3 once per candidate.** `batch_size` solves this for
    design (`cmd_run.py:20` → `engine.py:120`); fold has no equivalent.
31. **Three tiny CPU jobs** pay full queue latency for seconds of work.
32. **The MSA cache copies** (`msa_cache.py:51,74`).
33. **No resume, and the ledger cannot support one.** `ScreenLedger`'s own
    docstring (`ledger.py:122`) is "array index -> candidate";
    `jobs/06_fold_array.sbatch:22` gates `ok` on `SLURM_ARRAY_TASK_MAX`.
    **Nothing records per-task completion**, and `protocol.py:63`
    `array: tuple[int,int,int]` cannot express sparse indices.
34. **Concurrency caps are guesses** (`settings.py:152/214/293`).
35. **Stage 2 and `load_target_msa` reconstruct AF3's naming**
    (`screening.py:27–39`).

### E. Domain conventions

36. **No answer to "why not Snakemake or Nextflow".** **Decided: keep the
    bespoke orchestrator** — the dependency graph, contracts and ledgers are
    good and a port discards them — **and write the ADR.** Revisit if a second
    site appears. (Revision 3 wrongly also listed this under "Still open",
    inviting a reader to wait for a decision already made.)
37. **No ADRs.**
38. **No machine-readable schemas.**
39. **No results data dictionary.** `design_score`, `selection_score`,
    `ranking_score` are three different things, all real.
40. **Structures emitted as PDB** (`engine.py:182` probes
    `to_pdb_string`/`to_pdb`; `worker.py:143` writes `f"{cid}.pdb"`).
    `esmfold2.py:104` imports only a constant from
    `esm.utils.structure.mmcif_parsing` — **not a writer**.
41. **No control arms.**
42. **No regression benchmark.**
43. **Resource accounting not captured.**
44. **No `srun` wrapping.**
45. **Packaging stops at the repo.**
46. **No pre-commit, `Makefile`, devcontainer or docs build.**
47. **No `CHANGELOG.md`, `codemeta.json`, DOI.**

---

## Key specifications

Revision 3 published a *count* of site-token matches; three auditors have now
shown counts are the thing that rots. **Publish the rule, not the number.**

**Site-token regex** (case-insensitive, `--include='*.py' --include='*.sh'
--include='*.sbatch' --include='*.md'` over tracked files in `src/`, `jobs/`,
`env/`, `docs/`, excluding `docs/sites/` **and `docs/plans/`**):

```
\b(yale|bouchet|mccleary|grace|ycrc|getquota|slurm_checkup|gpu_h200|palmer|roberts)\b
|(?<![a-z_])pi_[a-z0-9]+|/vast/|/gpfs/|\$HOME/project
|^\s*\w*partition\w*:?\s*str\s*=\s*"(day|week|gpu|gpu_devel|gpu_h200|mpi|scavenge)"
```

Three corrections the fourth audit forced, each verified:

- **`pi_[a-z0-9]+` was unanchored and matched `apply_pi_filter`**
  (`settings.py:338`, `triage.py:41`). Under the severity rule below a field
  name is a *value*, so the sweep would have failed permanently on
  `BINDERFORGE_TRIAGE_APPLY_PI_FILTER`, a documented public env var that
  cannot be renamed away. Hence the negative lookbehind.
- **The rule missed tokens the defect list itself cites.** Defect 15 names
  `settings.py:146`, which is `partition: str = "day"` — invisible to the old
  pattern. Rule and list disagreed in both directions. Hence the third clause.
- **`docs/plans/` must be excluded**, or the invariant test flags this very
  document: it lives under `docs/` and contains 11 hits.

Two severities: an occurrence in a **value or user-facing string fails**; one
in a **comment or docstring warns** and is listed. This is why
`design/planner.py:99` is a blocker and `runs.py:43` is not. **The test
records the current baseline rather than asserting a count.** Revision 4
quoted "18 case-sensitive, ~34 insensitive" as the calibration; the fourth
audit reproduced neither over the stated scope, getting 24 and 56. The figures
are dropped rather than corrected — publishing a count is the habit this
section exists to break.

**Vendored change count — the rule, not the number.** The count has been wrong
in four consecutive revisions (four, five, seven, and revision 4's "eight
places" contradicted by its own ten-item list). It is not corrected again
here. Instead: **`vendor/patches/manifest.json` is the authoritative
enumeration**, and every prose mention becomes a pointer to it rather than a
number. Note that `CONTRIBUTING.md:30` — "all four `BINDERFORGE PATCH`
markers" — **stays true** after any correction, because there really are four
markers; the larger figure counts markers plus removals. A blind
find-and-replace there would introduce a new error.

**Relocation scope (Phase 4):** values and user-facing strings move to the
site profile. Docstrings are reworded opportunistically and only warned on.

**Schemas (Phase 6), enumerated:** `manifest.json`, `target.json`,
`design/plan.json`, `screen/candidates.json`, and the three `.env` contracts
(`run.env`, `design.env`, `screen.env`).

`results/scores.csv` gets column validation at `fold/score_cli.py:32`, its only
writer (`api/service.py:199` only reads; `runs.py` never touches it).
**Revision 4 said this was "validated by `pandera`" in the present tense.
`pandera` does not exist anywhere in this repo — not in any module, not in
`pyproject.toml`, not in a lockfile. I invented it.** Adding it is a new
dependency decision this bullet now owns: either take `pandera` as a `dev`
extra, or assert the column set and dtypes by hand in ~20 lines. **Recommend
by hand** — one more dependency on a login node to check seven column names is
a poor trade.

**Weight verification (Phase 6):** `fold/weights.verify_digests()`, called
from `preflight.run()`. **Revision 4 claimed `pipeline.submit()` "already
consults" preflight, making this "a location, not a hope". That was false:**
`pipeline.py:25` imports only `Problem, fatal`, and `submit()` acts on a
caller-supplied list. The real call sites are `api/service.py:87` and `:130`,
and `:130` is guarded by `if not skip_preflight:` (`:125`) — an explicit
bypass. So the honest guarantee is "the API layer verifies digests unless
asked not to". Two consequences: name `service.create_run()` as the call site,
and keep the check **graded** — `preflight` deliberately does not block an
MSA-only or design-only run for lacking AF3 weights it will never load, and a
digest check that blocks those runs would contradict that design.

**AF3 weight-load instrumentation (Phase 8):** one `bf_log` line per
`bf_load_af3` invocation, counted from the stage log, plus an
`af3_weight_loads` field in `report.json`. Without this, Phase 8's acceptance
measures nothing.

**Alias layer (Phase 4):** `src/binderforge/_env_aliases.py`, generated by
`make aliases`, checked in, and diffed by CI. Adding a field without
regenerating fails the build rather than silently dropping an env var.

**Container registry (Phase 5):** `ghcr.io/seanyu941/binderforge-{core,design,fold}`.
Acceptance permits locally built images via `kind load docker-image`, so it
does not block on registry provisioning.

---

## Work plan

Phases are numbered in **execution order**. Revision 3 kept a "Phase 0" after
reordering, which guaranteed someone would eventually read them in file order.

### Phase 1 — test triage
Two pull requests, per the third auditor: the instrument needed before
anything else is the *classification*, not a green suite.

**PR 1a — classify.** Two preparatory steps first, both from the fourth audit:
**land `.gitignore` and delete the eight existing `__pycache__/` directories
before measuring** (pulled out of Phase 2 — the measurement is otherwise taken
on a dirtier tree than CI will see, and at least one later acceptance grep
returns binary matches from those directories); then
`pip install -e '.[dev,parquet]'` **and re-measure**, since 2 of the 70
failures are `ModuleNotFoundError: No module named 'Bio'` and
`biopython>=1.81` is a declared core dependency (`pyproject.toml:16`). That is
an un-provisioned dev environment, not a platform artefact, so the real POSIX
count is unknown until this runs.

Then a written table of every failure, **classified by observable signature,
not by symptom** — revision 4's categories were not disjoint, since a bash
subprocess failing on Windows surfaces *as* `assert out.returncode == 0`:
- *shell-path artefact*: stderr shows a Windows path handed to `bash`, or
  `/bin/sh: not found`
- *privilege artefact*: `OSError: [WinError 1314]` (4, confirmed exact)
- *real defect*: the process ran to completion and the asserted value was
  wrong

**Executed. Result: 67 failures, not 70** — `biopython` fixed 3, not 2. Final
categories, disjoint by root cause: shell-path 42 (re-derived from the "~49"
estimate), posix-home 9, posix-pathsyntax 6, posix-modebits 5, privilege 4,
**real defect 1**. Nothing undetermined — every failing shell body was re-run
with `cygpath`-converted paths and nothing else changed.

**"Harness interaction" was not a category and is struck.** The count of 6 was
right and the diagnosis wrong: each is a plain `StopIteration` on the test's
own `next()` over an exhausted generator, which PEP 479 relabels as it crosses
pytest's generator hook wrapper. A traceback *presentation* artefact, not a
cause — no `conftest.py` change would have fixed one. Real causes: posix-home
×4, posix-modebits ×1, shell-path ×1.

The one real defect — `jobs/*.sbatch` committed `100644`, failing
`test_job_invocation.py:124` on any fresh clone — is issue #4, fixed.
- **Acceptance:** `docs/audits/test-triage.md` classifies every failure in the
  post-install re-measure and records the before/after counts; every failure
  classified as an artefact **names the platform capability it needs**; every
  real defect has a GitHub issue labelled `test-triage`. (The capability
  clause is what stops this being self-certifying — revision 4's wording could
  be satisfied by classifying all 70 as artefacts and filing nothing.)

**PR 1b — quiet.** `tests/conftest.py` with a POSIX-shell fixture; markers.
- Real product defects get `xfail(strict=True, reason="#NN")`, **which counts
  as green** — revision 3's acceptance demanded green-or-skipped while
  forbidding fixes, and a product bug is not a missing capability, so it could
  satisfy neither.
- Every test carries exactly one of `unit`/`integration`, enforced by a
  collection test; `slurm`, `gpu`, `slow` are additive, with `--runslow`.
- **Also land a minimal `.github/workflows/ci.yml`** — ruff plus pytest on
  ubuntu only. The fourth audit's argument: Phases 4, 5 and 6 are the three
  largest and would otherwise all merge with no cross-OS signal at all, on the
  strength of a Windows-local suite. One file now, grown in Phase 7, changes
  the risk profile of all three. It also settles the eight exec-bit tests,
  which should pass on Linux now that issue #4 is fixed.
- **Cost markers, sized against the measured cause.** Revision 4 attributed
  the 2m→6m21s runtime to code paths no longer short-circuiting on
  `ImportError`. **That was wrong.** 115s of it is five tests in
  `test_resource_limits.py` calling `_sparse()` → `truncate(3_000_000_000)`
  (`:281–284`, called at `:291,311,321,636,649`); NTFS does not honour the
  sparse request, so the suite physically writes ~17 GB. Those tests import
  only `binderforge.preflight` and never needed `biopython`, so they cost the
  same before the install, and on ext4 the calls are free. **Do not mark them
  `slow`** — that would hide 115s of coverage from the only OS where it is
  cheap. Mark them by *platform cost*, or give `_sparse()` a Windows path that
  skips the allocation. The one genuine `slow` candidate is
  `test_runs.py::test_allocate_is_atomic_under_concurrency` (11.7s, spawns
  interpreters); the bash-spawning files total 3–6s each, so per-process
  `bash` startup is not the cost it was assumed to be.
- **Do not broaden `filterwarnings`.** The run currently emits no warnings
  summary at all, so `error::DeprecationWarning:binderforge.*` is a live
  tripwire masking nothing.
- **Acceptance:** on a Windows developer machine with developer mode off
  (which is what makes the 4 symlink failures reproducible), green, xfailed or
  skipped, with every **newly added** skip naming the capability it lacks.
  (The 28 existing skips already name theirs: 27 are one `rsync`/`/dev/shm`
  guard in `test_migration_script.py`, 1 is "could not import 'torch'".) Plus
  the ubuntu CI job green.

### Phase 2 — make the repo honest
`.gitignore` has moved ahead of PR 1a; the rest stays here.
- `.gitattributes` (`* text=auto`, plus `*.sh *.sbatch text eol=lf` — a CRLF
  job script fails on Linux with a confusing `\r: command not found`),
  `CHANGELOG.md`, `.pre-commit-config.yaml`, `Makefile`, `docs/decisions/`
  with an ADR template **numbered from 0001**, **and a PR template carrying
  the preserve-list** — the mechanism revision 3 assumed without providing.
- `config/sites/bouchet.toml` as a stub with its real contents deferred: it
  has no consumer until Phase 4, so it holds only the partition, account and
  root-path keys Phase 4 will read.
- **`[tool.mypy]`, non-strict, beside the existing `[tool.ruff]` at
  `pyproject.toml:49–56`** (defect 13, which revision 3 assigned to this phase
  without a bullet). Version handling is wholly Phase 7; defect 6 is not
  claimed here.
- Write `docs/porting.md` (the engine/adapter contract) and
  `docs/vendoring.md` (the re-vendor procedure). The split, corrected —
  revision 4 said porting.md took "11 of the 13" while also giving
  `verify_layout.sh:68` to vendoring.md, double-counting it:
  **porting.md receives 10**, vendoring.md receives `verify_layout.sh:68`,
  **and the two `PATCHES.md` references (`settings.py:223`,
  `tests/test_settings.py:29`) are repointed at `docs/vendoring.md`** — revision
  4 counted them in the 13 but never said where they land, and `PATCHES.md` is
  never created. `test_failure_visibility.py:39`'s assertion stays valid.
- Fix **only the provenance sentence** in `design/engine.py:49–51`. All
  count-bearing text — `engine.py:4`, `engine.py:52` — moves to Phase 3,
  because Phase 2 cannot write a number Phase 3 has not yet re-derived.
  Revision 4 scheduled both, in that order, which was incoherent.
  `docs/design-engine.md:117` is also Phase 3's.
- Fix the torch rule in all five locations to one wording: "module-scope
  `import torch` is permitted only in `src/binderforge/design/esmfold2.py`;
  imports inside functions are unrestricted."
- Commit `lychee` config for the offline link check, so Phase 7 only wires it.
- **Acceptance:** `lychee --offline '**/*.md'` clean;
  `grep -rn --include='*.py' --include='*.md' "module-scope \`import torch\`"
  src docs CONTRIBUTING.md` returns five identical sentences, and each old
  wording returns zero. **Revision 4's check was
  `grep -rn "only module.*torch" src/`, which its own prescribed replacement
  text cannot match** — the new wording puts "only" after "module-scope", so a
  correct fix returned zero and a reviewer would read that as failure. It also
  searched only `src/`, while three of the five locations are
  `CONTRIBUTING.md`, `docs/architecture.md` and `verify_layout.sh`.
  (`.gitignore` acceptance moved to PR 1a with the file.)

**Executed.** Three premises in this section did not survive contact:

- **The torch rule was eight sites in six files, not five locations.** The
  list above omits `docs/installation.md`, which states it twice. The six
  files asserted four incompatible rules (three modules, two, one, and "exactly
  one, unnamed"), and the four sites naming `worker.py` were false: `worker.py`
  imports torch nowhere. `verify_layout.sh` enforced the loosest of the four;
  it now permits `esmfold2.py` only, and still passes. The acceptance grep
  above returns **six** identical sentences, not five.
- **"Fix only the provenance sentence" was mis-scoped.** The false claim was a
  premise, not a sentence: `engine.py`'s docstring, its
  `DesignEngineNotInstalled` message and `env/design_bouchet.sh` all said the
  engine is the user's own code to paste in, while `docs/design-engine.md` and
  `preflight.py` correctly say it ships. The last also directed users to paste
  over `design/engine.py`, which would destroy the adapter. All four corrected;
  counts left for Phase 3 as written. One test asserted the false text and was
  replaced with a stronger check of the same intent.
- **`lychee` is not installed on the development machine**, so its acceptance
  was checked by resolving every relative Markdown link outside `docs/plans/`
  (26, none broken) plus every code-side doc reference (13, all resolving).
  `lychee` itself first runs when Phase 7 wires it.

`mypy` was added and reports 17 errors, nearly all unchecked `Optional`s;
the 13 dangling references are resolved with the 10/1/2 split exactly as
specified above.

### Phase 3 — vendor extraction
Ahead of lockfiles and containers, because both bake in the vendored engine.
- **Provenance spike first.** The file cites only a bioRxiv DOI. **Trigger for
  the fallback, which revision 4 left undefined: if the upstream file is not
  identified within one working day of searching the DOI, the Biohub `esm`
  history and the authors' repository, take it.** The fallback is
  `vendor/baseline-v0` **produced by reverse-applying the patch set**, so
  `--check` still runs forward and still proves something. (Revision 3's
  fallback froze the already-patched file, which would have made
  baseline + patches ≠ shipped file and reduced the check to a tautology.)
- **Re-derive the change count from `esmfold2.py:30–44` and write it to
  `vendor/patches/manifest.json`, which becomes the single authoritative
  enumeration.** Then replace every prose mention with a pointer rather than a
  number — the count has now been wrong in four consecutive revisions, and
  revision 4's own list of "eight places" named ten while the repo holds at
  least thirteen lines across nine files, including `CONTRIBUTING.md:30`,
  `env/design_bouchet.sh:390`, `verify_layout.sh:68` and
  `test_engine_adapter.py:247`. Mind that `CONTRIBUTING.md:30` ("all four
  `BINDERFORGE PATCH` markers") stays true, and that `preflight.py:547`
  references *Patch 3* as an identifier, not a total — neither should be
  rewritten.
- `vendor/patches/*.patch` generated by `git diff --no-index` at `-p1`, apply
  order fixed in `vendor/patches/manifest.json`, which is **the one place**
  the set is enumerated and is read by `preflight.py:543` and the Phase 7
  invariant test.
- Rewrite `docs/design-engine.md`'s upstream-update section **against the
  Phase 7 checker, not `verify_layout.sh`**, which Phase 7 deletes — otherwise
  Phase 7 rewrites the same section again.
- Update the patch count in all eight places from defect 28.
- **Acceptance:** `scripts/vendor.sh --check` exits 0 locally, reproducing the
  shipped file byte for byte from baseline plus patches.

**Executed.** Acceptance met: `scripts/vendor.sh --check` exits 0 and runs in
the suite (`tests/test_vendor.py`), alongside tests proving it can fail.

- **The spike took under an hour; the fallback was not needed.** Upstream is
  Biohub/esm `cookbook/tutorials/binder_design.py` at `917af90b624535eed1e072d343c717e3ec11fef4`. Every other
  historical revision differs from the shipped file by 282-690 lines; this one
  by 264, all accounted for.
- **The re-derived series is eight patches, not seven modifications.** The
  docstring's seven (four marked patches, the Modal section, the PEP 723 header,
  `import modal`) were all real, with the header replacement and PEP 723 removal
  in one patch. The eighth was **undocumented**: a formatter pass had deleted
  the blank line after 13 docstrings. Without it, baseline + patches could not
  reproduce the shipped file, which is the strongest argument yet for the
  manifest over prose.
- **"Update the patch count in all eight places" became "replace each with a
  pointer".** No prose outside the manifest now states the size of the set.
  `CONTRIBUTING.md:30` ("all four markers") is left as the plan says; it
  counts markers, which remain four.
- **`preflight` keeps a mirror** of the manifest's marker list, because tests
  fabricate engine files away from the repository and a wheel install has no
  `vendor/`. A test fails if mirror and manifest disagree -- the same pattern
  as `cmd_status.py` and `_common.sh`.
- **`design-engine.md`'s update section is written against `vendor.sh`**, which
  is the checker that survives Phase 7 (Phase 7 deletes `verify_layout.sh`,
  not this). `verify_layout.sh` now delegates to it rather than counting.
- **Found while building it:** `git apply` honours the global
  `core.autocrlf=true` even outside a repository and writes CRLF, so
  `vendor.sh` pins it off; and `.gitattributes` pins the engine and `vendor/**`
  to LF so the byte comparison holds on a Windows checkout.

### Phase 4 — decouple the site
- `config/sites/*.toml` (`bouchet`, `generic-slurm`, `local`, `kubernetes`);
  precedence defaults → site file → env → CLI.
- `pydantic-settings` replacing the hand-rolled coercion — it also yields the
  config JSON Schema free. Collapse `FoldStage` to `dict[Stage, Resources]`
  with the generated alias layer specified above.
- `jobs/providers/<name>.sh`, each defining `bf_provider_activate_design` and
  `bf_provider_load_af3`; no `module` in `_common.sh`.
- `BINDERFORGE_FOLD_AF3_EXEC`; `AF3_MODULE` retained as the `lmod` input.
- Relocate per the scope rule above, `design/planner.py:99` first.
- **Acceptance:** a test asserts all **70** names from `env_var_table()` still
  resolve — the risky half, which revision 3 never tested;
  `BINDERFORGE_SITE=generic-slurm binderforge doctor` matches the published
  regex zero times in any value or user-facing string.

**Executed, part 4a (site profiles).** `generic-slurm` acceptance met, with a
control: the same `doctor` run under `bouchet` *must* show Bouchet wording, or
"zero hits" could mean the wording never reaches the output. All 70 variables
resolve (`tests/test_env_vars.py`, committed before the refactor as its
baseline). 4b (`pydantic-settings`, alias layer) and 4c (providers) follow.

- **Sub-PRs go to `main` one at a time, not stacked.** Stacking stranded PR 1a
  when the parent merged first; each part here is green on its own.
- **Code names no site.** Defaults are neutral, an empty partition omits
  `--partition`, and even the default *choice* lives in `config/default-site`
  -- the sweep flagged `DEFAULT_SITE = "bouchet"` in `settings.py` itself.
- **The published regex missed keyword arguments.** Its partition clause only
  matches annotated defaults, so `pipeline.py`'s
  `SlurmResources(partition="day")` for the Modal proxy was invisible. The test
  extends the clause; the proxy now uses the profile's CPU partition.
- **User-facing messages, not just defaults, were coupled**: `preflight` and
  `slurm_sched` told every user to `ssh netid@bouchet.ycrc.yale.edu` and run
  `slurm_checkup.sh`. Each is now neutral advice plus the profile's `[site]`
  wording. `Site` is a settings section, but not env-overridable;
  `BINDERFORGE_SITE` selects it.
- **`env/design_bouchet.sh` and `env/migrate_home_to_project.sh` are
  site-scoped by nature** -- a Bouchet installer and a YCRC storage migration
  -- and are listed as such in the sweep, like `docs/sites/`, not scrubbed.
- **A real bug surfaced:** `BINDERFORGE_CLUSTER_SCHEDULER` was dead through
  the CLI, and `run` and `status` could disagree on the scheduler. Fixed; the
  default is now `auto`.
- **`kubernetes.toml` waits for Phase 5**: a profile naming a backend that does
  not exist would fail at submit time.
- **`bouchet.toml`'s Phase 2 stub layout was replaced** by tables mirroring
  the settings sections, so there is no translation layer; unknown tables and
  keys are errors.
- Comment/docstring hits are held to `tests/site_tokens_baseline.txt`, which
  fails on drift in either direction rather than asserting a count.
- Like `vendor/` and `jobs/`, `config/` lives outside the package; an install
  without the repository gets the neutral defaults. Phase 10 owns packaging.

**Executed, part 4b (parsing and `FoldStage`).** The 70 published variables
are pinned by name in `tests/public_env_vars.txt` and all resolve; the table is
now 80. The safety net was moved onto public helpers (`field_types()`,
`Settings.get()`) and proven green against the *old* code before the refactor.

- **`pydantic`, not `pydantic-settings`.** `TypeAdapter` validates the frozen
  section dataclasses directly, so `replace`, `fields` and frozen semantics are
  untouched. `pydantic-settings` would have contributed only env reading;
  profile selection and the CLI layer need our code regardless.
- **No generated alias file.** Flattening nested fields as
  `<field>_<subfield>` reproduces every old name exactly
  (`BINDERFORGE_FOLD_MSA_PARTITION` is `fold.msa.partition`), so one rule in
  `_flat()` serves env vars, profile keys, manifest keys and the schema. A new
  field cannot lack a variable, which is what the alias file was for. The
  generated-checked-in-diffed mechanism went to the profile JSON Schema instead.
- **The safety net had a hole.** It asserted "at least 70", so a lost name
  could hide behind the ten new ones. It now pins the names.
- **A nested value merges onto the section's own default.** Setting
  `msa_partition` must keep the MSA job's 1-day limit, not reset it to
  `SlurmResources`' generic 6 hours; tested by env, profile and override.
- **Defect 23 closed:** an empty value unsets an optional field
  (`SIF_PATH=` was `Path(".")`). Pydantic's lax mode would also read a TOML
  `true` as `1`; that is rejected.
- **mypy briefly went 17 -> 24** (`functools.cache` on classes, an unnarrowed
  `**{sub: v}`); fixed back to 17. Nothing yet stops that count growing --
  Phase 7 should gate it.

**Executed, part 4c (providers).** `_common.sh` runs no `module` command
(tested), and Phase 4 is complete.

- `jobs/providers/{lmod,path}.sh` each define `bf_provider_activate_design`
  and `bf_provider_load_af3`; the contract is in `jobs/providers/README.md`.
  A Kubernetes/container provider is Phase 5's, with the images.
- **Stage scripts call `bf_run_af3`**, which runs `AF3_EXEC` or
  `run_alphafold.py`. Without that, `BINDERFORGE_FOLD_AF3_EXEC` would have had
  nowhere to take effect: the scripts named the binary directly.
- **The provider is chosen in Python and recorded in the contracts**
  (`BF_PROVIDER`), so a job runs with the provider its run was submitted with.
  The *shell* default is `lmod`, because every contract written before this
  has no `BF_PROVIDER` and used modules; the *settings* default is the neutral
  `path`, and Bouchet's profile says `lmod`.
- **`af3_module` moved into Bouchet's profile.** An EasyBuild module name is a
  site value the published regex did not catch; only `lmod` reads it, and
  `doctor` no longer asks Lmod for databases on other providers.
- **`doctor` checks the provider exists** before anything is queued, rather
  than a job exiting `EX_CONFIG` after its queue wait.
- The site-token sweep scans *tracked* files, so an unstaged file passes it
  locally; CI sees only committed files, where it holds. Two new mentions it
  caught once staged were reworded rather than baselined.

### Phase 5 — containers and Kubernetes
**Split into 5a and 5b.** The fourth audit counted seven distinct workstreams
under one acceptance, with the `SLURM_* → BF_TASK_ID` rename load-bearing
across every job script. **5a** is containers, the AF3 stub and the
task-variable abstraction, with acceptance "the Bouchet pilot completes
unchanged". **5b** is the Kubernetes backend and preemption, with acceptance
"the pilot completes on `kind`". 5a must leave Bouchet working before 5b
touches scheduling.

- `containers/{core,design,fold}`, digest-pinned on GHCR. AF3 parameters
  bind-mounted, never baked — they are licensed to a named requester.
- **AF3 stub** at `tests/stubs/af3/`: emits a minimal
  `*_summary_confidences.json` and an mmCIF per input, reproducing AF3's
  current output naming. Load-bearing for this phase's acceptance and Phase
  9's golden run, so it gets its own bullet.
- `jobs/*.sbatch` → `jobs/*.sh`; `SLURM_*` → `BF_TASK_ID`/`BF_TASK_COUNT`.
- `schedulers/k8s_sched.py`: indexed Jobs, `JOB_COMPLETION_INDEX` →
  `BF_TASK_ID`, PVC ReadWriteMany, **thin controller** for dependencies.
- Preemption: Slurm `--requeue` + `--signal=B:USR1@300`; k8s grace period +
  SIGTERM handler; checkpoint-on-signal in the design loop.
- Concurrent `LocalScheduler`, bounded by `min(cpu_count, 4)`.
- `srun` wrapping; **re-home Modal under the provider model** (defect 20).
- **Acceptance:** `--pilot` completes on a `kind` cluster using locally built
  or published images plus the AF3 stub; the same run completes on Bouchet
  unchanged.

**Executed, part 5a.1 (task variables and the rename).** 5a ships as three
PRs: this, the AF3 stub, then the images.

- **The `SLURM_*` translation lives in each backend**, not in the stage
  scripts: the Slurm wrapper `build_script()` generates exports `BF_*`, and
  `LocalScheduler` sets `BF_*` directly rather than impersonating Slurm. The
  Kubernetes wrapper will map `JOB_COMPLETION_INDEX` the same way.
  `BF_LOG_FILE` is set by the backend that names the log.
- **One fallback stays in `_common.sh`**: under a Slurm wrapper that is not
  ours, `BF_TASK_ID` comes from `SLURM_ARRAY_TASK_ID`, or every array task
  would silently run as task 0.
- **The rename broke queued jobs, and that is documented, not avoided.** A
  queued wrapper names its stage script by absolute path; the CHANGELOG tells
  users to drain the queue before pulling.
- **Globs meaning "the stage scripts" became `jobs/[0-9][0-9]_*.sh`.** A bare
  `jobs/*.sh` now matches `_common.sh`, which is sourced and deliberately
  `100644`; the CI exec-bit step would have failed on it.
- Generated wrappers keep `.sbatch`, which is now accurate.
**Executed, part 5a.2 (the AF3 stub).** Written from AF3 3.0.1's own source
(`run_alphafold.py`, `folding_input.py`, `post_processing.py`), not from
memory, and each behaviour it copies is asserted in `tests/test_af3_stub.py`:
the sanitised job-name directory, the `_data.json` written on every run, the
`seed-<s>_sample-<i>/` tree, the best sample repeated at the job root,
`ranking_scores.csv`, the timestamped sibling when the output directory is
non-empty, and the rejection of a chain lacking MSA fields under
`--norun_data_pipeline`.

- **It is the first thing to execute the real stage scripts.**
  `tests/test_fold_pilot.py` runs the fold half unmodified to a ranked
  `scores.csv`; `tests/test_end_to_end.py` replaces every stage script with a
  stub, so the scripts had no test coverage of their own. This is 5a's
  acceptance in miniature, minus the containers.
- **Biopython's `MMCIFParser` raised `KeyError` on the first mmCIF the stub
  wrote** (`_atom_site.label_alt_id`), so the stub now emits the full standard
  column set. A structure file no standard parser opens is not a useful stub.
- **Found, not fixed: `n_samples` in `scores.csv` is inflated by one.** AF3
  writes the best sample twice -- in its `seed-S_sample-I/` directory and
  again at the job root -- and `scoring.collect()`'s glob matches both, so
  five diffusion samples are reported as six. `_best_per_candidate` already
  deduplicates the *rows*, so rankings are unaffected; only the count is
  wrong. Pre-existing, now reproducible on demand. **Phase 9 owns it**, since
  changing it changes a reported number. *(Fixed in Phase 9; see below.)*
- The stub needs no execute bit: it is run as `python <stub>` through
  `AF3_EXEC`.

**Executed, part 5a.3 (the images).** `containers/{core,design,fold}.Dockerfile`
with `containers/images.lock.json` as the one record of what they are built
from, `scripts/containers.sh` to check, build and push them, and a `container`
provider that makes them usable from the job layer. This completes 5a's code;
its acceptance -- the pilot on Bouchet, unchanged -- needs a GPU node.

- **Every base digest, action SHA and third-party pin was resolved from its
  source, not written from memory.** The two Docker Hub digests from the
  registry API (`scripts/resolve_digest.py` reproduces them), the three
  `docker/*-action` SHAs from GitHub's tag refs, the Miniforge version and
  installer sha256 from its release assets, and the AF3 commit from its `main`.
  An invented digest is worse than none: it looks pinned.
- **AF3's licence split was checked at the source.** The repository's own
  `LICENSE` is Apache 2.0, though older copies of its README say CC-BY-NC-SA;
  the parameters' terms say "You must not publish or share AlphaFold 3 model
  parameters". So the fold image may be published and the parameters never
  enter it. The lock records both, with the URLs they were read from.
- **The fold image is a thin layer over AF3's own Dockerfile**, built from a
  pinned commit of AF3's repository, rather than a copy of DeepMind's build.
  DeepMind publishes no image, so this base is pinned by source commit, not
  registry digest; the lock says why the digest is `null`.
- **The design image and the vendored engine are pinned together.** It installs
  `esm` at the same full commit `vendor/patches/manifest.json` records, and
  `--check` fails if they diverge. Nothing compared the two before.
- **Only `core` is built in CI.** `design` and `fold` compile against CUDA and
  exceed a hosted runner; the lock says so per image, and a test checks that
  any image claiming `built_in_ci` is actually in the workflow.
- **Flat filenames** (`design.Dockerfile`, not `design/Dockerfile`): three
  files called `Dockerfile` would break the no-shared-basenames rule, which did
  not cover `containers/` or `scripts/`. It does now, and extending it caught
  `containers/README.md` against `jobs/providers/README.md` at once.
  `README.md` is now exempt alongside `__init__.py`: neither can shadow.
- **The `container` provider builds AF3's `apptainer exec` line** with each
  host directory bound to itself, because stage 6 passes `--model_dir` and
  `--db_dir` as host paths. It refuses rather than rewrites a conda design
  environment, and refuses a path with whitespace, which `bf_run_af3` cannot
  carry. `doctor` checks the same conditions before the queue.
- **Found and fixed:** `scripts/containers.sh` exited 1 with no message when
  no Python was on PATH -- a failed command substitution under `set -e` ended
  it before its own error ran. The first version of the no-runtime test found
  it, by trimming PATH in a way that also removed Python on Windows. That test
  now uses poison `docker`/`podman` stubs instead, and was confirmed to fail
  when a `docker` call is planted.
- **Not built here.** No Docker daemon or Apptainer was available, so no image
  was built during this phase; CI builds `core` on this PR. `design` and
  `fold` have been checked statically only.
- `env/design_apptainer.def` is marked superseded but kept, so instructions in
  use do not break. **Remove it once the design image has been built and run
  on Bouchet**, with its entries in `verify_layout.sh`'s required list, the
  `preflight.py` hint and `docs/installation.md`.
- **Found and fixed: the documented hand-written AF3 container line was wrong
  twice.** `config/sites/generic-slurm.toml` and the `af3_exec` comment in
  `settings.py` gave `apptainer exec --nv /path/af3.sif python
  /app/run_alphafold.py`: no bind for the model or database directories, and a
  path that AF3's own Dockerfile does not use (`COPY . /app/alphafold`). Both
  now point at the `container` provider.
- **Found by CI's first build: a non-editable install finds no site
  profiles, and with none named it says nothing.** `settings.CONFIG_DIR` is
  `Path(__file__).parents[2] / "config"`, which holds only in a checkout. After
  `pip install .` it points into the interpreter's `lib/`; an explicit
  `BINDERFORGE_SITE` then raises, and `default_site()` silently returns
  `None`, so a run gets *no* profile -- Bouchet's partitions and hints gone --
  with no error. Reproduced locally in a fresh venv. The images now install
  editable (as the repo documents) and **fail the build** if a profile cannot
  be loaded; the smoke test, which ended `doctor || true` and so passed while
  `doctor` crashed, now fails on a traceback and asserts both profiles
  resolve. **Pre-existing for any non-editable install; Phase 10 owns the
  general fix** -- ship `config/` as package data, and make a missing
  `CONFIG_DIR` an error rather than "no default".

- The vendored engine's docstring names `jobs/03_design_modal.sh`, so the patch
  series was regenerated; `vendor.sh --check` passes. **The builder that
  derives the series lives outside the repository** -- worth committing
  (e.g. `scripts/vendor_derive.py`) so the manifest can be regenerated by
  anyone, not only re-checked.

**Executed, part 5b.1 (the Kubernetes backend).** 5b ships as several PRs:
this one, then Kubernetes-ready `design`/`fold` images, preemption, the
concurrent local scheduler, and `srun`/Modal.

- **Dependencies: suspended Jobs and a thin controller.** A Job with
  dependencies is created `suspend: true` (no pods, nothing held) with them in
  an annotation; `binderforge.schedulers.k8s_controller`, one stateless
  Deployment per namespace, releases it or marks it cancelled by Slurm's
  rules. Rejected: an init container that waits (the pod is scheduled, so a
  fold task waiting on design holds a GPU) and Argo (an engine to operate for
  two dependency kinds). The decision function is pure and tested directly,
  including `afterany` after a failed fold and a cancel that cascades.
- **Arrays keep Slurm's semantics**: Indexed Jobs with
  `backoffLimitPerIndex: 0`, so a failed task does not stop its siblings and
  nothing is retried; `--time` becomes the *pod's* deadline, since a Job-level
  one would count time spent waiting for a parallelism slot.
- **JobSpec still speaks sbatch.** The backend translates `--cpus-per-task`,
  `--mem` (to `Gi`: Slurm's `G` is 1024^3), `--gpus` and `--time`, and reports
  what it ignores. Widening the protocol was not worth it for one backend.
- **The API over stdlib HTTPS** -- create, get, list, patch, version -- with no
  new dependency, tested against an in-memory fake that queues a whole
  pipeline through the real `pipeline.submit`.
- **Acceptance on kind in CI** (`scripts/kind-acceptance.sh`): submitted from a
  pod, as a user would, the fold half completes to a ranked `scores.csv`
  through the unmodified stage scripts. **Design is not exercised** -- no GPU,
  no design image -- and that is stated in the script and the docs.
- **Not yet: GPU stages on Kubernetes.** A stage's image must hold `jobs/`, the
  core environment and the interpreter path the contract records; only `core`
  does. Making `design` and `fold` Kubernetes-ready is 5b.2.
- **Found and fixed:** `check_scheduler` decided fatality by substring ("not
  found", "account"), so a run directory off the shared volume would have
  been a warning and the run queued anyway. A scheduler now declares
  `preflight_is_fatal`. The wrapper pasted a `shlex.quote`d path inside double
  quotes, making the quotes part of the filename for any path that needed
  them; ordinary paths did not, which hid it. And `design.Dockerfile` never
  installed `pydantic`, which its own build check imports.

**Executed, part 5b.2 (the GPU images, for Kubernetes).** Definitions only:
neither image has been built, which needs a GPU node.

- **Every stage image carries `jobs/`**, since on Kubernetes the stage script
  runs inside it.
- **`fold` gets binderforge in its own virtualenv**, built with the uv AF3
  already ships: `python3` there is AF3's uv-locked environment, and pandas,
  pyarrow and pydantic must not move a version it was locked against. The
  build asserts `python3` is still AF3's. The venv is exposed at
  `/usr/local/bin/python`, the path the contract records -- the core image's
  interpreter, which is what a Kubernetes run is submitted from.
- **`design` needs only `jobs/`**: stage 3 never calls the core interpreter,
  and in a pod the design environment is the image (`env_mode = none`).
- **AF3's databases and parameters as their own claims**, mounted read-only at
  the contract's paths, into stages 1, 2 and 6 only.
- **`doctor` refuses settings that cannot work in a pod**: a design env mode
  other than `none` (only when design runs -- a run from your own candidates
  never activates it, and the kind test is one) and any provider but `path`.

**Executed, part 5b.3 (preemption).**

- **The defect it fixes predates it.** SIGTERM ran `bf_trap`'s EXIT handler,
  which wrote a sticky `failed`; a requeued task that then succeeded could not
  clear it. **Corrected after measuring Bouchet:** this entry first said
  Slurm's `JobRequeue` defaults to on so it "could already happen on any
  preemptible partition". Bouchet sets `JobRequeue = 0` and
  `PreemptMode = CANCEL`, so there it needed `--requeue`; on Kubernetes,
  eviction triggered it unconditionally. A signal now appends to
  `status/<stage>.interrupted` and exits 128+n, never marking failed.
- **The verdict is the scheduler's.** Preemption, time limit and cancel are
  all SIGTERM from inside the job. `runs.reconcile_states` (pure, tested)
  turns `running`/absent + a terminal non-success job into `failed`, and an
  early `ok` from the last array index + a still-running job into `running` --
  the second a pre-existing inaccuracy, since array tasks finish in any order.
- **Verified before relying on it**: bash runs a pending TERM trap when the
  foreground child exits, *before* the `if ! cmd; then bf_fail` branch.
- **Slurm**: `cluster.requeue` is three-valued (`--requeue`, `--no-requeue`,
  or the site default); `--open-mode=append` always, since a requeued job
  keeps its id and Slurm would truncate the first attempt's log.
- **Kubernetes**: `podFailurePolicy` ignores `DisruptionTarget` failures, so an
  evicted index is replaced. The pod wrapper runs the stage under `setsid` and
  forwards SIGTERM to the group; in the foreground, bash would have deferred
  its trap until SIGKILL. The kind test evicts a fold task mid-inference.
- **Atomic task output** in the design worker: write beside, rename in.
- **Declined: checkpointing inside the design loop.** It means changing the
  vendored engine's inner loop (a new patch, in code that is not ours) to save
  at most one task's work. The unit of lost work is one array task; `--signal`
  is omitted for the same reason. Revisit if tasks grow to hours.
- **Hazard checked, not hit:** AF3 writes `<name>_data.json` before inference,
  so an evicted fold leaves a non-empty directory and its rerun writes to a
  timestamped sibling. `scoring.collect` walks the tree recursively, and the
  dead attempt wrote no confidences, so nothing is lost or doubled; the kind
  test exercises exactly this.

**Executed, part 5b.4 (concurrent local scheduler).**

- **The plan's bound was wrong, and was not built as written.** It said
  `min(cpu_count, 4)`. But every array in this pipeline is a GPU stage
  (design, fold), so on a one-GPU workstation that bound would run four
  AlphaFold processes on one GPU and exhaust its memory. Built instead: a GPU
  array runs one task per visible GPU (`CUDA_VISIBLE_DEVICES` first, then
  `nvidia-smi`), each pinned to its own; a CPU array runs up to
  `min(cpu_count, 4)`; the array's own `%M` cap always applies; no GPU means
  one at a time, which is exactly the old behaviour.
- **Jobs stay synchronous.** Stages run in order, so `afterok` needs no state
  store; only tasks within an array overlap. Running independent stages
  concurrently (design alongside MSA) would need one, and is not done.
- Tested with a runner that measures overlap and records each task's GPU:
  peak concurrency, no two tasks on one GPU, the cap honoured, results
  reported in index order whatever order tasks ran in.

**Executed, part 5b.5 (srun, measured; Modal).** The last 5b item, decided
by measurement on Bouchet rather than assumed. Two throwaway probes, run by
the user (Slurm 25.11.9, ~10 CPU-minutes and ~2 GPU-minutes on `day` and
`gpu_devel`):

| measured | result |
|---|---|
| `JobRequeue`, `PreemptMode`, `KillWait` | 0, CANCEL, 30 s |
| srun inside a job: CPUs | 2 of 2, with and without `--cpus-per-task` |
| srun inside a job: GPU | the job's GPU, same UUID, no flags |
| time limit, foreground program | **not signalled; trap never ran** |
| time limit, `srun <program>` | program SIGTERMed; trap ran at +65 s |
| time limit, whole stage under one srun | **trap never ran** (step's bash signalled, its program not) |
| `scontrol requeue` with `--requeue --open-mode=append` | same id, `SLURM_RESTART_COUNT` unset -> 1, one appended log |

- **Built: `bf_step`**, wrapping each stage's *program* (design worker, core
  Python, AF3) as an srun step under Slurm. The whole-stage wrapping the plan
  implied was measured and does not work. `cluster.srun` (default true;
  contracts carry `BF_SRUN`, absent = off for runs queued before it).
- **Corrected:** 5b.3 said `JobRequeue` defaults to on and the sticky failure
  "could already happen on any preemptible partition"; Bouchet has it off and
  cancels preempted jobs. And a code comment said Slurm signals the whole
  process group on preemption; for a batch script's program, it does not.
- **Found:** before this, a stage that hit its time limit on Bouchet was
  SIGKILLed recording nothing. `status` still reported it failed only because
  of 5b.3's reconciliation with the scheduler.
- **Modal: provider re-homing dropped.** Providers make software available in
  a job; Modal is remote execution from a 1-CPU proxy job that already runs
  under any scheduler, and Kubernetes now answers "Modal is the only cloud
  backend". **Still open:** the proxy cannot run on Kubernetes -- the core
  image lacks the `modal` extra, and pods have no way to receive Modal's
  token. Recorded, not fixed; small when wanted (an image extra and a Secret).
- The probes stay out of the repository; their results are recorded here, in
  `docs/hpc.md`, and in `config/sites/bouchet.toml`.

### Phase 6 — pin everything, record what ran
- Capture a known-good design env to `env/locks/design-env.txt`, then pin:
  `esm` to a commit SHA, torch/CUDA/flash-attn as constraints.
- `environment.{core,design,fold}.yml` with locks in `env/locks/`:
  `conda-lock` for the GPU environments, `uv.lock` for core. **Not because
  core is pure Python** — `pandas` and `biopython` both ship C extensions —
  but because core needs no CUDA solve and `uv` resolves wheels faster.
  (Revision 3's stated rationale was simply false.)
- Rewrite `env/design_bouchet.sh` to consume the lock, keeping its
  pyarrow/GLIBCXX and flash-attn/ABI comments.
- Extend `manifest.json`: `schema_version`, git SHA + dirty flag, lockfile
  hashes, container digests, AF3 module version as loaded, partition/QOS.
- The enumerated schemas, validated in the writers; `pandera` for `scores.csv`.
- `config/weights.sha256` plus the verification call site specified above.
- `Target` gains `retrieved_at`, RCSB revision date, source URL, CRC64 —
  UniProt's convention, so values are comparable with external records.
- Tier 3 behind `--deterministic`, with the Tier 3 acceptance above.
- Content-addressed MSA cache key: SHA-256 over sorted `(relative path, size)`
  — not mtimes, which change on every rsync — into a sidecar, not per run.
- `sacct`/`seff` capture at score time, which is also Phase 8's data source.
- **Acceptance:** `binderforge run 1mkc --pilot --dry-run` writes a manifest
  carrying git SHA, lockfile hashes and weight digests — executable without a
  cluster, since the manifest write at `pipeline.py:170` precedes the dry-run
  return at `:176`, **though it does need RCSB network access or a cached
  `target.json`**; schema validation passes over a LocalScheduler pilot against
  the Phase 5 stub; two pilots produce identical manifests except
  `created_at`, `run_id` and `run_dir`, which embed a timestamp by design.

**Executed, part 6a (provenance and the core lock).** 6 ships as several PRs:
this; weights and target provenance; result schemas; then the MSA cache key,
`sacct` capture and the deterministic tier. The GPU environment locks need a
GPU node and are last.

- **`provenance.collect`** records the binderforge version, git commit + dirty
  flag (or, in an image with no `.git`, the commit baked in at build), the
  image, Python and the core packages *as imported*, and lockfile digests.
  Pure of the environment: **two identical dry runs differ only in
  `created_at` and `run_id`** -- tested, and the reason the block is usable.
- **The manifest is a pydantic model** that forbids unknown keys, validated in
  both places it is written; a pre-versioned manifest is not validated, so
  updating an old run cannot fail. JSON Schema generated and checked current,
  as for site profiles. No new dependency: pydantic is already core.
- **`uv.lock`**, universal, 52 packages (two numpy pins: the newer one drops
  3.11). It resolves **pandas 3**, a major version the unpinned CI install was
  presumably already using. The core image installs it via `uv export` and
  `pip install --require-hashes --no-deps`; `uv` is pinned in the dev extra and
  in `images.lock.json`, and CI runs `uv lock --check`.
- **Found in my own change:** the manifest records the lock's sha256, and a
  CRLF checkout would hash differently -- the same environment would look
  different across platforms. `uv.lock` is pinned to LF.
- The plan's "pandera for scores.csv" is left to 6c, where it will be weighed
  against a dependency-free check.

**Executed, part 6b (weights and target provenance).**

- **The plan's `config/weights.sha256` could not hold "the" digest.** DeepMind
  publishes no checksum, and its README now offers two official variants
  (standard and SynthID-watermarked) by direct download. Downloading them to
  compute one would accept their terms on the user's behalf, so it was not
  done. Built instead: every run that loads the parameters records their
  sha256 (`provenance.weights`, manifest schema 2); the file is an allowlist
  of digests a site has checked, shipped empty; `doctor` warns, never blocks,
  on an unlisted copy -- the graded rule from Phase 6's spec. Hashing a
  gigabyte per submission is avoided with a cache keyed on (path, size, mtime).
- **Found: the access story in the docs was out of date.** "Licensed to a named
  requester, a human approves it" described the old request form; the terms
  themselves -- non-commercial, never publish or share -- are unchanged, and so
  is everything built on them. Reworded in eleven places.
- **Manifest validation is now version-aware**: only the current schema
  version is checked, so a version-1 manifest from 6a can still be updated.
- **Targets**: RCSB entry revision and date, source URL and `retrieved_at`;
  CRC64 as a derived property (it cannot disagree with the sequence). The
  implementation was checked against UniProt's own published values for
  hemoglobin alpha, insulin and PD-L1, and two are test vectors.
- `retrieved_at` is a third field that legitimately differs between two
  submissions of a remote target; the identical-runs test uses a literal
  sequence, where it is absent.

**Executed, part 6c (the enumerated schemas).**

- All seven records have models that forbid unknown keys, checked in their
  writers: the four JSON records, the three `.env` contracts, and
  `scores.csv`. Schemas generated into `config/schemas/`, staleness tested.
- **The models check what the readers rely on**, not only that fields exist:
  design task ids 0..n-1 (the array is sized from `n_tasks`), ledger
  `array_index` == position (task N folds entry N), unique candidate ids
  (every join is on them), target `length`/`crc64` vs the sequence. Running
  the whole suite with validation on passed unchanged, so every record the
  tests produce already met these -- the models describe the system, not a
  wish for it.
- **`pandera` not taken**, as the plan recommended: ~25 lines by hand for the
  columns a reader of `scores.csv` needs, against a new dependency on a login
  node. The hand-written check also reaches invariants a column schema would
  not (one row per candidate; ranked by the sort key).
- **Found, not fixed: `--sort-by min_pae_interface` ranks backwards.**
  `scoring.rank` sorts every key descending, but a PAE is an error in
  angstroms, where smaller is better -- so that flag puts the worst
  candidates first. Pre-existing and user-visible. The ordering check
  deliberately exempts those keys rather than blessing the order. **Phase 9
  owns it**, with the n_samples inflation: it changes what a reported
  ranking means. *(Fixed in Phase 9; see below.)*

**Executed, part 6d (the MSA cache key).**

- **The hole was worse than "not content-addressed".** The key took a
  hand-written `db_version` whose comment read "bump to invalidate". A site
  that restages its databases and forgets gets cache hits against alignments
  built from the old ones -- silently, since an MSA records nothing about what
  produced it, and the run then reports success.
- Built as the plan specified: sha256 over sorted (relative path, size),
  **sizes not mtimes** (an rsync rewrites every mtime while the content is
  identical, and discarding a valid cache costs CPU hours), into a sidecar
  beside the cache. Not content hashes: ~650 GB read to decide whether to
  reuse an alignment would cost more than building one.
- **It is a change detector, not a proof of identity**, and says so: two
  different databases with the same names and sizes would collide. Two copies
  of one release at different paths agree, which is what a shared cache wants.
- **Resolved once, at submit, and carried in the contract**, so the stage keys
  on what the submission decided. Unreachable databases fall back to the bare
  label rather than failing a run that only queues work; `doctor` warns,
  because in that state restaging would again go unnoticed.
- **The cost is stated, not hidden:** existing cache entries are unreachable
  under the new key, so the first run per target realigns. The CHANGELOG
  leads with it and gives the one-variable escape hatch.

**Executed, part 6e (accounting capture).**

- `results/resources.json` at score time: per stage, elapsed, peak RSS vs
  requested, and CPU efficiency. **`seff` not used** -- it is a site-installed
  wrapper that is not everywhere, and its two numbers are a ratio of fields
  `sacct` already returns.
- **Fields are negotiated, not assumed.** `sacct` fails the whole query on one
  unknown `--format` field and the set differs by version, so
  `sacct --helpformat` is asked first and the request is the intersection.
  Without that, one wrong name would have made this *silently* never work --
  and silence is the failure mode of anything best-effort.
- **Deduplicated the sacct range expander** (defect 25, listed under Phase 7):
  `expand_job_id` in slurm_sched, now used by `states()`, `details()` and
  accounting instead of two hand-rolled copies.
- **Found while testing: `.extern` clobbered the real numbers.** A job's steps
  are printed job, `.batch`, `.extern`, and the last reports near-zero usage
  -- so taking the latest row reported every job as having used no CPU. Usage
  fields now take the maximum across steps, as `MaxRSS` already did. This is
  the same mistake `details()` made once before, in a different place.
- Accounting is written **after** the scores and never instead of them, and a
  test drives stage 7 with accounting raising to hold that.

**Corrected, Phase 5a.3 and Phase 6, after inspecting the cluster's own design
environment.** It held torch 2.11/CUDA 13, esm at a different commit, and
neither flash-attn nor transformer-engine -- against a repository describing
torch 2.8/cu128 with both. Neither side was negligent:

- `env/design_bouchet.sh` says in its own comments that esm is the constraint
  owner and "Nothing below pins a torch version. Upstream moves; we follow",
  and it **deliberately** skips flash-attn on a cu13 torch because the
  published wheels are cu12 and a mismatch crashes inside a GPU job. The
  environment is exactly what that recipe produces. It did not drift from the
  recipe; the recipe follows upstream, so a rebuild reproduces the drift.
- `containers/design.Dockerfile`, written in 5a.3, pinned torch 2.8.0
  independently and installed esm **last** -- the precise ordering the shell
  recipe warns against, in a comment that predicts the observed outcome. That
  image would have been internally inconsistent.

Fixed by making the repository self-consistent and pinning the one input that
determines the rest: the esm commit, the same one the engine was vendored
from. torch is now *derived* in both the recipe and the image, flash-attn is
matched or skipped by the same rule in both, and `doctor` warns when the
installed environment's esm commit is not the pinned one -- the comparison
nobody was making, which is why this went unnoticed.

**The lesson for the plan's Phase 6 bullet** ("capture a known-good design env
to env/locks/"): capturing the environment as it stands would have frozen the
drift. The lock has to come from a rebuild against the pinned commit, which
needs a GPU node and is still outstanding.
**Executed, part 6f (the deterministic tier).**

- **Defect 7 was understated.** It said "`CUBLAS_WORKSPACE_CONFIG` in three
  code locations, zero calls to `use_deterministic_algorithms`" -- it is four
  locations (the job script, both container recipes, the vendored engine), and
  the variable alone changes nothing except what cuBLAS is *allowed* to do.
  Runs were described as deterministic and were not.
- `--deterministic` seeds Python, NumPy and torch, demands deterministic
  kernels, turns off `cudnn.benchmark` (it picks a convolution by timing, so
  its choice is not reproducible), and fixes `PYTHONHASHSEED` from the job
  script, which is the only place that can -- the interpreter reads it before
  Python runs.
- **Strict, not `warn_only`.** Warning prints to a log nobody reads and
  carries on producing the nondeterministic answer, which is the state being
  replaced. A failure here names the operation, which is the honest answer.
- **Tier 3's acceptance is NOT met yet.** It requires a CPU-only design task
  yielding byte-identical output across two runs on one machine; that needs a
  node with torch and the esm package. What is tested here is the plumbing:
  the flag reaches the contract, the worker acts on it *before* the model
  loads, and the calls that make torch deterministic are made (with a torch
  stand-in that records them). **Still needs a node**, with the GPU locks.
- What it does not promise -- identical output across machines, drivers or GPU
  models -- is written into the manifest's own record, not left to be
  inferred.
**Corrected, 6d (the MSA cache key), after measuring Bouchet.** The shipped
fingerprint walked every file under the database directory with a 10,000-file
cap. The real directory is eight FASTA files plus `mmcif_files/` holding
**195,859** entries, so the cap rejected it and `resolve()` fell back to the
bare label -- the exact behaviour the change existed to remove, on the only
cluster it was aimed at. `doctor` would have warned, so it was not silent, but
it would never have worked there.

Now the top level only: each file as (name, size), each subdirectory as
(name, entry count). That is what a restaging changes -- a new release renames
and resizes the FASTA files, a newer PDB snapshot changes the mmCIF count --
and counting that one directory took 4 seconds, against stat-ing 195,859
files per submission. The limit is honest and tested: a file edited inside a
subdirectory whose entry count is unchanged is **not** noticed.

### Phase 7 — CI and verification
- `.github/workflows/ci.yml`, actions pinned by SHA, Dependabot: ruff, mypy,
  pytest on ubuntu/macos/windows, shellcheck, `lychee`, `mkdocs build`,
  `scripts/vendor.sh --check`.
- Replace `verify_layout.sh` with `tests/test_repo_invariants.py`, and
  **update all nine inbound references** from defect 26 — no link checker
  catches them, and `docs/installation.md:25` is the documented install step.
- Generated table section of `docs/configuration.md`, markers only.
- `setuptools-scm` with `fallback_version`; branch protection; CODEOWNERS;
  tagged releases. Deduplicate the sacct range expander (defect 25).
- **Acceptance:** CI green on all three OSes; `verify_layout.sh` deleted and
  no file still names it; adding a file to `src/` needs no manifest edit.

**Executed, Phase 7 parts a and b.** `verify_layout.sh` is deleted and nothing
names it: the phase's acceptance. The suite runs on Windows as well as Linux,
with shellcheck, an offline link check and a mypy ratchet beside it.

- **The plan said nine inbound references to the script. There were 16
  files**, including `docs/installation.md`, where it is the documented step
  before `pip install` -- so the replacement has a standalone entry point
  that needs no pytest, in the same file as the tests so the two cannot drift.
- **Adding the matrix found five real bugs, none of which reading would have
  caught**: `["bash", ...]` reaching the WSL launcher stub in System32 (a
  PRODUCT bug in LocalScheduler, not only in tests -- and `PATH` cannot fix
  it, because CreateProcess searches System32 first); `date -Is`, GNU only,
  which broke every marker write on macOS; a bash 3.2 command-substitution
  parse error from one apostrophe in a comment; `mapfile`, bash 4, in
  `vendor.sh`; and `lychee.toml`, which had never parsed since Phase 2 and
  silently skipped 13 of 35 Markdown files.
- **macOS is not in the per-PR matrix**, and the reason is availability, not
  value: three of six attempts were cancelled after waiting fifteen minutes
  without starting a step, and a cancelled job fails the run whatever
  `continue-on-error` says. It runs weekly in `macos.yml`. GitHub's
  annotation on the cancelled jobs names arm64 capacity, so the workflow uses
  an Intel image, which was assigned a runner on the first try. That run
  confirmed the `date` fix: 42 failures became one, a test that copied a
  SIP-protected binary with its flags.
- The mypy gate is a ratchet, not a target: it fails above 17 and says so
  when the count drops, because "17 known errors" should be a fact.

**Executed, Phase 7 part c.** `setuptools-scm`, CODEOWNERS, Dependabot, the
release steps in `CONTRIBUTING.md`, and the generated settings table.

- `fallback_version` is `0.1.0+unknown`, not `0.1.0`: a tree without `.git`,
  which includes the container builds, must not claim to be a release.
- The table states path defaults symbolically. `env_var_table()` expands them
  against the generating machine, which had already leaked a home directory
  into the profile schema once.
- Dependabot leaves container bases alone: they are pinned in two places that
  `containers.sh --check` compares, and it would bump only one.
- `mkdocs build` does not apply; there is no `mkdocs.yml`.
- **Still to do, both changes to the live repository:** branch protection and
  the first tag.

**Executed, out of order: the esm pin had to move.** A user running
`env/design_bouchet.sh` could not build the design environment, and the cause
was not the cluster. `Biohub/transformers`, a fork that esm 3.3.0 and 3.4.0
declare as a git dependency, now 404s, so the pinned recipe is permanently
uninstallable. esm retired that fork at 3.4.2 and publishes to PyPI.

- Re-vendored against esm 3.5.1 (`0e49787c7`). The tutorial's **structure is
  unchanged** -- no function added, removed or renamed, 104 changed lines --
  so **all four functional patches applied unchanged**. Only 0005 and 0007,
  the two removals, needed regenerating, because the text around them moved.
- **The kernel-backend story in the docs was wrong after the move**, and it is
  the justification for two of the patches. In 3.5.1 the fused Triton kernels
  ship inside `esm` and their import is guarded by
  `torch.cuda.is_available()`, so `TRITON_KERNELS_AVAILABLE` is False on a
  login node *by design* and should be True in a GPU job. The cuequivariance
  backend is gone outright. Patch 3 therefore stays load-bearing, and patch 2
  (`compile_model`) is worth retesting on a GPU node.
- `env/design_apptainer.def` had been following `esm@...@main`, so it could
  never build the same image twice. Pinned to the same commit as the rest.
- esm 3.5.1 depends on neither xformers nor cuequivariance, which makes
  `design/attention.py` dormant: it returns early when xformers is absent. It
  is kept for environments built against 3.4 and earlier.
- **Not verified:** nothing here has been run against a GPU. The environment
  rebuild and a design task are the acceptance, and need a Bouchet GPU node.

### Phase 8 — efficiency

**Done, except what needs a cluster or data this repository does not have.**
ADR numbering shifted by one: 0005 is the minted candidate id, so batching is
[0006](../decisions/0006-af3-batching.md) and the CPU-stage merge is
[0007](../decisions/0007-cpu-stage-merge.md). Both are written, both are
**Proposed** rather than Accepted, and each states the measurement that would
settle it — which is the done condition for a decision that cannot yet be
taken.

- **Done — `binderforge resume <run_id>`.** `JobSpec.array_indices` carries a
  sparse set, per-task markers live at `status/tasks/<stage>/<index>.<ok|failed>`
  written by `bf_mark_task`, and a stage is complete when every task has
  recorded ok — *counted*, because `TASK_ID + 1 == BF_TASK_COUNT` can never
  fire for a sparse array. Kubernetes remaps: the pod gets the original index
  from an annotation, since an Indexed Job always runs `0..completions-1`.
  Resume also repairs a stage marker left `failed` by an attempt whose tasks
  all later succeeded, and clears the sticky verdict of a stage it re-queues.
- **Done — symlink, not copy, on cache hits.** `BINDERFORGE_FOLD_MSA_CACHE_LINK=0`
  restores the copy for a run that has to stand on its own; a platform that
  refuses symlinks falls back without being asked. Documented, because the run
  directory now depends on the cache.
- **Done — AF3 weight-load instrumentation.** One `bf_log` line and one file
  under `status/af3_loads/` per AF3 process that loads the parameters
  (`--norun_inference` excluded: stage 1 never touches them), surfaced as
  `af3_weight_loads` in `report.json`. Counted from files rather than from log
  lines because the backend names the log files, and one file per load rather
  than lines appended to one file because fold tasks run concurrently.
- **Done — `sacctmgr` discovery in `doctor`** (defect 34). The submitting
  user's association under the account being charged, plus the QOS it carries,
  tighter of the two per field. Reports a `max_concurrent` above the GPU limit
  and a `--screen-top` above `MaxSubmitJobs` — which Slurm counts per array
  *task*. Never fatal: Slurm holds the surplus. An unset cell is reported as
  nothing, never as "unlimited".
- **Done — stage 2 and `load_target_msa` read a recorded path** (defect 35).
  `run.env` carries `MSA_DATA_JSON`, written at submit; `RunDir.msa_data_json`
  is now the only place that knows AF3's naming. The fallbacks stay, because
  the contract says where the file *should* land and AF3 is what writes it.
- **Blocked on a cluster — the batching spike.** Does the site's
  `run_alphafold.py` load the parameters once per multi-input invocation or
  once per input, and at which AF3 version? Measured, not read: the same N
  complexes as N single invocations against one multi-input invocation,
  compared on wall-clock and on `af3_weight_loads`. Recorded in ADR 0006, which
  is explicit that a "once per input regardless" answer **cancels** it. Then
  `fold_batch_size`, blast radius stated: one failed task costs K candidates.
- **Blocked on data — the CPU-stage merge.** Merge only where median queue
  latency exceeds the stage's own runtime over **≥20 submissions**; the Phase 6
  capture has nowhere near that, and the pilots so far queued at quiet times.
  `prepare` cannot merge upward regardless: it needs the MSA. Recorded in ADR
  0007 with "merge nothing" named as a valid outcome.
- **Acceptance, partially met.** `resume` on a deliberately failed array
  re-queues only the missing indices — verified on `LocalScheduler` in
  `tests/test_resume_acceptance.py`, which fails one candidate mid-array,
  resumes, and asserts the re-queued job has exactly one task. The other half
  — a 128-candidate screen reporting fewer `af3_weight_loads` than candidates
  — cannot be met until batching exists, and batching waits on the spike. The
  counter it would be measured with is in place.

### Phase 9 — scientific record

**Done: the two reported-number defects.** Taken first, ahead of the rest of
the phase and ahead of Phase 8, because both change what a result *means*
rather than what it costs, and the first real pilot had already produced a
`scores.csv` a reader would have misread.

- **`--sort-by min_pae_interface` ranked backwards.** `scoring.rank` sorted
  every key descending; a PAE is an error in angstroms. Direction now comes
  from `best_first_is_ascending`, so the best candidate is the first row for
  every key. This was worse than an upside-down table: `--top` keeps the head
  of that order, so it discarded the good candidates and kept the bad. The
  ordering check in `check_scores` no longer exempts those columns -- it could
  not, while `rank` was producing the order it would have rejected.
- **`n_samples` was inflated by one.** AF3 writes each diffusion sample's
  confidences *and* a copy of the best one at the job root; the count included
  that copy. It now counts per-sample files only, with a floor of 1 for a
  candidate whose per-sample output is absent -- AF3 still wrote that file from
  a sample, so 0 would read as "scored from nothing". The overcount was exactly
  one, so the tests check several sample counts: "excludes the copy" and
  "subtracts one" are not the same rule.

Neither changed any ranking produced by the default `interface_iptm` sort, so
earlier results under that default stand.

**Done: `--controls n`, the negative arm.** Composition-preserving shuffle of
the selected designs, carried as ordinary candidates with
`source="control-scramble"`, reported as a separate arm by
`binderforge results`.

Two things the spec did not say, settled while building it:

- *Where the controls are built.* They scramble designs that triage selected,
  so they cannot exist before triage -- but the fold array is sized at submit
  time. The room is therefore reserved at submit (`N_CONTROLS` in
  `design.env`, added to `n_candidates_expected`) and filled by triage. The
  `--candidates` path has no triage at all, so there the controls are built at
  submit, where the sequences already are.
- *What happens when a sequence cannot be scrambled.* A run of one repeated
  residue has no distinct permutation. Carrying the original would be a
  control that scores like a design, so such a parent is skipped and reported;
  the shortfall is not made up silently, and the count is held by walking the
  parents again rather than losing a control per skip.

Control ids are `c_<rand>_<nnn>`, deliberately not derived from the parent id:
`scoring` matches AF3 output paths against known candidate ids by substring,
so `d_..._000_ctrl` could have been attributed to `d_..._000`.

**Done: the design-engine stub and the golden run.**
`tests/stubs/design/stub_engine.py` predicts nothing and is reached through a
new contract value, `DESIGN_ENGINE`, exactly as the AF3 stub is reached
through `AF3_EXEC` -- so the stage 3 worker, the parquet writer and stage 4
triage all run as shipped, on a laptop, with no GPU and no licensed
parameters. `tests/test_golden_run.py` compares the result with the committed
`tests/golden/design_triage.csv`.

Three things the spec did not settle:

- *The hook is a file path, not a dotted module name.* The stand-in is
  deliberately not installed; a dotted name would mean putting test fixtures
  (or a site's private loop) on the package path. Same reasoning as
  `AF3_EXEC`, and it means the engine a run used is in the run's own contract
  rather than in whoever's shell submitted it.
- *Candidate ids cannot be pinned.* They embed the run's random suffix, minted
  per run. The suffix is normalised to `XXXXXXXX` before comparison; the seed
  and index halves -- which are reproducible, and which say which design task
  produced a candidate -- are compared as they stand.
- *The triage knobs are asserted, not assumed.* A site profile or a changed
  default that moved `iptm_weight` would otherwise read as a triage
  regression. The run fails with "regenerate it in the same commit that
  changed them" instead.

The input was chosen so both narrowing mechanisms fire: the stub makes one
design in four lysine-rich, so 2 of 8 fail the pI filter, 6 survive, and
`screen_top=5` cuts one more. A golden input where nothing was filtered and
nothing was cut would pin neither. **Both gates were verified by breaking
them**: flipping `iptm_weight` fails on the knob assertion, and flipping
triage's sort direction fails on the table with both orderings printed.

Tolerance is per the spec: exact on selection membership, order and sequence;
1e-2 on `selection_score` and its two components, which cross a parquet
round-trip and a pandas `groupby.mean`.

**Still to do in this phase:**
- The *positive* control: an optional `Target.known_binder` supplied by the
  user, folded as a third arm. Not built -- it needs no new machinery now that
  `SOURCES` and the arm reporting exist, but it does need a decision about
  where a known binder's sequence comes from.
- mmCIF throughout. Availability of an mmCIF **writer** in `esm` is unproven
  and is checked first. **Fallback, stated as Phase 3's is:** use `biotite`,
  already imported at `esmfold2.py:67`, or add `gemmi`; cancel only if both
  fail. **Done condition:** every writer and reader of `*.pdb` under `src/` is
  listed in the PR body and either migrated or justified, and
  `grep -rn '\.pdb' src/` returns only the justified set.
- `docs/results-schema.md` as a data dictionary.
- ADRs: bespoke orchestrator; design does not wait for the MSA; arrays never
  submit loops; identity is a minted id.
- **Acceptance:** a pilot report distinguishes designs from controls; the
  golden run fails if triage selection membership changes.

### Phase 10 — distribution
- PyPI; `codemeta.json`; Zenodo hook; DOI into `CITATION.cff`;
  `.devcontainer/`. **Bioconda is explicitly aspirational** and not part of
  acceptance — it depends on a third-party recipe review.
- `esm`'s git pin does not conflict: it is a design-environment dependency and
  never enters the published core package.
- **Acceptance:** `pip install binderforge` in a clean venv, then
  `binderforge doctor` runs.

---

## Defect-to-phase traceability

Phase 1: 4 (partly) — Phase 2: 3, 11, 12, 13, 27, 28, 46, 47 — Phase 3: 22,
28 — Phase 4: 14, 15, 16, 17, 23, 24, 29 — Phase 5: 18, 19, 20, 21, 44 —
Phase 6: 1, 2, 5, 7, 8, 9, 10, 38, 43 — Phase 7: 4, 6, 25, 26 — Phase 8: 30,
31, 32, 33, 34, 35 — Phase 9: 36, 37, 39, 40, 41, 42 — Phase 10: 45.
Every numbered defect appears exactly once as its owning phase.

## GitHub

`origin` is `https://github.com/seanyu941/binderforge.git`. **One branch per
phase**; Phases 4 and 5 land as **stacked pull requests onto that branch**
rather than one PR each, resolving revision 3's contradiction between "one PR
per phase" and "per-module PRs". Every PR ticks the preserve-list via the
Phase 2 template.

## Sequencing

1 → 2 → … → 10, in file order. Weights: 1 medium, 2 small, 3 small, 4 large,
5 large, 6 medium-large, 7 medium, 8 medium, 9 medium, 10 small.

**Cluster needed in four places**, not three: the Phase 8 AF3 spike, Phase
8's acceptance screen, the Phase 5 Bouchet confirmation run, and Phase 6's
known-good environment capture, which `env/design_bouchet.sh:8` says must run
in an interactive job. Everything else develops and reviews on a laptop.

## Still open

1. Should `--controls` default on above a threshold run size?

(Revision 3 also listed the orchestrator question here while defect 36 had
already decided it. It is decided: keep it, write the ADR.)

## Audit history

- **Rev 1** — **NOT READY**, 12 blockers. Applied: 494 tests not 467; 13
  dangling refs not 8; `cmd_doctor.py` clean and `getquota` absent from
  `src/`; 47 `.py` files not 24; `configuration.md` is prose;
  `ScreenLedger` records existence not completion; `JobSpec.array` cannot
  express sparse indices. Added acceptance conditions, reproducibility tiers,
  the preserve-list, 19 decisions.
- **Rev 2** — **NOT READY**, 6 blockers. Applied: module-scope `torch` in ONE
  file, `worker.py` importing it nowhere while claiming otherwise — four
  inconsistent statements; five vendored changes not four; nine `src/` files
  with site tokens including user-facing `planner.py:99`; 2 failures are a
  missing `biopython`; `verify_layout.sh` omits three files, not all of `cli/`
  and `api/`; `preflight.py:524` wrongly accused; AF3 blocks three stages;
  `esm`'s mmCIF import is a constant. Fixed four acceptance conditions
  depending on later phases; published the site-token list; named the AF3
  stub, patch manifest, CSV validator, per-task marker path; decided
  controller over Argo; reordered 1 → 0.
- **Rev 3** — **READY WITH NOTES**, 11 notes, 4 near-blockers. Applied: **seven
  vendored changes, not five** — the REMOVED list names three removals, and
  the count had then been wrong twice; the patch count "four" lives in **eight**
  places including two tests rev 3 missed; **nine files reference
  `verify_layout.sh` by name** and no link checker catches them; 13 refs across
  **nine** files not eight; **four** docstring site-token files not five; 31
  config names not 32; "core is pure Python" false; Phase 6 acceptance needs
  network; the Phase 3 fallback baseline must be reverse-applied or `--check`
  is a tautology. Closed all 11 notes: xfail counts as green, marker
  assignment rule, mypy bullet, `git check-ignore` replacing a vacuous clause,
  `lychee` named, patch generation command, alias-layer file, relocation
  scope, GHCR namespace with `kind load`, conditional Phase 8 acceptance,
  weight-load instrumentation, merge-criterion data source, mmCIF fallback,
  Bioconda aspirational, PR template in Phase 2, stacked PRs, fourth cluster
  dependency, Tier 3 acceptance, enumerated schemas, weights call site,
  orchestrator question collapsed. Renumbered to execution order; split Phase
  1 into classify and quiet.
- **Rev 4** — **READY WITH NOTES**, 12 notes. Second consecutive READY, and
  the loop was stopped here deliberately: the remaining defects sat in one
  section written fresh for rev 4, and a fifth round would have cost another
  35 minutes finding the same class. Three statements about current code were
  simply false and are retracted in place: **`pandera` does not exist in this
  repo** — invented, present tense, with a line number; **`pipeline.submit()`
  does not consult `preflight.run()`** (`pipeline.py:25` imports only
  `Problem, fatal`; the real call is `api/service.py:130`, behind
  `skip_preflight`); and **the published regex's `pi_[a-z0-9]+` matched
  `apply_pi_filter`**, which under its own severity rule would have failed
  permanently on a public env var. Also applied: the regex missed the
  partition vocabulary defect 15 itself cites; `docs/plans/` had to be
  excluded or the test flags this document; the Phase 2 acceptance grep could
  not match its own prescribed wording and searched only `src/`; the
  porting/vendoring split double-counted `verify_layout.sh:68` and orphaned
  the two `PATCHES.md` references; Phase 2 and Phase 3 both wrote the patch
  count, in that order; the Phase 3 fallback had no trigger; Phase 5 was seven
  workstreams under one acceptance; the golden run needed a design stub
  nothing created; `verify_layout.sh` omits 23 tracked files once the 20 in
  `tests/` are counted, not three; and the tree is now 109 tracked files, not
  96, since the agents and this plan were committed. The vendored change count
  is **not** corrected a fifth time — `vendor/patches/manifest.json` becomes
  authoritative and every prose mention becomes a pointer.
- **Rev 5** — current. Loop closed; execution begins at Phase 1.
