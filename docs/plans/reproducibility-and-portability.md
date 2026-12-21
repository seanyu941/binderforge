# binderforge: reproducibility, portability, and structure work plan

**Revision 4.** Three cold reads by plan auditors with no context: NOT READY
(12 blockers), NOT READY (6), READY WITH NOTES (11, of which 4 near-blockers).
Every correction verified against the repo and applied. Revision 4 closes the
11 notes, renumbers the phases into execution order, and splits Phase 1.
Audit history at the end.

## Scope

Bouchet is the only target site today. Kubernetes is the cloud target. No
published results depend on current run directories, so schemas change freely
now and carry `schema_version` from first write.

## What I read

All 96 tracked files: `src/binderforge/**` (47 `.py`, 40 excluding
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

**Site-token regex** (case-insensitive, evaluated over tracked files in
`src/`, `jobs/`, `env/`, `docs/`, excluding `docs/sites/` and `.claude/`):

```
\b(yale|bouchet|mccleary|grace|ycrc|getquota|slurm_checkup|gpu_h200|palmer|roberts)\b
|pi_[a-z0-9]+|/vast/|/gpfs/|\$HOME/project
```

Two severities: an occurrence in a **value or user-facing string fails**; one
in a **comment or docstring warns** and is listed. This is why
`design/planner.py:99` is a blocker and `runs.py:43` is not. The invariant
test records the current baseline rather than asserting a count — a
case-sensitive sweep gives 18 and a case-insensitive one ~34, and revision 3's
"27" matched neither.

**Relocation scope (Phase 4):** values and user-facing strings move to the
site profile. Docstrings are reworded opportunistically and only warned on.

**Schemas (Phase 6), enumerated:** `manifest.json`, `target.json`,
`design/plan.json`, `screen/candidates.json`, and the three `.env` contracts
(`run.env`, `design.env`, `screen.env`). `results/scores.csv` is validated by
`pandera` in `fold/score_cli.py:32`, which is the only writer — `runs.py`
never touches it.

**Weight verification (Phase 6):** `fold/weights.verify_digests()`, called
from `preflight.run()`, which `pipeline.submit()` already consults before
`build_job_specs`. "Before any GPU allocation" is thereby a location, not a
hope.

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

**PR 1a — classify.** Begins with `pip install -e '.[dev,parquet]'` **and a
re-measure**: 2 of the 70 failures are `ModuleNotFoundError: No module named
'Bio'`, and `biopython>=1.81` is a declared core dependency
(`pyproject.toml:16`). That is an un-provisioned dev environment, not a
platform artefact, so the real POSIX count is currently unknown. Then a
written table of all 70 by category. Known tallies: **4** `WinError 1314`
(symlink privilege), **6** `generator raised StopIteration` (a
`_pytest.capture` interaction), 9 assertion failures at `test_runs.py:58,68`,
`test_resource_limits.py:243,293,313,323,383,431`, `test_pipeline.py:93`,
leaving ~49 shell-shelling path failures.
- **Acceptance:** `docs/audits/test-triage.md` classifies every one of the 70,
  and each real product defect has a GitHub issue labelled `test-triage`.

**PR 1b — quiet.** `tests/conftest.py` with a POSIX-shell fixture; markers.
- Real product defects get `xfail(strict=True, reason="#NN")`, **which counts
  as green** — revision 3's acceptance demanded green-or-skipped while
  forbidding fixes, and a product bug is not a missing capability, so it could
  satisfy neither.
- Every test carries exactly one of `unit`/`integration`, enforced by a
  collection test; `slurm`, `gpu`, `slow` are additive, with `--runslow`.
- **Acceptance:** on this Windows machine, green, xfailed or skipped, with
  every **newly added** skip naming the capability it lacks. (The 28 existing
  skips already name theirs: 27 are one `rsync`/`/dev/shm` guard in
  `test_migration_script.py`, 1 is "could not import 'torch'".) A Linux run
  waits for Phase 7, where CI arrives.

### Phase 2 — make the repo honest
- `.gitignore` (`runs/`, `models/`, `cache/`, `*.sif`, **`__pycache__/`**),
  `.gitattributes`, `CHANGELOG.md`, `.pre-commit-config.yaml`, `Makefile`,
  stub `config/sites/bouchet.toml`, `docs/decisions/` with an ADR template,
  **and a PR template carrying the preserve-list** — the mechanism revision 3
  assumed without providing.
- **`[tool.mypy]`, non-strict, beside the existing `[tool.ruff]` at
  `pyproject.toml:49–56`** (defect 13, which revision 3 assigned to this phase
  without a bullet). Version handling is wholly Phase 7; defect 6 is not
  claimed here.
- Write `docs/porting.md` (the engine/adapter contract; receives 11 of the 13
  references unchanged) and `docs/vendoring.md` (the re-vendor procedure;
  receives `verify_layout.sh:68` only). No test changes needed —
  `test_failure_visibility.py:39`'s assertion stays valid.
- Fix `design/engine.py:49–51`. **Also `engine.py:4` and `:52`**, which carry
  the patch count and sit outside the range revision 3 scheduled.
  `docs/design-engine.md:117` is left to Phase 3, which rewrites that section.
- Fix the torch rule in all five locations to one wording: "module-scope
  `import torch` is permitted only in `src/binderforge/design/esmfold2.py`;
  imports inside functions are unrestricted."
- Commit `lychee` config for the offline link check, so Phase 7 only wires it.
- **Acceptance:** `git check-ignore -q runs models cache __pycache__` succeeds
  with those paths created (revision 3's `git clean -fdxn` clause was vacuous
  — `models/` does not exist in a fresh checkout, so it passed either way);
  `lychee --offline '**/*.md'` clean; `grep -rn "only module.*torch" src/`
  returns one wording.

### Phase 3 — vendor extraction
Ahead of lockfiles and containers, because both bake in the vendored engine.
- **Provenance spike first.** The file cites only a bioRxiv DOI. If upstream
  is unrecoverable, the fallback is `vendor/baseline-v0` **produced by
  reverse-applying the patch set**, so `--check` still runs forward and still
  proves something. (Revision 3's fallback froze the already-patched file,
  which would have made baseline + patches ≠ shipped file and reduced the
  check to a tautology.)
- **Re-derive the change count from `esmfold2.py:30–43` before writing any
  patch** — four markers plus three removals is the current reading, and the
  count has been wrong twice.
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

### Phase 5 — containers and Kubernetes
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

### Phase 8 — efficiency
- **Spike:** does the site's `run_alphafold.py` accept multiple inputs in one
  process, and at which AF3 version? Done condition: recorded in
  `docs/decisions/0005-af3-batching.md`, or cancelled. **If cancelled, this
  phase's acceptance is the ADR plus the resume clause alone** — revision 3
  left the first half of its acceptance unreachable in that branch.
- Then `fold_batch_size`, with the weight-load instrumentation specified
  above. Blast radius stated: one failed complex costs K.
- `binderforge resume <run_id>`: needs `JobSpec.array_indices: tuple[int,...]`
  and per-task markers at `status/tasks/<stage>/<index>.<ok|failed>`, written
  through the existing `bf_mark`. Markers are not contracts, so this neither
  violates the preserve-list nor bumps `schema_version`. Kubernetes indexed
  Jobs run `0..completions-1`, so resume there needs index remapping.
- Symlink, not hard link, on cache hits — cache and run root are routinely on
  different filesystems, and copying bought nothing the symlink loses, since
  entries are immutable once `DONE` is written.
- Collapse CPU stages only where median queue latency exceeds the stage's own
  runtime over **≥20 submissions drawn from the Phase 6 `sacct` capture**,
  recorded in `docs/decisions/0006-cpu-stage-merge.md`. **"Merge nothing" is a
  valid recorded outcome.** `prepare` cannot merge upward: it needs the MSA.
- `sacctmgr` QOS discovery in `doctor` (defect 34).
- Stage 2 and `load_target_msa` read a path recorded in a contract at submit
  time.
- **Acceptance:** a 128-candidate screen reports fewer `af3_weight_loads` than
  candidates; `resume` on a deliberately failed array re-queues only the
  missing indices. **Both need a cluster** — this is a fourth cluster
  dependency, larger than the three revision 3 listed, though the resume half
  can run on `LocalScheduler` against the Phase 5 stub.

### Phase 9 — scientific record
- `--controls n`: mono-residue composition-preserving shuffle seeded from the
  task seed, carried as ordinary candidates with `source="control-scramble"`,
  reported as a separate arm. Positive control is an optional
  `Target.known_binder` supplied by the user.
- mmCIF throughout. Availability of an mmCIF **writer** in `esm` is unproven
  and is checked first. **Fallback, stated as Phase 3's is:** use `biotite`,
  already imported at `esmfold2.py:67`, or add `gemmi`; cancel only if both
  fail. **Done condition:** every writer and reader of `*.pdb` under `src/` is
  listed in the PR body and either migrated or justified, and
  `grep -rn '\.pdb' src/` returns only the justified set.
- `docs/results-schema.md` as a data dictionary.
- **Golden run, CPU-only:** one 60-aa target, 8 stubbed designs; *exact* on
  triage selection membership and ranking order, ±0.01 on carried floats. No
  AF3, no GPU, no licence.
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
- **Rev 4** — awaiting a fresh cold read.
