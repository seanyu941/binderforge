# binderforge: reproducibility, portability, and structure work plan

**Revision 3.** Two cold reads by plan auditors with no context, both NOT
READY (12 blockers, then 6). Every correction verified and applied. Revision 3
resolves all six remaining blockers, fixes four acceptance conditions that
depended on later phases, and reorders per the second auditor's argument.
Audit history at the end.

## Scope

Bouchet is the only target site today. Kubernetes is the cloud target. No
published results depend on current run directories, so schemas change freely
now and carry `schema_version` from first write.

## What I read

All 96 tracked files: `src/binderforge/**` (47 `.py`, 40 excluding
`__init__.py`), `jobs/`, `env/`, `docs/`, `tests/` (20 files, **494 collected**),
`pyproject.toml`, `verify_layout.sh`.

## What must not be lost

Every phase rewrites something. These are correct and load-bearing, and
**each phase's pull request ticks this list**:

- "Python decides, Bash obeys": job scripts are pure functions of one argument
- the stage graph as data, not control flow
- contracts written once at submit time, never edited
- ledgers keyed on a minted candidate id; no join matches on sequence
- sticky failure markers (`failed` wins; `ok` only if nothing failed)
- `afterany` from fold to score, so dead tasks cannot hide good results
- fan-out is always an array, never a submit loop
- `sysexits.h` exit codes, so `sacct ExitCode` alone is informative
- design does not wait for the MSA; the halves rejoin at prepare
- no two files share a basename; nothing durable defaults to scratch

Note the distinction, which Phase 7 depends on: **contracts** are immutable;
**markers** under `status/` are not contracts and may be written per task.

## What "reproducible" means here

- **Tier 1 — provenance (required, all stages).** Any run traces to the
  commit, lockfiles, container digests, weights and settings that made it.
  The Phase 5 target; the only tier that blocks science.
- **Tier 2 — stable selection (required, triage and score).** Re-running
  triage and scoring on the same artefacts yields the same top-N and ranking
  order. Cheap — these are pandas, not GPU — and `design/triage.py:111`
  already sorts on `["selection_score", "candidate_id"]`, so it is partly
  satisfied today.
- **Tier 3 — bit-identical structures (opt-in).** Only under
  `--deterministic`. ESMFold2 and AF3 are not bit-reproducible across driver
  or hardware changes, and the docs will say so rather than implying otherwise.

---

## Defects

### A. Reproducibility

1. **Nothing is pinned.** `env/design_bouchet.sh:179` installs
   `esm@git+https://github.com/Biohub/esm.git@main`; `:165` comments "Nothing
   below pins a torch version. Upstream moves; we follow." `pyproject.toml`
   carries only `>=` floors.
2. **The freeze file leaves the repo** (`env/design_bouchet.sh:379`, to
   `$PROJECT/design-env-freeze.txt`), so a working build cannot be diffed
   against a broken one. *(Addressed in Phase 5.)*
3. **No `.gitignore`**, though `docs/hpc.md:45`, `preflight.py:447` and
   `tests/test_resource_limits.py:515` all depend on one.
4. **No CI.** **70 of 494 tests fail** and nothing noticed.
5. **`manifest.json` records settings but not code** (`pipeline.py:156–170`).
6. **Version hardcoded `0.1.0`** (`pyproject.toml:3`, `__init__.py:12`).
7. **Determinism asserted, not enforced:** `CUBLAS_WORKSPACE_CONFIG` in three
   places, **zero** calls to `use_deterministic_algorithms`, and no stated tier.
8. **MSA cache key is a hand-edited string** (`settings.py:268`).
9. **Weights checked by size, not digest** (`fold/weights.py:23`); HF
   checkpoints not covered.
10. **Targets have no retrieval provenance** (`targets/resolver.py:45–58`).
11. **13 dangling references across 8 files.** `docs/porting.md`:
    `env/design_bouchet.sh:389`, `design/engine.py:4` and `:52`,
    `design/worker.py:8`, `preflight.py:524,541,547`,
    `tests/test_engine_adapter.py:159`, `tests/test_failure_visibility.py:39`
    and `:145`, `verify_layout.sh:68`. `PATCHES.md`: `settings.py:223`,
    `tests/test_settings.py:29`. `test_failure_visibility.py:39` is an
    **assertion** (`assert "docs/porting.md" in problems[0].fix`); `:145` is a
    fixture string.
12. **The engine contradiction is in two places, not three.**
    `design/engine.py:49–51` ("That file is YOUR binder_design.py … `cp …`")
    and `docs/design-engine.md:117` (the same `cp`, under "Taking an upstream
    update"). `preflight.py:524` **already has the vendoring story right** —
    revision 2 wrongly listed it as a third site.
13. **`py.typed` ships with no `[tool.mypy]`.**

### B. Portability

14. **No config file.** `env_var_table()` returns **exactly 70** names; no
    `--config`, no profile, no precedence chain.
15. **Nine `src/` files carry site tokens**, not four. Beyond `settings.py`
    (`:146` `"day"`, `:208` `"gpu_h200"`, `:270–298`), `preflight.py`,
    `schedulers/slurm_sched.py` and `design/worker.py`, there are
    `design/planner.py:99`, `design/emit.py:12`, `design/modal_proxy.py:5`,
    `fold/lmod.py:4`, `runs.py:43`. Five are prose, but
    **`design/planner.py:99` is a user-facing message** — "Bouchet
    standard-tier GPU hours are free…" — emitted in the estimate. 27 matches
    over the published token list below. `cli/cmd_doctor.py` has **zero**;
    `getquota` appears **zero** times in `src/`.
16. **Lmod assumed by every job script** (`_common.sh:203,207,234`), no-opping
    via `|| true` where absent.
17. **AF3 is a cluster module only.** **Three** job scripts call
    `bf_load_af3` — `01_msa`, `02_apo_predict`, `06_fold_array` — and stage 5
    depends on their output. `AF3_MODULE` already exists via
    `pipeline.py:235,260` → `_common.sh:274`.
18. **One of three environments is containerised.**
19. **The scheduler abstraction is inverted:** `_common.sh:129–143` reads
    `SLURM_ARRAY_*`; `local_sched.py:54–56` fabricates them.
20. **Modal is the only cloud backend, stage 3 only.** *(Phase 7 decides its
    fate: re-homed under the provider model, not deprecated.)*
21. **No preemption story**, so spot capacity is unusable.

### C. Structure

22. **The vendored engine carries FIVE modifications, not four.**
    `esmfold2.py:30–40` lists four `BINDERFORGE PATCH` markers **plus** a
    removal: the `# ---- Modal ----` section, enforced separately at
    `verify_layout.sh:71–73`. A four-patch reconstruction would not reproduce
    the file.
23. **`settings.py` hand-rolls configuration** (423 lines); the type table at
    `:73–77` has `"str | None": str`, discarding optionality.
24. **`FoldStage` repeats one shape five times** (`:270–298`) plus five
    `*_resources()` methods (`:307–329`).
25. **The sacct array-range expander exists twice**,
    `slurm_sched.py:74–86` and `:270–283`. *(Phase 6.)*
26. **`verify_layout.sh` hardcodes a 73-entry manifest** that must be hand-
    edited, mutates the tree (`chmod +x`, `:91`) from a command named
    "verify", and omits **three** tracked files: `CONTRIBUTING.md`,
    `design/attention.py`, `py.typed`. (Revision 2 claimed it omits all of
    `cli/` and `api/`; false — they are listed at `:41` and `:44`.)
27. **Four mutually inconsistent statements of the torch rule, and
    module-scope `import torch` exists in exactly ONE file.** Revision 2's
    "three modules is the truth" was wrong. The facts: `esmfold2.py:69–71` is
    the only module-scope import; `engine.py:99` and `attention.py:51` import
    inside functions, which the rule permits; **`worker.py` imports torch
    nowhere at all** — while `worker.py:3` declares "**This is the only module
    in the project that imports torch**". `engine.py:19` states a *two*-module
    rule. `architecture.md:14,124` says `worker.py` only.
    `CONTRIBUTING.md:26` and `verify_layout.sh:101` allow three.
28. **`docs/configuration.md` is 103 lines of prose with zero table rows**,
    covering 32 of the 70 names — a partial hand-written subset, which is why
    regenerating it wholesale would destroy explanation.

### D. Efficiency

29. **Stage 6 reloads AF3 once per candidate** (`jobs/06_fold_array.sbatch`).
    `batch_size` solves this for design (`cmd_run.py:20` → `engine.py:121`);
    fold has no equivalent.
30. **Three tiny CPU jobs** pay full queue latency for seconds of work.
31. **The MSA cache copies** (`msa_cache.py:51,74`).
32. **No resume, and the ledger cannot support one.** `ScreenLedger`
    (`ledger.py:120–167`) maps index → candidate, i.e. which tasks *exist*;
    `jobs/06_fold_array.sbatch:22` marks `ok` only on
    `SLURM_ARRAY_TASK_MAX`. **Nothing records per-task completion.** And
    `protocol.py:63` `array: tuple[int,int,int]` cannot express sparse indices.
33. **Concurrency caps are guesses** (`settings.py:152/214/293`). *(Phase 8.)*
34. **Stage 2 and `load_target_msa` reconstruct AF3's naming**
    (`screening.py:27–39`).

### E. Domain conventions

35. **No answer to "why not Snakemake or Nextflow".** They give away this
    plan's hard parts: site profiles, Slurm/Kubernetes/Batch executors,
    `-resume`, retries, config-schema validation, provenance reports.
    **Recommendation: keep the bespoke orchestrator** — the dependency graph,
    contracts and ledgers are good and a port discards them — **and write the
    ADR. Revisit if a second site appears.**
36. **No ADRs.** Excellent rationale lives in docstrings, uncitable.
37. **No machine-readable schemas** for the contracts or `scores.csv`.
38. **No results data dictionary.** `design_score`, `selection_score`,
    `ranking_score` are three different things, all real.
39. **Structures emitted as PDB** (`engine.py:181` probes
    `to_pdb_string`/`to_pdb`; `worker.py:143` writes `f"{cid}.pdb"`) while AF3
    writes mmCIF. `esmfold2.py:104` imports from
    `esm.utils.structure.mmcif_parsing`, but only a constant
    (`PLDDT_B_FACTOR_SCALE`) — **not a writer**, so availability is unproven.
40. **No control arms.** Cheapest real improvement to scientific value.
41. **No regression benchmark.**
42. **Resource accounting not captured**; `sacct` ages out.
43. **No `srun` wrapping.**
44. **Packaging stops at the repo.**
45. **No pre-commit, `Makefile`, devcontainer or docs build.**
46. **No `CHANGELOG.md`, `codemeta.json`, DOI.** `CITATION.cff` and `NOTICE`
    are well done and anchor the rest.

---

## Blockers from revision 2, now resolved

- **Which doc gets which reference.** `docs/porting.md` is the *engine/adapter
  contract*: what `esmfold2.py` must expose, the five modifications, and the
  autocast fix. It receives 11 of the 13 references unchanged — writing it
  resolves them without retargeting. `docs/vendoring.md` is the *re-vendor
  procedure* and receives only `verify_layout.sh:68` and
  `docs/design-engine.md:117`. `tests/test_failure_visibility.py:39`'s
  assertion stays as `docs/porting.md`, so no test changes in Phase 0.
- **The engine contradiction is two sites, not three.** `preflight.py:524` is
  already correct and is not touched. `design/engine.py:49–51` is rewritten in
  Phase 0. `docs/design-engine.md:117` sits under "Taking an upstream update",
  which Phase 2 replaces wholesale — so Phase 0 leaves it and **Phase 2 owns
  it**, rather than editing it twice.
- **Where pristine upstream comes from.** Genuinely unknown: the file cites
  only a bioRxiv DOI, and item 22 admits no recorded commit. Phase 2
  therefore **opens with a provenance spike** — locate the published
  implementation and record its commit. If it is unrecoverable, the fallback
  is explicit: freeze the current file as `vendor/baseline-v0` with a recorded
  SHA-256, state in `UPSTREAM.md` that upstream is unrecovered, and make the
  byte-for-byte check compare against that baseline instead. Either way the
  acceptance condition is reachable.
- **`esmfold2.py` keeps shipping as a committed file.** `vendor/` holds the
  baseline and patches for *verification only*; nothing is generated at build
  or install time. A generated source file in a scientific repo is a
  reproducibility hazard and breaks sdist installs. Consequence: the torch
  rule stays "`design/esmfold2.py` only" and does not move to `vendor/`.
- **The site-token list, published.** `yale`, `bouchet`, `mccleary`, `grace`,
  `ycrc`, `getquota`, `slurm_checkup`, `gpu_h200`, `pi_<netid>`, `palmer`,
  `roberts`, `/vast`, `/gpfs`, `$HOME/project`. Two severities: an occurrence
  in a **value or user-facing string is a failure**; one in a **comment or
  docstring is a warning** listed but not fatal. This is what makes
  `design/planner.py:99` a blocker and `runs.py:43` a note.
- **Per-task completion is marker files, not a contract.**
  `status/tasks/<stage>/<index>.<ok|failed>`, written by job scripts through
  the existing `bf_mark` mechanism. Markers are explicitly not contracts (see
  the preserve-list), so this neither violates "written once, never edited"
  nor needs a `schema_version` bump, which is why it can land in Phase 8
  without contradicting the early-schema rule.

### Other decisions

- **Torch rule wording:** "module-scope `import torch` is permitted only in
  `src/binderforge/design/esmfold2.py`; imports inside functions are
  unrestricted." Five locations to correct: `architecture.md:14` and `:124`,
  `CONTRIBUTING.md:26`, `worker.py:3`, `engine.py:19`. `verify_layout.sh:101`'s
  allowlist narrows to one entry.
- **Docs build:** `mkdocs-material`, `mkdocs.yml` at the root — the docs are
  already hand-written Markdown.
- **Windows:** a supported *developer* platform for the Python suite, never a
  run target. Shell tests skip there, naming the capability.
- **mypy ramp:** non-strict baseline; `strict` per-module as modules are
  touched, starting `settings.py`, `stages.py`, `ledger.py`, `schedulers/`.
- **Torch/CUDA pin:** taken from a known-good build, not chosen abstractly.
- **Weight digests** live in `config/weights.sha256` in the repo, because
  `.gitignore` covers `models/`. Upstream published digests where they exist,
  trust-on-first-use otherwise, and the file records which each is.
- **MSA cache key:** SHA-256 over sorted `(relative path, size)` for the AF3
  database tree — not mtimes, which change on every rsync — computed once into
  a sidecar, not per run.
- **`env_provider`:** `jobs/providers/<name>.sh`, each defining
  `bf_provider_activate_design` and `bf_provider_load_af3`. `_common.sh`
  sources one by name and never says `module`.
- **Registry:** GHCR. The `fold` image holds AF3 *code* only — parameters are
  licensed to a named requester and are bind-mounted, never baked in.
- **Kubernetes:** PVC ReadWriteMany; `terminationGracePeriodSeconds` plus a
  SIGTERM handler is the analogue of Slurm's `--signal`. **Dependencies via a
  thin controller, not Argo** — now decided, since it was the weight the
  estimate already assumed and Argo adds a cluster dependency for one DAG.
- **Collapsing CPU stages:** merge only where median queue latency exceeds the
  stage's own runtime, over **≥20 observed submissions**, and only where the
  stages share an environment with no intervening GPU stage. `prepare` cannot
  merge upward: it needs the MSA. **"Merge nothing" is a valid recorded
  outcome**, which is what makes the step falsifiable.
- **Controls:** mono-residue composition-preserving shuffle, seeded from the
  task seed, `n` per run, carried as ordinary candidates with
  `source="control-scramble"`. Positive control is an optional
  `Target.known_binder` supplied by the user; absent means negatives only.
- **`BINDERFORGE_FOLD_AF3_EXEC`** is the generic; `AF3_MODULE` is retained as
  the `lmod` provider's input.
- **`make`, not `just`** — present on every cluster login node.
- **CRC64** for sequence checksums, because it is UniProt's convention and the
  values are comparable with external records. Stated so nobody "improves" it.
- **Lockfiles** in `env/locks/`. `env/design_bouchet.sh` is rewritten to
  consume one, not deleted — its pyarrow/GLIBCXX and flash-attn/ABI comments
  are worth more than the script.
- **`docs/configuration.md`** gets a marker-delimited generated *table
  section*; the prose is preserved and CI diffs only between the markers.
- **`schema_version`:** one integer per file, bumped on field removal, rename
  or semantic change; readers refuse unknown versions. Additive fields do not
  bump.
- **`scores.csv`** is validated by `pandera`, not JSON Schema, and the check
  lives with its writer in `fold/score_cli.py` — not in the `runs.py`
  writers, which never touch it.
- **`--deterministic`** is a flag on `binderforge run`, recorded in the
  manifest, and propagated to array tasks through `design.env`.
- **PyPI versus the `esm` git pin:** no conflict — `esm` is a design-environment
  dependency and never enters the published core package.
- **`setuptools-scm` moves to Phase 6**, alongside tagging and branch
  protection. The second auditor was right that adopting it in Phase 0 means
  several phases of acceptance runs under a version string nobody agreed to.
- **Invariant-test scope:** tracked files under `src/`, `jobs/`, `env/`,
  `docs/`, excluding `docs/sites/` and `.claude/` — the agent definitions in
  `.claude/agents/` legitimately quote site tokens and the missing doc names.

---

## Work plan

**Reordered: test triage now comes first.** The second auditor's argument is
decisive — every later phase's acceptance is "run something and see a result",
and you cannot distinguish "my change broke this" from "this was already
broken" across 14% of the suite. Triage is the instrument; build it first.

Each phase states **acceptance**: a command and an observable result. None now
depends on an artefact a later phase creates.

### Phase 1 — test triage
Begins with `pip install -e '.[dev,parquet]'` **and a re-measure**: 2 of the 70
failures are `ModuleNotFoundError: No module named 'Bio'`, and `biopython>=1.81`
is a declared core dependency (`pyproject.toml:16`). That is an un-provisioned
dev environment, not a platform artefact, so the real POSIX count is currently
unknown.
- Then classify every remaining failure: platform artefact, stale expectation,
  or real defect. Known categories: ~50 shell-shelling path failures,
  **4** `WinError 1314` (symlink privilege), **6** `generator raised
  StopIteration` (a `_pytest.capture` interaction), and assertion failures at
  `test_runs.py:58,68`, `test_resource_limits.py:243,293,313,323,383,431`,
  `test_pipeline.py:93`.
- `tests/conftest.py` with a POSIX-shell fixture; markers `unit`,
  `integration`, `slurm`, `gpu`, `slow` with `--runslow`.
- Report real defects as one GitHub issue each, labelled `test-triage`. Do not
  fix them here.
- **Acceptance:** on this Windows machine, green-or-skipped, with every
  **newly added** skip naming the capability it lacks. (The 28 existing skips
  already name theirs: 27 are one `rsync`/`/dev/shm` guard in the
  migration-script tests, 1 is `No module named 'torch'`.) A Linux run is
  deferred to Phase 6, which is where CI arrives.

### Phase 0 — make the repo honest
- `.gitignore` (`runs/`, `models/`, `cache/`, `*.sif`), `.gitattributes`,
  `CHANGELOG.md`, `.pre-commit-config.yaml`, `Makefile`, stub
  `config/sites/bouchet.toml`, **and `docs/decisions/` with an ADR template**
  (moved here from Phase 9: a directory and a template cost nothing early, and
  Phase 8's AF3 spike needs somewhere to record its answer).
- Write `docs/porting.md` and `docs/vendoring.md` per the split above; the 13
  references then resolve with no retargeting and no test change.
- Fix `design/engine.py:49–51`. Leave `docs/design-engine.md:117` to Phase 2.
- Fix the torch rule in all five locations to the single wording above.
- **Acceptance:** `git clean -fdxn` lists nothing under `models/`; every
  relative link in `*.md` resolves; `grep -rn "only module.*torch" src/`
  returns one wording.

### Phase 2 — vendor extraction
Ahead of lockfiles and containers, because both bake in the vendored engine.
- **Provenance spike first**, with the recorded fallback above.
- `vendor/baseline-v0` (pristine or frozen), `vendor/UPSTREAM.md`,
  **five** modifications as `vendor/patches/*.patch` — four `BINDERFORGE
  PATCH` markers plus the Modal-section removal — applied by
  `scripts/vendor.sh`. `esmfold2.py` keeps shipping as a committed file.
- The patch set is enumerated in **one place**, `vendor/patches/manifest.json`,
  read by both `preflight.py:543` and the Phase 6 invariant test.
- Rewrite `docs/design-engine.md`'s upstream-update section.
- **Acceptance:** `scripts/vendor.sh --check` exits 0 locally, reproducing the
  shipped file byte for byte from baseline plus patches. CI wiring is Phase 6.

### Phase 3 — decouple the site
- `config/sites/*.toml` (`bouchet`, `generic-slurm`, `local`, `kubernetes`);
  precedence defaults → site file → env → CLI. All 70 names keep working.
- `pydantic-settings` replacing the hand-rolled coercion — it also yields the
  config JSON Schema free. Collapse `FoldStage` to `dict[Stage, Resources]`
  with an **explicit alias layer**: a generated name↔path map, since the 70 env
  names derive from flat field names and these two requirements fight.
- `jobs/providers/<name>.sh`; no `module` in `_common.sh`.
- `BINDERFORGE_FOLD_AF3_EXEC`, `AF3_MODULE` retained as the `lmod` input.
- Relocate site strings from all **nine** files, `design/planner.py:99` first.
- **Acceptance:** a test asserts all **70** names from `env_var_table()` still
  resolve (this is the risky half, and revision 2 never tested it);
  `BINDERFORGE_SITE=generic-slurm binderforge doctor` emits zero tokens from
  the published list in any value or user-facing string.

### Phase 4 — containers and Kubernetes
- `containers/{core,design,fold}`, digest-pinned on GHCR, Docker and
  Apptainer. AF3 parameters bind-mounted.
- **The AF3 stub gets its own bullet**, because Phase 4's acceptance and Phase
  9's golden run both depend on it: a script emitting a minimal
  `*_summary_confidences.json` and an mmCIF per input, reproducing AF3's
  current output naming, under `tests/stubs/af3/`.
- `jobs/*.sbatch` → `jobs/*.sh`; `SLURM_*` → `BF_TASK_ID`/`BF_TASK_COUNT`.
- `schedulers/k8s_sched.py`: indexed Jobs, `JOB_COMPLETION_INDEX` →
  `BF_TASK_ID`, PVC ReadWriteMany, **thin controller** for dependencies.
- Preemption: Slurm `--requeue` + `--signal=B:USR1@300`; k8s grace period +
  SIGTERM handler; checkpoint-on-signal in the design loop.
- Concurrent `LocalScheduler`, bounded by `min(cpu_count, 4)`.
- `srun` wrapping; **re-home Modal under the provider model** (item 20).
- **Acceptance:** `--pilot` completes on a `kind` cluster using the published
  images and the AF3 stub; the same run completes on Bouchet unchanged.

### Phase 5 — pin everything, record what ran
- Capture a known-good design env to `env/locks/design-env.txt`, then pin
  against it: `esm` to a commit SHA, torch/CUDA/flash-attn as constraints.
- `environment.{core,design,fold}.yml` with locks in `env/locks/`
  (`conda-lock` for GPU envs, `uv.lock` for core — core is pure Python).
  Rewrite `env/design_bouchet.sh` to consume the lock.
- Extend `manifest.json`: `schema_version`, git SHA + dirty flag, lockfile
  hashes, container digests, AF3 module version as loaded, partition/QOS.
- `schemas/*.json` validated inside the `runs.py`/`pipeline.py` writers with
  `jsonschema`; `pandera` for `scores.csv` in `fold/score_cli.py`.
- `config/weights.sha256`, verified before any GPU allocation.
- `Target` gains `retrieved_at`, RCSB revision date, source URL, CRC64.
- Tier 3 behind `--deterministic`; document all three tiers.
- Content-addressed MSA cache key; `sacct`/`seff` capture at score time.
- **Acceptance:** `binderforge run 1mkc --pilot --dry-run` writes a manifest
  carrying git SHA, lockfile hashes and weight digests (`pipeline.py:170`
  precedes the dry-run return, so this is executable without a cluster);
  schema validation passes over a LocalScheduler pilot run against the Phase 4
  AF3 stub; two such pilots produce identical manifests except
  `created_at`, `run_id` and `run_dir`, which embed a timestamp by design.

### Phase 6 — CI and verification
- `.github/workflows/ci.yml`, actions pinned by SHA, Dependabot: ruff, mypy,
  pytest on ubuntu/macos/windows, shellcheck, link check, `mkdocs build`,
  `scripts/vendor.sh --check`.
- Replace `verify_layout.sh` with `tests/test_repo_invariants.py`: duplicate
  basenames, torch isolation (one module), vendored attribution and the
  five-patch manifest, doc links, site tokens at the two severities. The
  current 73-entry manifest omits `CONTRIBUTING.md`, `design/attention.py`
  and `py.typed`.
- Generated table section of `docs/configuration.md`.
- `setuptools-scm` with `fallback_version`; branch protection; tagged releases.
- Deduplicate the sacct range expander (item 25).
- **Acceptance:** CI green on all three OSes; `verify_layout.sh` deleted;
  adding a file to `src/` needs no manifest edit.

### Phase 7 — efficiency
- **Spike:** does the site's `run_alphafold.py` accept multiple inputs in one
  process, and at which AF3 version? Done condition: the flag is recorded in
  `docs/decisions/` (which exists from Phase 0), or the item is cancelled.
- Then `fold_batch_size`, stating the blast radius: one failed complex costs K.
- `binderforge resume <run_id>`: needs `JobSpec.array_indices: tuple[int,...]`
  (the current `tuple[int,int,int]` cannot express sparse lists) **and** the
  per-task markers decided above. Kubernetes indexed Jobs run
  `0..completions-1`, so resume there needs an index remapping layer.
- Symlink, not hard link, on cache hits — cache and run root are routinely on
  different filesystems. Copying bought nothing the symlink loses, since cache
  entries are immutable once `DONE` is written.
- Collapse CPU stages per the measured criterion; `sacctmgr` QOS discovery in
  `doctor` (item 33).
- Stage 2 and `load_target_msa` read a path recorded in a contract at submit
  time, rather than reconstructing AF3's naming.
- **Acceptance:** a 128-candidate screen records fewer AF3 weight loads than
  candidates; `resume` on a deliberately failed array re-queues only the
  missing indices.

### Phase 8 — scientific record
- `--controls n` per the decision above, reported as a separate arm.
- mmCIF throughout. **Done condition:** every writer and reader of `*.pdb`
  under `src/` is listed in the PR body and either migrated or justified, and
  `grep -rn '\.pdb' src/` returns only the justified set. Availability of an
  mmCIF writer in `esm` is **unproven** and is the first thing to check.
- `docs/results-schema.md` as a data dictionary.
- **Golden run, CPU-only:** fixture is one 60-aa target and 8 stubbed designs;
  tolerances are *exact* on triage selection membership and ranking order
  (Tier 2 is deterministic), and ±0.01 on any carried float. No AF3, no GPU,
  no licence needed.
- ADRs: bespoke orchestrator; design does not wait for the MSA; arrays never
  submit loops; identity is a minted id.
- **Acceptance:** a pilot report distinguishes designs from controls; the
  golden run fails if triage selection membership changes.

### Phase 9 — distribution
- PyPI, then Bioconda; `codemeta.json`; Zenodo hook; DOI into `CITATION.cff`;
  `.devcontainer/`.
- **Acceptance:** `pip install binderforge` in a clean venv, then
  `binderforge doctor` runs.

---

## Defect-to-phase traceability

Phase 0: 3, 6*, 11, 12, 13*, 27, 45, 46 — Phase 1: 4 (partly) — Phase 2: 22 —
Phase 3: 14, 15, 16, 17, 18*, 19*, 23, 24, 28 — Phase 4: 18, 19, 20, 21, 43 —
Phase 5: 1, 2, 5, 7, 8, 9, 10, 37, 42 — Phase 6: 4, 25, 26, 6 — Phase 7: 29,
30, 31, 32, 33, 34 — Phase 8: 35, 36, 38, 39, 40, 41 — Phase 9: 44.
(*) begun in that phase, completed later. Every numbered defect appears.

## GitHub

`origin` is `https://github.com/seanyu941/binderforge.git`; `main` tracks
`origin/main`. One branch and one pull request per phase, each ticking the
preserve-list. Branch protection, Dependabot, CODEOWNERS and templates land
with Phase 6.

## Sequencing

1 → 0 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9. Weights: 1 medium, 0 small, 2 small,
3 large, 4 large, 5 medium-large, 6 medium, 7 medium, 8 medium, 9 small.
Phases 3 and 4 are the two large ones, back to back on the critical path, and
each should land as per-module pull requests rather than whole.

Cluster needed in **three** places, not two: the Phase 7 AF3 spike, the Phase 4
Bouchet confirmation run, and Phase 5's known-good environment capture, which
`env/design_bouchet.sh` itself says must run inside an interactive GPU job.
Everything else develops and reviews on a laptop.

## Still open

1. Keep the bespoke orchestrator and write the ADR? Recommended; the one
   choice expensive to revisit.
2. Should `--controls` default on above a threshold run size?

## Audit history

- **Rev 1** — cold read: **NOT READY**, 12 blockers. Verified and applied:
  494 tests not 467; 13 dangling references not 8; site strings in 4 files not
  5, `cmd_doctor.py` clean, `getquota` absent from `src/`; 47 `.py` files not
  24; manifest 73 entries; `configuration.md` prose with no tables;
  `ScreenLedger` records existence not completion; `JobSpec.array` cannot
  express sparse indices. Added acceptance conditions, reproducibility tiers,
  the preserve-list as a PR checklist, 19 decisions.
- **Rev 2** — fresh cold read: **NOT READY**, 6 blockers. Verified and
  applied: **module-scope `torch` is in ONE file, and `worker.py` imports it
  nowhere while claiming to be the only module that does** — four inconsistent
  statements, five locations to fix; **five vendored modifications not four**
  (the Modal removal is enforced separately); **nine `src/` files carry site
  tokens**, including the user-facing `design/planner.py:99`; **2 failures are
  a missing `biopython`**, not a platform artefact, so the POSIX count was
  unknown; `verify_layout.sh` omits three files, not all of `cli/` and `api/`;
  `preflight.py:524` was wrongly listed as a contradiction site; AF3 blocks
  three stages, not four; `esm`'s mmCIF import is a constant, not a writer.
  Fixed four acceptance conditions that depended on later phases; moved
  `docs/decisions/` to Phase 0 and `setuptools-scm` to Phase 6; published the
  site-token list; named the AF3 stub, the patch manifest, the CSV validator
  and the per-task marker path; decided controller over Argo; added the
  traceability list; reordered 1 → 0.
- **Rev 3** — awaiting a fresh cold read.
