# Test triage — Phase 1, PR 1a

**Scope: classification only.** Nothing in the harness or the product is
changed by this document. `tests/conftest.py`, markers, `--runslow` and the
`xfail`/skip decisions are PR 1b. One real defect is identified and a GitHub
issue is drafted for it below; it is **not** filed and **not** fixed here.

Measured on Windows 11 Home 10.0.26300, Python 3.13 (anaconda3), Git Bash
(`bash` on `PATH`), developer mode **off**, NTFS, repo on
`C:\Users\<user>\OneDrive\Desktop\binderforge` — i.e. inside the real home
directory. Branch `claude/phase-1-test-triage` at `f11df61`.

---

## 1. Before / after counts, and what the install changed

| Measurement | failed | passed | skipped | wall |
|---|---|---|---|---|
| Before `pip install -e '.[dev,parquet]'` | 70 | 397 | 28 | ~2m |
| After the install (coordinator's re-measure) | 67 | 400 | 28 | 381s |
| After the install (this audit, independent re-run) | **67** | **400** | **28** | **211s** |

467 collected, 495 including the 28 skips reported separately — `pytest -q`
reports `67 failed, 400 passed, 28 skipped`. The baseline reproduced exactly.

**What the install changed: three tests, all `ModuleNotFoundError: No module
named 'Bio'`.** One in `tests/test_resource_limits.py` and two in
`tests/test_design_flow.py`; the latter file is now entirely clean. Earlier
audits counted two, because `biopython>=1.81` is a declared *core* dependency
(`pyproject.toml:16`) and the third failure was attributed elsewhere. This was
an un-provisioned dev environment, not a platform problem.

**What the install did not change: the runtime.** See §5. The 381s-vs-211s
spread between two runs of identical code is NTFS block allocation on 17 GB of
test fixture writes, not work newly unlocked by `biopython`. The work plan's
premise for PR 1b's cost sizing — "the difference is real work now happening in
code paths that previously short-circuited on ImportError" — is wrong, and
§5 gives the measurement that refutes it.

**Skips are unchanged and all name their capability:** 27 from one
`test_migration_script.py` guard ("needs rsync and a second device (`/dev/shm`)
to be meaningful"), 1 from "could not import 'torch'".

**Warning filter is intact and currently clean.** The run emits no warnings
summary at all, so `filterwarnings = ["error::DeprecationWarning:binderforge.*"]`
(`pyproject.toml:48`) is neither firing nor masking anything today. It is a
live tripwire, not dead configuration; PR 1b must not broaden it.

---

## 2. Signature categories

The work plan prescribes four categories. Applied to the real failures, two of
them hold, one does not exist, and two more are needed. The revised set is
below; §6 explains the divergence.

| Category | Count | Decisive signature |
|---|---:|---|
| `shell-path` | 42 | A Windows path reaches a `bash` **word**; backslashes are consumed as escapes. Verbatim: `C:UsersseanyOneDriveDesktopbinderforgejobs_common.sh: No such file or directory` |
| `posix-home` | 9 | `monkeypatch.setenv("HOME", ...)` is a no-op; `Path.home()` on Windows reads `USERPROFILE` |
| `posix-pathsyntax` | 6 | `str(Path("/apps/x"))` is `\apps\x`, so a `"/apps/" in s` or `.startswith("/")` test cannot match |
| `posix-modebits` | 5 | `chmod` cannot express owner-execute or group/other on Windows; `os.access(X_OK)` is always true |
| `privilege` | 4 | `OSError: [WinError 1314] A required privilege is not held by the client` |
| `harness interaction` | **0** | Not an independent cause — see §6.1 |
| **real defect** | **1** | Platform-independent; git-verified |
| **Total** | **67** | |

### Reproductions of the two primary signatures

`shell-path`, isolated from the suite:

```
$ python -c "import subprocess,pathlib,tempfile
p=pathlib.Path(tempfile.gettempdir())/'bf_probe.env'; p.write_text('LABEL=hello\n')
print(subprocess.run(['bash','-c',f'source {p}; printf %s \"\$LABEL\"'],
                     capture_output=True,text=True).stderr)"
bash: line 1: C:UsersseanyAppDataLocalTempbf_probe.env: No such file or directory
```

`posix-home`, isolated:

```
$ python -c "import os,pathlib; os.environ['HOME']=r'C:\Temp\fakehome'
print(pathlib.Path.home())"
C:\Users\<user>
```

### Capability each artefact class needs, named

- **`shell-path` (42)** — *a shell whose path syntax is the OS's native path
  syntax*. Concretely: either a POSIX filesystem, so that `str(Path(...))`
  can be interpolated into a shell word without backslash-escape processing, or
  an explicit Windows→POSIX conversion (`cygpath -u`) at every such
  interpolation. The tests are correct as written on POSIX; nothing in the
  product is at fault. The suite hands `bash` a path in three distinct ways and
  only one of them breaks: as `argv` (`bash C:\...\t.sh` — **works** under Git
  Bash), as `bash -c "source C:\..."` (**breaks**), and as a path interpolated
  into a script body the test then writes (**breaks**).
- **`posix-home` (9)** — *`HOME`-honouring `expanduser()`*, i.e. POSIX
  `Path.home()` semantics. Three of the nine additionally need *a temporary
  directory that is not inside the user's home*: `tmp_path` here is
  `C:\Users\<user>\AppData\Local\Temp\...`, which is under the real home, so
  `preflight.check_home_storage()` legitimately flags fixtures the test
  intended to place outside home. On Linux `/tmp` is outside `$HOME` and the
  same code is silent.
- **`posix-pathsyntax` (6)** — *`os.sep == "/"`*, so that a POSIX literal in a
  test or in `preflight.MODULE_TREE_HINTS` (`preflight.py:39`) compares equal
  to a constructed `Path`.
- **`posix-modebits` (5)** — *POSIX permission bits*: a `chmod` that can set
  owner-execute independently of group and other, and an `os.access(X_OK)` that
  reflects it. Windows `chmod` only toggles the read-only attribute.
- **`privilege` (4)** — *the privilege to create symbolic links*: Windows
  `SeCreateSymbolicLinkPrivilege`, granted by enabling Developer Mode or by
  running elevated. Developer mode is off on this machine, which is what makes
  these four reproducible, and PR 1b's acceptance deliberately keeps it off.

### Evidence that the shell layer is sound, not merely untested

Classifying 42 failures as artefacts is only honest if the product underneath
them is shown to work. Every shell body in the failing set was re-run with
`cygpath -u`-converted paths and nothing else changed. All passed:

```
bf_mark msa running                  rc=0 SURVIVED=True
bf_mark msa ok                       rc=0 SURVIVED=True
bf_mark msa failed                   rc=0 SURVIVED=True     <- the historical bug
bf_mark msa failed "with a reason"   rc=0 SURVIVED=True
bf_mark running then ok              rc=0 state='ok'
bf_fail design "77 things ..."       rc=70  reason='77 things went wrong'
bf_trap on unexpected crash          rc=1   reason='exit 1 on Sean_Laptop. log:'  state='failed'
source run.env (evil label)          rc=0   stdout='x"; rm -rf / #|/a path/with spaces'
01_msa.sbatch   .. 07_score.sbatch   rc=0 PREAMBLE_OK=True   (all 8 stages)
```

The `bf_mark`-with-no-reason case — the bug that took out a whole run and that
`test_job_preamble.py` exists to guard — passes. The eight stage preambles
source `_common.sh`, `bf_load` their contract, `bf_core_python`, `bf_trap` and
`bf_mark <stage> running` without dying.

And for `test_end_to_end.py`, where the artefact is one level removed: the
`repo` fixture writes bash stubs that interpolate `{sys.executable}`, so every
stage log contains
`...03_design_array.sbatch: line 5: C:Usersseanyanaconda3python.exe: command not found`.
Re-running the file with `sys.executable` converted to its POSIX form and
nothing else changed gives **10 passed, 1 failed** — and the one failure is
`test_dead_design_task_is_reported_not_hidden`, which fails at
`test_end_to_end.py:232` where a *Python-side* `subprocess.run([sys.executable,
...])` now receives the POSIX path that Windows `CreateProcess` cannot resolve.
That is an artefact of the probe, not of the product. All 11 are confirmed.

---

## 3. Every failure

`shell-path` rows whose evidence is the identical `_common.sh` stderr line are
grouped; the line is quoted once above each group.

### tests/test_end_to_end.py — 11

Shared root cause, all 11: the `repo` fixture (`:38`) writes stage stubs via
`_stub()` (`:33`) containing `{sys.executable}`; `bash` eats the backslashes.
Evidence: `logs/bforge-*.err` for every stage reads
`line N: C:Usersseanyanaconda3python.exe: command not found`. Probe above:
10/11 pass with a POSIX `sys.executable`.

| Line | Test | Category | Observed |
|---|---|---|---|
| 145 | `test_full_pipeline_end_to_end` | shell-path | `AssertionError: {}` — `all_states()` empty, no stage ran |
| 172 | `test_identity_survives_every_hand_off` | shell-path | `StateError: no screen ledger at ...candidates.json` |
| 197 | `test_array_index_maps_to_the_right_candidate` | shell-path | `StateError: no screen ledger` |
| 206 | `test_complex_json_has_blank_binder_msa` | shell-path | `StopIteration` at `:211`, `next()` over an empty `glob("*.json")` |
| 220 | `test_dead_design_task_is_reported_not_hidden` | shell-path | `FileNotFoundError [WinError 2]` on `task_0001.parquet` |
| 243 | `test_byo_candidates_end_to_end` | shell-path | `FileNotFoundError` on `results/scores.csv` |
| 255 | `test_stop_after_triage` | shell-path | `assert set() == {'design','msa','triage'}` |
| 265 | `test_msa_cache_makes_a_second_run_a_copy` | shell-path | no `*_data.json` under `msa2/` |
| 282 | `test_run_status_reports_progress` | shell-path | `KeyError: 'score'` |
| 292 | `test_results_are_readable_through_the_service` | shell-path | `NotFoundError: no scores.csv yet` |
| 300 | `test_no_stray_files_and_outputs_are_aggregated` | shell-path | `assert 0 == 4` parquet files |

### tests/test_failure_visibility.py — 8

| Line | Test | Category | Observed |
|---|---|---|---|
| 123 | `test_bash_mark_and_python_read_agree` | shell-path | `rc 127`; `C:Usersseany...jobs_common.sh: No such file`, then `bf_mark: command not found` |
| 139 | `test_bf_fail_records_prints_and_exits` | shell-path | `assert 127 == 70`; same stderr, `bf_trap`/`bf_fail: command not found` |
| 158 | `test_trap_records_something_even_on_an_unexpected_crash` | shell-path | `assert 'exit 1' in ''` — trap never installed |
| 175 | `test_explicit_reason_is_not_overwritten_by_the_trap` | shell-path | `assert 'the specific thing' in ''` |
| 394 | `test_contamination_names_the_modules` | posix-pathsyntax | `IndexError: list index out of range`; `_is_module_tree` (`preflight.py:66`) tests `"/apps/" in str(path)` and `str(Path("/apps/..."))` is `\apps\...` |
| 407 | `test_alphafold_gets_a_specific_explanation` | posix-pathsyntax | `IndexError`, same mechanism |
| 420 | `test_fix_line_uses_the_real_env_name` | posix-pathsyntax | `IndexError`, same mechanism |
| 429 | `test_secure_weights_tightens_and_is_idempotent` | posix-modebits | `assert (33060 & 511) == 256` — `chmod(0o400)` yielded `0o444`; Windows cannot drop group/other independently |

### tests/test_job_invocation.py — 11

| Line | Test | Category | Observed |
|---|---|---|---|
| 28 | `test_generated_wrapper_invokes_through_bash` | posix-pathsyntax | emitted `exec bash '\x\03_design_array.sbatch' /run`; `Path("/x/...")` stringifies with backslashes, so `shlex.quote` quotes it. On POSIX the path is unchanged and unquoted |
| 35 | `test_non_executable_script_still_runs` | posix-modebits | `assert not True where True = os.access(..., os.X_OK)` — `X_OK` is unconditionally true on Windows |
| 86 | `test_preflight_warns_but_does_not_block_on_lost_exec_bit` | posix-modebits | `assert []` "should mention it" — `chmod(0o644)` left the file executable, so preflight correctly found nothing |
| 124 | `test_shipped_scripts_are_executable_in_the_repo` | **real defect** | all 8 `jobs/*.sbatch` lack `S_IXUSR`. See §4 |
| 157 | `test_contracts_record_the_submitting_interpreter` | posix-pathsyntax | `'C:\\Users\\<user>\\anaconda3\\python.exe'.startswith('/')` is false |
| 205 | `test_bf_core_python_uses_the_recorded_interpreter` | shell-path | `'PICKED=\n'`; stderr shows `C:Usersseany...jobs_common.sh: No such file` |
| 212 | `test_bf_core_python_ignores_a_shadowing_python_on_path` | privilege | `OSError [WinError 1314]` at `(fake_bin/"python").symlink_to(shadow)` (`:219`) |
| 239 | `test_missing_binderforge_gives_an_actionable_error` | shell-path | `assert 127 == 69`; same stderr |
| 251 | `test_repo_src_is_added_to_pythonpath` | shell-path | `'PP=\n'`; same stderr |
| 298 | `test_preflight_detects_pythonpath_into_a_module_tree` | posix-pathsyntax | `assert ([])` — `/apps/` hint cannot match a `WindowsPath` |
| 327 | `test_core_python_replaces_rather_than_extends_pythonpath` | shell-path | inherited `/apps/...` survived because `bf_core_python` was never defined |

### tests/test_job_preamble.py — 21

The 19 `shell-path` rows all carry the identical stderr, emitted by `_sh()`
(`:85`), whose script body is `source {JOBS / "_common.sh"} "$1"`:

```
...\t.sh: line 2: C:UsersseanyOneDriveDesktopbinderforgejobs_common.sh: No such file or directory
```

| Line | Test | Category | Observed |
|---|---|---|---|
| 96 | `test_bf_mark_returns_zero_under_set_e[bf_mark msa running]` | shell-path | `assert 1 == 0`, "killed the script" |
| 96 | `…[bf_mark msa ok]` | shell-path | `assert 1 == 0` |
| 96 | `…[bf_mark msa failed]` | shell-path | `assert 1 == 0` |
| 96 | `…[bf_mark msa failed "with a reason"]` | shell-path | `assert 1 == 0` |
| 103 | `test_bf_mark_running_then_ok_leaves_only_ok` | shell-path | `assert 1 == 0` |
| 109 | `test_set_e_failure_is_not_silent_anymore` | shell-path | `assert None == 'failed'`; `stage_state('msa')` is `None` |
| 138 | `test_preamble_runs_without_dying[01_msa.sbatch]` | shell-path | "preamble died", `assert 1 == 0` |
| 138 | `…[02_apo_predict.sbatch]` | shell-path | as above |
| 138 | `…[03_design_array.sbatch]` | shell-path | as above |
| 138 | `…[03_design_modal.sbatch]` | shell-path | as above |
| 138 | `…[04_triage.sbatch]` | shell-path | as above |
| 138 | `…[05_prepare_screen.sbatch]` | shell-path | as above |
| 138 | `…[06_fold_array.sbatch]` | shell-path | as above |
| 138 | `…[07_score.sbatch]` | shell-path | as above |
| 186 | `test_fix_job_script_modes_restores_and_is_idempotent` | posix-modebits | `assert (33206 & 64)` — `0o100666 & S_IXUSR == 0`; `chmod(0o644)` then `fix_job_script_modes` cannot set owner-execute |
| 222 | `test_exec_bit_warning_offers_both_a_now_and_a_permanent_fix` | posix-modebits | `StopIteration` at `:236`; `check_job_scripts` found no "not executable" problem because `chmod(0o644)` did not clear `X_OK` |
| 255 | `test_failure_survives_a_later_task_starting` | shell-path | `assert 1 == 0` |
| 266 | `test_failure_survives_the_last_task_marking_ok` | shell-path | `assert 1 == 0` |
| 276 | `test_a_clean_array_still_reaches_ok` | shell-path | `assert 1 == 0` |
| 284 | `test_running_does_not_overwrite_a_finished_stage` | shell-path | `assert None == 'ok'` |
| 290 | `test_failure_still_wins_after_ok` | shell-path | `assert None == 'failed'` |

### tests/test_pipeline.py — 1

| Line | Test | Category | Observed |
|---|---|---|---|
| 85 | `test_all_three_contracts_are_valid_bash` | shell-path | `run.env: bash: line 1: C:UsersseanyAppDataLocalTemp...run.env: No such file or directory`, `assert 1 == 0`. Assertion is at `:93` — the line previously cited as an assertion failure. Verified artefact; the same contract sources cleanly under a POSIX path (§2) |

### tests/test_resource_limits.py — 13

| Line | Test | Category | Observed |
|---|---|---|---|
| 231 | `test_bf_fail_does_not_treat_the_message_as_an_exit_code` | shell-path | `assert 127 == 70` at `:243`; stderr `C:Usersseany...jobs_common.sh: No such file`, `bf_fail: command not found`. Previously cited as an assertion failure — **not** one. Under a POSIX path `bf_fail design "77 things went wrong"` exits 70 and records the message (§2) |
| 287 | `test_large_pip_cache_in_home_is_flagged` | posix-home | `assert False` at `:293`; `_fake_home` set `HOME`, `Path.home()` ignored it, the 3 GB fixture is not under the real home's `.cache/pip` |
| 306 | `test_pip_cache_outside_home_is_ignored` | posix-home | `assert not True` at `:313`; `tmp_path.parent / "scratch-cache"` is *inside* `C:\Users\<user>`, so preflight correctly flags it. Needs a temp dir outside home |
| 317 | `test_large_hf_cache_in_home_is_flagged` | posix-home | `assert False` at `:323`; same `HOME` no-op |
| 351 | `test_usage_does_not_follow_symlinks_out_of_home` | privilege | `OSError [WinError 1314]` at `:360` `symlink_to` |
| 376 | `test_working_outside_home_is_not_mentioned` | posix-home | `assert not True` at `:383`; `monkeypatch.chdir(other)` where `other` is under the real home |
| 387 | `test_conda_env_report_includes_a_file_count` | posix-home | `StopIteration` at `:395`; no `.conda/envs` problem because the fake home is not home |
| 403 | `test_real_conda_envs_dir_is_flagged` | posix-home | `StopIteration` at `:410`; same |
| 416 | `test_symlinked_conda_envs_is_fine` | privilege | `OSError [WinError 1314]` at `:423` |
| 427 | `test_clean_home_produces_nothing` | posix-home | `assert [Problem(...)] == []` at `:431`; the one `Problem` is "you are working inside your home directory (C:\Users\<user>\OneDrive\Desktop\binderforge)" — true, because the repo lives under the real home and `HOME` was not redirected. Previously cited as an assertion failure; it is an artefact, and a correct product judgement besides |
| 558 | `test_symlinked_root_is_resolved_before_comparing` | privilege | `OSError [WinError 1314]`: `'/proc' -> ...\home\project` |
| 631 | `test_hf_fix_names_the_real_destination` | posix-home | `StopIteration` at `:638` |
| 645 | `test_hf_fix_degrades_without_a_destination` | posix-home | `StopIteration` at `:650` |

### tests/test_runs.py — 2

| Line | Test | Category | Observed |
|---|---|---|---|
| 47 | `test_env_file_quotes_dangerous_values` | shell-path | `assert 1 == 0` at `:58`; `bash: line 1: C:UsersseanyAppDataLocalTemp...run.env: No such file`. Previously cited as an assertion failure. Under a POSIX path the evil label round-trips exactly: `x"; rm -rf / #` (§2) |
| 62 | `test_env_file_survives_spaces_and_newlines_in_paths` | shell-path | `assert '' == '/a path/with spaces'` at `:68`; same cause, same POSIX-path verification |

### Previously cited assertion lines — verdict

All seven were re-derived from the stale baseline and **none is a real
defect**. `test_runs.py:58,68` and `test_pipeline.py:93` and
`test_resource_limits.py:243` are `shell-path`; `test_resource_limits.py:293,
313, 323, 383, 431` are `posix-home`. In every case the asserted value is right
and the platform prevented the code under test from being reached, or supplied
the code under test with a different world than the test intended.

---

## 4. Real defects

One, in the repository rather than in Python or shell.

### Proposed issue — `jobs/*.sbatch` ship without the execute bit (label: `test-triage`)

**Failing assertion** — `tests/test_job_invocation.py:124-128`:

```python
def test_shipped_scripts_are_executable_in_the_repo():
    """They should ship with the bit set even though we no longer need it."""
    missing = [p.name for p in sorted(JOBS.glob("*.sbatch"))
               if not (p.stat().st_mode & stat.S_IXUSR)]
    assert not missing, f"not executable in the repo: {missing}"
```

Observed: `AssertionError: not executable in the repo: ['01_msa.sbatch',
'02_apo_predict.sbatch', '03_design_array.sbatch', '03_design_modal.sbatch',
'04_triage.sbatch', '05_prepare_screen.sbatch', '06_fold_array.sbatch',
'07_score.sbatch']` — all eight.

**Why it fails on Linux too.** The mode is not a working-tree accident; it is
what is committed. `git ls-files -s jobs/` returns `100644` for every one:

```
100644 b6945d9c590da2312b0c083abb719e4ed2f2e005 0  jobs/01_msa.sbatch
100644 85a2cd651d34fa7967f401bdde405c86a2c99731 0  jobs/02_apo_predict.sbatch
100644 1e29ae5fb7498ea55c5d6f9b0c51dbeb9521bfc6 0  jobs/03_design_array.sbatch
100644 6dea7db26427462f234f89f9c8d13c33bac6fe67 0  jobs/03_design_modal.sbatch
100644 f6de07e8506ad976549b54da0c8128e97fd78570 0  jobs/04_triage.sbatch
100644 1d501884eef8f6fa7bf8f3fef3d6f62a40522b02 0  jobs/05_prepare_screen.sbatch
100644 06180759c0478758c4be0d1f715b15071afe1d97 0  jobs/06_fold_array.sbatch
100644 2f5e0572a07f68acab590ee57b78ae7aa77dc457 0  jobs/07_score.sbatch
100644 4307db5c7f3aa09cedc0783a5c1f0482af6ab556 0  jobs/_common.sh
100644 f322982ea1a212484ed85aab7684008838b86891 0  env/design_bouchet.sh
100644 adc55d3380bb599406704f9b49cc5fe14f125404 0  env/migrate_home_to_project.sh
100644 528fedae5b235b1e4c6546c879fa247426e79dc1 0  verify_layout.sh
```

A fresh `git clone` on Linux checks these out `0644`. `S_IXUSR` is unset, the
list comprehension is non-empty, the assertion fails. This failure is
independent of the operating system that produced it; Windows reaches the same
conclusion for an additional, irrelevant reason.

**What it would do on a cluster.** Nothing immediately fatal, which is exactly
why it survived. binderforge invokes stage scripts as `bash <script>` by
deliberate design — `slurm_sched.py:120-123` and `local_sched.py:57-59` both
say so, and `preflight.check_job_scripts` grades a missing bit as a
*non-fatal* warning. So submission works. The consequences are:

1. **The repair is local and uncommitted.** `verify_layout.sh:90-91` runs
   `chmod +x` — defect 26 in the work plan already notes that "verify" mutates
   the tree. `docs/installation.md:25` is the documented install step, so every
   developer who follows the documentation silently fixes their own working
   tree and the index is never updated. The defect is therefore invisible to
   anyone who has installed, and reappears on every clone and in every
   container build that copies from a fresh checkout.
2. **`env/design_bouchet.sh` and `env/migrate_home_to_project.sh` are in the
   same state.** `env/design_bouchet.sh:8` says it must be run from an
   interactive job; a user who types `./env/design_bouchet.sh` gets
   `Permission denied` rather than the script, on a login node, as their first
   contact with the project.
3. **It interacts with Phase 2.** `.gitattributes` with `*.sh *.sbatch text
   eol=lf` is already scheduled there. The mode bit belongs in the same change,
   via `git update-index --chmod=+x jobs/*.sbatch env/*.sh verify_layout.sh`
   — which is precisely the remedy
   `test_job_preamble.py:238` already asserts the *warning text* must
   recommend ("otherwise it returns on every clone"). The product knows the
   right fix and the repository has not applied it to itself.

**Not fixed here.** This is a one-line `git update-index` plus a commit, but it
changes repository state and belongs in a reviewed PR, not in a classification
pass.

---

## 5. Runtime breakdown

The independent re-run took **211s**; the coordinator's took **381s**. Same
code, same machine. The variance is one mechanism, and so is the bulk of the
absolute runtime.

### Where the time goes

| File | Share of 211s | Note |
|---|---:|---|
| `tests/test_resource_limits.py` | ~119s (56%) | 115s of it in five tests |
| `tests/test_runs.py` | ~12s (6%) | one concurrency test |
| `tests/test_end_to_end.py` | ~27s (13%) | 11 tests, 1.7–5.5s each |
| `tests/test_failure_visibility.py` | ~6s | bash subprocess spawn |
| `tests/test_job_invocation.py` | ~4s | bash subprocess spawn |
| `tests/test_job_preamble.py` | ~3s | bash subprocess spawn |
| everything else (14 files) | ~40s | none above 0.7s |

The five tests:

```
34.25s  test_resource_limits.py::test_pip_cache_outside_home_is_ignored
27.48s  test_resource_limits.py::test_large_hf_cache_in_home_is_flagged
20.89s  test_resource_limits.py::test_large_pip_cache_in_home_is_flagged
17.02s  test_resource_limits.py::test_hf_fix_degrades_without_a_destination
16.26s  test_resource_limits.py::test_hf_fix_names_the_real_destination
11.68s  test_runs.py::test_allocate_is_atomic_under_concurrency
```

### Cause, measured

All five call `_sparse()` (`test_resource_limits.py:280-283`), which is
`open(path,"wb").truncate(size)` for 3 GB or 5 GB. The name is a POSIX
assumption. On NTFS the call is not sparse and not metadata-only:

```
$ python -c "...open('probe.bin','wb').truncate(3_000_000_000)..."
truncate(3GB) took 35.71s; reported size 3.0 GB
This file is NOT set as sparse        # fsutil sparse queryflag
```

**17 GB is physically allocated per suite run** (3+5+3+3+3). On ext4 or xfs
the same five calls are effectively free. This is why the two runs differ by
170s with no code change: NTFS allocation throughput varies with free-space
fragmentation and cache state.

### Consequence for PR 1b's cost markers

The work plan attributes the 2m→6m21s change to "real work now happening in
code paths that previously short-circuited on ImportError". That cannot be
right for these five: they import `binderforge.preflight` only, which has never
needed `biopython`, so they ran before the install at the same cost. Sizing
markers on that premise would mark the wrong tests.

The actionable shape instead: the five `_sparse` tests are the `slow`
candidates and are slow *for a platform reason, on one platform*. A `slow`
marker gated by `--runslow` fixes the local developer experience; it does not
help Linux CI, where they are already fast. Marking them `slow` unconditionally
would hide 115s of coverage from the only OS where that coverage is cheap.
`test_allocate_is_atomic_under_concurrency` (`test_runs.py`, 11.7s) is slow for
a real reason — it spawns interpreters — and is the one genuine `slow`
candidate. The bash-spawning files are each only 3–6s in total; per-process
`bash` startup is not the problem the plan implies it might be.

---

## 6. Where this audit diverges from the work plan

### 6.1 "Harness interaction" is not a failure cause

The plan lists `RuntimeError: generator raised StopIteration` as one of four
categories, "6 known, a `_pytest.capture` interaction". There are exactly six,
and the count is right, but the category is not.

In all six the *primary* exception is a plain `StopIteration`, raised on the
test's own line by `next()` over an exhausted generator, with no default:

```
E       StopIteration
tests\test_resource_limits.py:395: StopIteration

The above exception was the direct cause of the following exception:
...
    @hookimpl(wrapper=True)
    def pytest_runtest_call(self, item: Item) -> Generator[None]:
        with self.item_capture("call", item):
>           return (yield)
E           RuntimeError: generator raised StopIteration
..\_pytest\capture.py:900: RuntimeError
```

`_pytest.capture`'s hook wrapper is a generator, so PEP 479 converts the
escaping `StopIteration` into `RuntimeError` as it passes through. That is a
*traceback presentation artefact*. It tells you nothing about why the generator
was empty, and it would appear identically on Linux for any empty-`next()`.

The six, and their actual causes:

| Test | Real cause |
|---|---|
| `test_end_to_end.py:206` `test_complex_json_has_blank_binder_msa` | shell-path |
| `test_job_preamble.py:222` `test_exec_bit_warning_offers_both_a_now_and_a_permanent_fix` | posix-modebits |
| `test_resource_limits.py:387` `test_conda_env_report_includes_a_file_count` | posix-home |
| `test_resource_limits.py:403` `test_real_conda_envs_dir_is_flagged` | posix-home |
| `test_resource_limits.py:631` `test_hf_fix_names_the_real_destination` | posix-home |
| `test_resource_limits.py:645` `test_hf_fix_degrades_without_a_destination` | posix-home |

Classified as "harness interaction", these six would have been handed to PR 1b
as a pytest-configuration problem, and no conftest change would have fixed any
of them. They are already counted under their real causes in §2 and are not
double-counted.

A secondary observation for PR 1b: six tests use bare `next(...)` where
`next(..., None)` plus an explicit assertion would have produced a legible
failure. That is a test-quality issue, not a semantics change, so it is in
scope for 1b if desired.

### 6.2 The four prescribed categories do not span the failures

`shell-path` + `privilege` + `harness interaction` accounts for 42 + 4 + 6 =
52. Since the six are not a cause, the plan's taxonomy genuinely covers 46 of
67. The remaining 21 split into three classes the plan does not name:
`posix-home` (9), `posix-pathsyntax` (6), `posix-modebits` (5), plus the one
real defect. All three are POSIX-capability artefacts, so the plan's *intent*
holds; its enumeration does not. The acceptance clause requiring a named
capability per artefact is what surfaced this.

### 6.3 "~49 shell-shelling path failures" re-derived as 42

The plan's figure came from the stale baseline and was explicitly flagged as
needing re-derivation. The measured number is 42.

### 6.4 The privilege count of 4 is exact

`test_job_invocation.py:212`, `test_resource_limits.py:351`, `:416`, `:558`.
All four are `symlink_to`. Confirmed.

### 6.5 The runtime premise is wrong

See §5. The install did not cause the runtime change.

### 6.6 PR 1b's `xfail(strict=True)` clause needs one real defect, and has one

The plan provides for "real product defects get `xfail(strict=True,
reason="#NN")`". With one real defect, which is a repository-state defect
rather than a product defect, 1b should prefer **fixing the index** over
xfailing the test: `git update-index --chmod=+x` makes
`test_shipped_scripts_are_executable_in_the_repo` pass on Linux honestly, and
the test still needs a `posix-modebits` skip on Windows regardless. An
`xfail(strict=True)` would be wrong on Linux once the index is fixed.

---

## 7. Suite health

**Counts:** 400 passed, 67 failed, 28 skipped. 66 of 67 failures are platform
artefacts on Windows; 1 is a real, git-verified defect. On Linux this suite
should be green but for that one test. **No assertion in the failing set was
found to be wrong**, and none was changed.

**The shell layer is the best-covered part of the project and the worst-served
by the harness.** `test_job_preamble.py` and `test_job_invocation.py` exercise
`_common.sh` through `bash` against real run directories, including the
no-reason `bf_mark` case that a helper-only test suite missed and that took out
a whole run. That design is right. It is also the entire source of the 42
`shell-path` failures, so on Windows the project's strongest coverage reports
as its loudest noise — and 42 red tests are indistinguishable from 42 broken
ones until someone does this exercise. That is the gap PR 1b closes, and the
reason the classification had to land first.

**Two coverage gaps that matter, neither visible in the failure list:**

- **The scheduler parsers.** `schedulers/slurm_sched.py` carries the sacct
  range expander *twice* (`:74-86` and `:270-283`, defect 25) and
  `tests/test_scheduler_slurm.py` is 215 lines against a 2-call-site parser
  of a format that changes between Slurm versions. The duplication means a
  test can pass against one copy while the other is wrong, and nothing in the
  suite asserts the two agree. Phase 7 deduplicates; until then an
  equivalence test over the two functions would be ten lines and would close a
  real hole.
- **The ledger joins.** The preserve-list's "ledgers keyed on a minted
  candidate id; no join matches on sequence" is load-bearing for scientific
  correctness, and the only test that exercises it end to end is
  `test_end_to_end.py::test_identity_survives_every_hand_off` — one of the 11
  that cannot run here. There is no unit-level test that a join *by sequence*
  would be caught. Defect 33 (resume, and `ScreenLedger` recording existence
  rather than completion) compounds this: nothing records per-task completion,
  and nothing tests that it doesn't.

**The exec-bit cluster is a coverage success, not a gap.** Six tests across
three files assert that the bit is unnecessary, that its absence warns without
blocking, that `doctor --fix` repairs it, and that the warning tells you to
`git update-index --chmod=+x`. The suite has a complete, correct theory of this
problem. The repository just never applied it to itself — which is the one real
defect, found because the tests were read rather than counted.
