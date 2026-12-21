# Changelog

Notable changes to binderforge. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project does not
yet publish versioned releases, so everything lands under Unreleased.

Entries record what changed for *someone running the pipeline* — a changed
default, a moved path, a new required step — not every commit.

## [Unreleased]

### Added

- `docs/porting.md`: the engine/adapter contract and the four `BINDERFORGE
  PATCH` fixes, previously referenced from eleven places and never written.
- `docs/vendoring.md`: the re-vendor procedure, the three properties
  `verify_layout.sh` enforces, and the autocast dtype bug.
- `docs/decisions/`, starting at 0001, with a template.
- A pull request template carrying the preserve-list.
- `.gitattributes`, pinning `*.sh` and `*.sbatch` to LF so a CRLF checkout
  cannot fail on Linux with `\r: command not found`.
- A minimal ubuntu CI job: lint, an index exec-bit check, and the suite.
- Platform capability gates and cost markers in the test suite; `-m unit`
  runs in seconds.

### Changed

- `ruff` is pinned exactly. It was unpinned, so CI resolved a newer version
  than any developer had and failed a commit that changed nothing.
- The torch rule is stated once, in one wording, in all six places that state
  it. Four of them named the wrong module.
- `verify_layout.sh` permits a module-scope `import torch` in
  `design/esmfold2.py` only, down from three modules, which is the rule the
  repo documents.
- The design engine is described as what it is: `design/esmfold2.py` ships
  with binderforge, vendored under MIT. `engine.py`, its missing-engine error
  and `env/design_bouchet.sh` said it was your own code to paste in, and the
  last told you to paste it over `design/engine.py`, binderforge's adapter.
  A missing engine now reads as a damaged checkout, with the restore command.

### Fixed

- Job and env scripts are `100755` in the index. They were `100644`, so a
  fresh clone failed `test_job_invocation.py` on any platform with permission
  bits. (#4)
- `jobs/_common.sh` is `100644`: it is sourced, never executed.
