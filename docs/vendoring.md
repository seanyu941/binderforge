# Vendoring the design engine

`src/binderforge/design/esmfold2.py` is vendored code: it originates outside
this repository and carries local modifications. This document covers taking an
upstream update without losing them. For first-time placement and the adapter
contract, see [docs/porting.md](porting.md).

## What must survive any re-vendor

`verify_layout.sh` checks all three on every run, so a re-vendor that drops one
fails before `pip install -e .`:

1. **The upstream copyright notice.** It is MIT-licensed; the notice is a
   licence condition, not a courtesy. Removing it makes distribution a
   violation.
2. **All four `BINDERFORGE PATCH` markers.** They are the only machine-readable
   record of what was changed. `preflight` reports missing patches by number
   before a run is queued.
3. **`COMPILE = False` at module scope.** Asserted as literal source text, not
   just as adapter behaviour.

## The autocast dtype bug

Referenced from `settings.py` and `tests/test_settings.py`, because it is the
reason `compile_model` defaults to `False`.

The model keeps fp32 weights with bf16 activations. On the pure-PyTorch path,
`model(**inputs)` without a `torch.autocast` wrapper dies inside
`confidence_head` with an `addmm` bf16/fp32 mismatch — after the full model
load, so the cost is paid before the failure appears. `BINDERFORGE PATCH 3`
is that wrapper, and it is the patch that must never be lost.

Compilation interacts with the same path: it is off by default, and
`_report_backend()` prints the resolved backend and torch ABI every run so the
choice is visible rather than silent. If `CUE_AVAILABLE` is true the fused
cuequivariance kernels run instead, the fallback path is not taken, and
re-enabling compilation is worth testing again.

## Procedure

1. Record the upstream revision you are taking — DOI, commit or release tag.
2. Diff the new upstream against the *unpatched* baseline, not against the
   vendored file, so your own changes do not read as upstream changes.
3. Re-apply each `BINDERFORGE PATCH` by number. If a patch no longer applies
   because upstream fixed it, delete the marker and say so in `CHANGELOG.md` —
   do not leave a marker over code that no longer needs it.
4. Re-apply the removals: the `# ---- Modal ----` section (app, image,
   `ESMFold2DesignModal`, `main`), the PEP 723 script header, and
   `import modal`. binderforge owns deployment — see `design/modal_proxy.py`
   and `jobs/03_design_modal.sbatch`.
5. Keep `TARGET_SEQUENCES` and `BINDER_PROMPT_FACTORIES`, which are unused but
   looked up at runtime. See [docs/porting.md](porting.md).
6. Run `bash verify_layout.sh`, then `binderforge doctor`, then the suite.
7. Record the new revision and the patch outcome in `CHANGELOG.md`.

## Known gap

The vendored file cites only a bioRxiv DOI — not a commit, tag or retrieval
date — so step 2 cannot currently be performed against a known baseline. Until
that provenance is pinned, a re-vendor is a manual re-read of the whole file
rather than a diff. Closing this is tracked as the vendor-extraction work and
is the reason the patch inventory is being moved out of prose and into a
machine-readable manifest.
