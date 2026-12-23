# Vendoring the design engine

`src/binderforge/design/esmfold2.py` is vendored: it is upstream's
`cookbook/tutorials/binder_design.py` from [Biohub/esm](https://github.com/Biohub/esm)
with binderforge's changes applied. This page covers how that is recorded and
how to take an upstream update. For replacing the engine with your own code,
see [docs/porting.md](porting.md).

## Layout

```
vendor/
  esmfold2/
    binder_design.py      pristine upstream, at the pinned commit
    LICENSE.md            upstream's MIT licence, verbatim
  patches/
    manifest.json         THE list: upstream commit, hashes, patches in order
    0001-*.patch ...      one change each, `git apply -p1` format
scripts/vendor.sh         --check / --apply
```

**`vendor/patches/manifest.json` is the one place the patch set is
enumerated** -- order, purpose, and which patches carry a `BINDERFORGE PATCH n`
marker. Nothing else in the repository states how many patches there are;
other places point here. `preflight`, `tests/test_repo_invariants.py` and the tests all read
it.

## What must survive any re-vendor

1. **The upstream copyright notice**, in the shipped file and as
   `vendor/esmfold2/LICENSE.md`. It is MIT-licensed; the notice is a licence
   condition. The upstream file carries no notice of its own, which is why
   the header patch adds one.
2. **Every marked patch the manifest lists.** `preflight` reports a missing
   marker by number before a run is queued.
3. **Byte-for-byte reproducibility.** `scripts/vendor.sh --check` rebuilds the
   file from the baseline plus the patches and compares. `COMPILE = False` and
   the attribution are therefore guaranteed by the patches themselves, not by
   separate greps.

## The autocast dtype bug

Referenced from `settings.py` and `tests/test_settings.py`, because it is the
reason `compile_model` defaults to `False`.

The model keeps fp32 weights with bf16 activations. On the pure-PyTorch path,
`model(**inputs)` without a `torch.autocast` wrapper dies inside
`confidence_head` with an `addmm` bf16/fp32 mismatch -- after the full model
load, so the cost is paid before the failure appears. The patch with marker 3
is that wrapper, and it is the one that must never be lost.

Compilation interacts with the same path: it is off by default, and
`_report_backend()` prints the resolved backend and torch ABI every run so the
choice is visible rather than silent. If `TRITON_KERNELS_AVAILABLE` is true,
esm's own fused kernels run instead, the fallback path is not taken, and
re-enabling compilation is worth testing again. See
[docs/design-engine.md](design-engine.md) for the full account.

## Taking an upstream update

1. Fetch the new upstream file and note its full commit hash.
2. Replace the **baseline**, never the shipped file:
   `cp new/binder_design.py vendor/esmfold2/binder_design.py`
3. Run `scripts/vendor.sh --check`. It applies the patches in manifest order
   and stops at the first that no longer applies, naming it (exit 65).
4. For each patch that fails: if upstream fixed the problem, delete the patch
   file and its manifest entry; otherwise re-make it against the new baseline
   with `git diff --no-index --no-prefix a/<path> b/<path>` so it stays in
   `-p1` form.
5. `scripts/vendor.sh --apply` writes the rebuilt engine.
6. In the manifest, update `upstream.commit`, `upstream.commit_date`, and both
   `sha256` fields. If a marked patch was added or removed, update
   `VENDOR_PATCH_MARKERS` in `preflight.py`; `tests/test_vendor.py` fails until
   the two agree.
7. Run `python tests/test_repo_invariants.py`, the suite, and record the update in
   `CHANGELOG.md`.

## Changing the vendored file deliberately

Do not edit `esmfold2.py` directly and stop there: `vendor.sh --check` will
fail, by design. Make the edit, then capture it as a new patch at the end of
the series and add a manifest entry saying what it does and why. A change that
is not in the manifest is a change nobody can find at the next re-vendor.

## History

Until the baseline was pinned, the file cited only a bioRxiv DOI, and the
prose described four patches. Pinning it found the real series: four marked
patches, the header replacement, two removals of upstream's Modal deployment,
and one unrecorded formatter pass that had deleted the blank line after
thirteen docstrings. That last one is why a count in prose is not trusted
here.
