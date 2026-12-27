# Porting your design code into binderforge

**You do not need this document for a normal install.** The ESMFold2/ESMC
engine ships with binderforge as `src/binderforge/design/esmfold2.py` — the
vendored reference implementation, used under the MIT licence. `binderforge
run` works once the design environment exists. See
[docs/design-engine.md](design-engine.md) for what it is and what was changed.

This document is for the one case that is not normal: **replacing that engine
with your own optimisation loop.** It is the contract your file must satisfy.
[docs/vendoring.md](vendoring.md) covers the different question of taking an
upstream update to the vendored file.

## Replacing the engine

```
cp /path/to/binder_design.py src/binderforge/design/esmfold2.py
```

That path replaces the vendored engine, so keep a copy of anything you may
want back — `git checkout -- src/binderforge/design/esmfold2.py` restores it.
`design/engine.py` is binderforge's adapter: do not copy your code over it.

Module-scope `import torch` is permitted only in
`src/binderforge/design/esmfold2.py`; imports inside functions are
unrestricted, which is why every other module stays importable on a login node
with no scientific stack present.

Confirm placement before anything else:

```
python tests/test_repo_invariants.py
binderforge doctor
```

## The interface the adapter expects

`design/engine.py` wraps your file. It requires:

| What | Where | Why |
|---|---|---|
| a class `ESMFold2Design` | module scope | `preflight.check_design_engine()` fails with a named error if absent |
| `.load(use_scaling_critics)` | on that class | called once per array task, after the attention backend is settled |
| `.design(target_name=…, binder_name=…)` | on that class | returns `(sequences, trajectory, critic_results)` |
| `STEPS`, `LEARNING_RATE`, `COMPILE` | module scope | the adapter **overwrites** these from `design.env`, so your defaults are honoured only when the setting is absent |

`design()` returns one entry per (design × critic) pair, carrying `complex`
objects and `logits` tensors. The worker wants one dict per *design*, critics
nested, no tensors, structures as text. The adapter regroups and converts on
the GPU node so the large objects are built once and never travel further.

It asks the `complex` object for mmCIF first (`to_mmcif_string`), then PDB
(`to_pdb_string`, `to_pdb`), and records which it got as `structure_format`.
mmCIF is preferred because AlphaFold 3 writes its models as mmCIF, so a design
stage emitting PDB would leave one run carrying two formats. Which methods
exist depends on your installed `esm`, so the adapter probes rather than
assumes; a PDB-only engine still works and the archive says `.pdb`.

The pre-mmCIF spelling of this field was `"pdb": "<PDB text>"`. The worker
still reads it, as PDB, so an engine written against the older interface keeps
producing structures — but new code should set `structure` and
`structure_format`.

If your function names differ, change the adapter, not your file. Keeping your
code byte-identical to what you ran elsewhere is the point of this split.

## Replacing the adapter instead: `DESIGN_ENGINE`

The route above replaces the *engine* and keeps binderforge's adapter. The
other route replaces the adapter too, and is the right one when your loop is
nothing like ESMFold2's — a different model, a service call, or a stand-in
that predicts nothing:

```
export BINDERFORGE_DESIGN_ENGINE_PATH=/path/to/my_engine.py
```

Stage 3's worker then loads `DesignEngine` from that file instead of from
`design/engine.py`. The path travels in `design.env` as `DESIGN_ENGINE`, so
the engine a run used is recorded in the run's own contract rather than
inferred from whoever's shell submitted it — the same arrangement as
`AF3_EXEC` for the fold stage.

Your file must define a class `DesignEngine` with:

| What | Why |
|---|---|
| `__init__(*, steps, learning_rate, compile_model, use_scaling_critics, epitope_contact_distance)` | all keyword-only, all read from `design.env`; accept and ignore any you do not use |
| `.load()` returning self | called once per array task, before any design work |
| `.design(*, target_sequence, binder_prompt, is_antibody, seed, batch_size, hotspots)` | returns a list of dicts, one per design |

Each returned dict carries `binder_sequence`, `target_sequence`, `pdb` (PDB
text or `None`), and `critics`: a list of flat dicts, each with at least
`critic_name`. Everything else in a critic dict becomes a column in the task
parquet and is available to triage — including `iptm` and
`distogram_iptm_proxy`, which are the two halves of the selection score.

A path, not a dotted module name, because the file is deliberately not
installed: making it importable would mean putting it on the package path.
It is executed under a private module name, so it cannot shadow an installed
module.

The worked example is `tests/stubs/design/stub_engine.py`, which is how the
golden run (`tests/test_golden_run.py`) exercises the real stage 3 and stage 4
on a laptop with no GPU. Read it before writing your own.

## The patches a replacement must keep

These are already applied in the vendored engine; this section exists so a
replacement keeps them. The authoritative list is the entries with a `marker`
in [`vendor/patches/manifest.json`](../vendor/patches/manifest.json). Each is marked `BINDERFORGE PATCH <n>` in place, so the
markers are greppable and `tests/test_repo_invariants.py` checks them. `preflight` reports any that are missing by
number before a run starts, rather than letting the job fail on a GPU node.

**PATCH 3 — `torch.autocast` around the fold call. This is the one that
matters.** `fold_and_get_distogram` wraps `model(**inputs)`. The model keeps
fp32 weights and bf16 activations; without the wrapper every design task dies
in `confidence_head` with an `addmm` bf16/fp32 dtype mismatch. It fails after
model loading, so you pay the full startup cost before seeing it.

The other three are hygiene:

1. **`_apply_torch_compile` imports `torch._inductor.config` explicitly** and
   disables shape padding. `torch._inductor` is not always pulled in by the
   top-level torch import.
2. **`COMPILE` defaults to `False`.** Disabling shape padding alone does not
   make compilation safe here, and the autocast bug lives on the pure-PyTorch
   path that compilation changes. `tests/test_engine_adapter.py` asserts the
   adapter forces it off; `tests/test_repo_invariants.py` asserts the file itself declares
   `COMPILE = False`.
4. **`.float()` before `.cpu().numpy()`** on the two autocast-affected
   tensors. NumPy has no bfloat16, so the conversion raises without it.

Patch 2's default is deliberately conservative. `_report_backend()` prints the
resolved kernel backend and the torch ABI on every run: if
`TRITON_KERNELS_AVAILABLE` is true, esm's own fused kernels run instead of the
fallback path where the dtype bug lives, and `compile_model=True` becomes worth
retesting. That flag is False without a CUDA device by design, so judge it from
a GPU job's log, not a login node's.

## What is deliberately left alone

`TARGET_SEQUENCES` and `BINDER_PROMPT_FACTORIES` stay in the file although
binderforge never reaches them: `design_binder()` looks them up at runtime, so
deleting them raises `NameError`. The adapter passes `target_name="target"`
with an explicit sequence and neither name is a preset key. Targets come from
`targets/resolver.py` (RCSB, with provenance) and prompts from
`design/scaffold.py`.

## If it goes wrong

| Symptom | Cause |
|---|---|
| `DesignEngineNotInstalled` | no file at `design/esmfold2.py` — restore it with `git checkout --`, or put yours there |
| `does not define ESMFold2Design` | present but the class is named differently — fix the adapter |
| `missing patch(es) [...]` | a marker was lost; the numbers tell you which |
| dies in `confidence_head`, `addmm` dtype mismatch | PATCH 3 is absent |
| `.numpy()` raises on bfloat16 | PATCH 4 is absent |

`binderforge doctor` reports all of these before a run is queued.
