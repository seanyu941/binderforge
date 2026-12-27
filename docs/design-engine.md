# The vendored design engine

`src/binderforge/design/esmfold2.py` **ships with binderforge.** It is the
reference implementation accompanying "Language Modeling Materializes a World
Model of Protein Biology" (Chan Zuckerberg Biohub), used under the MIT licence
with the copyright notice preserved in the file and in `NOTICE`.

You do not have to copy anything in. `binderforge run` works out of the box
once the design conda environment exists.

## What was changed

The upstream file is pinned: `cookbook/tutorials/binder_design.py` in
[Biohub/esm](https://github.com/Biohub/esm), at the commit recorded in
[`vendor/patches/manifest.json`](../vendor/patches/manifest.json). A pristine
copy lives at `vendor/esmfold2/binder_design.py` with upstream's licence beside
it.

**The manifest is the one authoritative list of what binderforge changed**,
with the reason for each, in the order they apply. This page deliberately does
not repeat the count, which was wrong in four consecutive revisions of the
plan while it lived in prose. The functional changes carry a
`BINDERFORGE PATCH n` marker in place and are explained below; the rest remove
upstream's Modal deployment and its PEP 723 header, which binderforge owns.

`scripts/vendor.sh --check` rebuilds the file from the baseline plus the
patches and compares byte for byte. It runs in the test suite, so any change to
the shipped file that is not recorded as a patch fails CI.

`TARGET_SEQUENCES` and `BINDER_PROMPT_FACTORIES` are **kept but unreachable**.
`design_binder()` looks them up at runtime, so deleting them would be a
`NameError`. binderforge never enters those branches: the adapter passes
`target_name="target"` with an explicit sequence, and neither placeholder is a
preset key — a test asserts that, because `design_binder()` *raises* if a
preset name arrives alongside an explicit sequence.

## The patches in detail

### 1. Inductor shape padding

Inductor's shape-padding pass re-executes `op(input, mat1, mat2)` directly to
decide whether padding a matmul is worthwhile, and it does so *outside* the
autocast context. No autocast, no cast, dtype mismatch — which is why it blew
up at compile time rather than on any real forward pass.

`jobs/03_design_array.sh` also exports `TORCHINDUCTOR_SHAPE_PADDING=0`, so
this holds even if the source edit is ever lost.

### 2. Compilation off

Turning off shape padding only moved the same dtype mismatch from compile-time
benchmarking into the generated kernel. The trace showed why:
`torch_dynamo_resume_in_forward_at_2664` means Dynamo graph-broke inside
`_fused_trimul_with_residual` and split the forward into resume frames, and
autocast state does not reliably propagate into resumed graphs.

Measured cost of leaving it off: peak VRAM **22 GiB** at `batch_size=1` — not
the ~51 GB the original comment predicts — and step time drifting from 1.67 to
2.5 s past step 130. Both acceptable.

Override per run with `BINDERFORGE_DESIGN_COMPILE_MODEL=1` if you want to
retest it after fixing the kernel backend (below).

### 3. Autocast around the fold call — the actual root cause

The model keeps fp32 weights and relies on autocast to downcast at each
matmul. Called bare, `addmm` gets a bf16 activation and an fp32 weight and
raises, in `confidence_head` → `folding_trunk` → `pair_transition` →
`_addmm_residual`. The main trunk runs fine; only this fallback path trips.

**Why that path is live at all:** `_load_hf_model` picks `BACKEND_FUSED` if
`TRITON_KERNELS_AVAILABLE`, else `None` — the pure-PyTorch fallback where
`_addmm_residual` lives.

In esm 3.5.1 those kernels ship **inside the package**, as
`esm.models.esmfold2.kernels`, and `triton>=3.6` is a hard dependency on Linux
x86_64. Their import block is guarded:

```python
if not torch.cuda.is_available():
    raise ImportError("no CUDA device; skipping the Triton kernels")
```

So the flag is **False on a login node by design** and should be **True inside
a GPU job**. False in a GPU job means the kernels failed to import for some
other reason, and the rest of the log is worth reading.

This replaced an earlier arrangement where `TRITON_KERNELS_AVAILABLE` referred
to a separate `triton_kernels` package and a `BACKEND_CUEQ` cuequivariance
backend was tried next. **esm 3.5.1 has no cuequivariance dependency and the
design script no longer selects that backend**, so `CUE_AVAILABLE` and
`BACKEND_CUEQ` are gone. `engine.py` still reports `CUE_AVAILABLE` when the
module defines it, which only an environment built against esm 3.4 or earlier
will.

Two consequences, both worth measuring rather than assuming:

* **Patch 3 stays load-bearing.** The fallback is reachable whenever the
  kernels do not import, which includes every CPU-only invocation.
* **`compile_model=True` is worth retesting** on a GPU node, where the fused
  path is now the expected one. Patch 2 disabled compilation to work around a
  bug on the fallback path, at a cost of 1.67 → 2.5 s per step. Try one task
  with `BINDERFORGE_DESIGN_COMPILE_MODEL=1` and compare.

Check the first lines of any design log:

```
[engine] torch=2.11.0+cu130
[engine] TRITON_KERNELS_AVAILABLE=True
[engine] flash_attn=unavailable (...)
```

### 4. bf16 to NumPy

NumPy has no bfloat16, so `.numpy()` on a bf16 tensor raises
`Got unsupported ScalarType BFloat16`. Only two of the nine nearby conversions
need it — the rest are integer index and mask tensors, which autocast does not
touch.

`worker._to_python()` also coerces at the parquet write step, so one missed
conversion elsewhere cannot lose a finished GPU job.

## Taking an upstream update

Replace the baseline, not the shipped file, then let the patch series tell you
what no longer applies:

```bash
cp /path/to/new/binder_design.py vendor/esmfold2/binder_design.py
scripts/vendor.sh --check   # names the first patch that no longer applies
```

The full procedure, including how to record the new commit, is in
[docs/vendoring.md](vendoring.md).

Upstream's own comment says *"In an update coming soon, scaling critics will be
loaded on demand to avoid needing this large amount of RAM."* When that lands,
`ComputeConfig.memory_mb` and `DesignStage.mem` can both come down.

## The adapter

`design/engine.py` sits between the vendored file and the worker:

| esmfold2.py | adapter handles |
|---|---|
| `ESMFold2Design.load(use_scaling_critics)` | called for you |
| `design(target_name=…, binder_name=…, …)` | argument mapping |
| returns `(sequences, trajectory, critic_results)` | unpacked |
| one row per design × critic | regrouped to one dict per design |
| rows carry `complex` objects and `logits` tensors | structure text extracted (mmCIF if the engine can write it, else PDB), tensors dropped |
| module globals `STEPS`, `LEARNING_RATE`, `COMPILE` | set from `design.env` |

That last row is how configuration reaches code that was written with
module-level constants, without editing the file per run.

## Swapping in a different engine

Replace `design/engine.py` with anything exposing:

```python
class DesignEngine:
    def __init__(self, *, steps=150, learning_rate=0.1,
                 compile_model=False, use_scaling_critics=True): ...
    def load(self) -> "DesignEngine": ...
    def design(self, *, target_sequence: str, binder_prompt: str,
               is_antibody: bool, seed: int, batch_size: int,
               hotspots: list[str] | None) -> list[dict]:
        """One dict per designed binder:

            {"binder_sequence": "MKT...",
             "target_sequence": "...",
             "structure": "<mmCIF or PDB text>",   # optional
             "structure_format": "mmcif",           # or "pdb"
             "critics": [{"critic_name": ..., "iptm": ...,
                          "distogram_iptm_proxy": ...,
                          "cdr_distogram_iptm_proxy": ...}]}
        """
```

`binder_prompt` arrives as a concrete string with `#` at each designable
position, already sampled for this seed on the login node. You do not sample
lengths. `tests/test_engine_adapter.py` shows exactly what the worker does
with the result.

## Checking it

```bash
# no model loading; resolves the task from the ledger and prints it
python -m binderforge.design.worker --run-dir <run_dir> --task-id 0 --dry-run

# one real task, on a GPU node
binderforge run 1mkc --pilot --stop-after design
```
