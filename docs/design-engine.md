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

`jobs/03_design_array.sbatch` also exports `TORCHINDUCTOR_SHAPE_PADDING=0`, so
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

**Why that path is live at all:** `_load_hf_model` picks `BACKEND_FUSED` only
if `TRITON_KERNELS_AVAILABLE`, else `BACKEND_CUEQ` if `CUE_AVAILABLE`, else
`None`. `TRITON_KERNELS_AVAILABLE` refers to the separate `triton_kernels`
package — *not* the `triton==3.4.0` the environment pins — and
`cuequivariance` is not installed either. So you are on `kernel_backend=None`,
the pure-PyTorch fallback where `_addmm_residual` lives.

`engine.py` prints both flags at load time so this is visible rather than
silent.

**This has likely changed.** Recent `esm` revisions pull `cuequivariance-torch`
and `cuequivariance-ops-torch-cu13` in as hard dependencies, so a fresh
environment build now installs them — which should make `CUE_AVAILABLE` True
and route the model through the fused kernels instead of the pure-PyTorch
fallback where `_addmm_residual` lives.

If so, two things follow, and both are worth checking rather than assuming:

* Patch 3 becomes belt-and-braces rather than load-bearing. Keep it: it is
  correct either way, costs nothing, and the fallback is still reachable if a
  future environment lacks the kernels.
* **`compile_model=True` is worth retesting.** Patch 2 disabled compilation to
  work around a bug on a path you may no longer be taking, at a cost of
  1.67 → 2.5 s per step. Try one task with
  `BINDERFORGE_DESIGN_COMPILE_MODEL=1` and compare.

Check the first lines of any design log:

```
[engine] torch=2.11.0+cu130
[engine] TRITON_KERNELS_AVAILABLE=False
[engine] CUE_AVAILABLE=True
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
| rows carry `complex` objects and `logits` tensors | PDB text extracted, tensors dropped |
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
             "pdb": "<PDB text>",        # optional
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
