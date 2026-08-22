# Porting your ESMFold2 code in

## One command, then four edits

The file binderforge does not ship is **your `binder_design.py`** — the
1,500-line ESMFold2/ESMC optimisation loop with `ESMFold2Design`,
`design_binder`, the loss functions and the critics.

```bash
cp /path/to/binder_design.py src/binderforge/design/esmfold2.py
```

Then apply the four fixes below. **You do not restructure it.**
`design/engine.py` is an adapter, already written, that translates between
your class and what the worker wants:

| your code | adapter handles it |
|---|---|
| `ESMFold2Design.load(use_scaling_critics)` | called for you |
| `design(target_name=…, binder_name=…, …)` | argument mapping |
| returns `(sequences, trajectory, critic_results)` | regrouped |
| `critic_results` is one row per (design × critic) | nested per design |
| rows carry `complex` objects and `logits` tensors | converted to PDB text, tensors dropped |
| module constants `STEPS`, `LEARNING_RATE`, `COMPILE` | set from `design.env` |

`esmfold2.py` and `engine.py` are the only modules allowed to import torch —
`verify_layout.sh` fails the build if that leaks anywhere else.

## What you must delete from your copy

Two blocks, because binderforge owns these now:

**The `# ---- Modal ----` section** (roughly lines 1354–1504): `get_base_image`,
`app`, `ESMFold2DesignModal`, `main`, and the `__main__` block. Modal is
handled by `design/modal_proxy.py` and `jobs/03_design_modal.sbatch`.

**`TARGET_SEQUENCES`** — the hardcoded target table. Targets now come from
`targets/resolver.py`, which fetches from RCSB and records provenance.

You may keep `PromptFactory` and `BINDER_PROMPT_FACTORIES`; nothing calls them
any more, because prompts are sampled on the login node by
`design/scaffold.py` so the exact string lands in the ledger. Deleting them is
tidier.

## What the adapter passes you

`binder_prompt` arrives as a concrete string with `#` at each designable
position, already sampled for this seed. It is handed to your `design()` as
the `binder_sequence` argument, exactly as your notebook did. You do not
sample lengths yourself.

## The four fixes your code needs

These took a debugging session to find. Apply them when you copy the file in.

### 1. Import `torch._inductor.config` explicitly

```python
import torch._inductor.config as inductor_config
inductor_config.shape_padding = False
```

`torch._inductor` is not always pulled in by `import torch`, so the attribute
access fails depending on import order. Inductor's shape-padding pass
re-executes `op(input, mat1, mat2)` outside the autocast context to decide
whether padding a matmul is worthwhile — no autocast, no cast, dtype mismatch.

`jobs/03_design_array.sbatch` also exports `TORCHINDUCTOR_SHAPE_PADDING=0`, so
this holds even if the source edit does not land.

### 2. Compilation off

`DesignConfig.compile_model` defaults to `False` and `design.env` carries
`DESIGN_COMPILE=0`.

Turning off shape padding only moved the same dtype mismatch from compile-time
benchmarking into the generated kernel. The trace showed why:
`torch_dynamo_resume_in_forward_at_2664` means Dynamo graph-broke inside
`_fused_trimul_with_residual` and split the forward into resume frames, and
autocast state does not reliably propagate into resumed graphs.

Measured cost of leaving it off: peak VRAM 22 GiB at `batch_size=1` — not the
~51 GB the original comment predicted — and step time drifting from 1.67 s to
2.5 s past step 130. Both acceptable.

### 3. Autocast around the fold call — **the actual root cause**

In `fold_and_get_distogram`, the model is called bare. It keeps fp32 weights
and relies on autocast to downcast at each matmul; with no autocast context,
`addmm` gets a bf16 activation and an fp32 weight and raises.

```python
with seed_context(seed), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
    output = model(**inputs, ...)
```

Without this the run dies in `confidence_head` → `folding_trunk` →
`pair_transition` → `_addmm_residual`. The main trunk runs fine; only this
fallback path trips.

**Why that path is live at all:** `_load_hf_model` picks `BACKEND_FUSED` only
if `TRITON_KERNELS_AVAILABLE`, else `BACKEND_CUEQ` if `CUE_AVAILABLE`, else
`None`. `TRITON_KERNELS_AVAILABLE` refers to the separate `triton_kernels`
package — *not* the `triton==3.4.0` the environment pins — and
`cuequivariance` is not installed either. So you are on `kernel_backend=None`,
the pure-PyTorch fallback where `_addmm_residual` lives. Adding the missing
kernel package would be the cleaner long-term fix and would recover the step
time lost to fix 2.

Print the resolved backend in `load()` so this is visible:

```python
print(f"kernel_backend={kernel_backend}", flush=True)
```

### 4. `.float()` before `.cpu().numpy()`

NumPy has no bfloat16, so `.numpy()` on a bf16 tensor raises
`Got unsupported ScalarType BFloat16`.

```python
plddt_per_atom = plddt_per_atom[0].float().cpu().numpy() * PLDDT_B_FACTOR_SCALE
coords = output["sample_atom_coords"][0].float().cpu().numpy()
```

Nearby integer index/mask tensors are untouched by autocast — leave them
alone. `worker._to_python()` catches stragglers at the parquet write step so
one missed conversion cannot lose a finished GPU job, but fix the source
anyway.

## Checking it

```bash
# no model loading; resolves the task from the ledger and prints it
python -m binderforge.design.worker --run-dir <run_dir> --task-id 0 --dry-run

# one real task, on a GPU node
binderforge run 1mkc --pilot --stop-after design
```

If `esmfold2.py` is missing, the worker exits with instructions rather than a
bare `ModuleNotFoundError`.

## If you would rather not use the adapter

Write your own `design/engine.py` exposing:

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

That is the whole contract. `tests/test_engine_adapter.py` shows what the
worker does with the result.
