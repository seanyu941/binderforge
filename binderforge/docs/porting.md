# Porting your ESMFold2 code in

`src/binderforge/design/engine.py` is the one file binderforge does not ship.
It is your optimisation loop, and it is the **only module allowed to import
torch** — `verify_layout.sh` fails the build if that leaks anywhere else.

## The interface

`design/worker.py` expects exactly this:

```python
class DesignEngine:
    def __init__(self, *, steps: int = 150, learning_rate: float = 0.1,
                 compile_model: bool = False, use_scaling_critics: bool = True): ...

    def load(self) -> "DesignEngine":
        """Load models. Slow (minutes). Returns self."""

    def design(self, *, target_sequence: str, binder_prompt: str,
               is_antibody: bool, seed: int, batch_size: int,
               hotspots: list[str] | None) -> list[dict]:
        """Return one dict per designed binder:

            {
              "binder_sequence": "MKT...",
              "target_sequence": "...",
              "pdb": "<PDB text>",          # optional
              "critics": [                   # one entry per critic
                 {"critic_name": "...", "iptm": 0.83,
                  "distogram_iptm_proxy": 0.71,
                  "cdr_distogram_iptm_proxy": 0.68},
              ],
            }
        """
```

`binder_prompt` is a concrete string with `#` at each designable position,
already sampled on the login node so the exact prompt is in the ledger. You do
not sample lengths yourself.

The worker owns everything around this: reading contracts, picking the task,
aggregating output into one parquet and one tarball per array task. You only
have to design.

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
# no model loading; resolves the task and prints it
python -m binderforge.design.worker --run-dir <run_dir> --task-id 0 --dry-run

# one real task
binderforge run 1mkc --pilot --stop-after design
```
