"""Make a design task repeat itself, when asked.

Four files set ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` -- the job script, two
container recipes and the vendored engine -- and nothing ever called
``torch.use_deterministic_algorithms``. That environment variable on its own
changes nothing except what cuBLAS is *allowed* to do: it is the precondition
for determinism, not determinism. So runs were described as deterministic and
were not, which is worse than not claiming it.

``--deterministic`` turns it on, per run, and off by default because it costs
speed: deterministic kernels are slower, and ``cudnn.benchmark`` -- which picks
the fastest convolution algorithm by trying them -- has to be turned off, since
its choice depends on timing and timing is not reproducible.

**Strict on purpose.** ``use_deterministic_algorithms(True)`` raises when an
operation has no deterministic implementation. The alternative, ``warn_only``,
prints to a log nobody reads and carries on producing the nondeterministic
answer -- which is exactly the state this replaces. If a run fails here, the
error names the operation, and that is the honest answer to "is this
deterministic?".

**What this does not promise.** Bit-identical output across *different*
machines, drivers or GPU models. ESMFold2 and AlphaFold 3 are not reproducible
across those, and no flag here changes it. The claim is the plan's Tier 3: the
same task, twice, on one machine.
"""
from __future__ import annotations

import os
import random
from typing import Any

#: cuBLAS needs this set before it initialises, so the job script and the
#: images export it rather than this module setting it -- by the time Python
#: runs, CUDA may already have been initialised by an import.
CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def enable(seed: int) -> dict[str, Any]:
    """Seed everything and demand deterministic kernels. Returns what it did.

    Safe to call when torch is absent: the Python-level seeding still happens
    and the report says torch was not available, which is the state in the
    core environment and in a dry run.
    """
    report: dict[str, Any] = {"seed": seed, "python": True, "torch": False}

    random.seed(seed)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != CUBLAS_WORKSPACE_CONFIG:
        # Not fatal: it only matters for CUDA matmuls, and torch raises a
        # clear error of its own if it is needed and missing.
        report["cublas_workspace_config"] = os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG") or "unset"

    try:
        import numpy as np
    except ImportError:
        report["numpy"] = False
    else:
        np.random.seed(seed)
        report["numpy"] = True

    try:
        import torch
    except ImportError:
        return report

    torch.manual_seed(seed)
    if getattr(torch, "cuda", None) is not None and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        report["cuda"] = True
    # Raises on an operation with no deterministic implementation; see above.
    torch.use_deterministic_algorithms(True)
    backends = getattr(torch, "backends", None)
    cudnn = getattr(backends, "cudnn", None) if backends is not None else None
    if cudnn is not None:
        cudnn.deterministic = True
        # Picks a convolution algorithm by timing them, so its choice is not
        # reproducible -- and it is on by default.
        cudnn.benchmark = False
        report["cudnn"] = True
    report["torch"] = True
    report["torch_version"] = getattr(torch, "__version__", "unknown")
    return report


def describe(enabled: bool) -> dict[str, Any]:
    """What a run's manifest records about determinism, without enabling it."""
    return {
        "requested": enabled,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG") or None,
        "note": ("the same task twice on one machine; not across machines, "
                 "drivers or GPU models"),
    }
