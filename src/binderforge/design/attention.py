"""Work around an xformers build that cannot run on the installed torch.

The problem, concretely:

* ``esm`` 3.4 required ``torch>=2.11`` and ``xformers>=0.0.35,<0.1.0``.
* xformers 0.0.35 is the newest release on PyPI, and it ships one Linux wheel
  built for **PyTorch 2.10.0+cu128 / Python 3.10**.

Those constraints cannot both be satisfied by published wheels. The wheel
installs and imports, warns on stderr, and then raises the moment attention is
actually computed::

    NotImplementedError: No operator found for `memory_efficient_attention_forward`
      `fa3F@0.0.0` is not supported because: xFormers wasn't build with CUDA support

**esm 3.5.1 dropped the xformers dependency**, so a freshly built environment
has no xformers at all and this shim does nothing: it returns early on the
import. It is kept because an environment built against esm 3.4 or earlier
still has the broken wheel, and because nothing stops a transitive dependency
from reintroducing it.
      `cutlassF-pt` is not supported because: xFormers wasn't build with CUDA support

ESMC calls ``xops.memory_efficient_attention`` unconditionally, so this is
fatal rather than slow -- unlike the LayerNorm and RoPE paths, which already
fall back to pure PyTorch and merely print a notice.

The fix here replaces ``memory_efficient_attention`` with
``torch.nn.functional.scaled_dot_product_attention``, which is built into
torch, needs no extension, and on an H200 dispatches to a fused kernel anyway.
Applied **only** when xformers is present and its CUDA ops are provably
unavailable, so a correctly built xformers is never touched.

The alternatives, and why not:

* Upgrade xformers -- no newer release exists.
* Downgrade torch to 2.10 -- ``esm`` refuses it.
* Build xformers from source against torch 2.11 -- hours of nvcc, and it
  would silently rot the next time either side moves.
* Uninstall xformers -- plausible (ESMC guards it with ``# type:
  ignore[union-attr]``, implying an Optional), but it fights ``esm``'s
  dependency pin and every reinstall undoes it.
"""

from __future__ import annotations

XFORMERS_SHAPE = "(batch, seqlen, heads, head_dim)"
TORCH_SHAPE = "(batch, heads, seqlen, head_dim)"


def sdpa_memory_efficient_attention(query, key, value, attn_bias=None, p=0.0,
                                    scale=None, **_ignored):
    """Drop-in for ``xformers.ops.memory_efficient_attention`` using torch SDPA.

    xformers takes ``(B, M, H, K)``; torch SDPA takes ``(B, H, M, K)``. The
    transposes are the whole adapter.
    """
    import torch
    import torch.nn.functional as F

    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)

    mask = None
    if attn_bias is not None:
        if isinstance(attn_bias, torch.Tensor):
            mask = attn_bias
        elif hasattr(attn_bias, "materialize"):
            # xformers bias objects (causal, block-diagonal) can render
            # themselves into a dense tensor.
            mask = attn_bias.materialize(
                shape=(q.shape[0], q.shape[1], q.shape[2], k.shape[2]),
                dtype=q.dtype, device=q.device,
            )
        else:
            raise NotImplementedError(
                f"binderforge's SDPA fallback cannot express an attn_bias of "
                f"type {type(attn_bias).__name__}. Install an xformers built "
                "for this torch, or report this -- silently ignoring a bias "
                "would change the result."
            )

    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, dropout_p=p or 0.0, scale=scale
    )
    return out.transpose(1, 2)


def xformers_cuda_broken() -> bool:
    """True when xformers imports but its CUDA operators are unusable.

    Decided by running a tiny attention, not by parsing version strings: the
    question is whether the kernels dispatch, and only an attempt answers it.
    """
    try:
        import torch
        import xformers.ops as xops
    except ImportError:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        q = torch.zeros(1, 2, 1, 8, device="cuda", dtype=torch.bfloat16)
        xops.memory_efficient_attention(q, q, q)
        return False
    except NotImplementedError:
        return True
    except Exception:
        # Anything else (OOM, driver hiccup) is not our diagnosis to make.
        return False


def install_sdpa_fallback() -> list[str]:
    """Point every xformers consumer at the SDPA shim. Returns what was patched."""
    patched: list[str] = []
    try:
        import xformers.ops as xops
    except ImportError:
        return patched

    xops.memory_efficient_attention = sdpa_memory_efficient_attention
    patched.append("xformers.ops.memory_efficient_attention")

    # Modules that bound the symbol directly keep their own reference, so the
    # module-level patch above would not reach them.
    import sys

    for name, mod in list(sys.modules.items()):
        if not name.startswith(("transformers.models.esm", "esm.")):
            continue
        if getattr(mod, "memory_efficient_attention", None) is not None:
            mod.memory_efficient_attention = sdpa_memory_efficient_attention
            patched.append(f"{name}.memory_efficient_attention")
    return patched


def ensure_attention_backend(log=print) -> bool:
    """Patch if needed. Returns True when a fallback was installed."""
    if not xformers_cuda_broken():
        return False
    log("[engine] xformers has no usable CUDA operators on this torch; "
        "routing attention through torch SDPA instead.")
    for target in install_sdpa_fallback():
        log(f"[engine]   patched {target}")
    log("[engine] this is a correctness-preserving fallback, not a workaround "
        "for a wrong result. See design/attention.py for why no xformers "
        "build fits.")
    return True
