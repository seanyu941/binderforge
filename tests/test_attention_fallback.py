"""The xformers fallback must compute the same attention, not merely run.

Context: `esm` requires torch>=2.11 and xformers>=0.0.35, but xformers 0.0.35
(the newest release) ships one wheel built for torch 2.10+cu128. It imports,
warns, and then raises when attention is computed:

    NotImplementedError: No operator found for memory_efficient_attention_forward
      ... xFormers wasn't build with CUDA support

ESMC calls it unconditionally, so this is fatal. binderforge substitutes
torch's built-in SDPA. These tests check the substitution is *correct*, since
a silently-wrong attention is far worse than a crash.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit

torch = pytest.importorskip("torch")

from binderforge.design import attention  # noqa: E402


def reference_attention(query, key, value, attn_bias=None, p=0.0, scale=None):
    """Textbook attention in xformers' (B, M, H, K) layout, written out longhand."""
    import math

    q = query.transpose(1, 2).float()
    k = key.transpose(1, 2).float()
    v = value.transpose(1, 2).float()
    s = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    logits = (q @ k.transpose(-2, -1)) * s
    if attn_bias is not None:
        logits = logits + attn_bias.float()
    weights = torch.softmax(logits, dim=-1)
    return (weights @ v).transpose(1, 2)


@pytest.mark.parametrize("shape", [
    (1, 1, 1, 8),
    (2, 5, 3, 16),
    (24, 92, 40, 64),   # the exact shape from the Bouchet traceback
])
def test_matches_reference_attention(shape):
    torch.manual_seed(0)
    q, k, v = (torch.randn(*shape, dtype=torch.float32) for _ in range(3))
    got = attention.sdpa_memory_efficient_attention(q, k, v)
    want = reference_attention(q, k, v)
    assert got.shape == q.shape
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), \
        (got - want).abs().max().item()


def test_preserves_the_xformers_layout():
    """xformers is (B, M, H, K); torch SDPA is (B, H, M, K). Output must be
    back in xformers layout or the caller reshapes garbage."""
    q = torch.randn(3, 7, 5, 16)
    out = attention.sdpa_memory_efficient_attention(q, q, q)
    assert out.shape == (3, 7, 5, 16)


def test_distinct_q_k_v_are_not_confused():
    """A transpose bug can still pass when q is k is v."""
    torch.manual_seed(1)
    q = torch.randn(2, 6, 4, 8)
    k = torch.randn(2, 6, 4, 8)
    v = torch.randn(2, 6, 4, 8)
    got = attention.sdpa_memory_efficient_attention(q, k, v)
    want = reference_attention(q, k, v)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(got, attention.sdpa_memory_efficient_attention(k, q, v),
                              atol=1e-3)


def test_custom_scale_is_honoured():
    torch.manual_seed(2)
    q = torch.randn(1, 4, 2, 8)
    got = attention.sdpa_memory_efficient_attention(q, q, q, scale=0.05)
    want = reference_attention(q, q, q, scale=0.05)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(got, attention.sdpa_memory_efficient_attention(q, q, q),
                              atol=1e-3), "scale must actually change the result"


def test_tensor_attn_bias_is_applied():
    torch.manual_seed(3)
    q = torch.randn(1, 4, 2, 8)
    bias = torch.zeros(1, 2, 4, 4)
    bias[..., 2:] = float("-inf")  # mask out the last two keys
    got = attention.sdpa_memory_efficient_attention(q, q, q, attn_bias=bias)
    want = reference_attention(q, q, q, attn_bias=bias)
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    assert not torch.allclose(got, attention.sdpa_memory_efficient_attention(q, q, q),
                              atol=1e-3), "the bias must change the result"


def test_materializable_bias_object():
    class FakeCausalBias:
        def materialize(self, shape, dtype, device):
            m = torch.full(shape, float("-inf"), dtype=dtype, device=device)
            return torch.triu(m, diagonal=1)

    q = torch.randn(1, 5, 2, 8)
    got = attention.sdpa_memory_efficient_attention(q, q, q, attn_bias=FakeCausalBias())
    want = reference_attention(q, q, q,
                               attn_bias=FakeCausalBias().materialize(
                                   (1, 2, 5, 5), torch.float32, q.device))
    assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)


def test_unknown_bias_raises_rather_than_ignoring_it():
    """Silently dropping a bias would change the maths without saying so."""
    q = torch.randn(1, 4, 2, 8)
    with pytest.raises(NotImplementedError, match="attn_bias"):
        attention.sdpa_memory_efficient_attention(q, q, q, attn_bias="causal")


def test_bfloat16_round_trips():
    q = torch.randn(2, 6, 4, 16, dtype=torch.bfloat16)
    out = attention.sdpa_memory_efficient_attention(q, q, q)
    assert out.dtype == torch.bfloat16 and out.shape == q.shape


def test_gradients_flow():
    """The design loop optimises through attention; the shim must be autograd-safe."""
    q = torch.randn(1, 4, 2, 8, requires_grad=True)
    attention.sdpa_memory_efficient_attention(q, q, q).sum().backward()
    assert q.grad is not None and torch.isfinite(q.grad).all()


def test_extra_kwargs_are_tolerated():
    """xformers accepts op=, output_dtype= and friends; ignoring them must not crash."""
    q = torch.randn(1, 4, 2, 8)
    attention.sdpa_memory_efficient_attention(q, q, q, op=None, output_dtype=None)


def test_detection_is_false_without_cuda():
    """No GPU here, so nothing should be diagnosed as broken."""
    assert attention.xformers_cuda_broken() is False


def test_detection_is_false_when_xformers_is_absent(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("xformers"):
            raise ImportError("no xformers")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert attention.xformers_cuda_broken() is False


def test_ensure_is_a_noop_when_nothing_is_broken():
    lines: list[str] = []
    assert attention.ensure_attention_backend(log=lines.append) is False
    assert lines == [], "must stay silent when xformers is fine"


def test_install_patches_module_and_direct_bindings(monkeypatch):
    """Modules that did `from xformers.ops import memory_efficient_attention`
    hold their own reference and would miss a module-level patch."""
    import sys
    import types

    xops = types.ModuleType("xformers.ops")
    xops.memory_efficient_attention = lambda *a, **k: "original"
    xformers = types.ModuleType("xformers")
    xformers.ops = xops
    consumer = types.ModuleType("transformers.models.esmc.modeling_esmc")
    consumer.memory_efficient_attention = xops.memory_efficient_attention

    monkeypatch.setitem(sys.modules, "xformers", xformers)
    monkeypatch.setitem(sys.modules, "xformers.ops", xops)
    monkeypatch.setitem(sys.modules, "transformers.models.esmc.modeling_esmc", consumer)

    patched = attention.install_sdpa_fallback()
    assert "xformers.ops.memory_efficient_attention" in patched
    assert any("modeling_esmc" in p for p in patched)
    assert xops.memory_efficient_attention is attention.sdpa_memory_efficient_attention
    assert consumer.memory_efficient_attention is attention.sdpa_memory_efficient_attention


# ------------------------------------------------------- wiring and messaging


def test_engine_installs_the_fallback_before_loading_models():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "design" / "engine.py").read_text()
    assert "ensure_attention_backend" in src
    body = src[src.index("def load("):]
    assert body.index("ensure_attention_backend(log") < body.index("self._impl.load("), \
        "patching after model loading wastes the minutes it took to get there"


def test_setup_treats_xformers_as_a_note_not_a_blocker():
    """It is handled automatically, so it must not stop the build."""
    from pathlib import Path

    t = (Path(__file__).resolve().parent.parent / "env" / "design_bouchet.sh").read_text()
    # The *branch*, not the earlier import line that shares the same condition.
    seg = t[t.index('if "can\'t load" in warned'):]
    branch = seg[seg.index('if name == "xformers"'):]
    assert "notes.append" in branch[:600], "must be a note, not a blocker"
    assert "routes attention through torch SDPA" in branch
    assert "problems.append" in branch, "other packages stay blockers"


def test_docs_describe_the_failure_as_fatal():
    """A kernel-less xformers raises rather than running slowly, because ESMC
    calls memory_efficient_attention unconditionally."""
    from pathlib import Path

    docs = Path(__file__).resolve().parent.parent / "docs"
    text = "\n".join(p.read_text() for p in docs.rglob("*.md"))
    assert "slow path, not a broken one" not in text
    assert "rather than merely running slowly" in text or "raises mid-design" in text
