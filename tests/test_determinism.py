"""`--deterministic` actually demands determinism.

The defect this closes: four files set `CUBLAS_WORKSPACE_CONFIG=:4096:8` and
nothing ever called `torch.use_deterministic_algorithms`. That variable only
changes what cuBLAS is *allowed* to do -- it is the precondition, not the
thing -- so runs were described as deterministic and were not.

torch is not installed in the core environment, so these drive a stand-in that
records what was asked of it. What that can prove is the plumbing: that the
flag reaches the contract, that the worker acts on it before the model loads,
and that the calls which make torch deterministic are made. Whether ESMFold2
then produces identical bytes is the plan's Tier 3 acceptance and needs a node
with a GPU; it has not been run.
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from binderforge.design import determinism

pytestmark = pytest.mark.unit


class FakeTorch:
    """Enough torch to see what determinism.enable asks for."""

    def __init__(self, cuda_available: bool = False):
        self.calls: list[tuple] = []
        self.__version__ = "2.8.0+fake"
        self.cuda = SimpleNamespace(
            is_available=lambda: cuda_available,
            manual_seed_all=lambda s: self.calls.append(("cuda_manual_seed_all", s)),
        )
        self.backends = SimpleNamespace(cudnn=SimpleNamespace(
            deterministic=False, benchmark=True))

    def manual_seed(self, seed):
        self.calls.append(("manual_seed", seed))

    def use_deterministic_algorithms(self, flag, **kw):
        self.calls.append(("use_deterministic_algorithms", flag, kw))


@pytest.fixture
def fake_torch(monkeypatch):
    t = FakeTorch()
    monkeypatch.setitem(sys.modules, "torch", t)
    return t


def test_it_demands_deterministic_kernels(fake_torch, monkeypatch):
    """The call that was missing. Without it the env var changes nothing."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    report = determinism.enable(7)
    assert ("use_deterministic_algorithms", True, {}) in fake_torch.calls
    assert ("manual_seed", 7) in fake_torch.calls
    assert report["torch"] is True and report["seed"] == 7


def test_it_is_strict_rather_than_warn_only(fake_torch, monkeypatch):
    """warn_only prints to a log nobody reads and carries on producing the
    nondeterministic answer -- the state this replaces."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    determinism.enable(1)
    call = next(c for c in fake_torch.calls if c[0] == "use_deterministic_algorithms")
    assert call[1] is True
    assert call[2].get("warn_only") in (None, False)


def test_cudnn_benchmark_is_turned_off(fake_torch, monkeypatch):
    """It picks a convolution algorithm by timing candidates, so its choice is
    not reproducible -- and it is on by default."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    determinism.enable(1)
    assert fake_torch.backends.cudnn.deterministic is True
    assert fake_torch.backends.cudnn.benchmark is False


def test_cuda_is_seeded_only_when_there_is_a_gpu(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with_gpu = FakeTorch(cuda_available=True)
    monkeypatch.setitem(sys.modules, "torch", with_gpu)
    assert determinism.enable(3)["cuda"] is True
    assert ("cuda_manual_seed_all", 3) in with_gpu.calls


def test_a_missing_cublas_setting_is_reported_not_fatal(fake_torch, monkeypatch):
    """It must be set before cuBLAS initialises, so the job script and the
    images export it; by the time Python runs it may be too late to help."""
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    report = determinism.enable(1)
    assert report["cublas_workspace_config"] == "unset"
    assert report["torch"] is True


def test_python_level_seeding_happens_without_torch(monkeypatch):
    """The core environment has no torch, and a dry run still seeds."""
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.delitem(sys.modules, "torch")

    import builtins
    real_import = builtins.__import__

    def no_torch(name, *a, **kw):
        if name == "torch":
            raise ImportError("no torch here")
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_torch)
    report = determinism.enable(5)
    assert report["python"] is True and report["torch"] is False


def test_seeding_makes_pythons_own_randomness_repeat():
    import random

    determinism.enable(11)
    first = [random.random() for _ in range(5)]
    determinism.enable(11)
    assert [random.random() for _ in range(5)] == first


# -------------------------------------------------------------- plumbing --

def test_it_is_off_by_default():
    from binderforge.settings import Settings

    assert Settings.load().design.deterministic is False


def test_the_flag_reaches_the_contract(tmp_path, monkeypatch):
    """The worker reads DESIGN_DETERMINISTIC; a flag that stopped at the CLI
    would change nothing on the compute node."""
    from binderforge import pipeline, runs
    from binderforge.settings import Settings
    from binderforge.targets.resolver import Target

    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "root"))
    cands = tmp_path / "c"
    cands.mkdir()
    (cands / "a.fasta").write_text(">a\nMKTAYIAKQR\n", encoding="utf-8")

    class _S:
        name = "x"
        def submit(self, spec): raise AssertionError("dry run")
        def states(self, i): return {}
        def task_states(self, j): return {}
        def cancel(self, j): pass
        def preflight(self): return []

    req = pipeline.RunRequest(
        target=Target(id="t", label="t", sequence="MAAAKKKLLLEEE" * 8, source="test"),
        candidates_dir=cands, dry_run=True)
    settings = Settings.load("generic-slurm").with_overrides(
        design={"deterministic": True})
    from pathlib import Path
    result = pipeline.submit(req, settings, _S(),
                             jobs_dir=Path(__file__).resolve().parents[1] / "jobs")
    rd = runs.RunDir(run_id=result.run_dir.name, path=result.run_dir)
    assert runs.read_env_file(rd.design_env)["DESIGN_DETERMINISTIC"] == "1"
    manifest = result.run_dir / "manifest.json"
    import json
    assert json.loads(manifest.read_text())["provenance"]["deterministic"]["requested"]


def test_the_job_script_fixes_the_hash_seed_only_when_asked():
    """PYTHONHASHSEED is read before the interpreter starts, so Python cannot
    set it for itself."""
    from pathlib import Path

    script = (Path(__file__).resolve().parents[1] / "jobs" / "03_design_array.sh"
              ).read_text(encoding="utf-8")
    assert 'if [[ "${DESIGN_DETERMINISTIC:-0}" == 1 ]]; then' in script
    assert "export PYTHONHASHSEED=0" in script


def test_the_worker_enables_it_before_the_model_loads():
    """Seeding after weights have initialised seeds nothing that mattered."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "src" / "binderforge" / "design"
           / "worker.py").read_text(encoding="utf-8")
    enable_at = src.index("determinism.enable")
    load_at = src.index("_load_engine(env)")
    assert enable_at < load_at


def test_what_it_does_not_promise_is_written_down():
    """Bit-identical output across machines is not on offer, and a reader of
    the manifest should not have to infer that."""
    note = determinism.describe(True)["note"]
    assert "not across machines" in note
