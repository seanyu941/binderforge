"""The adapter is tested against a fake ESMFold2Design that mimics the real
return shape: (design x critic) rows carrying complex objects and tensors."""
from __future__ import annotations

import json
import sys
import types

import pytest

from binderforge.design.engine import DesignEngine, DesignEngineNotInstalled, regroup

pytestmark = pytest.mark.unit


class FakeComplex:
    """An esm ProteinComplex as of the pinned version: mmCIF and PDB both."""
    def __init__(self, tag):
        self.tag = tag

    def to_mmcif_string(self):
        return f"data_{self.tag}\n_atom_site.id {self.tag}\n"

    def to_pdb_string(self):
        return f"ATOM  {self.tag}\nEND\n"


class FakeTensor:
    """Stands in for a bf16 logits tensor -- must never reach the output."""
    def detach(self):
        return self

    def cpu(self):
        return self


def make_critic_rows(batch_size=2, scaling=True):
    rows = []
    critics = ["ESMFold2-Experimental-Cutoff2025"]
    if scaling:
        critics.append("ESMFold2-Experimental-Fast-base300M-step250k")
    for name in critics:
        is_scaling = "Fast-base" in name
        for i in range(batch_size):
            rows.append({
                "is_antibody": False,
                "critic_name": name,
                "is_scaling_critic": is_scaling,
                "batch_idx": i,
                "designed_sequence": f"TARGET|BINDER{i}",
                "complex": None if is_scaling else FakeComplex(i),
                "final_loss": 1.5 - 0.1 * i,
                "iptm": None if is_scaling else 0.8 - 0.1 * i,
                "logits": FakeTensor(),
                "distogram_iptm_proxy": 0.7 - 0.1 * i,
                "cdr_distogram_iptm_proxy": 0.6 - 0.1 * i,
            })
    return rows


# ------------------------------------------------------------------- regroup

def test_regroup_produces_one_entry_per_design():
    seqs = ["TARGET|BINDER0", "TARGET|BINDER1"]
    out = regroup(seqs, make_critic_rows(2), "TARGET")
    assert len(out) == 2
    assert out[0]["binder_sequence"] == "BINDER0"
    assert out[1]["binder_sequence"] == "BINDER1"
    assert out[0]["target_sequence"] == "TARGET"


def test_regroup_nests_every_critic():
    out = regroup(["T|B0", "T|B1"], make_critic_rows(2), "T")
    for design in out:
        assert len(design["critics"]) == 2
        names = {c["critic_name"] for c in design["critics"]}
        assert len(names) == 2


def test_regroup_drops_tensors_and_complex_objects():
    """logits and complex would be tens of MB per design if they escaped."""
    out = regroup(["T|B0", "T|B1"], make_critic_rows(2), "T")
    for design in out:
        for critic in design["critics"]:
            assert "logits" not in critic
            assert "complex" not in critic
            assert "batch_idx" not in critic
            assert all(not isinstance(v, FakeTensor) for v in critic.values())


def test_regroup_converts_structures_to_text():
    out = regroup(["T|B0", "T|B1"], make_critic_rows(2), "T")
    assert out[0]["structure"].startswith("data_")
    assert "0" in out[0]["structure"] and "1" in out[1]["structure"]


def test_regroup_prefers_mmcif():
    """AF3 writes mmCIF for the same complex downstream. A design stage that
    emits PDB leaves one run carrying two formats."""
    out = regroup(["T|B0"], make_critic_rows(1), "T")
    assert out[0]["structure_format"] == "mmcif"


def test_regroup_falls_back_to_pdb_and_says_so():
    """Whether the installed esm has an mmCIF writer is a property of the
    pinned version, so the format is probed and reported, never assumed."""
    class PdbOnly(FakeComplex):
        to_mmcif_string = None       # not callable: the probe must skip it

    rows = make_critic_rows(1)
    for r in rows:
        if r.get("complex") is not None:
            r["complex"] = PdbOnly("0")
    out = regroup(["T|B0"], rows, "T")
    assert out[0]["structure_format"] == "pdb"
    assert out[0]["structure"].startswith("ATOM")


def test_regroup_skips_a_serialiser_that_raises():
    class Broken(FakeComplex):
        def to_mmcif_string(self):
            raise RuntimeError("no entity records for a designed chain")

    rows = make_critic_rows(1)
    for r in rows:
        if r.get("complex") is not None:
            r["complex"] = Broken("0")
    out = regroup(["T|B0"], rows, "T")
    assert out[0]["structure_format"] == "pdb", \
        "a failed mmCIF write must cost the format, not the structure"


def test_regroup_handles_no_structure():
    """Scaling critics return complex=None; a design with only those has none."""
    rows = [r for r in make_critic_rows(2) if r["is_scaling_critic"]]
    out = regroup(["T|B0", "T|B1"], rows, "T")
    assert all(d["structure"] is None for d in out)
    assert all(d["structure_format"] is None for d in out)
    assert all(len(d["critics"]) == 1 for d in out)


def test_regroup_keeps_the_scores_triage_needs():
    out = regroup(["T|B0"], make_critic_rows(1), "T")
    keys = set().union(*(c.keys() for c in out[0]["critics"]))
    for needed in ("critic_name", "iptm", "distogram_iptm_proxy",
                   "cdr_distogram_iptm_proxy", "is_antibody"):
        assert needed in keys, needed


def test_regroup_ignores_out_of_range_batch_index():
    rows = make_critic_rows(1)  # 1 design x 2 critics
    n_before = len(rows)
    rows.append({**rows[0], "batch_idx": 99})
    out = regroup(["T|B0"], rows, "T")
    assert len(out) == 1
    assert len(out[0]["critics"]) == n_before, "the stray row must be dropped, not crash"


def test_regroup_with_no_critics_at_all():
    out = regroup(["T|B0"], [], "T")
    assert len(out) == 1 and out[0]["critics"] == []


# -------------------------------------------------------------------- engine

def test_missing_esmfold2_module_explains_what_to_do(monkeypatch):
    monkeypatch.setitem(sys.modules, "binderforge.design.esmfold2", None)
    with pytest.raises(DesignEngineNotInstalled) as exc:
        DesignEngine().load()
    msg = str(exc.value)
    # The engine ships with binderforge, so a missing file is a damaged
    # checkout: name it, say exactly how to restore it, and point at the
    # contract for the one case where the file is deliberately replaced.
    assert "design/esmfold2.py" in msg
    assert "git checkout -- src/binderforge/design/esmfold2.py" in msg
    assert "docs/porting.md" in msg


@pytest.fixture
def fake_module(monkeypatch):
    mod = types.ModuleType("binderforge.design.esmfold2")
    mod.STEPS = 999
    mod.LEARNING_RATE = 9.9
    mod.COMPILE = True
    mod.TRITON_KERNELS_AVAILABLE = False
    mod.CUE_AVAILABLE = False
    calls = {}

    class FakeImpl:
        def load(self, use_scaling_critics):
            calls["load"] = use_scaling_critics

        def design(self, **kw):
            calls["design"] = kw
            n = kw["batch_size"]
            seqs = [f"TARGET|BINDER{i}" for i in range(n)]
            return seqs, {"trajectory": "ignored"}, make_critic_rows(n)

    mod.ESMFold2Design = FakeImpl
    monkeypatch.setitem(sys.modules, "binderforge.design.esmfold2", mod)
    return mod, calls


def test_engine_pushes_settings_into_the_module(fake_module):
    mod, _ = fake_module
    DesignEngine(steps=150, learning_rate=0.1, compile_model=False).load()
    assert mod.STEPS == 150
    assert mod.LEARNING_RATE == 0.1
    assert mod.COMPILE is False, "compilation must be forced off, see docs/porting.md"


def test_engine_passes_scaling_critic_flag(fake_module):
    _, calls = fake_module
    DesignEngine(use_scaling_critics=False).load()
    assert calls["load"] is False


def test_engine_design_maps_arguments(fake_module):
    _, calls = fake_module
    eng = DesignEngine().load()
    out = eng.design(target_sequence="TARGET", binder_prompt="###",
                     is_antibody=True, seed=7, batch_size=3, hotspots=["A56"])
    kw = calls["design"]
    assert kw["target_sequence"] == "TARGET"
    assert kw["binder_sequence"] == "###", "the prompt is the binder_sequence argument"
    assert kw["is_antibody"] is True
    assert kw["seed"] == 7 and kw["batch_size"] == 3
    assert kw["target_hotspot_ids"] == ["A56"]
    assert len(out) == 3


def test_engine_output_matches_what_the_worker_writes(fake_module):
    """The worker reads binder_sequence, pdb and critics; nothing else."""
    from binderforge import ids, runs
    from binderforge.design.worker import write_task_output
    from binderforge.ledger import DesignTask

    eng = DesignEngine().load()
    results = eng.design(target_sequence="TARGET", binder_prompt="###",
                         is_antibody=False, seed=0, batch_size=2, hotspots=None)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        rd = runs.allocate(Path(tmp), "x")
        task = DesignTask(task_id=0, seed=0, prompt="###",
                          scaffold_canonical="minibinder:len=3",
                          is_antibody=False, batch_size=2)
        n_rows, n_structs = write_task_output(rd, rd.run_id, task, results)
        assert n_rows == 4, "2 designs x 2 critics"
        assert n_structs == 2

        import pandas as pd
        df = pd.read_parquet(rd.task_parquet(0))
        assert set(df.candidate_id) == {
            ids.new_candidate_id(rd.run_id, 0, i) for i in range(2)
        }
        for col in ("candidate_id", "binder_sequence", "critic_name", "iptm"):
            assert col in df.columns
        assert "logits" not in df.columns and "complex" not in df.columns


def test_design_before_load_is_an_error():
    with pytest.raises(RuntimeError, match="call load"):
        DesignEngine().design(target_sequence="T", binder_prompt="#",
                              is_antibody=False, seed=0, batch_size=1)


# ------------------------------------------------------- vendored file checks
# These assert properties of design/esmfold2.py without importing it (it needs
# torch and a GPU). Text-level checks, but they cover the things that silently
# break: a lost attribution, a lost patch, a preset-name collision.

VENDORED = __import__("pathlib").Path(__file__).resolve().parent.parent / \
    "src" / "binderforge" / "design" / "esmfold2.py"


def vendored_code() -> str:
    """The file below its module docstring.

    The docstring legitimately names everything that was removed, so a naive
    substring search over the whole file would flag its own changelog.
    """
    text = VENDORED.read_text()
    return text[text.index("import logging"):]


def test_vendored_file_keeps_upstream_attribution():
    """MIT requires the copyright notice to survive redistribution."""
    text = VENDORED.read_text()
    assert "Chan Zuckerberg Biohub" in text
    assert "MIT License" in text
    assert "biorxiv.org" in text


def test_every_marked_patch_in_the_manifest_is_present():
    """The manifest enumerates the patch set; this file must not re-count it."""
    manifest = json.loads((VENDORED.parents[3] / "vendor" / "patches" / "manifest.json")
                          .read_text(encoding="utf-8"))
    markers = [p["marker"] for p in manifest["patches"] if p["marker"]]
    assert markers, "the manifest lists no marked patches"
    text = VENDORED.read_text()
    for n in markers:
        assert f"BINDERFORGE PATCH {n}" in text, f"patch {n} missing"


def test_patch_3_wraps_the_fold_call_in_autocast():
    """The one without which the run dies in confidence_head."""
    code = vendored_code()
    assert 'torch.autocast(device_type="cuda", dtype=torch.bfloat16)' in code
    assert "with seed_context(seed):\n        output = model(" not in code, \
        "the bare call is still there"


def test_compilation_defaults_off():
    code = vendored_code()
    assert "\nCOMPILE = False\n" in code
    assert "\nCOMPILE = True\n" not in code


def test_bf16_conversions_are_floated():
    code = vendored_code()
    assert code.count(".float().cpu().numpy()") == 2
    assert "plddt_per_atom[0].cpu().numpy()" not in code


def test_modal_section_removed():
    code = vendored_code()
    for gone in ("ESMFold2DesignModal", "modal.App(", "@app.local_entrypoint",
                 "get_base_image", "import modal"):
        assert gone not in code, f"{gone} should have been removed"


def test_adapter_names_cannot_collide_with_preset_tables():
    """design_binder() RAISES if a preset name is passed with an explicit
    sequence, so the adapter's placeholder names must not be preset keys."""
    code = vendored_code()
    # crude but dependency-free: the keys are quoted at the head of a line
    import re
    targets = set(re.findall(r'^\s{4}"([a-z0-9-]+)":',
                             code[code.index("TARGET_SEQUENCES = {"):
                                  code.index("# fmt: on")], re.M))
    assert targets, "could not find the preset target keys"
    assert "target" not in targets
    assert "binder" not in targets


def test_preset_tables_are_retained_because_design_binder_reads_them():
    code = vendored_code()
    assert "TARGET_SEQUENCES = {" in code
    assert "if target_name in TARGET_SEQUENCES:" in code
