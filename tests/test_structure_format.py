"""What format the design stage writes its predicted complexes in.

AlphaFold 3 writes its models as mmCIF. A design stage emitting PDB leaves one
run carrying two formats for the same kind of object, and the reader
converting one of them. PDB is also not a format a prediction should be pinned
to: its ATOM records are fixed-column, which caps a file at 99,999 atoms and
chain ids at a single character, and the wwPDB has treated it as legacy since
2014.

So mmCIF is preferred. But *whether* the installed engine can produce it is a
property of the pinned ``esm`` version, not something this repository decides,
so it is probed at run time and the format that was actually produced is
recorded -- in the archive member's own extension, where a reader cannot miss
it. These are the tests that the probe, the naming and the fallback agree.
"""

from __future__ import annotations

import tarfile

import pytest

from binderforge import runs
from binderforge.design.worker import write_task_output

pytestmark = pytest.mark.unit


def _task(batch_size: int = 1):
    from binderforge.ledger import DesignTask

    return DesignTask(task_id=0, seed=0, prompt="###",
                      scaffold_canonical="minibinder:len=3",
                      is_antibody=False, batch_size=batch_size)


def _members(rd) -> list[str]:
    with tarfile.open(rd.task_structures(0)) as tar:
        return sorted(tar.getnames())


def _design(**kw) -> dict:
    return {"binder_sequence": "MKV",
            "critics": [{"critic_name": "c", "iptm": 0.5}], **kw}


def test_mmcif_is_archived_as_cif(tmp_path):
    """``.cif``, as AlphaFold 3 names its own models -- a run should not spell
    one format two ways."""
    rd = runs.allocate(tmp_path, "x")
    write_task_output(rd, rd.run_id, _task(),
                      [_design(structure="data_x\n", structure_format="mmcif")])
    assert [n.rsplit(".", 1)[1] for n in _members(rd)] == ["cif"]


def test_pdb_is_archived_as_pdb(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    write_task_output(rd, rd.run_id, _task(),
                      [_design(structure="ATOM\n", structure_format="pdb")])
    assert [n.rsplit(".", 1)[1] for n in _members(rd)] == ["pdb"]


def test_an_unstated_format_is_taken_as_pdb(tmp_path):
    """The conservative reading: PDB is what this field held before mmCIF."""
    rd = runs.allocate(tmp_path, "x")
    write_task_output(rd, rd.run_id, _task(), [_design(structure="ATOM\n")])
    assert [n.rsplit(".", 1)[1] for n in _members(rd)] == ["pdb"]


def test_the_pre_mmcif_key_is_still_read(tmp_path):
    """docs/porting.md published ``pdb`` as the key a third-party engine has
    to present. A plugin written against it must not silently stop producing
    structures -- it would look like an engine that predicts nothing."""
    rd = runs.allocate(tmp_path, "x")
    _, n_structs = write_task_output(
        rd, rd.run_id, _task(), [_design(pdb="ATOM\n")])
    assert n_structs == 1
    assert [n.rsplit(".", 1)[1] for n in _members(rd)] == ["pdb"]


def test_the_new_key_wins_over_the_old_one(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    write_task_output(rd, rd.run_id, _task(),
                      [_design(structure="data_x\n", structure_format="mmcif",
                               pdb="ATOM\n")])
    names = _members(rd)
    assert [n.rsplit(".", 1)[1] for n in names] == ["cif"]
    with tarfile.open(rd.task_structures(0)) as tar:
        assert tar.extractfile(names[0]).read() == b"data_x\n"


def test_a_design_with_no_structure_archives_nothing(tmp_path):
    """Scaling critics return no complex; a design scored only by those has
    no structure, which is not a failure."""
    rd = runs.allocate(tmp_path, "x")
    _, n_structs = write_task_output(rd, rd.run_id, _task(), [_design()])
    assert n_structs == 0
    assert not rd.task_structures(0).exists()


def test_the_archive_member_is_named_for_the_candidate(tmp_path):
    """The join key, so a structure can be traced to its row in scores.csv."""
    from binderforge import ids

    rd = runs.allocate(tmp_path, "x")
    write_task_output(rd, rd.run_id, _task(batch_size=2),
                      [_design(structure="data_a\n", structure_format="mmcif"),
                       _design(structure="data_b\n", structure_format="mmcif")])
    expected = sorted(f"{ids.new_candidate_id(rd.run_id, 0, i)}.cif"
                      for i in range(2))
    assert _members(rd) == expected


def test_the_stub_engine_produces_mmcif():
    """The stub stands in for the real engine in the golden run. If it emitted
    PDB, every integration test would exercise only the fallback leg."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).parent / "stubs" / "design" / "stub_engine.py"
    spec = importlib.util.spec_from_file_location("bf_stub_engine_probe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out = mod.DesignEngine().load().design(
        target_sequence="MKTVRQERLK" * 3, binder_prompt="#" * 12,
        is_antibody=False, seed=0, batch_size=1, hotspots=None)
    assert out[0]["structure_format"] == "mmcif"
    assert out[0]["structure"].startswith("data_")
    assert "_atom_site.group_PDB" in out[0]["structure"], \
        "an mmCIF with no atom_site loop is not a structure"
