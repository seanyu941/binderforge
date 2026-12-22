"""Run records are checked when written, including what readers rely on.

A run directory is hand-offs between stages that never import each other, so
the invariants the readers assume are not visible from either side alone: the
Slurm array is sized from the design plan's n_tasks, and array task N folds
screen entry N. These tests pin those, and that a bad record fails at the
stage that wrote it rather than at the stage that reads it.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from binderforge import records
from binderforge.fold import scoring
from binderforge.ledger import Candidate, DesignPlan, DesignTask, ScreenLedger
from binderforge.targets.resolver import Target

pytestmark = pytest.mark.unit


def _plan(n=3, batch=2) -> DesignPlan:
    return DesignPlan(
        run_id="r", target_id="t", scaffold_canonical="minibinder:len=60",
        n_requested=n * batch,
        tasks=[DesignTask(task_id=i, seed=i, prompt="#" * 60,
                          scaffold_canonical="minibinder:len=60",
                          is_antibody=False, batch_size=batch) for i in range(n)])


def _ledger(n=3) -> ScreenLedger:
    return ScreenLedger(run_id="r", target_id="t", entries=[
        Candidate(candidate_id=f"c{i}", sequence="MKTAYIAKQR", source="design",
                  seed=i, task_id=0) for i in range(n)])


# ------------------------------------------------------------ happy paths --

def test_the_records_the_pipeline_writes_are_valid(tmp_path):
    _plan().write(tmp_path / "plan.json")
    _ledger().write(tmp_path / "cands.json")
    Target(id="x", label="x", sequence="MKTAYIAKQR", source="test").write(tmp_path / "t.json")
    for name in ("plan.json", "cands.json", "t.json"):
        assert json.loads((tmp_path / name).read_text())


def test_a_target_from_before_the_provenance_fields_still_validates():
    t = Target(id="x", label="x", sequence="MKTAYIAKQR", source="test")
    records.check(records.TargetRecord, t.to_dict())


# ------------------------------------------------- what the readers need --

def test_a_plan_with_a_gap_in_its_task_ids_is_refused(tmp_path):
    """The array is 0..n-1; a gap means some task id has no entry to find."""
    plan = _plan()
    plan.tasks[1] = DesignTask(task_id=7, seed=1, prompt="#" * 60,
                               scaffold_canonical="minibinder:len=60",
                               is_antibody=False, batch_size=2)
    with pytest.raises(ValidationError, match=r"0\.\.n-1"):
        plan.write(tmp_path / "plan.json")


def test_a_ledger_whose_index_is_not_its_position_is_refused():
    data = _ledger().to_dict()
    data["entries"][0]["array_index"] = 5
    with pytest.raises(ValidationError, match="array task N folds entry N"):
        records.check(records.ScreenLedgerRecord, data)


def test_a_ledger_with_a_repeated_candidate_id_is_refused():
    data = _ledger().to_dict()
    data["entries"][1]["candidate_id"] = data["entries"][0]["candidate_id"]
    with pytest.raises(ValidationError, match="unique"):
        records.check(records.ScreenLedgerRecord, data)


def test_a_target_whose_checksum_disagrees_with_its_sequence_is_refused():
    t = Target(id="x", label="x", sequence="MKTAYIAKQR", source="test")
    data = t.to_dict() | {"crc64": "0" * 16}
    with pytest.raises(ValidationError, match="crc64"):
        records.check(records.TargetRecord, data)


def test_a_misspelt_field_is_refused_rather_than_written():
    with pytest.raises(ValidationError):
        records.check(records.DesignPlanRecord, _plan().to_dict() | {"n_task": 3})


# ------------------------------------------------------------- contracts --

def test_every_contract_the_pipeline_writes_has_the_keys_it_declares(tmp_path, monkeypatch):
    """The contracts are written once at submit; a key missing from one makes
    a job script fall back to a default nobody chose."""
    from binderforge import pipeline
    from binderforge.settings import Settings

    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "root"))
    cands = tmp_path / "c"
    cands.mkdir()
    (cands / "a.fasta").write_text(">a\nMKTAYIAKQR\n", encoding="utf-8")
    req = pipeline.RunRequest(
        target=Target(id="t", label="t", sequence="MAAAKKKLLLEEE" * 8, source="test"),
        candidates_dir=cands, dry_run=True)

    class _S:
        name = "x"
        def submit(self, spec): raise AssertionError
        def states(self, i): return {}
        def task_states(self, j): return {}
        def cancel(self, j): pass
        def preflight(self): return []

    result = pipeline.submit(req, Settings.load("generic-slurm"), _S(),
                             jobs_dir=Path(__file__).resolve().parents[1] / "jobs")
    from binderforge import runs
    rd = runs.RunDir(run_id=result.run_dir.name, path=result.run_dir)
    for name, path in (("run.env", rd.run_env), ("design.env", rd.design_env),
                       ("screen.env", rd.screen_env)):
        records.check_contract(name, runs.read_env_file(path))


def test_a_contract_missing_a_key_is_refused():
    with pytest.raises(ValidationError):
        records.check_contract("run.env", {"BINDERFORGE_RUN_ID": "r"})


# ------------------------------------------------------------ scores.csv --

def _scores(**over) -> pd.DataFrame:
    base = {"candidate_id": ["a", "b"], "sequence": ["MK", "MR"], "source": ["byo", "byo"],
            "n_samples": [5, 5], "interface_iptm": [0.9, 0.5], "iptm": [0.8, 0.4]}
    base.update(over)
    return pd.DataFrame(base)


def test_a_good_scores_table_passes():
    scoring.check_scores(_scores(), sort_by="interface_iptm")


def test_an_empty_scores_table_is_valid():
    """Every candidate failing is a result, recorded in failures.csv."""
    scoring.check_scores(pd.DataFrame(), sort_by="interface_iptm")


@pytest.mark.parametrize("over,match", [
    ({"candidate_id": ["a", "a"]}, "more than one row"),
    ({"source": ["byo", "mystery"]}, "unknown source"),
    ({"interface_iptm": [1.4, 0.5]}, r"outside \[0, 1\]"),
    ({"interface_iptm": [0.5, 0.9]}, "not ranked"),
])
def test_a_table_a_reader_could_not_rely_on_is_refused(over, match):
    with pytest.raises(ValueError, match=match):
        scoring.check_scores(_scores(**over), sort_by="interface_iptm")


def test_a_missing_required_column_is_refused():
    df = _scores().drop(columns=["n_samples"])
    with pytest.raises(ValueError, match="n_samples"):
        scoring.check_scores(df, sort_by="interface_iptm")


def test_ordering_is_not_asserted_for_a_lower_is_better_key():
    """`rank` sorts every key descending, so sorting by a PAE puts the worst
    first. A pre-existing defect (Phase 9); this check must not bless it."""
    df = _scores(min_pae_interface=[3.4, 19.0])
    scoring.check_scores(df, sort_by="min_pae_interface")


def test_every_checked_in_schema_is_current():
    import json as _json

    for name in records.SCHEMAS:
        path = Path(__file__).resolve().parents[1] / "config" / "schemas" / name
        assert path.is_file(), f"{name} is missing; run `make schema`"
        on_disk = _json.loads(path.read_text(encoding="utf-8"))
        assert on_disk == _json.loads(_json.dumps(records.json_schema(name))), (
            f"{name} is stale; run `make schema` and commit it")
