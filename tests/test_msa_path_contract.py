"""Where stage 1's alignment is, decided once at submit.

AF3 derives its output directory and file prefix from the `name` in its input
JSON, and stage 1 sets that to the run id precisely so the path can be stated
rather than searched for. It was being stated twice: once in shell
(`jobs/02_apo_predict.sh`) and once in Python (`screening.load_target_msa`).
Two spellings of one convention are two things to keep in step, and an AF3
that named its output differently would have broken them at different places
with different messages.

So the path goes in `run.env` as `MSA_DATA_JSON`, written at submit with every
other contract value, and both stages read it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from binderforge import records, runs
from binderforge.fold import screening

pytestmark = pytest.mark.unit

JOBS = Path(__file__).resolve().parent.parent / "jobs"


def _msa(rd: runs.RunDir, at: Path) -> Path:
    doc = {"sequences": [{"protein": {"id": "A", "sequence": "MKV",
                                      "unpairedMsa": ">q\nMKV\n"}}]}
    at.parent.mkdir(parents=True, exist_ok=True)
    at.write_text(json.dumps(doc))
    return at


# ----------------------------------------------------------- the contract

def test_the_contract_carries_the_path():
    """A key that is missing makes a job script fall back to a default
    nobody chose -- records.py says so, and this is such a path."""
    assert "MSA_DATA_JSON" in records.RunEnv.__annotations__


def test_the_run_directory_is_the_one_place_that_knows_af3s_naming(tmp_path):
    rd = runs.allocate(tmp_path, "1mkc")
    assert rd.msa_data_json == rd.path / "msa" / rd.run_id / f"{rd.run_id}_data.json"


def test_stage_two_reads_the_contract_and_rebuilds_nothing():
    body = (JOBS / "02_apo_predict.sh").read_text()
    assert "${MSA_DATA_JSON}" in body
    assert "_data.json" not in body, "stage 2 is spelling the convention out again"


# ------------------------------------------------------------- reading it

def test_the_recorded_path_is_used(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    at = _msa(rd, rd.path / "msa" / "somewhere-else" / "out_data.json")

    doc = screening.load_target_msa(rd.path / "msa", rd.run_id, recorded=at)

    assert doc["sequences"][0]["protein"]["sequence"] == "MKV"


def test_the_convention_still_works_with_nothing_recorded(tmp_path):
    """An older run's contract has no such key, and must keep working."""
    rd = runs.allocate(tmp_path, "x")
    _msa(rd, rd.msa_data_json)

    doc = screening.load_target_msa(rd.path / "msa", rd.run_id)

    assert doc["sequences"][0]["protein"]["sequence"] == "MKV"


def test_a_recorded_path_that_is_not_there_falls_back(tmp_path):
    """AF3 writes the file; the contract only says where it should land.

    A version that cased the directory differently would otherwise take down
    every task in the array with a message naming a path that looks right.
    """
    rd = runs.allocate(tmp_path, "x")
    _msa(rd, rd.path / "msa" / "RUN-X" / "RUN-X_data.json")

    doc = screening.load_target_msa(rd.path / "msa", rd.run_id,
                                    recorded=rd.msa_data_json)

    assert doc["sequences"][0]["protein"]["sequence"] == "MKV"


def test_nothing_anywhere_is_still_an_error_about_stage_one(tmp_path):
    rd = runs.allocate(tmp_path, "x")

    with pytest.raises(Exception, match="status/msa"):
        screening.load_target_msa(rd.path / "msa", rd.run_id,
                                  recorded=rd.msa_data_json)


# -------------------------------------------------------------- stage five

def test_materialize_takes_the_recorded_path(tmp_path):
    from binderforge.ledger import Candidate, ScreenLedger

    rd = runs.allocate(tmp_path, "x")
    at = _msa(rd, rd.path / "msa" / "elsewhere" / "e_data.json")
    ScreenLedger(run_id=rd.run_id, target_id="x",
                 entries=[Candidate(candidate_id="c_0", sequence="AAAA",
                                    source="design")]).write(
        rd.path / "screen" / "candidates.json")

    paths = screening.materialize(rd.path, msa_data_json=at)

    assert len(paths) == 1
    doc = json.loads(paths[0].read_text())
    assert doc["sequences"][0]["protein"]["sequence"] == "MKV"
