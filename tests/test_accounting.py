"""A run records what it cost, and never fails because it could not.

The sacct text below is the real format: ``--parsable2`` rows, one for the job
and one each for its ``.batch`` and ``.extern`` steps, with an array's pending
tasks collapsed the way sacct collapses them. Most of these tests are about
which row a field is taken from -- the memory from a step, the state from the
job's own row -- because taking whichever came first is the mistake the
neighbouring ``details()`` already made once.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from binderforge import accounting

pytestmark = pytest.mark.unit

FIELDS = ["JobID", "JobName", "State", "ExitCode", "Elapsed", "TotalCPU",
          "AllocCPUS", "MaxRSS", "ReqMem"]

#: One completed fold job: 41 minutes on 8 cores, 4h20m of CPU, 12G peak.
SACCT = (
    "4812|bforge-fold-1a2b|COMPLETED|0:0|00:41:00|00:00:00|8||\n"
    "4812.batch|batch|COMPLETED|0:0|00:41:00|04:20:00|8|12G|80G\n"
    "4812.extern|extern|COMPLETED|0:0|00:41:00|00:00:00|8|4K|80G\n"
)


def _runner(helpformat: str, stdout: str = "", rc: int = 0):
    def run(cmd, **kw):
        if "--helpformat" in cmd:
            return SimpleNamespace(returncode=0, stdout=helpformat, stderr="")
        return SimpleNamespace(returncode=rc, stdout=stdout,
                               stderr="boom" if rc else "")
    return run


# --------------------------------------------------------------- parsing --

def test_memory_comes_from_the_steps_and_state_from_the_job():
    job = accounting.parse(SACCT, FIELDS)["4812"]
    assert job["State"] == "COMPLETED"
    assert job["JobName"] == "bforge-fold-1a2b", "not the .batch step's name"
    assert job["MaxRSS"] == "12G", "the largest a step reached, not the first seen"
    assert job["max_rss_bytes"] == 12 * 1024**3
    assert job["req_mem_bytes"] == 80 * 1024**3


def test_cpu_efficiency_is_time_burned_over_time_reserved():
    """4h20m of CPU on 8 cores held for 41 minutes is about 79%: the number
    that shows a stage spending its allocation loading a model."""
    eff = accounting.parse(SACCT, FIELDS)["4812"]["efficiency"]
    assert eff["cpu"] == pytest.approx(0.7927, abs=1e-3)
    assert eff["memory"] == pytest.approx(0.15, abs=1e-3)


def test_an_array_becomes_one_row_per_task():
    text = ("4900_[0-2]|bforge-fold-x|PENDING|0:0|00:00:00|00:00:00|8||\n"
            "4900_3|bforge-fold-x|RUNNING|0:0|00:05:00|00:30:00|8|2G|80G\n")
    rows = accounting.parse(text, FIELDS)
    assert sorted(rows) == ["4900_0", "4900_1", "4900_2", "4900_3"]
    assert rows["4900_3"]["State"] == "RUNNING"
    assert rows["4900_0"]["State"] == "PENDING"


@pytest.mark.parametrize("text,seconds", [
    ("00:41:00", 2460), ("1-02:03:04", 93784), ("04:20:00", 15600),
    ("00:00:00", 0), ("", None), ("garbage", None),
])
def test_slurm_times_parse(text, seconds):
    assert accounting._seconds(text) == seconds


@pytest.mark.parametrize("text,n", [
    ("12G", 12 * 1024**3), ("4K", 4096), ("80Gn", 80 * 1024**3),
    ("1024", 1024), ("", None), ("??", None),
])
def test_slurm_memory_sizes_parse(text, n):
    """Binary units: sacct's G is 1024^3, as Slurm's requests are."""
    assert accounting._bytes(text) == n


def test_a_row_with_the_wrong_number_of_columns_is_skipped():
    assert accounting.parse("4812|only|three\n", FIELDS) == {}


# ------------------------------------------------------- asking for fields --

def test_only_fields_this_sacct_knows_are_requested():
    """sacct fails the whole query on one unknown --format field, and the set
    differs between versions, so an unverified list would never work -- and
    being best-effort, it would never say so either."""
    asked = {}

    def run(cmd, **kw):
        if "--helpformat" in cmd:
            return SimpleNamespace(returncode=0, stdout="JobID State Elapsed MaxRSS",
                                   stderr="")
        asked["cmd"] = cmd
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    out = accounting.collect(["1"], run=run)
    assert out["fields"] == ["JobID", "State", "Elapsed", "MaxRSS"]
    assert "--format=JobID,State,Elapsed,MaxRSS" in asked["cmd"]


def test_no_sacct_is_a_recorded_reason_not_an_exception():
    def run(cmd, **kw):
        raise FileNotFoundError("sacct")

    out = accounting.collect(["1"], run=run)
    assert out["available"] is False and "not available" in out["reason"]


def test_a_failing_sacct_is_a_recorded_reason():
    out = accounting.collect(["1"], run=_runner("JobID State", rc=2))
    assert out["available"] is False and "exited 2" in out["reason"]


def test_a_run_with_no_job_ids_says_so():
    assert accounting.collect([])["available"] is False


# -------------------------------------------------------------- by stage --

def test_accounting_is_reported_under_the_stage_name():
    acct = accounting.collect(["4812"], run=_runner(" ".join(FIELDS), SACCT))
    stages = accounting.by_stage({"bforge-fold-1a2b3c4d": "4812"}, acct)
    assert list(stages) == ["fold"]
    assert stages["fold"]["n_tasks"] == 1
    assert stages["fold"]["states"] == ["COMPLETED"]
    assert stages["fold"]["elapsed_seconds_max"] == 2460
    assert stages["fold"]["cpu_efficiency_mean"] == pytest.approx(0.7927, abs=1e-3)


def test_every_task_of_an_array_is_summarised_under_its_stage():
    """"How long did folding take" is a question about N tasks, not one."""
    text = "".join(
        f"4900_{i}|bforge-fold-x|COMPLETED|0:0|00:0{i + 1}:00|00:10:00|8|{i + 1}G|80G\n"
        for i in range(3))
    acct = {"available": True, "jobs": accounting.parse(text, FIELDS)}
    fold = accounting.by_stage({"bforge-fold-1a2b3c4d": "4900"}, acct)["fold"]
    assert fold["n_tasks"] == 3
    assert fold["elapsed_seconds_max"] == 180
    assert fold["elapsed_seconds_total"] == 60 + 120 + 180
    assert fold["max_rss_bytes"] == 3 * 1024**3


def test_a_stage_sacct_knows_nothing_about_is_left_out():
    acct = {"available": True, "jobs": {}}
    assert accounting.by_stage({"bforge-fold-1a2b3c4d": "4900"}, acct) == {}


# ----------------------------------------------------------------- write --

def test_writing_produces_a_file_beside_the_scores(tmp_path):
    out = accounting.write(tmp_path, {"bforge-fold-1a2b3c4d": "4812"},
                           run=_runner(" ".join(FIELDS), SACCT))
    assert out.name == "resources.json"
    data = json.loads(out.read_text())
    assert data["available"] is True
    assert data["stages"]["fold"]["max_rss_bytes"] == 12 * 1024**3


def test_the_file_is_written_even_when_there_is_no_accounting(tmp_path):
    """The reason belongs where someone looking for the numbers will find it,
    not only in a log nobody kept."""
    def run(cmd, **kw):
        raise FileNotFoundError("sacct")

    data = json.loads(accounting.write(tmp_path, {"bforge-fold-x": "1"},
                                       run=run).read_text())
    assert data["available"] is False and data["reason"]
    assert data["stages"] == {}


def test_scoring_still_succeeds_when_accounting_raises(tmp_path, monkeypatch):
    """The last stage must not lose the results because sacct misbehaved."""
    import pandas as pd

    from binderforge import runs
    from binderforge.fold import score_cli
    from binderforge.ledger import Candidate, ScreenLedger

    rd = runs.allocate(tmp_path, "x")
    ScreenLedger(run_id=rd.run_id, target_id="t", entries=[
        Candidate(candidate_id="c0", sequence="MKTAYIAKQR", source="byo"),
    ]).write(rd.screen_ledger_path)
    rd.manifest_path.write_text(json.dumps({"run_id": rd.run_id,
                                            "jobs": {"bforge-score-x": "1"}}))
    monkeypatch.setattr(score_cli.scoring, "collect",
                        lambda *a, **k: (pd.DataFrame(), pd.DataFrame()))
    monkeypatch.setattr(score_cli.accounting, "write",
                        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sacct ate it")))
    assert score_cli.main(["--run-dir", str(rd.path)]) == 0
    assert (rd.results_dir / "report.json").is_file()


def test_a_stage_still_running_is_labelled_incomplete():
    """The score stage writes this file while running, so its own row is
    partial by construction. Unlabelled, "scoring used 0% CPU" reads as a
    measurement -- and these numbers are what the next run is sized from."""
    acct = {"jobs": {
        "100": {"State": "COMPLETED", "elapsed_seconds": 60.0,
                "max_rss_bytes": 1024, "efficiency": {"cpu": 0.5}},
        "101": {"State": "RUNNING", "elapsed_seconds": 4.0,
                "max_rss_bytes": None, "efficiency": {"cpu": 0.0}},
    }}
    out = accounting.by_stage(
        {"bforge-fold-abc": "100", "bforge-score-abc": "101"}, acct)

    assert "incomplete" not in out["fold"], "a finished stage is final"
    assert "running" in out["score"]["incomplete"]
    assert "score stage" in out["score"]["incomplete"], (
        "the label has to say this is expected for score, or every run looks "
        "broken"
    )


def test_every_terminal_state_counts_as_finished():
    """A failed or out-of-memory job is finished: its numbers are real, and
    labelling them 'partial' would hide the evidence of how it died."""
    for state in ("COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED"):
        acct = {"jobs": {"1": {"State": state, "elapsed_seconds": 1.0,
                               "max_rss_bytes": 2048, "efficiency": {"cpu": 0.1}}}}
        out = accounting.by_stage({"bforge-design-abc": "1"}, acct)
        assert "incomplete" not in out["design"], state


#: The two design tasks of Bouchet job 38629869, 2026-12-25. Task 1 completed
#: 60 MiB under its request; task 0, same job and node, used half that. These
#: are the numbers this warning exists for.
BOUCHET_DESIGN_PEAK = 103019298816      # 95.94 GiB
BOUCHET_DESIGN_SIBLING = 57447297024    # 53.50 GiB
BOUCHET_DESIGN_REQ = 103079215104       # 96 GiB
BOUCHET_FOLD_PEAK = 7146614784          # 6.66 GiB
BOUCHET_FOLD_REQ = 85899345920          # 80 GiB


def test_a_near_miss_on_memory_is_called_out():
    note = accounting.memory_note(BOUCHET_DESIGN_PEAK, BOUCHET_DESIGN_REQ)
    assert note and "99.9%" in note
    assert "Raise it" in note, "the note has to say which way to move"


def test_a_wasteful_memory_request_is_called_out_differently():
    note = accounting.memory_note(BOUCHET_FOLD_PEAK, BOUCHET_FOLD_REQ)
    assert note and "Lowering it" in note
    assert "larger target" in note, (
        "one run's peak is not the worst case, and the note must not invite "
        "someone to size AF3 from a single small complex"
    )


def test_a_comfortable_request_says_nothing():
    """Silence is the common case; a warning on every stage is no warning."""
    assert accounting.memory_note(BOUCHET_DESIGN_SIBLING, BOUCHET_DESIGN_REQ) is None


def test_memory_note_needs_both_numbers():
    """A running stage has no MaxRSS yet. It must not read as 0% of request."""
    assert accounting.memory_note(None, BOUCHET_DESIGN_REQ) is None
    assert accounting.memory_note(BOUCHET_DESIGN_PEAK, None) is None
    assert accounting.memory_note(0, BOUCHET_DESIGN_REQ) is None


def test_the_stage_rollup_carries_the_note():
    """by_stage takes the max across tasks, so one hot task flags the stage."""
    acct = {"jobs": {
        "9_0": {"State": "COMPLETED", "elapsed_seconds": 387.0,
                "max_rss_bytes": BOUCHET_DESIGN_SIBLING,
                "req_mem_bytes": BOUCHET_DESIGN_REQ, "efficiency": {"cpu": 0.16}},
        "9_1": {"State": "COMPLETED", "elapsed_seconds": 387.0,
                "max_rss_bytes": BOUCHET_DESIGN_PEAK,
                "req_mem_bytes": BOUCHET_DESIGN_REQ, "efficiency": {"cpu": 0.17}},
    }}
    out = accounting.by_stage({"bforge-design-abc": "9"}, acct)
    assert "Raise it" in out["design"]["memory_note"], (
        "the mean of the two tasks is comfortable; the max is not, and the "
        "max is what kills a job"
    )
