"""Two reporting bugs found on real pilot runs.

1. "scored: 24 of 4". AF3 writes a summary_confidences.json per diffusion
   sample as well as one at the job root, so a 4-candidate screen produced 24
   files -- and every one became a row. Not cosmetic: it would multiply-count
   each binder in any ranking built on that table.

2. A partly-failed 84-task array reported RUNNING in the stage table and
   FAILED in the detail block, in the same output, with a MaxRSS of 2920K
   belonging to an .extern row of a task that had barely started.
"""
from __future__ import annotations

import json
import subprocess

import pytest

from binderforge.fold import scoring
from binderforge.ledger import Candidate, ScreenLedger
from binderforge.schedulers.protocol import State
from binderforge.schedulers.slurm_sched import SlurmScheduler, _rollup

pytestmark = pytest.mark.unit

# ------------------------------------------------------- scoring: one row each

def _af3_tree(root, candidate_id, n_samples=5, top_rank=0.9, sample_rank=0.5):
    d = root / candidate_id
    d.mkdir(parents=True)

    def write(path, rank, iface):
        path.write_text(json.dumps({
            "ranking_score": rank, "iptm": 0.7, "ptm": 0.8,
            "chain_pair_iptm": [[0.9, iface], [iface, 0.9]],
            "chain_pair_pae_min": [[0.5, 1.2], [1.2, 0.5]],
        }))

    write(d / f"{candidate_id}_summary_confidences.json", top_rank, 0.85)
    for s in range(n_samples):
        sd = d / f"seed-1_sample-{s}"
        sd.mkdir()
        write(sd / "summary_confidences.json", sample_rank + s * 0.01, 0.4 + s * 0.01)


def _ledger(n=4):
    cands = [Candidate(f"d_abc12345_s00_{i:03d}", "MKT" * 30, "design",
                       design_score=0.5) for i in range(n)]
    return ScreenLedger("run", "target", cands), cands


def test_one_row_per_candidate_not_per_sample(tmp_path):
    ledger, cands = _ledger(4)
    for i, c in enumerate(cands):
        _af3_tree(tmp_path, c.candidate_id, top_rank=0.9 - i * 0.05)

    assert len(list(tmp_path.rglob("*summary_confidences.json"))) == 24
    scores, failures = scoring.collect(tmp_path, ledger)
    assert len(scores) == 4, "24 files, 4 candidates, 4 rows"
    assert scores.candidate_id.is_unique
    assert failures.empty


def test_best_sample_wins(tmp_path):
    ledger, cands = _ledger(1)
    c = cands[0]
    _af3_tree(tmp_path, c.candidate_id, top_rank=0.42, sample_rank=0.80)
    scores, _ = scoring.collect(tmp_path, ledger)
    assert len(scores) == 1
    assert scores.iloc[0].ranking_score == pytest.approx(0.84, abs=0.01), \
        "the highest-ranked sample, not whichever was read first"


def test_n_samples_is_reported(tmp_path):
    """One candidate scored from five samples is not the same evidence as one
    scored from a single sample."""
    ledger, cands = _ledger(2)
    _af3_tree(tmp_path, cands[0].candidate_id, n_samples=5)
    _af3_tree(tmp_path, cands[1].candidate_id, n_samples=0)
    scores, _ = scoring.collect(tmp_path, ledger)
    by_id = dict(zip(scores.candidate_id, scores.n_samples, strict=False))
    assert by_id[cands[0].candidate_id] == 5, "five samples, not five plus AF3's copy"
    assert by_id[cands[1].candidate_id] == 1, \
        "only a top-level file, but that file still came from one sample"


def test_missing_candidate_still_reported_once(tmp_path):
    ledger, cands = _ledger(3)
    _af3_tree(tmp_path, cands[0].candidate_id)
    scores, failures = scoring.collect(tmp_path, ledger)
    assert len(scores) == 1
    assert len(failures) == 2
    assert set(failures.candidate_id) == {c.candidate_id for c in cands[1:]}


def test_ranked_output_has_no_duplicates(tmp_path):
    ledger, cands = _ledger(4)
    for c in cands:
        _af3_tree(tmp_path, c.candidate_id)
    scores, _ = scoring.collect(tmp_path, ledger)
    ranked = scoring.rank(scores, top=10)
    assert ranked.candidate_id.is_unique
    assert len(scoring.to_fasta_records(ranked)) == 4


# --------------------------------------------------- rollup must not guess

@pytest.mark.parametrize("tasks,expected", [
    ([State.SUCCESS, State.SUCCESS], State.SUCCESS),
    ([State.SUCCESS, State.UNKNOWN], State.UNKNOWN),
    ([State.UNKNOWN, State.UNKNOWN], State.UNKNOWN),
    ([State.SUCCESS, State.FAILED], State.FAILED),
    ([State.FAILED, State.RUNNING], State.RUNNING),
    ([State.PENDING, State.PENDING], State.PENDING),
    ([], State.UNKNOWN),
])
def test_rollup(tasks, expected):
    assert _rollup(tasks) is expected


def test_rollup_never_invents_success():
    """Reporting a stage finished on unparseable output is the one wrong
    answer worse than admitting ignorance."""
    assert _rollup([State.UNKNOWN] * 84) is not State.SUCCESS


# ------------------------------------------------ details must be array-aware

TWO_FIELD = ["23163164_0|FAILED", "23163164_1|FAILED", "23163164_2|RUNNING",
             "23163164_[3-83%8]|PENDING"]
SIX_FIELD = ["23163164_0|FAILED|||00:00:03|70:0",
             "23163164_0.batch|FAILED|2920K|96G|00:00:03|70:0",
             "23163164_0.extern|COMPLETED|1024K|96G|00:00:03|0:0",
             "23163164_1|FAILED|||00:00:03|70:0",
             "23163164_2|RUNNING|||00:02:00|0:0",
             "23163164_[3-83%8]|PENDING|||00:00:00|0:0"]


def _sched(two=TWO_FIELD, six=SIX_FIELD):
    class R:
        def __call__(self, cmd, **kw):
            fmt = next((c for c in cmd if c.startswith("--format")), "")
            rows = six if "MaxRSS" in fmt else two
            return subprocess.CompletedProcess(cmd, 0, "\n".join(rows), "")

    return SlurmScheduler(runner=R())


def test_details_agrees_with_the_rollup():
    """They contradicted each other in the same output: RUNNING vs FAILED."""
    s = _sched()
    rolled = s.states(["23163164"])["23163164"]
    detail = s.details(["23163164"])["23163164"]
    assert detail["state"] == rolled.value == "RUNNING"
    assert detail["normalised"] == "RUNNING"


def test_details_keeps_the_informative_raw_state():
    """STATE_MAP folds OUT_OF_MEMORY into FAILED; that word IS the diagnosis."""
    two = ["9|OUT_OF_MEMORY"]
    six = ["9|OUT_OF_MEMORY|||00:04:12|0:125",
           "9.batch|OUT_OF_MEMORY|51203204K|96G|00:04:12|0:125"]
    d = _sched(two, six).details(["9"])["9"]
    assert d["state"] == "OUT_OF_MEMORY"
    assert d["normalised"] == "FAILED"


def test_details_counts_every_array_task():
    d = _sched().details(["23163164"])["23163164"]
    assert d["n_tasks"] == 84
    assert d["task_states"] == {"FAILED": 2, "RUNNING": 1, "PENDING": 81}
    assert d["n_failed"] == 2
    assert d["all_terminal"] is False


def test_details_surfaces_the_failing_exit_code():
    """70 = the stage's own program failed, so the traceback is in the log.
    Without this you cannot tell it from an out-of-memory kill."""
    d = _sched().details(["23163164"])["23163164"]
    assert d["failing_exit_codes"] == ["70:0"]


def test_details_ignores_extern_rows_for_state():
    d = _sched().details(["23163164"])["23163164"]
    assert "COMPLETED" not in d["task_states"], ".extern must not count as a task state"


def test_all_terminal_when_every_task_has_finished():
    two = ["23163164_0|FAILED", "23163164_1|COMPLETED"]
    six = ["23163164_0|FAILED|||00:01|70:0", "23163164_1|COMPLETED|5G|96G|00:10|0:0"]
    d = _sched(two, six).details(["23163164"])["23163164"]
    assert d["all_terminal"] is True
    assert d["n_tasks"] == 2 and d["n_failed"] == 1


def test_details_survives_a_non_array_job():
    two = ["23163163|COMPLETED"]
    six = ["23163163|COMPLETED|4G|80G|00:20:00|0:0",
           "23163163.batch|COMPLETED|4G|80G|00:20:00|0:0"]
    d = _sched(two, six).details(["23163163"])["23163163"]
    assert d["n_tasks"] == 1
    # `state` is the RAW Slurm word (diagnosis); `normalised` is the rollup.
    assert d["state"] == "COMPLETED"
    assert d["normalised"] == "SUCCESS"
    assert d["max_rss"] == "4G"


# ---------------------------------------------------------- status wording

def test_status_distinguishes_in_progress_from_killed():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "cli" / "cmd_status.py").read_text()
    assert "tasks have failed" in src, "in-progress failures are progress, not a kill"
    assert "ended without reporting" in src
    assert "all_terminal" in src, "the distinction must be made on that flag"


def test_status_points_at_a_specific_log_file():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "cli" / "cmd_status.py").read_text()
    assert "_point_at_logs" in src
    assert "tail -40" in src, "name a command, not a directory"
