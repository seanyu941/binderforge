"""Why a queued run has not started.

`sacct` says PENDING and stops there, so for a long time `binderforge status`
could not distinguish a run submitted a minute ago from one wedged for four
days. That happened: a pilot sat `PENDING (Priority)` from 2026-12-23 to a
scheduled start on the 27th, and diagnosing it meant six hand-run commands on
the cluster. `squeue` had the answer the whole time.

The squeue payloads below are the real ones from that run.
"""
from __future__ import annotations

import subprocess

import pytest

from binderforge.schedulers.slurm_sched import (
    PENDING_REASONS,
    SlurmScheduler,
    classify_pending,
)

pytestmark = pytest.mark.unit

#: Verbatim from `squeue --format=%i|%T|%r|%S|%E` on Bouchet, 2026-12-25,
#: for the run that stalled. Four stages: one waiting its turn, three
#: waiting on it.
STALLED_RUN = """\
38383159|PENDING|Priority|2026-12-27T02:40:00|
38383164|PENDING|Dependency|N/A|afterany:38383163_*(unfulfilled)
38383162|PENDING|Dependency|N/A|afterok:38383159(unfulfilled)
38383163_[0-3%10]|PENDING|Dependency|N/A|afterok:38383162(unfulfilled)
"""


def _sched(stdout: str, returncode: int = 0):
    def run(cmd, **kw):
        return subprocess.CompletedProcess(cmd, returncode, stdout, "")
    return SlurmScheduler(runner=run)


# --------------------------------------------------------------- the parse

def test_the_real_stalled_run_is_read_correctly():
    out = _sched(STALLED_RUN).pending(
        ["38383159", "38383162", "38383163", "38383164"])

    assert set(out) == {"38383159", "38383162", "38383163", "38383164"}
    assert out["38383159"]["reason"] == "Priority"
    assert out["38383159"]["start_time"] == "2026-12-27T02:40:00"
    assert out["38383162"]["reason"] == "Dependency"
    assert "afterok:38383159" in out["38383162"]["dependency"]


def test_an_array_is_keyed_on_its_base_job():
    """squeue prints a pending array as 38383163_[0-3%10]; status looks it up
    by the id the manifest recorded, which is the base."""
    out = _sched(STALLED_RUN).pending(["38383163"])
    assert "38383163" in out
    assert "38383163_[0-3%10]" not in out


def test_a_running_job_is_not_reported_as_queued():
    """squeue lists running jobs too. They are not what this is for."""
    text = ("1|RUNNING|None|2026-12-25T18:00:00|\n"
            "2|PENDING|Priority|N/A|\n")
    out = _sched(text).pending(["1", "2"])
    assert set(out) == {"2"}


def test_the_worst_reason_in_an_array_wins():
    """Tasks of one array can give different reasons. Reporting whichever
    squeue printed first would hide the one worth acting on."""
    text = ("9_1|PENDING|Priority|N/A|\n"
            "9_2|PENDING|AssocGrpBillingMinutes|N/A|\n"
            "9_3|PENDING|Priority|N/A|\n")
    out = _sched(text).pending(["9"])
    assert out["9"]["reason"] == "AssocGrpBillingMinutes"
    assert out["9"]["n_pending"] == 3


# ------------------------------------------------------- best effort always

@pytest.mark.parametrize("stdout,code", [
    ("", 1),            # squeue failed
    ("garbage\n", 0),   # unparseable
    ("", 0),            # nothing queued
])
def test_squeue_trouble_is_never_fatal(stdout, code):
    """A status query must not fail because the scheduler was unreachable.
    Being unable to explain a wait is not itself a failure."""
    assert _sched(stdout, code).pending(["1"]) == {}


def test_no_squeue_on_this_host_is_not_fatal():
    def run(cmd, **kw):
        raise FileNotFoundError("squeue")
    assert SlurmScheduler(runner=run).pending(["1"]) == {}


def test_no_jobs_asks_nothing():
    def run(cmd, **kw):
        raise AssertionError("squeue must not be called with no job ids")
    assert SlurmScheduler(runner=run).pending([]) == {}


# ------------------------------------------------------------ the classifier

def test_dependency_never_satisfied_outranks_dependency():
    """Prefix matching, so order in the table is load-bearing: a job that can
    never run must not be read as one merely waiting its turn."""
    assert classify_pending("DependencyNeverSatisfied")[0] == "blocked"
    assert classify_pending("Dependency")[0] == "waiting"


def test_slurm_appended_detail_still_matches():
    """Slurm appends detail to several reasons."""
    severity, advice = classify_pending(
        "ReqNodeNotAvail, UnavailableNodes:a1132u18n03")
    assert severity == "limited"
    assert "maintenance" in advice


@pytest.mark.parametrize("reason,severity", [
    ("Priority", "waiting"),
    ("Resources", "waiting"),
    ("JobHeldUser", "blocked"),
    ("PartitionTimeLimit", "blocked"),
    ("InvalidAccount", "blocked"),
    ("QOSMaxJobsPerUserLimit", "limited"),
    ("AssocGrpBillingMinutes", "limited"),
])
def test_reasons_are_graded(reason, severity):
    assert classify_pending(reason)[0] == severity


def test_an_unknown_reason_is_not_guessed_at():
    """Slurm's reason list grows. Inventing a diagnosis for a code this table
    has never seen would be worse than saying nothing."""
    severity, advice = classify_pending("SomeFutureSlurmReason")
    assert severity == "waiting"
    assert advice == ""


def test_every_table_entry_carries_advice_and_a_known_severity():
    for prefix, severity, advice in PENDING_REASONS:
        assert severity in ("blocked", "limited", "waiting"), prefix
        assert advice.strip(), f"{prefix} has no advice"


def test_pending_and_details_are_methods_on_the_scheduler():
    """A regression guard with a real story.

    When this module's classifier was first added it landed *inside* the
    class body, which ended the class early and turned `pending` and
    `details` into nested functions of a module-level helper. That parses,
    imports and lints cleanly -- `hasattr(sched, "pending")` in the service
    would simply have been False for ever, and status would have gone back to
    saying nothing, silently.
    """
    for name in ("pending", "details", "states", "submit"):
        assert callable(getattr(SlurmScheduler, name, None)), name


# ------------------------------------------------------------- what is shown

def _render(pending: dict, stages: list[str], jobs: dict) -> str:
    from binderforge.cli import cmd_status

    printed: list[str] = []
    out = {"stages": stages, "scheduler_pending": pending}
    original = cmd_status.typer.echo, cmd_status.typer.secho
    cmd_status.typer.echo = lambda m="", **k: printed.append(str(m))
    cmd_status.typer.secho = lambda m="", **k: printed.append(str(m))
    try:
        cmd_status._report_queued(out, jobs)
    finally:
        cmd_status.typer.echo, cmd_status.typer.secho = original
    return "\n".join(printed)


def test_the_stalled_run_now_explains_itself():
    """The four-day wait, as status would have reported it."""
    jobs = {"bforge-msa-c51565b0": "38383159",
            "bforge-prepare-c51565b0": "38383162",
            "bforge-fold-c51565b0": "38383163",
            "bforge-score-c51565b0": "38383164"}
    pending = _sched(STALLED_RUN).pending(list(jobs.values()))
    text = _render(pending, ["msa", "prepare", "fold", "score"], jobs)

    assert "msa" in text and "Priority" in text
    assert "2026-12-27T02:40:00" in text, "the estimated start is the headline"
    # The three dependency stages are one line, not three paragraphs.
    assert "waiting on an earlier stage: prepare, fold, score" in text
    assert text.count("Dependency") == 0, (
        "six identical dependency paragraphs would bury the one stage that "
        "is actually stuck"
    )


def test_a_blocked_stage_is_not_buried():
    jobs = {"bforge-fold-x": "9"}
    text = _render({"9": {"reason": "DependencyNeverSatisfied", "n_pending": 1,
                          "start_time": "", "dependency": ""}}, ["fold"], jobs)
    assert "can never run" in text


def test_nothing_queued_prints_nothing():
    assert _render({}, ["msa"], {"bforge-msa-x": "1"}) == ""
