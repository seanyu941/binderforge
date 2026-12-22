"""Preemption: a stopped task is an interruption, not a sticky failure.

The defect this prevents: a preempted task gets SIGTERM, exits 143, and the
stage's EXIT trap marked it FAILED. Failure markers are sticky by design, so
when the scheduler reran the task and it succeeded, the stage still said
failed -- forever. From inside the job a preemption, a time limit and a cancel
are the same SIGTERM, so the job records an interruption and leaves the
verdict to the scheduler (see runs.reconcile_states and `binderforge status`).

The signalling is done from bash, not Python: kill(1) reaches bash's own
processes on every platform the suite runs on, where Python's os.kill on
Windows would terminate the process without delivering a signal at all.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from _platform import requires_posix_shell, sh_path

pytestmark = [pytest.mark.integration, requires_posix_shell]

JOBS = Path(__file__).resolve().parents[1] / "jobs"

#: A stage that runs one task: it marks itself running, then either waits to
#: be stopped or does what MODE says. `sleep & wait` so a trapped signal
#: interrupts the wait at once rather than after the sleep -- with the sleep's
#: output sent nowhere, because an orphaned sleep holding the captured pipes
#: makes every subprocess.run here wait out the full sleep.
STAGE = r'''
source {common} "$1"
bf_trap demo
bf_mark demo running
case "$MODE" in
  wait)  : > "$RUN_DIR/ready"; sleep 30 >/dev/null 2>&1 & wait $! ;;
  ok)    bf_mark demo ok ;;
  fail)  bf_fail demo "the program failed" ;;
  crash) exit 3 ;;
esac
trap - EXIT
'''


@pytest.fixture
def stage(tmp_path):
    script = tmp_path / "stage.sh"
    script.write_text(STAGE.format(common=sh_path(JOBS / "_common.sh")), encoding="utf-8")
    run = tmp_path / "run"
    (run / "status").mkdir(parents=True)
    return script, run


def _run(script, run, mode, *, env_extra="") -> int:
    return subprocess.run(
        ["bash", "-c", f'{env_extra} MODE={mode} bash {sh_path(script)} {sh_path(run)}'],
        capture_output=True, text=True, timeout=60).returncode


def _stop(script, run, sig="TERM") -> int:
    """Start the task, wait until it is running, send it `sig`, return its code.

    `set -m`: without job control, POSIX starts a `&` job with SIGINT ignored,
    and a signal ignored on entry cannot be trapped -- so INT would never
    reach the task. A scheduler does not launch jobs that way; this driver
    should not either.
    """
    driver = f'''
set -m
MODE=wait bash {sh_path(script)} {sh_path(run)} & p=$!
for _ in $(seq 200); do [[ -e {sh_path(run)}/ready ]] && break; sleep 0.05; done
kill -{sig} $p
wait $p
'''
    return subprocess.run(["bash", "-c", driver], capture_output=True, text=True,
                          timeout=60).returncode


def markers(run: Path) -> set[str]:
    return {p.name for p in (run / "status").iterdir()}


def test_a_stopped_task_is_an_interruption_not_a_failure(stage):
    script, run = stage
    assert _stop(script, run) == 143
    assert "demo.failed" not in markers(run), "a sticky failure would outlive the rerun"
    assert "demo.running" in markers(run)
    (line,) = (run / "status" / "demo.interrupted").read_text().splitlines()
    assert "SIGTERM" in line


@pytest.mark.parametrize("sig,code", [("INT", 130), ("HUP", 129)])
def test_other_stop_signals_are_interruptions_too(stage, sig, code):
    script, run = stage
    assert _stop(script, run, sig) == code
    assert "demo.failed" not in markers(run)


def test_a_rerun_after_preemption_can_still_mark_the_stage_ok(stage):
    """The whole point: requeued, it succeeds, and the stage says so."""
    script, run = stage
    _stop(script, run)
    assert _run(script, run, "ok") == 0
    assert "demo.ok" in markers(run) and "demo.failed" not in markers(run)


def test_interruptions_accumulate_one_line_each(stage):
    script, run = stage
    _stop(script, run)
    (run / "ready").unlink()
    _stop(script, run)
    assert len((run / "status" / "demo.interrupted").read_text().splitlines()) == 2


def test_the_attempt_number_is_recorded_from_slurm(stage):
    script, run = stage
    driver = f'''
SLURM_RESTART_COUNT=2 MODE=wait bash {sh_path(script)} {sh_path(run)} & p=$!
for _ in $(seq 200); do [[ -e {sh_path(run)}/ready ]] && break; sleep 0.05; done
kill -TERM $p; wait $p
'''
    subprocess.run(["bash", "-c", driver], capture_output=True, timeout=60)
    assert "attempt=2" in (run / "status" / "demo.interrupted").read_text()


def test_a_real_failure_is_still_sticky(stage):
    script, run = stage
    assert _run(script, run, "fail") == 70
    assert _run(script, run, "ok") == 0
    assert "demo.failed" in markers(run) and "demo.ok" not in markers(run)


def test_an_unexplained_crash_is_still_a_failure(stage):
    """Only signals are interruptions. Exit 3 from the stage is a failure."""
    script, run = stage
    assert _run(script, run, "crash") == 3
    assert "demo.failed" in markers(run)
    assert not (run / "status" / "demo.interrupted").exists()


# ------------------------------------------------- what status reports ----

def _rec(markers, sched):
    from binderforge.runs import reconcile_states
    return reconcile_states(markers, {"fold": "J"}, {"J": sched})


@pytest.mark.parametrize("marker", [None, "running"])
@pytest.mark.parametrize("sched", ["FAILED", "CANCELLED"])
def test_an_interrupted_task_that_never_came_back_is_a_failure(marker, sched):
    """A time limit or a cancel: SIGTERM, recorded as an interruption, and the
    scheduler says the job did not succeed. That is a failure."""
    markers = {"fold": marker} if marker else {}
    states, notes = _rec(markers, sched)
    assert states["fold"] == "failed"
    assert sched in notes["fold"]


def test_a_preempted_task_that_was_rerun_and_succeeded_is_ok():
    states, notes = _rec({"fold": "ok"}, "SUCCESS")
    assert states == {"fold": "ok"} and notes == {}


def test_ok_from_the_last_index_while_others_still_run_reads_as_running():
    """Array tasks finish in any order; the last index is not the last task."""
    states, notes = _rec({"fold": "ok"}, "RUNNING")
    assert states["fold"] == "running" and "still running" in notes["fold"]


def test_a_recorded_failure_is_never_overridden():
    states, notes = _rec({"fold": "failed"}, "SUCCESS")
    assert states["fold"] == "failed" and notes == {}


def test_no_scheduler_answer_keeps_the_marker():
    states, notes = _rec({"fold": "running"}, "UNKNOWN")
    assert states["fold"] == "running" and notes == {}


# ------------------------------------------- design output, all or nothing --

def _task():
    from binderforge.ledger import DesignTask
    return DesignTask(task_id=0, seed=0, prompt="###", scaffold_canonical="minibinder:len=3",
                      is_antibody=False, batch_size=1)


RESULTS = [{"binder_sequence": "MKV", "pdb": "ATOM\n",
            "critics": [{"critic_name": "c", "iptm": 0.5}]}]


def test_task_output_leaves_no_partial_files(tmp_path):
    from binderforge import runs
    from binderforge.design.worker import write_task_output

    rd = runs.allocate(tmp_path, "x")
    write_task_output(rd, rd.run_id, _task(), RESULTS)
    written = [p.name for p in rd.task_parquet(0).parent.rglob("*")]
    assert not [n for n in written if n.endswith(".partial")], written
    assert rd.task_parquet(0).is_file() and rd.task_structures(0).is_file()


def test_a_task_stopped_mid_write_leaves_no_parquet_at_all(tmp_path, monkeypatch):
    """Absent or complete: a truncated parquet is what a rerun, or triage,
    would otherwise find after a task was stopped while writing it."""
    import pandas as pd

    from binderforge import runs
    from binderforge.design.worker import write_task_output

    def dies_halfway(self, path, **kw):
        Path(path).write_bytes(b"PAR1 then nothing")
        raise KeyboardInterrupt("stopped mid-write")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", dies_halfway)
    rd = runs.allocate(tmp_path, "x")
    with pytest.raises(KeyboardInterrupt):
        write_task_output(rd, rd.run_id, _task(), RESULTS)
    assert not rd.task_parquet(0).exists()
    assert not list(rd.task_parquet(0).parent.glob(".*.partial")), "no litter left behind"
