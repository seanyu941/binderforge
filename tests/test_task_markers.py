"""Per-task markers: which array index produced a result, and which did not.

The stage marker cannot answer that. It is one file for a whole array, written
stickily *because* it is shared -- so it says "something failed", never which
index. Re-queueing a 128-task fold because one task died is the expense
`binderforge resume` exists to avoid, and it needs per-index truth to do it.

So: ``status/tasks/<stage>/<index>.<ok|failed>``, written by ``bf_mark_task``
through the same shell that writes everything else under ``status/``. Markers
are not contracts -- the preserve-list draws that line explicitly -- so writing
them per task breaks no invariant and bumps no ``schema_version``.

Two properties carry the feature, and both are tested through a real shell
rather than against the Python twin, because the shell is what runs in
production:

* a task's marker survives whatever its siblings do;
* it is NOT sticky, which is the opposite of ``bf_mark``, and has to be --
  a task re-queued by resume must be able to record the success that clears
  its earlier failure.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from _platform import BASH, requires_posix_shell, sh_path
from binderforge import runs

# Integration, not unit, for the whole file: most of it runs a real shell, and
# tests/test_markers.py requires exactly one kind per file. tests/test_runs.py
# makes the same call for the same subject.
pytestmark = pytest.mark.integration

JOBS = Path(__file__).resolve().parent.parent / "jobs"


def _sh(run_dir: Path, body: str, **env_extra: str) -> subprocess.CompletedProcess:
    """Run `body` with _common.sh sourced, as a stage script would."""
    import os

    script = (
        f'source {sh_path(JOBS / "_common.sh")}\n'
        f"{body}\n"
    )
    env = {**os.environ, "BINDERFORGE_PYTHON": "", **env_extra}
    return subprocess.run(
        [BASH, "-c", script, "bf-test", sh_path(run_dir)],
        capture_output=True, text=True, env=env,
    )


def _markers(rd, stage: str) -> dict[int, str]:
    return rd.task_states(stage)


# ------------------------------------------------------------- the shell

@requires_posix_shell
def test_a_task_records_its_own_index(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap fold\nbf_mark_task ok\ntrap - EXIT",
            BF_TASK_ID="7")
    assert p.returncode == 0, p.stderr
    assert _markers(rd, "fold") == {7: "ok"}


@requires_posix_shell
def test_outside_an_array_it_writes_nothing(tmp_path):
    """Stages 1, 2, 4, 5 and 7 are single jobs. A marker for "task none"
    would be a file resume has to learn to ignore."""
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap msa\nbf_mark_task ok\ntrap - EXIT")
    assert p.returncode == 0, p.stderr
    assert not (rd.path / "status" / "tasks").exists()


@requires_posix_shell
def test_the_stage_comes_from_bf_trap(tmp_path):
    """bf_mark_task takes no stage argument. Every stage script already calls
    `bf_trap <stage>`, so that is where the name comes from -- a call site
    cannot pass the wrong one because it passes none."""
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap design\nbf_mark_task ok\ntrap - EXIT",
            BF_TASK_ID="2")
    assert p.returncode == 0, p.stderr
    assert _markers(rd, "design") == {2: "ok"}
    assert _markers(rd, "fold") == {}


@requires_posix_shell
def test_a_task_marker_is_not_sticky(tmp_path):
    """The inversion of bf_mark, and the feature depends on it: a task
    re-queued by resume has to be able to clear its own earlier failure."""
    rd = runs.allocate(tmp_path, "x")
    _sh(rd.path, "bf_trap fold\nbf_mark_task failed 'node died'\ntrap - EXIT",
        BF_TASK_ID="3")
    assert _markers(rd, "fold") == {3: "failed"}

    p = _sh(rd.path, "bf_trap fold\nbf_mark_task ok\ntrap - EXIT",
            BF_TASK_ID="3")
    assert p.returncode == 0, p.stderr
    assert _markers(rd, "fold") == {3: "ok"}, \
        "a retried task that cannot record success makes resume a one-shot"


@requires_posix_shell
def test_the_stage_marker_stays_sticky(tmp_path):
    """The two rules are opposite on purpose; neither may leak into the other."""
    rd = runs.allocate(tmp_path, "x")
    _sh(rd.path, "bf_trap fold\nbf_mark fold failed 'task 3 died'\ntrap - EXIT")
    _sh(rd.path, "bf_trap fold\nbf_mark fold ok\ntrap - EXIT")
    assert rd.stage_state("fold") == "failed", \
        "ok must not erase a sibling's failure at the STAGE level"


@requires_posix_shell
def test_one_task_failing_leaves_its_siblings_alone(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    for i in (0, 1, 2):
        body = ("bf_trap fold\nbf_mark_task failed 'oom'\ntrap - EXIT" if i == 1
                else "bf_trap fold\nbf_mark_task ok\ntrap - EXIT")
        _sh(rd.path, body, BF_TASK_ID=str(i))
    assert _markers(rd, "fold") == {0: "ok", 1: "failed", 2: "ok"}


@requires_posix_shell
def test_an_unexpected_exit_records_the_index(tmp_path):
    """The important case: a task that dies without reaching any bf_mark_task
    of its own. bf_trap's EXIT handler has to name the index, because that is
    the only record a crashed task leaves."""
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap fold\nfalse", BF_TASK_ID="5")
    assert p.returncode != 0
    assert _markers(rd, "fold") == {5: "failed"}
    reason = (rd.task_status_dir("fold") / "5.failed").read_text()
    assert "exit 1" in reason


@requires_posix_shell
def test_bf_fail_records_the_index(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap design\nbf_fail design 'worker died'",
            BF_TASK_ID="4")
    assert p.returncode == 70, p.stderr
    assert _markers(rd, "design") == {4: "failed"}
    assert "worker died" in (rd.task_status_dir("design") / "4.failed").read_text()


@requires_posix_shell
def test_an_interrupted_task_is_not_marked_failed(tmp_path):
    """A preempted task runs again. Marking its index failed would be a lie
    resume then acts on -- and the stage marker has the same rule for the
    same reason."""
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap fold\nbf_interrupted fold TERM", BF_TASK_ID="6")
    assert p.returncode == 143
    assert _markers(rd, "fold") == {}, \
        "an interruption is not an outcome; the scheduler decides"
    assert rd.interruptions("fold"), "but it is still recorded"


# ------------------------------------------- when is the STAGE complete

# "The highest index marks the stage ok" was index arithmetic:
# TASK_ID + 1 == BF_TASK_COUNT. A resumed array breaks it twice -- an array of
# 3,17,90 has a count of 3 and no index 2, so no task ever satisfies it, and a
# stage that finished would report failed forever. Counting markers works for
# a dense array, a sparse one, and tasks finishing in any order.


@requires_posix_shell
def test_the_stage_is_not_done_until_every_task_is(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    for i in (0, 1):
        _sh(rd.path, "bf_trap fold\nbf_mark_task ok\n"
                     "bf_stage_done_when_all_tasks_are 3\ntrap - EXIT",
            BF_TASK_ID=str(i))
        assert rd.stage_state("fold") is None, f"only {i + 1} of 3 are done"

    _sh(rd.path, "bf_trap fold\nbf_mark_task ok\n"
                 "bf_stage_done_when_all_tasks_are 3\ntrap - EXIT",
        BF_TASK_ID="2")
    assert rd.stage_state("fold") == "ok"


@requires_posix_shell
def test_the_stage_completes_whatever_order_the_tasks_finish_in(tmp_path):
    """Tasks finish in any order; the last one to finish is not the highest."""
    rd = runs.allocate(tmp_path, "x")
    for i in (2, 0, 1):
        _sh(rd.path, "bf_trap fold\nbf_mark_task ok\n"
                     "bf_stage_done_when_all_tasks_are 3\ntrap - EXIT",
            BF_TASK_ID=str(i))
    assert rd.stage_state("fold") == "ok"


@requires_posix_shell
def test_a_resumed_sparse_array_can_still_complete_the_stage(tmp_path):
    """The case the old arithmetic could not express. Index 1 of a 3-task
    stage is re-queued alone: BF_TASK_COUNT is 1, and the expected total is
    still 3."""
    rd = runs.allocate(tmp_path, "x")
    for i in (0, 2):
        rd.mark_task("fold", i, "ok")
    rd.mark_task("fold", 1, "failed")

    _sh(rd.path, "bf_trap fold\nbf_mark_task ok\n"
                 "bf_stage_done_when_all_tasks_are 3\ntrap - EXIT",
        BF_TASK_ID="1", BF_TASK_COUNT="1")
    assert rd.stage_state("fold") == "ok", \
        "a sparse resume that fixes the last gap has to finish the stage"


@requires_posix_shell
def test_a_failed_sibling_still_blocks_the_stage(tmp_path):
    """Counting .ok markers must not count a .failed one."""
    rd = runs.allocate(tmp_path, "x")
    rd.mark_task("fold", 0, "failed")
    _sh(rd.path, "bf_trap fold\nbf_mark_task ok\n"
                 "bf_stage_done_when_all_tasks_are 2\ntrap - EXIT",
        BF_TASK_ID="1")
    assert rd.stage_state("fold") != "ok"


# ------------------------------------------------------- what resume reads

def test_unfinished_tasks_counts_absence_as_unfinished(tmp_path):
    """An index that never started leaves no marker at all -- the common case
    after a cancelled run -- so the array's size cannot come from the markers.
    It comes from the caller, which has the plan."""
    rd = runs.allocate(tmp_path, "x")
    rd.mark_task("fold", 0, "ok")
    rd.mark_task("fold", 2, "failed")
    assert rd.unfinished_tasks("fold", 5) == [1, 2, 3, 4]


def test_a_finished_array_has_nothing_to_resume(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    for i in range(4):
        rd.mark_task("fold", i, "ok")
    assert rd.unfinished_tasks("fold", 4) == []


def test_a_stage_that_never_ran_is_entirely_unfinished(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    assert rd.unfinished_tasks("fold", 3) == [0, 1, 2]
    assert rd.task_states("fold") == {}


def test_task_markers_do_not_show_up_as_a_stage(tmp_path):
    """`status/tasks` is a directory inside `status/`, which all_states()
    walks. A stage called "tasks" would appear in every run's status table."""
    rd = runs.allocate(tmp_path, "x")
    rd.mark("fold", "running")
    rd.mark_task("fold", 0, "ok")
    assert set(rd.all_states()) == {"fold"}


def test_a_task_marker_records_when_and_why(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    p = rd.mark_task("fold", 1, "failed", "out of memory on node a1")
    first, second = p.read_text().splitlines()[:2]
    assert first.startswith("20")
    assert second == "out of memory on node a1"


@pytest.mark.parametrize("bad", ["running", "interrupted", "", "OK"])
def test_a_task_is_ok_or_failed_and_nothing_else(tmp_path, bad):
    """`running` is deliberately absent: a task with no marker is one with no
    outcome, and resume treats that the same as a failure. A third state
    would be a third thing to get wrong."""
    rd = runs.allocate(tmp_path, "x")
    with pytest.raises(ValueError):
        rd.mark_task("fold", 0, bad)


def test_an_unsafe_stage_name_cannot_escape_the_status_directory(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    with pytest.raises(ValueError, match="unsafe stage name"):
        rd.task_status_dir("../../etc")
