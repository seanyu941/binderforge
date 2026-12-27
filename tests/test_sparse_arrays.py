"""An array that runs only some of its indices.

A resumed array has to re-queue the tasks that are missing and no others. The
indices it asks for are the ORIGINAL ones: a task derives its work from its
index by reading the ledger, so re-queueing index 7 as task 0 would fold the
wrong candidate. Renumbering is the failure mode this whole file exists to
prevent, and it is per-backend -- each one maps indices its own way.

`JobSpec.array_indices` carries them. It is mutually exclusive with `array`,
because a spec that said both "0-9" and "3,7" would leave a reader guessing
which the backend obeyed, and the answer would differ between backends.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from binderforge.schedulers.protocol import JobSpec

pytestmark = pytest.mark.unit

SCRIPT = Path("jobs/06_fold_array.sh")


def _template():
    from binderforge.schedulers.k8s_sched import JobTemplate

    return JobTemplate(namespace="bf", image="core:1", design_image="design:1",
                       fold_image="fold:1", pvc="data", mount_path="/data")


_TEMPLATE = _template()


def _spec(**kw) -> JobSpec:
    return JobSpec(name="fold", script=SCRIPT, args=["/run"], **kw)


# ------------------------------------------------------------- the spec

def test_a_dense_array_is_a_range():
    assert _spec(array=(0, 9, 4)).array_spec() == "0-9%4"


def test_a_sparse_array_is_a_list():
    """Slurm takes a comma list, which is how a resume asks for its own
    indices back."""
    s = _spec(array_indices=(3, 17, 90), array_concurrency=8)
    assert s.array_spec() == "3,17,90%8"


def test_a_sparse_array_without_a_throttle_has_no_percent():
    assert _spec(array_indices=(1, 4)).array_spec() == "1,4"


def test_indices_are_sorted_however_they_arrive():
    """`unfinished_tasks` returns them in order, but a caller assembling them
    from a set would not, and `--array=90,3` is a different string for the
    same job."""
    assert _spec(array_indices=(90, 3, 17)).array_spec() == "3,17,90"


def test_both_forms_at_once_is_refused():
    with pytest.raises(ValueError, match="not both"):
        _spec(array=(0, 9, 4), array_indices=(3,))


def test_a_duplicate_index_is_refused():
    """Slurm would run it once; the task count would then disagree with the
    spec, and `status` reports N of M from that count."""
    with pytest.raises(ValueError, match="duplicate"):
        _spec(array_indices=(3, 3))


def test_a_negative_index_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        _spec(array_indices=(-1,))


def test_task_indices_is_the_one_place_the_arithmetic_lives():
    assert _spec(array=(2, 5, 0)).task_indices() == [2, 3, 4, 5]
    assert _spec(array_indices=(5, 2)).task_indices() == [2, 5]
    assert _spec().task_indices() == []


def test_a_non_array_job_still_counts_as_one_task():
    """`n_tasks` feeds SubmittedJob, and `status` prints "N tasks" from it."""
    assert _spec().n_tasks == 1
    assert not _spec().is_array
    assert _spec(array_indices=(4,)).n_tasks == 1
    assert _spec(array_indices=(4,)).is_array


def test_an_empty_dense_range_is_refused():
    with pytest.raises(ValueError, match="empty array range"):
        _spec(array=(5, 3, 0)).array_spec()


# ------------------------------------------------------------------ slurm

def test_slurm_renders_the_sparse_array_directive():
    from binderforge.schedulers.slurm_sched import build_script

    text = build_script(_spec(array_indices=(3, 17, 90), array_concurrency=8))
    assert "#SBATCH --array=3,17,90%8" in text


def test_slurm_reports_the_task_count_of_a_sparse_array(tmp_path):
    from binderforge.schedulers.slurm_sched import SlurmScheduler

    calls = []

    class Proc:
        returncode = 0
        stdout = "4242\n"
        stderr = ""

    def runner(cmd, **kw):
        calls.append(cmd)
        return Proc()

    sched = SlurmScheduler(runner=runner)
    job = sched.submit(_spec(array_indices=(3, 17, 90), array_concurrency=8))
    assert job.n_tasks == 3, "three tasks, not 88 -- a range would say 88"
    assert calls, "sbatch was never called"


# ------------------------------------------------------------------ local

class _Runner:
    """Captures the environment each task would run with, and runs nothing."""
    def __init__(self):
        self.task_ids: list[str | None] = []
        self.counts: set[str] = set()

    def __call__(self, cmd, **kw):
        env = kw.get("env") or {}
        self.task_ids.append(env.get("BF_TASK_ID"))
        self.counts.add(env.get("BF_TASK_COUNT"))

        class Proc:
            returncode = 0
            stdout = ""
            stderr = ""
        return Proc()


def test_the_local_scheduler_runs_exactly_the_named_indices():
    from binderforge.schedulers.local_sched import LocalScheduler

    r = _Runner()
    job = LocalScheduler(runner=r, gpus=[]).submit(
        JobSpec(name="t", script=SCRIPT, args=["/run"], array_indices=(1, 4, 5)))
    assert job.n_tasks == 3
    assert sorted(r.task_ids) == ["1", "4", "5"], \
        "not 0,1,2 -- a renumbered task reads the wrong row of the ledger"
    assert r.counts == {"3"}, "BF_TASK_COUNT is how many run, not the span"


def test_the_local_scheduler_reports_per_task_state_by_original_index():
    from binderforge.schedulers.local_sched import LocalScheduler
    from binderforge.schedulers.protocol import State

    r = _Runner()
    sched = LocalScheduler(runner=r, gpus=[])
    job = sched.submit(JobSpec(name="t", script=SCRIPT, args=["/run"],
                               array_indices=(2, 9)))
    states = sched.task_states(job.job_id)
    assert set(states) == {2, 9}, "keyed by the original index, not 0 and 1"
    assert all(s is State.SUCCESS for s in states.values())


# ------------------------------------------------------------- kubernetes

def test_kubernetes_maps_completion_indices_back_to_the_originals():
    """An Indexed Job always runs 0..N-1. The pod's BF_TASK_ID must be the
    original index, or it reads the wrong joblist position."""
    from binderforge.schedulers.k8s_sched import build_job

    job = build_job(_spec(array_indices=(3, 17, 90)), template=_TEMPLATE)
    script = job["spec"]["template"]["spec"]["containers"][0]["command"][-1]
    assert "_bf_indices=(3 17 90)" in script
    assert 'BF_TASK_ID="${_bf_indices[$JOB_COMPLETION_INDEX]}"' in script
    assert job["spec"]["completions"] == 3


def test_kubernetes_keeps_the_arithmetic_for_a_contiguous_array():
    """A dense array needs no table, and a manifest is read by people."""
    from binderforge.schedulers.k8s_sched import build_job

    job = build_job(_spec(array=(0, 9, 4)), template=_TEMPLATE)
    script = job["spec"]["template"]["spec"]["containers"][0]["command"][-1]
    assert "_bf_indices" not in script
    assert "JOB_COMPLETION_INDEX + 0" in script


def test_kubernetes_records_the_sparse_mapping_on_the_job():
    from binderforge.schedulers.k8s_sched import (
        ANNOTATION_ARRAY_INDICES,
        build_job,
    )

    job = build_job(_spec(array_indices=(3, 17, 90)), template=_TEMPLATE)
    ann = job["metadata"]["annotations"]
    assert ann[ANNOTATION_ARRAY_INDICES] == "3,17,90"


def test_kubernetes_reads_the_sparse_mapping_back():
    from binderforge.schedulers.k8s_sched import (
        ANNOTATION_ARRAY_INDICES,
        State,
        task_states,
    )

    job = {
        "metadata": {"annotations": {ANNOTATION_ARRAY_INDICES: "3,17,90",
                                     "binderforge.io/array-first": "3"}},
        "spec": {"completionMode": "Indexed", "completions": 3},
        "status": {"succeeded": 3, "completedIndexes": "0-2"},
    }
    assert task_states(job) == {3: State.SUCCESS, 17: State.SUCCESS,
                                90: State.SUCCESS}


def test_kubernetes_still_reads_a_dense_job_by_offset():
    """Jobs created before the annotation existed must stay readable."""
    from binderforge.schedulers.k8s_sched import task_states

    job = {
        "metadata": {"annotations": {"binderforge.io/array-first": "0"}},
        "spec": {"completionMode": "Indexed", "completions": 3},
        "status": {"succeeded": 3, "completedIndexes": "0-2"},
    }
    assert set(task_states(job)) == {0, 1, 2}


def test_kubernetes_ignores_a_mapping_that_does_not_fit():
    """A truncated or edited annotation must not silently misattribute a
    result to the wrong candidate; falling back to the offset is wrong too,
    but it is wrong in a way the index set makes visible."""
    from binderforge.schedulers.k8s_sched import task_states

    job = {
        "metadata": {"annotations": {"binderforge.io/array-indices": "3,17",
                                     "binderforge.io/array-first": "3"}},
        "spec": {"completionMode": "Indexed", "completions": 3},
        "status": {"succeeded": 3, "completedIndexes": "0-2"},
    }
    assert set(task_states(job)) == {3, 4, 5}
