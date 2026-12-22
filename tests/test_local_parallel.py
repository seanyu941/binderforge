"""The local scheduler runs an array's tasks concurrently -- by what they need.

Every array in this pipeline is a GPU stage, so the bound that matters is
GPUs, not CPUs: four AlphaFold processes on a workstation's one GPU would run
it out of memory. These tests measure, with a fake runner, how many tasks
were ever running at once and which GPU each one saw.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from binderforge.schedulers.local_sched import LocalScheduler, visible_gpus
from binderforge.schedulers.protocol import JobSpec, State

pytestmark = pytest.mark.unit

GPU = ["--gpus=1"]


class Recorder:
    """A runner that records overlap and each task's environment."""

    def __init__(self, fail: set[str] = frozenset(), hold: float = 0.05):
        self.lock = threading.Lock()
        self.running = 0
        self.peak = 0
        self.seen: list[dict] = []
        self.gpu_in_use: set[str] = set()
        self.clash = False
        self.fail = fail
        self.hold = hold

    def __call__(self, cmd, env, **kw):
        gpu = env.get("CUDA_VISIBLE_DEVICES")
        with self.lock:
            self.running += 1
            self.peak = max(self.peak, self.running)
            if gpu is not None:
                self.clash |= gpu in self.gpu_in_use
                self.gpu_in_use.add(gpu)
            self.seen.append({"task": env.get("BF_TASK_ID"), "gpu": gpu})
        time.sleep(self.hold)
        with self.lock:
            self.running -= 1
            if gpu is not None:
                self.gpu_in_use.discard(gpu)
        rc = 1 if env.get("BF_TASK_ID") in self.fail else 0
        return SimpleNamespace(returncode=rc, stdout="", stderr="")


def spec(n=6, conc=0, directives=GPU):
    return JobSpec(name="bf-fold", script=Path("06_fold_array.sh"), directives=list(directives),
                   array=(0, n - 1, conc))


def test_a_gpu_array_runs_one_task_per_gpu_each_pinned_to_its_own():
    r = Recorder()
    LocalScheduler(runner=r, gpus=["0", "1"]).submit(spec())
    assert r.peak == 2, "one task per GPU"
    assert not r.clash, "two tasks shared a GPU"
    assert {s["gpu"] for s in r.seen} == {"0", "1"}
    assert sorted(s["task"] for s in r.seen) == [str(i) for i in range(6)]


def test_without_a_gpu_a_gpu_array_runs_one_task_at_a_time_as_before():
    r = Recorder()
    LocalScheduler(runner=r, gpus=[]).submit(spec())
    assert r.peak == 1
    assert {s["gpu"] for s in r.seen} == {None}, "nothing to pin to; env left alone"


def test_a_cpu_array_is_bounded_by_cpu_slots_not_gpus():
    r = Recorder()
    LocalScheduler(runner=r, gpus=[], cpu_slots=3).submit(spec(directives=["--mem=1G"]))
    assert r.peak == 3


def test_the_arrays_own_cap_is_honoured_as_under_slurm():
    """--array=0-5%1 means one at a time, however many GPUs there are."""
    r = Recorder()
    LocalScheduler(runner=r, gpus=["0", "1", "2", "3"]).submit(spec(conc=1))
    assert r.peak == 1


def test_one_failed_task_fails_the_job_and_is_reported_by_index():
    r = Recorder(fail={"3"})
    sched = LocalScheduler(runner=r, gpus=["0", "1"])
    job = sched.submit(spec())
    assert sched.states([job.job_id])[job.job_id] is State.FAILED
    tasks = sched.task_states(job.job_id)
    assert list(tasks) == [0, 1, 2, 3, 4, 5], "reported in index order whatever order they ran"
    assert tasks[3] is State.FAILED
    assert all(tasks[i] is State.SUCCESS for i in (0, 1, 2, 4, 5))


def test_stages_still_run_in_order_so_dependencies_need_no_bookkeeping():
    """submit returns only when the job is done; afterok is still checked."""
    r = Recorder(fail={"0"})
    sched = LocalScheduler(runner=r, gpus=["0", "1"])
    first = sched.submit(spec(n=2))
    from binderforge.schedulers.protocol import DependencyType
    later = sched.submit(JobSpec(name="bf-score", script=Path("07_score.sh"),
                                 depends_on=[first.as_dependency(DependencyType.AFTER_OK)]))
    assert sched.states([later.job_id])[later.job_id] is State.CANCELLED


@pytest.mark.parametrize("value,gpus", [
    ("0,1", ["0", "1"]), ("2", ["2"]), ("", []), ("-1", []), (" 0 , 3 ", ["0", "3"]),
])
def test_cuda_visible_devices_wins_over_detection(monkeypatch, value, gpus):
    """An allocation that already restricted this process says which GPUs it
    may use; "-1" and "" are CUDA's ways of saying none."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    assert visible_gpus() == gpus


def test_no_driver_means_no_gpus(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("binderforge.schedulers.local_sched.shutil.which", lambda _: None)
    assert visible_gpus() == []
