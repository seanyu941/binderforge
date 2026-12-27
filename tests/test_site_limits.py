"""What the site will let you run at once, read instead of guessed.

`design.max_concurrent = 8` and `fold.fold.max_concurrent = 10` were numbers
someone chose. The site keeps the real ones in its accounting database, and a
submission that exceeds one is rejected or parked only after everything has
been built. So `doctor` asks `sacctmgr`, compares, and says what it found.

Three properties carry it, and each has cost a run somewhere:

* the *tighter* of the association and its QOS binds, because Slurm applies
  both;
* an absent cell is silence, never "unlimited" -- a site that never set
  MaxJobs must not be reported as having no limit;
* nothing here can fail a run. A cap above the site's limit costs wall-clock,
  not correctness, and a check that blocks work it needn't block is one people
  learn to bypass.
"""

from __future__ import annotations

import subprocess

import pytest

from binderforge import preflight
from binderforge.schedulers.slurm_sched import Limits, SlurmScheduler
from binderforge.settings import Settings
from binderforge.stages import Stage, build_plan

pytestmark = pytest.mark.unit


class _Sacctmgr:
    """Answers `sacctmgr show <kind> ...` from a canned table."""

    def __init__(self, assoc: str = "", qos: str = "", rc: int = 0,
                 raises: Exception | None = None):
        self.assoc, self.qos, self.rc, self.raises = assoc, qos, rc, raises
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kw):
        self.calls.append(list(cmd))
        if self.raises is not None:
            raise self.raises
        out = self.assoc if "assoc" in cmd else self.qos
        return subprocess.CompletedProcess(cmd, self.rc, stdout=out, stderr="")


def _sched(runner, monkeypatch, *, user: str = "sjy8", have: bool = True):
    monkeypatch.setenv("USER", user)
    monkeypatch.setattr("binderforge.schedulers.slurm_sched.shutil.which",
                        lambda n: "/usr/bin/sacctmgr" if have else None)
    return SlurmScheduler(account="pi_mg269", runner=runner)


# ------------------------------------------------------------- discovery

def test_reads_the_association(monkeypatch):
    r = _Sacctmgr(assoc="200|12|cpu=48,gres/gpu=8,mem=200G||\n")
    limits = _sched(r, monkeypatch).limits()

    assert limits.max_submit == 200
    assert limits.max_jobs == 12
    assert limits.max_gpus == 8


def test_the_account_being_charged_is_the_one_asked_about(monkeypatch):
    """A user with associations under two accounts has two sets of limits."""
    r = _Sacctmgr(assoc="200|12|||\n")
    _sched(r, monkeypatch).limits()

    assert "account=pi_mg269" in r.calls[0]
    assert "user=sjy8" in r.calls[0]


def test_the_tighter_of_association_and_qos_binds(monkeypatch):
    """Slurm applies both, so the binding limit is whichever is smaller."""
    r = _Sacctmgr(assoc="200|12|gres/gpu=8||gpu_devel\n",
                  qos="50|4|gres/gpu=2|\n")
    limits = _sched(r, monkeypatch).limits()

    assert (limits.max_submit, limits.max_jobs, limits.max_gpus) == (50, 4, 2)
    assert limits.sources == ("association", "QOS gpu_devel")


def test_a_looser_qos_does_not_loosen_the_association(monkeypatch):
    r = _Sacctmgr(assoc="50|4|gres/gpu=2||normal\n",
                  qos="500|40|gres/gpu=16|\n")
    limits = _sched(r, monkeypatch).limits()

    assert (limits.max_submit, limits.max_jobs, limits.max_gpus) == (50, 4, 2)


def test_several_partition_associations_take_the_tightest(monkeypatch):
    r = _Sacctmgr(assoc="200|12|||\n100|20|||\n")
    limits = _sched(r, monkeypatch).limits()

    assert (limits.max_submit, limits.max_jobs) == (100, 12)


def test_gpus_come_from_either_tres_field(monkeypatch):
    r = _Sacctmgr(assoc="||cpu=48|gres/gpu=4,mem=100G|\n")
    assert _sched(r, monkeypatch).limits().max_gpus == 4


# --------------------------------------------------------- saying nothing

def test_an_empty_cell_is_silence_not_unlimited(monkeypatch):
    """Slurm prints an unset limit as an empty cell. A site that never set
    MaxJobs must not be reported as having no limit on it."""
    r = _Sacctmgr(assoc="200||||\n")
    limits = _sched(r, monkeypatch).limits()

    assert limits.max_submit == 200
    assert limits.max_jobs is None
    assert limits.max_gpus is None


def test_no_sacctmgr_means_no_opinion(monkeypatch):
    r = _Sacctmgr(assoc="200|12|||\n")
    limits = _sched(r, monkeypatch, have=False).limits()

    assert limits.empty
    assert r.calls == []


def test_a_failing_sacctmgr_means_no_opinion(monkeypatch):
    """An association nobody may read, or a site with no accounting database."""
    r = _Sacctmgr(assoc="", rc=1)
    assert _sched(r, monkeypatch).limits().empty


def test_sacctmgr_blowing_up_means_no_opinion(monkeypatch):
    """Discovery is a convenience. It must never be the reason doctor fails."""
    r = _Sacctmgr(raises=subprocess.TimeoutExpired("sacctmgr", 20))
    assert _sched(r, monkeypatch).limits().empty


def test_no_user_in_the_environment_means_no_opinion(monkeypatch):
    monkeypatch.delenv("USERNAME", raising=False)
    r = _Sacctmgr(assoc="200|12|||\n")
    assert _sched(r, monkeypatch, user="").limits().empty


def test_everything_unset_is_empty_not_a_row_of_nones(monkeypatch):
    r = _Sacctmgr(assoc="||||\n")
    assert _sched(r, monkeypatch).limits() == Limits()


# ------------------------------------------------------------ the check

class _Limited:
    name = "slurm"

    def __init__(self, limits):
        self._limits = limits

    def limits(self):
        return self._limits


def _problems(limits, **overrides):
    s = Settings.load().with_overrides(**overrides) if overrides else Settings.load()
    return preflight.check_concurrency_caps(s, build_plan(), _Limited(limits))


def test_a_cap_above_the_site_limit_is_reported(monkeypatch):
    out = _problems(Limits(max_gpus=2, sources=("QOS gpu_devel",)))

    assert any("fold.fold.max_concurrent" in p.what for p in out)
    assert all(not p.fatal for p in out), "a queueing delay is not a failure"


def test_the_message_names_where_the_limit_came_from(monkeypatch):
    out = _problems(Limits(max_gpus=1, sources=("association", "QOS gpu_devel")))

    assert any("association, QOS gpu_devel" in p.what for p in out)


def test_a_cap_within_the_site_limit_is_silent(monkeypatch):
    assert _problems(Limits(max_gpus=64, max_submit=5000)) == []


def test_no_discovered_limits_is_silent(monkeypatch):
    assert _problems(Limits()) == []


def test_a_scheduler_that_cannot_discover_is_silent(monkeypatch):
    s = Settings.load()
    assert preflight.check_concurrency_caps(s, build_plan(), object()) == []


def test_a_screen_larger_than_maxsubmitjobs_is_reported(monkeypatch):
    """An array costs one submission to make but counts as one job per task."""
    out = _problems(Limits(max_submit=64, sources=("association",)))

    assert any("fold array is up to 128 tasks" in p.what for p in out)


def test_a_stage_that_will_not_run_is_not_reported(monkeypatch):
    """Reporting a GPU cap for a run that stops at triage is noise."""
    s = Settings.load()
    plan = build_plan(stop_after=Stage.TRIAGE)
    out = preflight.check_concurrency_caps(s, plan, _Limited(Limits(max_gpus=1)))

    assert not any("fold" in p.what for p in out)
