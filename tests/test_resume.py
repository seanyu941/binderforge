"""Re-queueing what a run has not finished, and nothing it has.

The acceptance this file exists for, from the plan: *resume on a deliberately
failed array re-queues only the missing indices.* Stage 6 dominates the cost of
a run, so a run that died with 126 of 128 folds done has already spent nearly
all of its bill; re-running it from the top spends that bill again to
recompute results sitting in the run directory.

Four properties carry it, and each has a way of going silently wrong:

* only the unfinished indices are asked for -- and they are the **original**
  indices, because a task reads its work from the ledger by position;
* a stage that finished is not re-queued, but anything *downstream* of a stage
  being redone is, because its input is about to change;
* no contract is rewritten. ``design.env`` and ``screen.env`` are written once
  at submit and never edited, and a resumed stage reads the same file its
  siblings read;
* the first attempt's job ids survive in the manifest, because that is how
  ``sacct`` is asked what the earlier attempt cost.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from binderforge import resume as resume_mod
from binderforge import runs
from binderforge.schedulers.protocol import SubmittedJob
from binderforge.settings import Settings
from binderforge.stages import Stage

pytestmark = pytest.mark.unit

JOBS = Path(__file__).resolve().parents[1] / "jobs"


class _Recording:
    """Captures JobSpecs and submits nothing."""
    name = "recording"

    def __init__(self):
        self.specs = []

    def submit(self, spec):
        self.specs.append(spec)
        return SubmittedJob(job_id=f"r{len(self.specs)}", name=spec.name,
                            n_tasks=spec.n_tasks)

    def preflight(self):
        return []

    def states(self, job_ids):
        return {}


def _target():
    from binderforge.targets.resolver import Target

    return Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                  source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)


@pytest.fixture
def run(tmp_path):
    """A submitted run, with its plan and ledgers on disk. Nothing has run."""
    from binderforge import pipeline
    from binderforge.design.scaffold import parse as parse_scaffold

    settings = Settings.load(site="local").with_overrides(
        paths={"root": tmp_path / "root"}, cluster={"provider": "path"})
    result = pipeline.submit(
        pipeline.RunRequest(target=_target(),
                            scaffold=parse_scaffold("90aa minibinder"),
                            n_designs=12, screen_top=6, batch_size=4),
        settings, _Recording(), jobs_dir=JOBS)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    return rd, settings


def _finish(rd, stage: Stage, n: int, failed=()):
    """Mark a whole array done, except the indices in `failed`."""
    for i in range(n):
        if i in failed:
            rd.mark_task(stage.value, i, runs.FAILED, "node died")
        else:
            rd.mark_task(stage.value, i, runs.OK)
    rd.mark(stage.value, runs.FAILED if failed else runs.OK)


def _fold_ready(rd):
    """Put a screen ledger on disk, as triage would, so fold has a size."""
    from binderforge.ledger import Candidate, ScreenLedger

    led = ScreenLedger(
        run_id=rd.run_id, target_id="rcsb:1mkc:1",
        entries=[Candidate(f"d_x_s00_{i:03d}", "DDEECCGGAAWWYY", "design")
                 for i in range(6)])
    led.write(rd.screen_ledger_path)
    for st in (Stage.MSA, Stage.TRIAGE, Stage.PREPARE):
        rd.mark(st.value, runs.OK)
    _finish(rd, Stage.DESIGN, 3)
    return led.n


# ------------------------------------------------------------ the decision

def test_a_finished_run_has_nothing_to_resume(run):
    rd, _ = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n)
    rd.mark(Stage.SCORE.value, runs.OK)
    rd.mark(Stage.APO.value, runs.OK)

    plan = resume_mod.plan_resume(rd)
    assert plan.nothing_to_do
    assert {s.action for s in plan.stages} == {"skip"}


def test_only_the_unfinished_fold_tasks_are_re_queued(run):
    """The acceptance."""
    rd, _ = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2, 5})

    plan = resume_mod.plan_resume(rd)
    fold = next(s for s in plan.stages if s.stage is Stage.FOLD)
    assert fold.action == "rerun-tasks"
    assert fold.indices == (2, 5), "not 0..5 -- four folds are already paid for"
    assert fold.n_total == n


def test_a_task_that_never_started_counts_as_unfinished(run):
    """After a cancel, most indices have no marker at all -- the common case,
    and the one markers alone cannot report."""
    rd, _ = run
    _fold_ready(rd)
    rd.mark_task(Stage.FOLD.value, 0, runs.OK)
    rd.mark_task(Stage.FOLD.value, 1, runs.OK)
    rd.mark(Stage.FOLD.value, runs.RUNNING)

    fold = next(s for s in resume_mod.plan_resume(rd).stages
                if s.stage is Stage.FOLD)
    assert fold.indices == (2, 3, 4, 5)


def test_a_stage_downstream_of_a_redo_runs_again(run):
    """Score read a fold directory that is about to gain two more results."""
    rd, _ = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})
    rd.mark(Stage.SCORE.value, runs.OK)

    plan = resume_mod.plan_resume(rd)
    score = next(s for s in plan.stages if s.stage is Stage.SCORE)
    assert score.runs_again
    assert "upstream" in score.reason


def test_a_stage_upstream_of_a_redo_is_left_alone(run):
    """The MSA cost CPU hours and has not changed."""
    rd, _ = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})

    plan = resume_mod.plan_resume(rd)
    for st in (Stage.MSA, Stage.TRIAGE, Stage.PREPARE, Stage.DESIGN):
        assert not next(s for s in plan.stages if s.stage is st).runs_again


def test_design_resumes_by_task_too(run):
    rd, _ = run
    rd.mark(Stage.MSA.value, runs.OK)
    _finish(rd, Stage.DESIGN, 3, failed={1})

    plan = resume_mod.plan_resume(rd)
    design = next(s for s in plan.stages if s.stage is Stage.DESIGN)
    assert design.action == "rerun-tasks" and design.indices == (1,)
    assert next(s for s in plan.stages if s.stage is Stage.TRIAGE).runs_again


def test_a_stage_that_never_started_is_rerun_whole(run):
    rd, _ = run
    plan = resume_mod.plan_resume(rd)
    msa = next(s for s in plan.stages if s.stage is Stage.MSA)
    assert msa.action == "rerun" and "not started" in msa.reason


def test_a_stale_stage_marker_is_repaired_not_recomputed(run):
    """Every task succeeded but the stage marker still says failed -- the
    usual cause being an earlier resume, whose retried task wrote `ok` and had
    it refused by the sticky rule. Re-running 128 folds to rewrite one marker
    file is the expense this whole feature avoids."""
    rd, settings = run
    n = _fold_ready(rd)
    for i in range(n):
        rd.mark_task(Stage.FOLD.value, i, runs.OK)
    rd.mark(Stage.FOLD.value, runs.FAILED, "task 2 died")

    plan = resume_mod.plan_resume(rd)
    fold = next(s for s in plan.stages if s.stage is Stage.FOLD)
    assert fold.action == "repair"
    assert not fold.runs_again

    sched = _Recording()
    result = resume_mod.resume(rd, settings, sched, jobs_dir=JOBS)
    assert result.repaired == [Stage.FOLD.value]
    assert rd.stage_state(Stage.FOLD.value) == runs.OK
    assert "repaired by resume" in (rd.path / "status" / "fold.ok").read_text()
    assert not any("-fold-" in s.name for s in sched.specs), \
        "a marker is rewritten, not recomputed"


def test_a_repair_does_not_dirty_the_stages_after_it(run):
    """Nothing downstream has a changed input: the results were always there."""
    rd, _ = run
    n = _fold_ready(rd)
    for i in range(n):
        rd.mark_task(Stage.FOLD.value, i, runs.OK)
    rd.mark(Stage.FOLD.value, runs.FAILED)
    rd.mark(Stage.SCORE.value, runs.OK)

    plan = resume_mod.plan_resume(rd)
    assert not next(s for s in plan.stages if s.stage is Stage.SCORE).runs_again


def test_a_dry_run_repairs_nothing(run):
    """--dry-run promises to change nothing, and a marker is a change."""
    rd, settings = run
    n = _fold_ready(rd)
    for i in range(n):
        rd.mark_task(Stage.FOLD.value, i, runs.OK)
    rd.mark(Stage.FOLD.value, runs.FAILED)

    resume_mod.resume(rd, settings, _Recording(), jobs_dir=JOBS, dry_run=True)
    assert rd.stage_state(Stage.FOLD.value) == runs.FAILED


def test_stage_forces_one_stage_whatever_its_markers_say(run):
    """The escape hatch for the case above, and for anything else the markers
    cannot see."""
    rd, _ = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n)
    rd.mark(Stage.SCORE.value, runs.OK)

    plan = resume_mod.plan_resume(rd, only=Stage.SCORE)
    assert next(s for s in plan.stages if s.stage is Stage.SCORE).runs_again
    assert all(not s.runs_again for s in plan.stages if s.stage is not Stage.SCORE)


def test_stop_after_queues_nothing_later(run):
    rd, _ = run
    plan = resume_mod.plan_resume(rd, stop_after=Stage.TRIAGE)
    later = [s for s in plan.stages if s.stage.number > Stage.TRIAGE.number]
    assert later and all(not s.runs_again for s in later)


# ------------------------------------------------------------ the submission

def test_the_resubmitted_array_asks_for_the_original_indices(run):
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2, 5})

    sched = _Recording()
    result = resume_mod.resume(rd, settings, sched, jobs_dir=JOBS)
    fold = next(s for s in sched.specs if "-fold-" in s.name)
    assert fold.array_indices == (2, 5)
    assert fold.array is None, "the dense range must be dropped, not overridden"
    assert fold.array_spec().startswith("2,5")
    assert result.jobs


def test_the_resubmitted_array_keeps_its_throttle(run):
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={0, 1, 2, 3})

    sched = _Recording()
    resume_mod.resume(rd, settings, sched, jobs_dir=JOBS)
    fold = next(s for s in sched.specs if "-fold-" in s.name)
    assert fold.concurrency == settings.fold.fold.max_concurrent


def test_only_the_stages_that_need_it_are_submitted(run):
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})

    sched = _Recording()
    resume_mod.resume(rd, settings, sched, jobs_dir=JOBS)
    names = [s.name for s in sched.specs]
    assert len(names) == 2, names
    assert any("-fold-" in x for x in names) and any("-score-" in x for x in names)
    assert not any("-msa-" in x or "-design-" in x for x in names)


def test_score_waits_for_the_refold(run):
    """afterany, as the first submission used: two dead tasks must not hide
    the results of the rest."""
    from binderforge.schedulers.protocol import DependencyType

    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})

    sched = _Recording()
    resume_mod.resume(rd, settings, sched, jobs_dir=JOBS)
    fold = next(s for s in sched.specs if "-fold-" in s.name)
    score = next(s for s in sched.specs if "-score-" in s.name)
    assert [d.job_id for d in score.depends_on] == ["r1"]
    assert score.depends_on[0].kind is DependencyType.AFTER_ANY
    assert not fold.depends_on, "prepare is finished; there is nothing to wait for"


def test_a_stale_failure_is_cleared_before_the_retry(run):
    """The stage marker is sticky, so a retried task's `bf_mark fold ok` is
    refused while the old `failed` is still there -- a resume that fixed
    everything would leave the run reporting FAILED forever."""
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})
    assert rd.stage_state(Stage.FOLD.value) == runs.FAILED

    resume_mod.resume(rd, settings, _Recording(), jobs_dir=JOBS)
    assert rd.stage_state(Stage.FOLD.value) == runs.RUNNING
    assert "re-queued by resume" in (rd.path / "status" / "fold.running").read_text()


def test_the_failed_task_marker_survives_until_the_retry_runs(run):
    """Only the STAGE verdict is void. The task's own record is what the
    retry will overwrite when it succeeds, and until then it is the truth."""
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})

    resume_mod.resume(rd, settings, _Recording(), jobs_dir=JOBS)
    assert rd.task_states(Stage.FOLD.value)[2] == runs.FAILED


def test_no_contract_is_rewritten(run):
    """The preserve-list item this feature is most able to break."""
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
              for p in (rd.run_env, rd.design_env, rd.screen_env) if p.exists()}
    assert before, "the fixture must have written contracts for this to mean anything"

    resume_mod.resume(rd, settings, _Recording(), jobs_dir=JOBS)
    after = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
             for p in (rd.run_env, rd.design_env, rd.screen_env) if p.exists()}
    assert after == before


def test_the_first_attempts_job_ids_survive(run):
    """They are how `sacct` is asked what the first attempt cost."""
    rd, settings = run
    n = _fold_ready(rd)
    rd.update_manifest(jobs={"bforge-fold-abcd1234": "111", "bforge-score-abcd1234": "222"})
    _finish(rd, Stage.FOLD, n, failed={2})

    resume_mod.resume(rd, settings, _Recording(), jobs_dir=JOBS)
    jobs = rd.read_manifest()["jobs"]
    assert jobs["bforge-fold-abcd1234"] == "111"
    assert jobs["bforge-score-abcd1234"] == "222"
    assert len(jobs) == 4, "and the new ones are added beside them"


def test_a_finished_run_submits_nothing(run):
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n)
    for st in (Stage.SCORE, Stage.APO):
        rd.mark(st.value, runs.OK)

    sched = _Recording()
    result = resume_mod.resume(rd, settings, sched, jobs_dir=JOBS)
    assert sched.specs == []
    assert result.jobs == []
    assert result.plan.nothing_to_do


def test_dry_run_submits_nothing_and_renders_the_scripts(run):
    rd, settings = run
    n = _fold_ready(rd)
    _finish(rd, Stage.FOLD, n, failed={2})

    sched = _Recording()
    result = resume_mod.resume(rd, settings, sched, jobs_dir=JOBS, dry_run=True)
    assert sched.specs == []
    assert result.scripts
    assert any("--array=2" in t for t in result.scripts.values())


# ------------------------------------------------------------------ sizes

def test_the_fold_array_size_comes_from_the_ledger_not_the_settings(run):
    """The array that ran is the one resume has to match. screen_top is what
    was asked for; the ledger is what triage actually produced."""
    rd, _ = run
    assert resume_mod.array_size(rd, Stage.FOLD) == 0, "no ledger yet"
    n = _fold_ready(rd)
    assert resume_mod.array_size(rd, Stage.FOLD) == n


def test_the_design_array_size_comes_from_the_plan(run):
    rd, _ = run
    assert resume_mod.array_size(rd, Stage.DESIGN) == 3, "12 designs / 4 per task"


def test_fold_before_triage_is_rerun_whole_not_by_task(run):
    """Without a ledger the candidates are not decided, so there are no
    indices to be selective about."""
    rd, _ = run
    rd.mark(Stage.MSA.value, runs.OK)
    _finish(rd, Stage.DESIGN, 3)
    rd.mark(Stage.TRIAGE.value, runs.FAILED)

    fold = next(s for s in resume_mod.plan_resume(rd).stages
                if s.stage is Stage.FOLD)
    assert fold.action == "rerun"
