"""Re-queue what a run has not finished, and nothing it has.

The cost of this pipeline is almost entirely stage 6: one AF3 fold per
candidate, on a GPU, for as long as it takes. A run that dies with 126 of 128
folds done has already spent nearly all of its bill, and re-running it from the
top spends that bill again to recompute results that are sitting in the run
directory.

So resume works out what is missing and asks for exactly that:

* a stage marked ``ok`` is not re-queued;
* an array stage with per-task markers is re-queued as a **sparse array** over
  the indices that recorded no success -- see ``JobSpec.array_indices``;
* every stage downstream of one being redone is re-queued whole, because its
  input is about to change.

Two things it deliberately does not do.

**It never rewrites a contract.** ``design.env`` and ``screen.env`` are written
once at submit time and never edited; that is the invariant the whole pipeline
rests on, and a resumed stage reads the same contract its siblings read. The
corollary is that resume cannot change what a stage *does* -- only run it
again.

**It does not re-plan.** The design plan and the screen ledger are read as
they are. A task's work follows from its index, so the array a resume submits
must cover the original indices; re-queueing index 7 as task 0 would fold the
wrong candidate.

Resources, by contrast, come from the settings in force *now*, not from the
manifest. That is a deliberate difference and usually the point: the common
reason a fold task dies is memory, and raising ``BINDERFORGE_FOLD_MEM`` and
resuming is how it gets fixed. ``resume`` reports the resources it will use so
the difference is visible rather than discovered.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
from pathlib import Path

from binderforge import runs
from binderforge.errors import StateError, UserError
from binderforge.ledger import DesignPlan, ScreenLedger
from binderforge.schedulers.protocol import (
    Dependency,
    DependencyType,
    JobSpec,
    SubmittedJob,
)
from binderforge.settings import Settings
from binderforge.stages import Stage, build_plan, parse_stage

#: Stages that fan out, and where their size is recorded. A stage absent from
#: here is a single job: it is either done or it is re-run whole.
ARRAY_STAGES = (Stage.DESIGN, Stage.FOLD)


@dataclass
class StagePlan:
    """What resume intends to do about one stage."""
    stage: Stage
    action: str                      #: skip | repair | rerun | rerun-tasks
    reason: str = ""
    indices: tuple[int, ...] = ()    #: for rerun-tasks: the original indices
    n_total: int = 0                 #: the array's full size, for context

    @property
    def runs_again(self) -> bool:
        return self.action in ("rerun", "rerun-tasks")

    @property
    def repairs_marker(self) -> bool:
        return self.action == "repair"

    def describe(self) -> str:
        if self.action == "skip":
            return f"{self.stage.value:<8} skip      {self.reason}"
        if self.action == "repair":
            return f"{self.stage.value:<8} repair    {self.reason}"
        if self.action == "rerun-tasks":
            shown = ",".join(str(i) for i in self.indices[:8])
            more = f" (+{len(self.indices) - 8} more)" if len(self.indices) > 8 else ""
            return (f"{self.stage.value:<8} {len(self.indices)} of {self.n_total} "
                    f"tasks  {shown}{more}")
        return f"{self.stage.value:<8} rerun     {self.reason}"


@dataclass
class ResumePlan:
    """The whole decision, before anything is submitted."""
    run_id: str
    run_dir: Path
    stages: list[StagePlan] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def nothing_to_do(self) -> bool:
        return not any(s.runs_again or s.repairs_marker for s in self.stages)

    @property
    def nothing_to_queue(self) -> bool:
        return not any(s.runs_again for s in self.stages)

    def describe(self) -> list[str]:
        return [s.describe() for s in self.stages]

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "nothing_to_do": self.nothing_to_do,
            "stages": [
                {"stage": s.stage.value, "action": s.action, "reason": s.reason,
                 "indices": list(s.indices), "n_total": s.n_total}
                for s in self.stages
            ],
            "warnings": self.warnings,
        }


@dataclass
class ResumeResult:
    plan: ResumePlan
    jobs: list[SubmittedJob] = field(default_factory=list)
    scripts: dict[str, str] = field(default_factory=dict)
    #: Stages whose marker was corrected rather than re-run.
    repaired: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            **self.plan.to_dict(),
            "repaired": self.repaired,
            "jobs": [{"stage": j.name, "job_id": j.job_id, "n_tasks": j.n_tasks}
                     for j in self.jobs],
        }


def array_size(rd: runs.RunDir, stage: Stage) -> int:
    """How many tasks this stage's array had. 0 if that cannot be known yet.

    Read from the ledger the stage itself was sized against, never recomputed
    from settings -- the array that ran is the one resume has to match.
    """
    if stage is Stage.DESIGN:
        try:
            return DesignPlan.read(rd.design_plan_path).n_tasks
        except Exception:
            return 0
    if stage is Stage.FOLD:
        try:
            return ScreenLedger.read(rd.screen_ledger_path).n
        except Exception:
            # Triage has not written it, so the candidates are not decided and
            # there is nothing to resume selectively.
            return 0
    return 0


def plan_resume(rd: runs.RunDir, *, stop_after: Stage | None = None,
                only: Stage | None = None) -> ResumePlan:
    """Decide, from the run directory alone, what has to run again.

    Pure apart from reading the run: no scheduler, no submission, so
    ``--dry-run`` shows exactly what a real resume would do.
    """
    m = rd.read_manifest()
    recorded = [parse_stage(s) for s in m.get("stages", [])]
    if not recorded:
        raise StateError(f"{rd.run_id}: the manifest records no stages to resume")

    out = ResumePlan(run_id=rd.run_id, run_dir=rd.path)
    states = rd.all_states()
    # Once one stage has to run again, everything after it does too: its input
    # is about to change. Tracked as a latch rather than decided per stage.
    downstream_dirty = False

    for stage in recorded:
        if stop_after is not None and stage.number > stop_after.number:
            out.stages.append(StagePlan(stage, "skip", "past --stop-after"))
            continue
        if only is not None and stage is not only:
            out.stages.append(StagePlan(stage, "skip", f"not --stage {only.value}"))
            continue

        state = states.get(stage.value)
        if state == runs.OK and not downstream_dirty and only is None:
            out.stages.append(StagePlan(stage, "skip", "already ok"))
            continue

        if downstream_dirty and state == runs.OK:
            out.stages.append(StagePlan(
                stage, "rerun", "an upstream stage is being redone"))
            continue

        n = array_size(rd, stage) if stage in ARRAY_STAGES else 0
        if n:
            missing = rd.unfinished_tasks(stage.value, n)
            if not missing:
                # Every task recorded success, but the stage marker says
                # otherwise. The usual cause is a resume: the retried task
                # wrote `ok` and the sticky rule refused it, because an older
                # `failed` from the attempt before was still there.
                #
                # The stage marker is a summary of its tasks, so once every
                # task has succeeded the summary is simply stale. Repair it
                # rather than recompute: re-running 128 folds to rewrite one
                # marker file is the expense this whole feature avoids, and
                # leaving it alone would make `status` report a finished run
                # as FAILED forever and every later resume propose the same
                # no-op.
                #
                # Stickiness is not being broken here. That rule protects a
                # marker from a CONCURRENT sibling, which cannot know what the
                # others did; this runs afterwards, from outside, with every
                # task's outcome in hand.
                out.stages.append(StagePlan(
                    stage, "repair",
                    f"all {n} tasks succeeded; the stage marker says "
                    f"{state or 'nothing'}", n_total=n))
                continue
            out.stages.append(StagePlan(stage, "rerun-tasks",
                                        f"{len(missing)} of {n} unfinished",
                                        tuple(missing), n))
            downstream_dirty = True
            continue

        out.stages.append(StagePlan(
            stage, "rerun", f"state is {state or 'not started'}"))
        downstream_dirty = True

    return out


def resume(
    rd: runs.RunDir,
    settings: Settings,
    scheduler,
    *,
    jobs_dir: Path,
    stop_after: Stage | None = None,
    only: Stage | None = None,
    dry_run: bool = False,
) -> ResumeResult:
    """Queue the missing work. Raises rather than prompting."""
    from binderforge.pipeline import build_job_specs

    plan = plan_resume(rd, stop_after=stop_after, only=only)
    result = ResumeResult(plan=plan)
    if plan.nothing_to_do:
        return result

    # Stale stage markers first. Skipped on a dry run: --dry-run promises to
    # change nothing, and a repaired marker is a change to the run.
    if not dry_run:
        for sp in plan.stages:
            if sp.repairs_marker:
                rd.mark(sp.stage.value, runs.OK,
                        f"repaired by resume: all {sp.n_total} tasks "
                        "had succeeded")
                result.repaired.append(sp.stage.value)

    if plan.nothing_to_queue:
        return result

    m = rd.read_manifest()
    design_plan = None
    with contextlib.suppress(Exception):
        design_plan = DesignPlan.read(rd.design_plan_path)
    n_candidates = array_size(rd, Stage.FOLD) or int(m.get("screen_top") or 0) or 1

    # The stage graph the run was submitted with, so dependencies between the
    # stages being redone are the same edges as the first time.
    recorded = {parse_stage(s) for s in m.get("stages", [])}
    full = build_plan(
        design=Stage.DESIGN in recorded,
        apo=Stage.APO in recorded,
        validate=Stage.FOLD in recorded,
    )
    specs = build_job_specs(rd, full, settings, jobs_dir=jobs_dir,
                            design_plan=design_plan, n_candidates=n_candidates)

    wanted = {sp.stage: sp for sp in plan.stages if sp.runs_again}
    to_submit: dict[Stage, JobSpec] = {}
    for stage, sp in wanted.items():
        if stage not in specs:
            raise UserError(
                f"{stage.value} has to run again but the run's plan has no job "
                "for it; this run cannot be resumed automatically."
            )
        spec = specs[stage]
        if sp.action == "rerun-tasks":
            # A sparse array over the ORIGINAL indices. `array` and
            # `array_indices` are mutually exclusive, so the dense range the
            # first submission used is dropped, not overridden.
            spec = replace(spec, array=None, array_indices=sp.indices,
                           array_concurrency=spec.concurrency)
        to_submit[stage] = spec

    if dry_run:
        from binderforge.schedulers.slurm_sched import build_script

        result.scripts = {
            s.name: build_script(s, account=settings.cluster.account)
            for s in to_submit.values()
        }
        return result

    # The previous attempt's verdict is void for a stage about to run again,
    # so its sticky `failed` is cleared and replaced with `running`.
    #
    # This is not optional tidying. The marker is sticky, so a retried task's
    # `bf_mark <stage> ok` is refused while an older `failed` sits there -- a
    # resume that fixed everything would leave the run reporting FAILED
    # forever. Clearing it here is safe for the reason the sticky rule does not
    # cover: this runs from outside, before the new attempt starts, not from
    # one task that cannot know what its siblings did.
    for stage in to_submit:
        rd.mark(stage.value, runs.RUNNING, "re-queued by resume")

    submitted: dict[Stage, SubmittedJob] = {}
    for stage in full.stages:
        if stage not in to_submit:
            continue
        deps = []
        for edge in full.dependencies(stage):
            up = submitted.get(edge.upstream)
            if up is None:
                # The upstream stage is not being redone, so it is already
                # finished -- there is nothing to wait for.
                continue
            deps.append(Dependency(
                up.job_id,
                DependencyType.AFTER_OK if edge.require_success
                else DependencyType.AFTER_ANY,
            ))
        job = scheduler.submit(replace(to_submit[stage], depends_on=deps))
        submitted[stage] = job
        result.jobs.append(job)

    # Appended, not replaced: the first submission's job ids are how `sacct`
    # is asked what the earlier attempt cost, and a resume does not make that
    # history untrue.
    jobs = dict(m.get("jobs") or {})
    for j in result.jobs:
        jobs[f"{j.name}-resume{len(jobs)}"] = j.job_id
    rd.update_manifest(jobs=jobs)
    return result
