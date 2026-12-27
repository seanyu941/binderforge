"""Assemble a run: allocate, decide, write contracts, queue everything, exit.

This is the "Python decides" half. It runs on the login node, where we know
what was asked for, and it produces two things: a run directory full of
contracts, and a set of queued jobs wired together with dependencies. Nothing
here waits for anything.

The function below is deliberately shaped like an HTTP handler -- arguments
in, a result object out, no prompts, no working-directory dependence, no
printing. The CLI does the printing; a future web service would not have to.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from binderforge import ids, records, runs
from binderforge.design import emit, planner
from binderforge.design import known_binder as kb_mod
from binderforge.design.known_binder import KnownBinder
from binderforge.design.scaffold import Scaffold
from binderforge.errors import NotReadyError, UserError
from binderforge.ledger import DesignPlan
from binderforge.preflight import Problem, fatal
from binderforge.schedulers import (
    Dependency,
    DependencyType,
    JobSpec,
    SubmittedJob,
)
from binderforge.settings import Settings
from binderforge.stages import (
    ENVIRONMENT,
    MODAL_DESIGN_SCRIPT,
    SCRIPTS,
    Plan,
    Stage,
)
from binderforge.targets.resolver import Target


@dataclass
class RunRequest:
    """Everything a caller can ask for. One object so the CLI, a test, and a
    future POST body all build the same thing."""
    target: Target
    scaffold: Scaffold | None = None
    n_designs: int = 100
    screen_top: int | None = None
    #: Composition-preserving scrambles folded alongside the designs as a null
    #: arm. Part of the request, not a setting, because it changes the fold
    #: array's size and so has to be known at submit time.
    n_controls: int = 0
    #: The positive control, already resolved. Resolved by the caller rather
    #: than here because a PDB route needs the network, which a compute node
    #: may not have -- so it happens where the target is resolved, at submit,
    #: on a login node. Like the scrambles, it occupies a fold array slot and
    #: so has to be known before the array is sized.
    known_binder: KnownBinder | None = None
    batch_size: int | None = None
    candidates_dir: Path | None = None
    apo: bool = False
    validate: bool = True
    stop_after: Stage | None = None
    force: bool = False
    dry_run: bool = False
    notes: str | None = None


@dataclass
class RunResult:
    run_id: str
    run_dir: Path
    plan: Plan
    jobs: list[SubmittedJob] = field(default_factory=list)
    design_plan: DesignPlan | None = None
    n_candidates_expected: int = 0
    n_controls: int = 0
    n_known: int = 0
    estimate: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    scripts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_dir": str(self.run_dir),
            "stages": [s.value for s in self.plan.stages],
            "skipped": {k.value: v for k, v in self.plan.skipped.items()},
            "jobs": [{"stage": j.name, "job_id": j.job_id, "n_tasks": j.n_tasks}
                     for j in self.jobs],
            "n_designs": self.design_plan.n_designs if self.design_plan else 0,
            "n_candidates_expected": self.n_candidates_expected,
            "n_controls": self.n_controls,
            "n_known": self.n_known,
            "estimate": self.estimate,
            "warnings": self.warnings,
        }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def submit(
    request: RunRequest,
    settings: Settings,
    scheduler,
    *,
    jobs_dir: Path,
    problems: list[Problem] | None = None,
) -> RunResult:
    """Allocate a run and queue its stages. Raises rather than prompting."""
    if problems and fatal(problems):
        raise NotReadyError(
            "environment is not ready", [p.render() for p in fatal(problems)]
        )

    design = request.candidates_dir is None
    if design and request.scaffold is None:
        raise UserError("a scaffold is required unless --candidates is given")
    if not design and not Path(request.candidates_dir).is_dir():
        raise UserError(f"--candidates {request.candidates_dir} is not a directory")

    plan = _build_plan(request, design)
    rd = runs.allocate(settings.paths.runs_dir, request.target.label)
    result = RunResult(run_id=rd.run_id, run_dir=rd.path, plan=plan,
                       warnings=list(request.target.warnings()))

    # -- the shared target record; every later stage reads this ------------
    request.target.write(rd.target_path)

    # -- design planning: N must be known before Slurm sizes the array -----
    screen_top = request.screen_top or settings.triage.screen_top
    n_controls = request.n_controls or settings.triage.n_controls
    result.n_controls = n_controls
    # Written before the array is sized, and read back by triage. One slot:
    # a positive control is a single named sequence, not a population.
    binder = request.known_binder
    n_known = 1 if binder is not None else 0
    result.n_known = n_known
    if binder is not None:
        rd.known_binder_path.parent.mkdir(parents=True, exist_ok=True)
        binder.write(rd.known_binder_path)
        result.warnings.extend(
            kb_mod.warnings_for(binder, request.target.length))
    if design:
        dp = planner.plan_designs(
            run_id=rd.run_id, target=request.target, scaffold=request.scaffold,
            n_designs=request.n_designs,
            batch_size=request.batch_size or settings.design.batch_size,
            force=request.force,
        )
        dp.write(rd.design_plan_path)
        result.design_plan = dp
        result.estimate = planner.estimate(
            dp, max_concurrent=settings.design.max_concurrent,
            cost_note=settings.site.cost_note,
        )
        # Controls are built by triage, from sequences that do not exist yet,
        # but the array is sized now -- so the room for them is reserved here.
        result.n_candidates_expected = (
            min(screen_top, dp.n_designs) + n_controls + n_known)
        if screen_top > dp.n_designs:
            result.warnings.append(
                f"--screen-top {screen_top} exceeds --n {dp.n_designs}; every design "
                "will be folded, which removes the point of the triage stage."
            )
    else:
        cands = emit.candidates_from_fasta_dir(Path(request.candidates_dir))
        # Unlike the design path, these sequences are in hand at submit time,
        # so their controls are built here rather than by triage -- which does
        # not run at all when candidates are supplied.
        if n_controls:
            from binderforge.design import controls as controls_mod

            made, notes = controls_mod.make_controls(
                cands, n_controls, run_id=rd.run_id)
            result.warnings.extend(notes)
            cands = cands + made
        if binder is not None:
            cands = [*cands, kb_mod.as_candidate(binder, rd.run_id)]
        emit.write_candidates(rd.candidates_dir, cands)
        emit.build_ledger(rd.run_id, request.target.id, cands).write(rd.screen_ledger_path)
        result.n_candidates_expected = len(cands)

    if result.n_candidates_expected > settings.fold.max_candidates and not request.force:
        raise UserError(
            f"{result.n_candidates_expected} candidates would be folded, above the "
            f"{settings.fold.max_candidates} limit. Stage 6 dominates the cost of the "
            "whole pipeline -- lower --screen-top, or pass --force."
        )

    # -- contracts ---------------------------------------------------------
    from binderforge.fold import db_fingerprint as db_fingerprint_mod

    # Resolved once, here, and carried in the contract: the stage must key its
    # cache on the same value the submission decided, not re-derive it.
    db_version, db_fingerprint = db_fingerprint_mod.resolve(
        settings.fold.db_version, settings.paths.af3_db_dir, settings.paths.cache_dir / "msa")
    _write_contracts(rd, request, settings, screen_top, design, db_version,
                     n_controls=n_controls, n_known=n_known)

    from binderforge import manifest as manifest_schema
    from binderforge import provenance

    manifest = {
        "schema_version": manifest_schema.SCHEMA_VERSION,
        "run_id": rd.run_id,
        "created_at": _now(),
        "target": request.target.to_dict(),
        "scaffold": request.scaffold.canonical if request.scaffold else None,
        "n_designs": result.design_plan.n_designs if result.design_plan else 0,
        "screen_top": screen_top,
        "stages": [s.value for s in plan.stages],
        "skipped": {k.value: v for k, v in plan.skipped.items()},
        "design_backend": settings.design.backend,
        "scheduler": scheduler.name,
        "settings": settings.describe(),
        "notes": request.notes,
        # What produced the run, not just what it was asked to do: the
        # commit, the environment as imported, the lockfile. See provenance.py.
        "provenance": provenance.collect(
            Path(jobs_dir).resolve().parent,
            af3_model_dir=(settings.paths.af3_model_dir
                           if any(plan.includes(x) for x in (Stage.FOLD, Stage.APO))
                           else None),
            cache=settings.paths.cache_dir / "weights-digests.json",
            deterministic=settings.design.deterministic,
        ) | {"msa_databases": db_fingerprint},
    }
    runs.write_json_atomic(rd.manifest_path, manifest_schema.validate(manifest))

    # -- queue -------------------------------------------------------------
    specs = build_job_specs(rd, plan, settings, jobs_dir=jobs_dir,
                            design_plan=result.design_plan,
                            n_candidates=result.n_candidates_expected)
    if request.dry_run:
        from binderforge.schedulers.slurm_sched import build_script

        result.scripts = {
            s.name: build_script(s, account=settings.cluster.account)
            for s in specs.values()
        }
        return result

    if len(specs) > settings.cluster.max_jobs_per_submit:
        raise UserError(
            f"{len(specs)} jobs would be submitted; the guard is "
            f"{settings.cluster.max_jobs_per_submit}. Fan-out must be arrays."
        )

    # Before the first sbatch, not after. Every stage is queued at once with
    # dependencies, so a rejection partway through leaves the earlier jobs
    # queued against a stage that will never exist.
    _check_cpus_per_gpu(specs, settings.cluster.cpu_per_gpu_limits())

    submitted: dict[Stage, SubmittedJob] = {}
    for stage in plan.stages:
        deps = []
        for edge in plan.dependencies(stage):
            up = submitted.get(edge.upstream)
            if up is None:
                continue
            deps.append(Dependency(
                up.job_id,
                DependencyType.AFTER_OK if edge.require_success else DependencyType.AFTER_ANY,
            ))
        job = scheduler.submit(replace(specs[stage], depends_on=deps))
        submitted[stage] = job
        result.jobs.append(job)

    rd.update_manifest(jobs={j.name: j.job_id for j in result.jobs})
    return result


def _directive(spec: JobSpec, flag: str) -> str | None:
    """The value of ``--flag=value`` in a spec's directives, if present."""
    prefix = f"--{flag}="
    for d in spec.directives:
        if d.startswith(prefix):
            return d[len(prefix):]
    return None


def _gpu_count(gpus: str) -> int:
    """How many GPUs ``--gpus=`` asks for. Accepts "2" and "h200:2"."""
    tail = gpus.rpartition(":")[2]
    return int(tail) if tail.isdigit() else 0


def _check_cpus_per_gpu(specs: dict[Stage, JobSpec], limits: dict[str, int]) -> None:
    """Refuse a request a capped partition would reject.

    The cap is enforced by a submit plugin, so sbatch is the only thing that
    reports it, and it reports it one job at a time. Checking the built
    directives rather than the settings covers every stage -- including the
    Modal proxy, whose resources are a `replace` of another stage's -- and
    cannot drift from the stage graph.
    """
    if not limits:
        return
    bad = []
    for stage, spec in specs.items():
        partition = _directive(spec, "partition")
        limit = limits.get(partition or "")
        if limit is None:
            continue
        gpus = _gpu_count(_directive(spec, "gpus") or "")
        cpus = int(_directive(spec, "cpus-per-task") or 0)
        if gpus and cpus > limit * gpus:
            bad.append(
                f"  {stage.value}: {cpus} CPUs for {gpus} GPU(s) on "
                f"{partition}, which allows {limit} per GPU "
                f"(at most {limit * gpus})")
    if bad:
        raise UserError(
            "these stages request more CPUs than their partition allows, and "
            "sbatch would reject them:\n" + "\n".join(bad)
            + "\nLower the stage's cpus, or ask for more GPUs. For the design "
            "stage:\n  export BINDERFORGE_DESIGN_CPUS=6\nIf the limit itself "
            "is wrong, it comes from cluster.max_cpus_per_gpu in the site "
            "profile."
        )


def _requeue_directives(requeue: bool | None) -> list[str]:
    """What a stage asks of Slurm about being preempted and run again.

    ``--open-mode=append`` always: a requeued job keeps its job id, so its log
    file has the same name, and Slurm's default (truncate) erases the first
    attempt's log -- the one that says why it was stopped. Whether jobs are
    requeued at all is the site's JobRequeue default (docs/sites/) unless the
    profile says otherwise. A requeue is safe because a stopped task records an
    interruption rather than a sticky failure (jobs/_common.sh) and writes its
    output atomically (design/worker.py).
    """
    out = ["--open-mode=append"]
    if requeue is True:
        out.append("--requeue")
    elif requeue is False:
        out.append("--no-requeue")
    return out


def _build_plan(request: RunRequest, design: bool) -> Plan:
    from binderforge.stages import build_plan

    return build_plan(design=design, apo=request.apo, validate=request.validate,
                      stop_after=request.stop_after)


def _write_contracts(rd: runs.RunDir, request: RunRequest, s: Settings,
                     screen_top: int, design: bool, db_version: str = "",
                     *, n_controls: int = 0, n_known: int = 0) -> None:
    common = {
        "BINDERFORGE_RUN_ID": rd.run_id,
        "BINDERFORGE_RUN_DIR": str(rd.path),
        "BINDERFORGE_TARGET_JSON": str(rd.target_path),
        # The interpreter that queued this run, recorded absolutely.
        #
        # Job scripts must not resolve `python` from PATH: Slurm exports the
        # submitting environment by default, so modules loaded on the login
        # node follow the job to the compute node, and an EasyBuild Python
        # module will shadow the intended one -- giving a bare
        # ModuleNotFoundError from an interpreter nobody chose. "Python
        # decides, Bash obeys" applies to *which* Python too.
        "BINDERFORGE_PYTHON": sys.executable,
        # Which jobs/providers/<name>.sh makes software available in the job.
        "BF_PROVIDER": s.cluster.provider,
        # Whether stage programs run as their own Slurm steps (bf_step).
        "BF_SRUN": "1" if s.cluster.srun else "0",
    }
    runs.write_env_file(rd.run_env, records.check_contract('run.env', {
        **common,
        "AF3_MODULE": s.fold.af3_module,
        "AF3_EXEC": s.fold.af3_exec,
        "FOLD_SIF": str(s.fold.sif_path) if s.fold.sif_path else "",
        "AF3_MODEL_DIR": str(s.paths.af3_model_dir),
        "AF3_DB_DIR": str(s.paths.af3_db_dir) if s.paths.af3_db_dir else "",
        "MSA_DB_VERSION": db_version,
        "MSA_CACHE_DIR": str(s.paths.cache_dir / "msa"),
        "MSA_CACHE_LINK": int(s.fold.msa_cache_link),
        # Decided here, at submit, so stages 2 and 5 are told where stage 1's
        # alignment is instead of each rebuilding AF3's naming convention.
        "MSA_DATA_JSON": str(rd.msa_data_json),
    }))
    runs.write_env_file(rd.design_env, records.check_contract('design.env', {
        **common,
        "DESIGN_PLAN_JSON": str(rd.design_plan_path),
        "DESIGN_BACKEND": s.design.backend,
        "DESIGN_ENV_MODE": s.design.env_mode,
        "DESIGN_CONDA_ENV": s.design.conda_env,
        "DESIGN_SIF": str(s.design.sif_path) if s.design.sif_path else "",
        "DESIGN_STEPS": s.design.steps,
        "DESIGN_LEARNING_RATE": s.design.learning_rate,
        "DESIGN_COMPILE": s.design.compile_model,
        "DESIGN_DETERMINISTIC": s.design.deterministic,
        "DESIGN_SCALING_CRITICS": s.design.use_scaling_critics,
        "DESIGN_ENGINE": str(s.design.engine_path) if s.design.engine_path else "",
        "HF_HOME": str(s.paths.hf_home),
        "MODAL_APP_NAME": s.modal.app_name,
        "MODAL_CLS_NAME": s.modal.cls_name,
        "MODAL_ENVIRONMENT_NAME": s.modal.environment_name or "",
        "SCREEN_TOP": screen_top,
        "N_CONTROLS": n_controls,
        "N_KNOWN": n_known,
    }))
    runs.write_env_file(rd.screen_env, records.check_contract('screen.env', {
        **common,
        "AF3_MODULE": s.fold.af3_module,
        "AF3_EXEC": s.fold.af3_exec,
        "FOLD_SIF": str(s.fold.sif_path) if s.fold.sif_path else "",
        "AF3_MODEL_DIR": str(s.paths.af3_model_dir),
        "AF3_DB_DIR": str(s.paths.af3_db_dir) if s.paths.af3_db_dir else "",
        "CANDIDATES_DIR": str(rd.candidates_dir),
        "SCREEN_LEDGER": str(rd.screen_ledger_path),
        "SCREEN_TOP": screen_top,
        "HAVE_DESIGN": design,
    }))


def build_job_specs(rd: runs.RunDir, plan: Plan, s: Settings, *, jobs_dir: Path,
                    design_plan: DesignPlan | None,
                    n_candidates: int) -> dict[Stage, JobSpec]:
    """One JobSpec per stage, without dependencies.

    Pure: no side effects, no scheduler. ``submit`` fills in ``depends_on``
    once it knows the real job ids, so this function is directly testable and
    ``--dry-run`` can render the same objects the scheduler would receive.
    """
    jobs_dir = Path(jobs_dir)
    out: dict[Stage, JobSpec] = {}
    arg = [str(rd.path)]

    def spec(stage: Stage, res, array=None, script_name: str | None = None) -> JobSpec:
        return JobSpec(
            name=f"bforge-{stage.value}-{ids.run_suffix(rd.run_id)}",
            script=jobs_dir / (script_name or SCRIPTS[stage]),
            args=list(arg),
            directives=res.sbatch_directives() + _requeue_directives(s.cluster.requeue),
            array=array,
            log_dir=rd.logs_dir,
            account=s.cluster.account,
            mail_user=s.cluster.mail_user,
            mail_type=s.cluster.mail_type,
        )

    if plan.includes(Stage.MSA):
        out[Stage.MSA] = spec(Stage.MSA, s.fold.msa)
    if plan.includes(Stage.APO):
        out[Stage.APO] = spec(Stage.APO, s.fold.predict)
    if plan.includes(Stage.DESIGN):
        if design_plan is None:
            raise UserError("design stage planned but no design plan was built")
        if s.design.backend == "modal":
            # A 1-CPU proxy job spawns Modal work and waits, so the dependency
            # graph is unchanged and Modal stays an implementation detail.
            # It is a CPU job, so it runs where the site sends CPU work.
            res = replace(s.fold.prepare, time="12:00:00", cpus=2, mem="8G")
            out[Stage.DESIGN] = spec(Stage.DESIGN, res, None, MODAL_DESIGN_SCRIPT)
        else:
            out[Stage.DESIGN] = spec(
                Stage.DESIGN, s.design.resources(),
                (0, design_plan.n_tasks - 1, s.design.max_concurrent),
            )
    if plan.includes(Stage.TRIAGE):
        out[Stage.TRIAGE] = spec(Stage.TRIAGE, s.fold.score)
    if plan.includes(Stage.PREPARE):
        out[Stage.PREPARE] = spec(Stage.PREPARE, s.fold.prepare)
    if plan.includes(Stage.FOLD):
        if n_candidates < 1:
            raise UserError("fold stage planned but zero candidates are expected")
        out[Stage.FOLD] = spec(
            Stage.FOLD, s.fold.fold,
            (0, n_candidates - 1, s.fold.fold.max_concurrent),
        )
    if plan.includes(Stage.SCORE):
        out[Stage.SCORE] = spec(Stage.SCORE, s.fold.score)
    return out


def environment_of(stage: Stage) -> str:
    return ENVIRONMENT[stage]
