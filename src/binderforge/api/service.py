"""Framework-free service layer.

Every operation the CLI performs is a method here: arguments in, a plain dict
out, no printing, no prompting, no working-directory dependence. The CLI is a
thin formatter over this; a FastAPI app would be an equally thin one.

Keeping it framework-free is the point -- importing this must not drag in
typer, fastapi, or torch, so it stays cheap to call from a request handler.

Sketch of the HTTP layer this is shaped for::

    @app.post("/runs")
    def create(body: CreateRun):
        return Service().create_run(**body.model_dump())

    @app.get("/runs/{run_id}")
    def status(run_id: str):
        return Service().run_status(run_id)

Before exposing it: rate-limit the RCSB fetch, cap per-user concurrent jobs
and candidate counts, and run as a service account with its own Slurm
allocation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from binderforge import preflight, runs
from binderforge.design import scaffold as scaffold_mod
from binderforge.errors import NotFoundError
from binderforge.fold import lmod, weights
from binderforge.ledger import DesignPlan, ScreenLedger
from binderforge.pipeline import RunRequest, RunResult, submit
from binderforge.schedulers import SCHEDULERS, detect_scheduler, get_scheduler
from binderforge.settings import Settings
from binderforge.stages import all_stages, parse_stage
from binderforge.targets import resolver

#: jobs/ ships alongside the package; resolved once here so callers need not.
DEFAULT_JOBS_DIR = Path(__file__).resolve().parents[3] / "jobs"


def _summarise_arms(df) -> list[dict]:
    """Per-source summary, so a control arm can be compared with the designs.

    A confidence score means nothing on its own: 0.47 is only informative
    against what the same target and the same amino-acid composition score
    when the residue *order* carries no design. Reporting the arms side by
    side is the whole point of folding controls, so it is computed here rather
    than left to whoever reads the CSV.

    Returns an empty list when there is only one arm -- a comparison of one
    thing against nothing is noise in the output.
    """
    import pandas as pd

    if "source" not in df.columns or df["source"].nunique() < 2:
        return []
    out = []
    for name, group in df.groupby("source", sort=True):
        row = {"source": str(name), "n": len(group)}
        for col in ("interface_iptm", "min_pae_interface"):
            if col not in group.columns:
                continue
            vals = pd.to_numeric(group[col], errors="coerce").dropna()
            if vals.empty:
                continue
            # Best means largest for a confidence, smallest for an error.
            from binderforge.fold.scoring import best_first_is_ascending

            row[f"best_{col}"] = float(
                vals.min() if best_first_is_ascending(col) else vals.max())
            row[f"median_{col}"] = float(vals.median())
        out.append(row)
    return out


@dataclass
class Service:
    settings: Settings = None
    jobs_dir: Path = None
    scheduler_name: str | None = None

    def __post_init__(self):
        self.settings = self.settings or Settings.load()
        self.jobs_dir = Path(self.jobs_dir or DEFAULT_JOBS_DIR)
        self.scheduler_name = self.scheduler_name or self.settings.cluster.scheduler

    # ---------------------------------------------------------------- info
    def vocabulary(self) -> dict:
        return {
            "scaffolds": scaffold_mod.vocabulary(),
            "target_aliases": _alias_rows(),
            "stages": [s.value for s in all_stages()],
            "schedulers": list(SCHEDULERS),
            "design_backends": ["slurm", "modal"],
        }

    def resolve_target(self, spec: str) -> dict:
        t = resolver.resolve(spec)
        return {"target": t.to_dict(), "summary": t.summary(), "warnings": t.warnings()}

    def resolve_known_binder(self, spec: str) -> dict:
        """Resolve a positive control, for showing before a run is queued.

        Separate from ``create_run`` so the CLI can print what it found and
        what worries it, the same way it does for the target, before anything
        is spent. ``create_run`` resolves again; a PDB fetch twice is the same
        trade the target already makes, and the alternative -- threading a
        resolved object through the CLI -- would put network types in the
        argument list of an API that otherwise takes strings.
        """
        from binderforge.design import known_binder as kb_mod

        kb = kb_mod.resolve_known_binder(spec)
        return {"known_binder": kb.to_dict(), "summary": kb.summary()}

    def resolve_scaffold(self, spec: str) -> dict:
        s = scaffold_mod.parse(spec)
        return {
            "canonical": s.canonical, "kind": s.kind, "is_antibody": s.is_antibody,
            "describe": s.describe(),
            "example_prompt": s.sample(0),
        }

    # ------------------------------------------------------------- doctor
    def doctor(self, *, stages: list[str] | None = None) -> dict:
        from binderforge.stages import build_plan

        plan = build_plan()
        if stages:
            wanted = {parse_stage(x) for x in stages}
            plan = build_plan(stop_after=max(wanted, key=lambda s: s.number))
        sched = self._scheduler()
        problems = preflight.run(self.settings, plan, sched, jobs_dir=self.jobs_dir)
        w = weights.locate(self.settings.paths.af3_model_dir)
        s = self.settings
        db, how = lmod.find_db_dir(
            s.paths.af3_db_dir, s.fold.af3_module if s.cluster.provider == "lmod" else "")
        return {
            "scheduler": sched.name,
            "run_root": str(self.settings.paths.runs_dir),
            "af3_weights": {"present": w.present, "path": str(w.path) if w.path else None},
            "af3_db_dir": {"path": str(db) if db else None, "found_via": how},
            "problems": [{"what": p.what, "fix": p.fix, "fatal": p.fatal} for p in problems],
            "ready": not preflight.fatal(problems),
        }

    # ---------------------------------------------------------------- runs
    def create_run(
        self, *, target: str, scaffold: str | None = None, n: int = 100,
        screen_top: int | None = None, n_controls: int | None = None,
        batch_size: int | None = None,
        candidates_dir: str | None = None, apo: bool = False, validate: bool = True,
        stop_after: str | None = None, design_backend: str | None = None,
        force: bool = False, dry_run: bool = False, notes: str | None = None,
        skip_preflight: bool = False, deterministic: bool = False,
        known_binder: str | None = None,
    ) -> RunResult:
        s = self.settings
        if design_backend:
            s = s.with_overrides(design={"backend": design_backend})
        if deterministic:
            # A flag, not a setting override that could be forgotten: it has
            # to reach the contract, and the manifest has to say it was asked
            # for even when the stage it affects does not run.
            s = s.with_overrides(design={"deterministic": True})

        t = resolver.resolve(target)
        sc = scaffold_mod.parse(scaffold) if scaffold and not candidates_dir else None
        kb = None
        if known_binder:
            from binderforge.design import known_binder as kb_mod

            # Resolved here, on whatever machine submits, because the PDB
            # route needs the network and a compute node may not have it.
            kb = kb_mod.resolve_known_binder(known_binder)
        req = RunRequest(
            target=t, scaffold=sc, n_designs=n, screen_top=screen_top,
            n_controls=n_controls or 0, batch_size=batch_size,
            candidates_dir=Path(candidates_dir) if candidates_dir else None,
            apo=apo, validate=validate, known_binder=kb,
            stop_after=parse_stage(stop_after) if stop_after else None,
            force=force, dry_run=dry_run, notes=notes,
        )
        sched = self._scheduler()
        problems = None
        if not skip_preflight:
            from binderforge.stages import build_plan

            plan = build_plan(design=sc is not None, apo=apo, validate=validate,
                              stop_after=req.stop_after)
            problems = preflight.run(s, plan, sched, jobs_dir=self.jobs_dir)
        return submit(req, s, sched, jobs_dir=self.jobs_dir, problems=problems)

    def resume_run(self, run_id: str, *, stage: str | None = None,
                   stop_after: str | None = None, dry_run: bool = False):
        """Re-queue a run's unfinished work.

        Takes no settings overrides: a resumed stage reads the contract its
        siblings read, so the only thing a caller can change is the resources
        the new jobs ask for, which come from this Service's settings.
        """
        from binderforge import resume as resume_mod

        rd = runs.open_run(self.settings.paths.runs_dir, run_id)
        return resume_mod.resume(
            rd, self.settings, self._scheduler(), jobs_dir=self.jobs_dir,
            stop_after=parse_stage(stop_after) if stop_after else None,
            only=parse_stage(stage) if stage else None,
            dry_run=dry_run,
        )

    def resume_plan(self, run_id: str, *, stage: str | None = None,
                    stop_after: str | None = None) -> dict:
        """What a resume would do, without submitting anything."""
        from binderforge import resume as resume_mod

        rd = runs.open_run(self.settings.paths.runs_dir, run_id)
        return resume_mod.plan_resume(
            rd,
            stop_after=parse_stage(stop_after) if stop_after else None,
            only=parse_stage(stage) if stage else None,
        ).to_dict()

    def list_runs(self, limit: int = 25) -> list[dict]:
        out = []
        for rd in runs.list_runs(self.settings.paths.runs_dir, limit=limit):
            try:
                m = rd.read_manifest()
            except NotFoundError:
                m = {}
            out.append({
                "run_id": rd.run_id,
                "created_at": m.get("created_at"),
                "target": (m.get("target") or {}).get("label"),
                "scaffold": m.get("scaffold"),
                "states": rd.all_states(),
            })
        return out

    def run_status(self, run_id: str) -> dict:
        rd = runs.open_run(self.settings.paths.runs_dir, run_id)
        m = rd.read_manifest()
        out = {
            "run_id": rd.run_id,
            "run_dir": str(rd.path),
            "created_at": m.get("created_at"),
            "target": m.get("target"),
            "scaffold": m.get("scaffold"),
            "stages": m.get("stages", []),
            "skipped": m.get("skipped", {}),
            # Corrected below by what the scheduler knows; `markers` keeps
            # what the jobs themselves wrote.
            "states": rd.all_states(),
            "markers": rd.all_states(),
            "failures": {s: rd.failure_reason(s)
                         for s, v in rd.all_states().items() if v == "failed"},
            "jobs": m.get("jobs", {}),
        }
        interrupted = {st: lines for st in out["stages"]
                       if (lines := rd.interruptions(st))}
        if interrupted:
            out["interruptions"] = interrupted
        try:
            plan = DesignPlan.read(rd.design_plan_path)
            out["design"] = {"n_designs": plan.n_designs, "n_tasks": plan.n_tasks}
        except Exception:
            pass
        try:
            lg = ScreenLedger.read(rd.screen_ledger_path)
            out["screen"] = {"n_candidates": lg.n}
        except Exception:
            pass

        job_ids = list((m.get("jobs") or {}).values())
        if job_ids:
            try:
                sched = self._scheduler()
                out["scheduler_states"] = {
                    k: v.value for k, v in sched.states(job_ids).items()
                }
                stage_jobs = {st: jid for st in out["stages"]
                              for name, jid in (m.get("jobs") or {}).items()
                              if f"-{st}-" in name}
                out["states"], notes = runs.reconcile_states(
                    out["markers"], stage_jobs, out["scheduler_states"])
                for st, note in notes.items():
                    if out["states"][st] == "failed" and st not in out["failures"]:
                        why = [note, *interrupted.get(st, [])]
                        out["failures"][st] = "\n".join(why)
                if notes:
                    out["corrections"] = notes
                if hasattr(sched, "details"):
                    out["scheduler_detail"] = sched.details(job_ids)
                # Why anything still queued has not started. Separate from
                # `details`, which reads sacct: sacct says PENDING and stops,
                # and the reason lives only in squeue.
                if hasattr(sched, "pending"):
                    out["scheduler_pending"] = sched.pending(job_ids)
            except Exception as e:
                out["scheduler_states_error"] = f"{type(e).__name__}: {e}"

        report = rd.results_dir / "report.json"
        if report.exists():
            import json

            out["report"] = json.loads(report.read_text())
        return out

    def run_results(self, run_id: str, top: int = 20) -> dict:
        import pandas as pd

        rd = runs.open_run(self.settings.paths.runs_dir, run_id)
        path = rd.results_dir / "scores.csv"
        if not path.exists():
            raise NotFoundError(
                f"{run_id}: no scores.csv yet. Stage 7 has not run -- check "
                "`binderforge status` first."
            )
        df = pd.read_csv(path)
        return {"run_id": run_id, "n": len(df),
                "arms": _summarise_arms(df),
                "rows": df.head(top).to_dict("records")}

    def cancel_run(self, run_id: str) -> dict:
        rd = runs.open_run(self.settings.paths.runs_dir, run_id)
        m = rd.read_manifest()
        sched = self._scheduler()
        cancelled = []
        for name, jid in (m.get("jobs") or {}).items():
            try:
                sched.cancel(jid)
                cancelled.append(name)
            except Exception:
                continue
        return {"run_id": run_id, "cancelled": cancelled}

    # ------------------------------------------------------------ internal
    def _scheduler(self):
        name = self.scheduler_name
        if name == "auto":
            name = detect_scheduler()
        kw: dict[str, Any] = {}
        if name == "slurm":
            kw = {
                "account": self.settings.cluster.account,
                "mail_user": self.settings.cluster.mail_user,
                "mail_type": self.settings.cluster.mail_type,
                "login_hint": self.settings.site.login_hint,
                "account_hint": self.settings.site.account_hint,
            }
        elif name in ("kubernetes", "k8s"):
            k = self.settings.kubernetes
            kw = {
                "api_url": k.api_url, "namespace": k.namespace, "image": k.image,
                "design_image": k.design_image, "fold_image": k.fold_image,
                "image_pull_policy": k.image_pull_policy, "pvc": k.pvc,
                "mount_path": k.mount_path, "jobs_dir": k.jobs_dir,
                "root": self.settings.paths.root,
                "af3_db": (k.af3_db_pvc, Path(self.settings.paths.af3_db_dir).as_posix()
                           if self.settings.paths.af3_db_dir else ""),
                "af3_model": (k.af3_model_pvc,
                              Path(self.settings.paths.af3_model_dir).as_posix()
                              if self.settings.paths.af3_model_dir else ""),
            }
        return get_scheduler(name, **kw)


def _alias_rows() -> list[dict]:
    from binderforge.targets import aliases

    return [
        {"name": a.name, "pdb_id": a.pdb_id, "entity": a.entity, "note": a.note}
        for a in sorted(aliases.ALIASES.values(), key=lambda x: x.name)
    ]
