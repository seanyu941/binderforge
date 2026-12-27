"""Status, results, listing, cancellation."""

from __future__ import annotations

import typer

from binderforge.api import Service
from binderforge.errors import BinderforgeError
from binderforge.units import is_missing, parse_size

_GLYPH = {"ok": "OK", "failed": "FAIL", "running": "..", None: "--"}

#: Mirrors jobs/_common.sh. Kept in sync by tests/test_resource_limits.py so that
#: `sacct ... ExitCode` is readable without opening a log.
_EXIT_HINTS = {
    "64": "bad arguments to the job script",
    "65": "a contract file was missing from the run directory",
    "69": "an environment could not be loaded (conda env, cluster module, interpreter)",
    "70": "the stage's own program failed -- the traceback is in this stage's log",
    "78": "the run is configured inconsistently",
    "137": "killed (SIGKILL) -- usually out of memory, or scancel",
    "143": "terminated (SIGTERM) -- usually the Slurm time limit",
}


def status(
    run_id: str = typer.Argument(..., help="Run id from `binderforge run`."),
    json_out: bool = typer.Option(False, "--json"),
):
    """Where is my run?"""
    from binderforge.cli.app import echo_json

    try:
        out = Service().run_status(run_id)
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None
    if json_out:
        echo_json(out)
        return

    tgt = out.get("target") or {}
    typer.echo(f"{out['run_id']}   {tgt.get('label', '?')}  {out.get('scaffold') or ''}")
    typer.echo("")
    states = out.get("states", {})
    sched = out.get("scheduler_states", {})
    jobs = out.get("jobs", {})
    for stage in out.get("stages", []):
        marker = _GLYPH.get(states.get(stage), "--")
        jid = next((v for k, v in jobs.items() if f"-{stage}-" in k), "")
        sstate = sched.get(jid, "")
        colour = {"OK": typer.colors.GREEN, "FAIL": typer.colors.RED}.get(marker)
        typer.secho(f"  {marker:<5} {stage:<9} {jid:<10} {sstate}", fg=colour)
    for stage, why in (out.get("skipped") or {}).items():
        typer.echo(f"  --    {stage:<9} skipped: {why}")

    # What Slurm knows about a stage that could not report on itself.
    # Three situations, and conflating them sends you to the wrong place:
    #   * tasks still queued or running        -> progress, not a failure
    #   * every task finished, marker running  -> killed by something untrappable
    #   * some tasks failed, all finished      -> a plain failure
    detail = out.get("scheduler_detail") or {}
    for stage in out.get("stages", []):
        jid = next((v for k, v in jobs.items() if f"-{stage}-" in k), None)
        info = detail.get(jid) if jid else None
        if not info:
            continue

        counts = info.get("task_states") or {}
        n_tasks = int(info.get("n_tasks") or 1)
        n_failed = int(info.get("n_failed") or 0)
        raw = str(info.get("state") or "")
        # Tolerate a minimal payload: an older scheduler, or a caller that
        # sends only what it has.
        terminal = info.get("all_terminal")
        if terminal is None:
            terminal = raw in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                               "OUT_OF_MEMORY", "NODE_FAIL", "BOOT_FAIL")
        if not n_failed and raw in ("FAILED", "OUT_OF_MEMORY", "TIMEOUT"):
            n_failed = 1

        if n_failed and not terminal:
            typer.echo("")
            typer.secho(f"  {stage}: {n_failed} of {n_tasks} tasks have failed so far "
                        "(the rest are still going)", fg=typer.colors.YELLOW)
            _diagnose(info, stage, out, raw)
        elif states.get(stage) == "running" and terminal:
            typer.echo("")
            typer.secho(f"  {stage} ended without reporting:", fg=typer.colors.RED)
            line = f"    slurm state: {raw}"
            if counts:
                line += f"   tasks: {counts}"
            typer.echo(line)
            _diagnose(info, stage, out, raw)
        elif n_failed and terminal:
            typer.echo("")
            typer.secho(f"  {stage}: {n_failed} of {n_tasks} tasks failed",
                        fg=typer.colors.YELLOW)
            _diagnose(info, stage, out, raw)

    _report_queued(out, jobs)

    failures = out.get("failures") or {}
    if failures:
        typer.echo("")
        for stage, reason in failures.items():
            typer.secho(f"  {stage} failed:", fg=typer.colors.RED)
            for line in (reason or "no reason recorded").splitlines():
                typer.echo(f"    {line}")
            jid = next((v for k, v in jobs.items() if f"-{stage}-" in k), None)
            info = detail.get(jid) if jid else None
            code = (info or {}).get("exit_code", "")
            hint = _EXIT_HINTS.get(code.split(":")[0])
            if hint:
                typer.echo(f"    exit {code.split(':')[0]}: {hint}")

    if "design" in out:
        typer.echo(f"\ndesign: {out['design']['n_designs']} designs "
                   f"in {out['design']['n_tasks']} tasks")
    if "screen" in out:
        typer.echo(f"screen: {out['screen']['n_candidates']} candidates")
    r = out.get("report")
    if r:
        typer.echo(f"scored: {r['n_scored']} of {r['n_expected']}"
                   + (f", {r['n_failed']} produced nothing" if r.get("n_failed") else ""))
        typer.echo(f"\nbinderforge results {out['run_id']}")


def results(
    run_id: str = typer.Argument(...),
    top: int = typer.Option(20, help="How many rows to show."),
    json_out: bool = typer.Option(False, "--json"),
):
    """Ranked hits, best first."""
    from binderforge.cli.app import echo_json

    try:
        out = Service().run_results(run_id, top=top)
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None
    if json_out:
        echo_json(out)
        return
    typer.echo(f"{out['n']} scored candidates\n")
    arms = out.get("arms") or []
    # With a control arm the per-candidate table is not the headline: the
    # comparison between the arms is. Print it first, before the rows.
    if arms:
        typer.echo(f"{'arm':<18} {'n':>4} {'best':>8} {'median':>8}   (interface_iptm)")
        for arm in arms:
            typer.echo(
                f"{arm['source']:<18} {arm['n']:>4} "
                f"{_fmt(arm.get('best_interface_iptm')):>8} "
                f"{_fmt(arm.get('median_interface_iptm')):>8}"
            )
        typer.echo("")

    show_arm = bool(arms)
    header = f"{'candidate':<24} {'iface_iptm':>10} {'rank':>7} {'minPAE':>7}  len"
    if show_arm:
        header += "  arm"
    typer.echo(header)
    for row in out["rows"]:
        line = (
            f"{row.get('candidate_id', '')!s:<24} "
            f"{_fmt(row.get('interface_iptm')):>10} "
            f"{_fmt(row.get('ranking_score')):>7} "
            f"{_fmt(row.get('min_pae_interface')):>7}  "
            f"{row.get('length', '')}"
        )
        if show_arm:
            line += f"  {row.get('source', '')}"
        typer.echo(line)
    typer.echo("\ninterface_iptm is the sort key: global ipTM is skewed by size "
               "asymmetry, which is the minibinder case.")
    if arms:
        names = {a["source"] for a in arms}
        if "control-scramble" in names:
            typer.echo("A design arm that does not beat control-scramble has "
                       "not been shown to bind: the controls hold length and "
                       "composition fixed and vary only the residue order.")
        if "known-binder" in names:
            typer.echo("known-binder is the positive arm. If it scores badly, "
                       "this run could not recognise a binder for this target "
                       "and no other arm here means anything -- read that "
                       "before reading the designs.")


def list_runs(limit: int = typer.Option(25, help="How many runs to show."),
              json_out: bool = typer.Option(False, "--json")):
    """Recent runs."""
    from binderforge.cli.app import echo_json

    rows = Service().list_runs(limit=limit)
    if json_out:
        echo_json(rows)
        return
    if not rows:
        typer.echo("no runs yet")
        return
    for r in rows:
        done = sum(1 for v in (r["states"] or {}).values() if v == "ok")
        total = len(r["states"] or {})
        typer.echo(f"{r['run_id']:<40} {r.get('target')!s:<10} "
                   f"{r.get('scaffold') or ''!s:<26} {done}/{total} stages ok")


def cancel(run_id: str = typer.Argument(...),
           yes: bool = typer.Option(False, "--yes", "-y")):
    """Cancel every queued job for a run."""
    if not yes:
        typer.confirm(f"Cancel all jobs for {run_id}?", abort=True)
    out = Service().cancel_run(run_id)
    typer.echo(f"cancelled: {', '.join(out['cancelled']) or 'nothing'}")


#: Below this, the job died before it had loaded anything, so quoting MaxRSS
#: would point at memory when the cause is code or environment.
_TRIVIAL_RSS_BYTES = 100e6


def _rss_is_tiny(text: str | None) -> bool:
    """True only when a real, small MaxRSS was recorded.

    Optional because sacct may not have reported MaxRSS at all. Absent is not
    tiny: `0 <` excludes both a missing field and an unparseable one, so a
    job we know nothing about is never diagnosed as "died before loading".
    """
    return 0 < parse_size(text) < _TRIVIAL_RSS_BYTES


def _report_queued(out: dict, jobs: dict) -> None:
    """Say why anything still queued has not started.

    Without this a run wedged for four days looks exactly like one submitted
    a minute ago: `sacct` reports PENDING and the reason lives only in
    `squeue`. The stage lines above already show PENDING; this says why.

    Stages merely waiting on an earlier stage are summarised in one line
    rather than listed. In a seven-stage run six of them are always waiting
    on a dependency, and printing six identical paragraphs would bury the one
    stage that is actually stuck.
    """
    from binderforge.schedulers.slurm_sched import classify_pending

    pending = out.get("scheduler_pending") or {}
    if not pending:
        return

    rows = []
    for stage in out.get("stages", []):
        jid = next((v for k, v in jobs.items() if f"-{stage}-" in k), None)
        info = pending.get(jid) if jid else None
        if info:
            rows.append((stage, jid, info, *classify_pending(str(info.get("reason", "")))))

    if not rows:
        return
    interesting = [r for r in rows if r[3] != "waiting" or r[2].get("reason") != "Dependency"]
    waiting_on_deps = [r[0] for r in rows if r[2].get("reason") == "Dependency"]

    typer.echo("")
    n = len(rows)
    typer.secho(f"  queued: {n} stage{'' if n == 1 else 's'} not started yet",
                bold=True)
    for stage, jid, info, severity, advice in interesting:
        colour = {"blocked": typer.colors.RED,
                  "limited": typer.colors.YELLOW}.get(severity)
        n = int(info.get("n_pending") or 1)
        tasks = f" ({n} tasks)" if n > 1 else ""
        typer.secho(f"    {stage} [{jid}]{tasks}: {info.get('reason') or 'unknown'}",
                    fg=colour)
        if advice:
            typer.echo(f"      {advice}")
        if info.get("start_time"):
            typer.echo(f"      scheduler estimates a start at {info['start_time']}")
    if waiting_on_deps:
        typer.echo(f"    waiting on an earlier stage: {', '.join(waiting_on_deps)}")


def _diagnose(info: dict, stage: str, out: dict, raw: str) -> None:
    """Say what went wrong, and only quote the number that is relevant.

    Quoting "used 2920K of 96G requested" on a plain failure sent a real
    diagnosis chasing memory for an hour. 2.8 MB against a 96 GB request is
    not a memory problem; it is a job that died before loading a model.
    """
    max_rss = info.get("max_rss")
    req_mem = info.get("req_mem")

    if raw == "OUT_OF_MEMORY":
        if max_rss and req_mem:
            typer.echo(f"    memory: used {max_rss} of {req_mem} requested")
        typer.echo("    raise BINDERFORGE_DESIGN_MEM, or set")
        typer.echo("    BINDERFORGE_DESIGN_USE_SCALING_CRITICS=0 to load fewer models")
    elif raw == "TIMEOUT":
        if info.get("elapsed"):
            typer.echo(f"    ran for {info['elapsed']} and hit the limit")
        typer.echo("    raise BINDERFORGE_DESIGN_TIME")
    elif _rss_is_tiny(max_rss):
        typer.echo(f"    used only {max_rss}: died before loading models, so this")
        typer.echo("    is a code or environment problem, not a resource one")

    codes = info.get("failing_exit_codes")
    if not codes and info.get("exit_code"):
        codes = [info["exit_code"]]
    for code in codes or []:
        hint = _EXIT_HINTS.get(str(code).split(":")[0])
        typer.echo(f"    exit {code}" + (f": {hint}" if hint else ""))

    _point_at_logs(out, stage)


def _point_at_logs(out: dict, stage: str) -> None:
    """Name the file, not the directory. Exit 70 means the answer is in there."""
    run_dir = out.get("run_dir")
    if not run_dir:
        return
    typer.echo(f"    logs: {run_dir}/logs/*{stage}*.err")
    typer.echo(f"    e.g.  tail -40 {run_dir}/logs/*{stage}*.err")
    typer.echo(f"    per-task: binderforge status {out.get('run_id', '<run_id>')} --failed")


def _fmt(v) -> str:
    try:
        if is_missing(v):
            return "-"
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return "-"
