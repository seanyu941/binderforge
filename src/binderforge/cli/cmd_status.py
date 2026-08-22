"""Status, results, listing, cancellation."""

from __future__ import annotations

import typer

from binderforge.api import Service
from binderforge.errors import BinderforgeError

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
        raise typer.Exit(e.exit_code)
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

    # A stage still marked "running" whose job has ended was killed by
    # something it could not trap -- SIGKILL from the OOM killer, or scancel.
    # The job script cannot report this, so Slurm is the only witness.
    detail = out.get("scheduler_detail") or {}
    for stage in out.get("stages", []):
        if states.get(stage) != "running":
            continue
        jid = next((v for k, v in jobs.items() if f"-{stage}-" in k), None)
        info = detail.get(jid) if jid else None
        if not info:
            continue
        raw = info.get("state", "")
        if raw in ("RUNNING", "PENDING", ""):
            continue
        typer.echo("")
        typer.secho(f"  {stage} was killed before it could report:", fg=typer.colors.RED)
        typer.echo(f"    slurm state: {raw}")
        if info.get("max_rss") and info.get("req_mem"):
            typer.echo(f"    memory: used {info['max_rss']} of {info['req_mem']} requested")
        if raw == "OUT_OF_MEMORY":
            typer.echo("    raise BINDERFORGE_DESIGN_MEM, or set")
            typer.echo("    BINDERFORGE_DESIGN_USE_SCALING_CRITICS=0 to load fewer models")
        elif raw == "TIMEOUT":
            typer.echo("    raise BINDERFORGE_DESIGN_TIME")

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
        raise typer.Exit(e.exit_code)
    if json_out:
        echo_json(out)
        return
    typer.echo(f"{out['n']} scored candidates\n")
    header = f"{'candidate':<24} {'iface_iptm':>10} {'rank':>7} {'minPAE':>7}  len"
    typer.echo(header)
    for row in out["rows"]:
        typer.echo(
            f"{str(row.get('candidate_id', '')):<24} "
            f"{_fmt(row.get('interface_iptm')):>10} "
            f"{_fmt(row.get('ranking_score')):>7} "
            f"{_fmt(row.get('min_pae_interface')):>7}  "
            f"{row.get('length', '')}"
        )
    typer.echo("\ninterface_iptm is the sort key: global ipTM is skewed by size "
               "asymmetry, which is exactly the minibinder case.")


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
        typer.echo(f"{r['run_id']:<40} {str(r.get('target')):<10} "
                   f"{str(r.get('scaffold') or ''):<26} {done}/{total} stages ok")


def cancel(run_id: str = typer.Argument(...),
           yes: bool = typer.Option(False, "--yes", "-y")):
    """Cancel every queued job for a run."""
    if not yes:
        typer.confirm(f"Cancel all jobs for {run_id}?", abort=True)
    out = Service().cancel_run(run_id)
    typer.echo(f"cancelled: {', '.join(out['cancelled']) or 'nothing'}")


def _fmt(v) -> str:
    try:
        if v is None or v != v:
            return "-"
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return "-"
