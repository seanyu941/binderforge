"""``binderforge doctor`` -- is this machine ready?"""

from __future__ import annotations

import typer

from binderforge.api import Service


def doctor(
    stage: list[str] = typer.Option(None, "--stage",
                                    help="Only check what these stages need."),
    fix: bool = typer.Option(False, "--fix",
                             help="Apply the safe local fixes (file permissions)."),
    json_out: bool = typer.Option(False, "--json"),
):
    """Check the environment before committing GPU hours.

    Graded: an MSA-only or design-only run is not blocked for lacking AF3
    weights it will never load. A check that blocks work it needn't block is
    one people learn to bypass.
    """
    from binderforge.cli.app import echo_json

    svc = Service()
    if fix:
        from binderforge import preflight
        from binderforge.fold import weights

        changed = weights.secure(svc.settings.paths.af3_model_dir)
        changed += preflight.fix_job_script_modes(svc.jobs_dir)
        for c in changed:
            typer.secho(f"fixed: {c}", fg=typer.colors.GREEN)
        if not changed:
            typer.echo("nothing to fix (permissions already correct)")
        typer.echo("")

    out = svc.doctor(stages=list(stage) if stage else None)
    if json_out:
        echo_json(out)
        raise typer.Exit(0 if out["ready"] else 3)

    typer.echo(f"scheduler:    {out['scheduler']}")
    typer.echo(f"run root:     {out['run_root']}")
    w = out["af3_weights"]
    typer.echo(f"AF3 weights:  {w['path'] or 'NOT FOUND'}")
    db = out["af3_db_dir"]
    typer.echo(f"AF3 database: {db['path'] or 'NOT FOUND'}  (via {db['found_via']})")
    typer.echo("")

    if not out["problems"]:
        typer.secho("ready", fg=typer.colors.GREEN)
        return
    for p in out["problems"]:
        colour = typer.colors.RED if p["fatal"] else typer.colors.YELLOW
        label = "BLOCKER" if p["fatal"] else "warning"
        typer.secho(f"  [{label}] {p['what']}", fg=colour)
        typer.echo(f"            fix: {p['fix']}")
    _next_steps(out)
    if out["ready"]:
        typer.secho("\nready (warnings only)", fg=typer.colors.YELLOW)
    else:
        typer.secho("\nnot ready", fg=typer.colors.RED)
        raise typer.Exit(3)


def _next_steps(out: dict) -> None:
    """A block you can paste, rather than five fixes to reassemble by hand."""
    import os

    what = " ".join(p["what"] for p in out["problems"])
    cmds: list[str] = []
    if "PYTHONPATH points into" in what:
        env = os.environ.get("CONDA_DEFAULT_ENV") or "<env>"
        cmds += ["module purge", "module load miniconda",
                 f"conda activate {env}", "unset PYTHONPATH"]
    if "readable by others" in what or "not readable" in what:
        cmds.append("binderforge doctor --fix")
    if "resolve outside your environment" in what:
        cmds.append("pip install --force-reinstall pandas biopython typer")
    if not cmds:
        return
    typer.echo("")
    typer.secho("  run this, then re-check:", fg=typer.colors.CYAN)
    for c in cmds:
        typer.echo(f"    {c}")
    typer.echo("    binderforge doctor")
