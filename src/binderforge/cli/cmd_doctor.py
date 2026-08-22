"""``binderforge doctor`` -- is this machine ready?"""

from __future__ import annotations

import typer

from binderforge.api import Service


def doctor(
    stage: list[str] = typer.Option(None, "--stage",
                                    help="Only check what these stages need."),
    json_out: bool = typer.Option(False, "--json"),
):
    """Check the environment before committing GPU hours.

    Graded: an MSA-only or design-only run is not blocked for lacking AF3
    weights it will never load. A check that blocks work it needn't block is
    one people learn to bypass.
    """
    from binderforge.cli.app import echo_json

    out = Service().doctor(stages=list(stage) if stage else None)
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
    if out["ready"]:
        typer.secho("\nready (warnings only)", fg=typer.colors.YELLOW)
    else:
        typer.secho("\nnot ready", fg=typer.colors.RED)
        raise typer.Exit(3)
