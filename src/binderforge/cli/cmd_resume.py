"""``binderforge resume`` -- re-queue what a run has not finished."""

from __future__ import annotations

import typer

from binderforge.api import Service
from binderforge.errors import BinderforgeError


def resume(
    run_id: str = typer.Argument(..., help="The run to resume."),
    stage: str = typer.Option(None, "--stage",
                              help="Re-queue only this stage, whatever its "
                                   "markers say. The escape hatch when a "
                                   "stage has to run again for a reason the "
                                   "markers cannot see."),
    stop_after: str = typer.Option(None, "--stop-after",
                                   help="Queue nothing past this stage."),
    scheduler: str = typer.Option(None, help="slurm | local | kubernetes | auto."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="Print the plan and the scripts; submit "
                                      "nothing."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation."),
    json_out: bool = typer.Option(False, "--json"),
):
    """Queue a run's missing work, and only that.

    Stage 6 dominates the cost of a run, so a run that died with 126 of 128
    folds done has already spent nearly all of its bill. Resume re-queues the
    tasks that recorded no result -- as a sparse array over their original
    indices -- plus every stage downstream of one being redone.

    Contracts are not rewritten: a resumed stage reads the same `design.env`
    and `screen.env` its siblings read. Resources come from the settings in
    force now, which is how raising a memory limit and resuming fixes an
    out-of-memory task.
    """
    from binderforge.cli.app import echo_json

    svc = Service(scheduler_name=scheduler)
    try:
        plan = svc.resume_plan(run_id, stage=stage, stop_after=stop_after)
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None

    for line in _describe(plan):
        typer.echo("  " + line)
    for w in plan["warnings"]:
        typer.secho(f"!          {w}", fg=typer.colors.YELLOW)

    if plan["nothing_to_do"]:
        typer.secho("\nnothing to resume: every stage this run planned has "
                    "finished.", fg=typer.colors.GREEN)
        if json_out:
            echo_json(plan)
        raise typer.Exit(0)

    if not yes and not dry_run:
        typer.confirm("\nQueue this?", abort=True)

    try:
        result = svc.resume_run(run_id, stage=stage, stop_after=stop_after,
                                dry_run=dry_run)
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None

    if json_out:
        echo_json(result.to_dict())
        return

    if dry_run:
        typer.secho("\ndry run -- nothing submitted.", fg=typer.colors.CYAN)
        for name, text in result.scripts.items():
            typer.echo(f"\n----- {name} -----")
            typer.echo(text)
        return

    typer.secho(f"\nresumed {run_id}", fg=typer.colors.GREEN)
    for j in result.jobs:
        tasks = f"  ({j.n_tasks} tasks)" if j.n_tasks > 1 else ""
        typer.echo(f"  {j.name:<30} {j.job_id}{tasks}")
    typer.echo(f"\nnext: binderforge status {run_id}")


def _describe(plan: dict) -> list[str]:
    """The same lines ResumePlan.describe() renders, from its dict form."""
    out = []
    for s in plan["stages"]:
        if s["action"] == "skip":
            out.append(f"{s['stage']:<8} skip      {s['reason']}")
        elif s["action"] == "rerun-tasks":
            idx = s["indices"]
            shown = ",".join(str(i) for i in idx[:8])
            more = f" (+{len(idx) - 8} more)" if len(idx) > 8 else ""
            out.append(f"{s['stage']:<8} {len(idx)} of {s['n_total']} tasks  "
                       f"{shown}{more}")
        else:
            out.append(f"{s['stage']:<8} rerun     {s['reason']}")
    return out
