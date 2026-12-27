"""``binderforge run`` -- the front door."""

from __future__ import annotations

from pathlib import Path

import typer

from binderforge.api import Service
from binderforge.errors import BinderforgeError, NotReadyError


def run(
    target: str = typer.Argument(..., help="PDB id, alias, name=SEQUENCE, or FASTA path."),
    scaffold: str = typer.Option("90aa minibinder", "--scaffold", "-s",
                                 help='Plain language: "90aa minibinder", "nanobody".'),
    n: int = typer.Option(100, "--n", help="How many binders to generate."),
    screen_top: int = typer.Option(None, "--screen-top",
                                   help="How many advance to AF3. Default 128."),
    controls: int = typer.Option(None, "--controls",
                                 help="Fold this many scrambled designs as a "
                                      "null arm. Same length and composition, "
                                      "shuffled order. Costs AF3 time."),
    known_binder: str = typer.Option(
        None, "--known-binder",
        help="Fold a binder that is already known to bind this target, as a "
             "positive arm. PDB entity (7x9y:2), FASTA path, name=SEQUENCE, "
             "or a bare sequence. Costs one AF3 task."),
    batch_size: int = typer.Option(None, help="Designs per array task."),
    candidates: Path = typer.Option(None, "--candidates", "-c",
                                    help="Skip design; fold these FASTAs instead."),
    design_on: str = typer.Option(None, "--design-on",
                                  help="slurm | modal. Only stage 3 can use Modal."),
    scheduler: str = typer.Option(
        None, help="slurm | local | kubernetes | auto. Default: BINDERFORGE_CLUSTER_SCHEDULER, "
                   "then the site profile, then auto."),
    stop_after: str = typer.Option(None, help="Stop after this stage, e.g. triage."),
    apo: bool = typer.Option(False, help="Also fold the target alone."),
    no_validate: bool = typer.Option(False, "--no-validate",
                                     help="Skip the AF3 half entirely."),
    pilot: bool = typer.Option(False, "--pilot",
                               help="n=8, screen-top=4. Exercises every stage "
                                    "in one queue cycle."),
    deterministic: bool = typer.Option(
        False, "--deterministic",
        help="Demand deterministic kernels and seed everything, so the same "
             "task twice on one machine gives the same bytes. Slower."),
    force: bool = typer.Option(False, help="Override the guard rails."),
    dry_run: bool = typer.Option(False, "--dry-run",
                                 help="Build the run directory and print the "
                                      "scripts; submit nothing."),
    notes: str = typer.Option(None, help="Free text recorded in the manifest."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
    json_out: bool = typer.Option(False, "--json"),
):
    """Resolve a target, generate binders, triage them, fold and rank the best.

    Everything is queued at once with dependencies -- submit it and log off.
    """
    from binderforge.cli.app import echo_json

    if pilot:
        n, screen_top = 8, screen_top or 4

    svc = Service(scheduler_name=scheduler)

    # Show what will happen before anything is spent.
    try:
        t = svc.resolve_target(target)
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None

    typer.echo(f"target:    {t['summary']}")
    for w in t["warnings"]:
        typer.secho(f"!          {w}", fg=typer.colors.YELLOW)

    if not candidates:
        try:
            sc = svc.resolve_scaffold(scaffold)
        except BinderforgeError as e:
            typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(e.exit_code) from None
        typer.echo(f"scaffold:  {sc['canonical']}  ({sc['kind']})")
        typer.echo(f"generate:  {n}   ->  fold top {screen_top or 128}")
        if controls:
            typer.echo(f"controls:  {controls}  (scrambled designs, folded "
                       "alongside as a null arm)")
    else:
        typer.echo(f"candidates: {candidates}")

    if known_binder:
        try:
            kb = svc.resolve_known_binder(known_binder)
        except BinderforgeError as e:
            typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(e.exit_code) from None
        typer.echo(f"positive:  {kb['summary']}  (folded alongside as a "
                   "positive arm)")

    if not yes and not dry_run:
        typer.confirm("Queue this run?", abort=True)

    try:
        result = svc.create_run(
            target=target, scaffold=None if candidates else scaffold, n=n,
            screen_top=screen_top, n_controls=controls, batch_size=batch_size,
            candidates_dir=str(candidates) if candidates else None,
            apo=apo, validate=not no_validate, stop_after=stop_after,
            design_backend=design_on, force=force, dry_run=dry_run, notes=notes,
            deterministic=deterministic, known_binder=known_binder,
        )
    except NotReadyError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        for p in e.problems:
            typer.secho(f"  - {p}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(e.exit_code) from None
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None

    if json_out:
        echo_json(result.to_dict())
        return

    typer.echo("")
    for line in result.plan.describe():
        typer.echo("  " + line)
    if result.estimate:
        est = result.estimate
        typer.echo(f"\nestimate:  {est['n_tasks']} design tasks, "
                   f"~{est['gpu_hours']} GPU-hours")
        typer.echo(f"           {est['note']}")
    for w in result.warnings:
        typer.secho(f"!          {w}", fg=typer.colors.YELLOW)

    if dry_run:
        scripts_dir = result.run_dir / "logs"
        typer.secho(f"\ndry run -- nothing submitted. Run directory: {result.run_dir}",
                    fg=typer.colors.CYAN)
        for name, text in result.scripts.items():
            path = scripts_dir / f"{name}.sbatch"
            path.write_text(text)
        typer.echo(f"generated scripts written to {scripts_dir}")
        typer.echo("read them, then rerun without --dry-run")
        return

    typer.secho(f"\nrun_id={result.run_id}", fg=typer.colors.GREEN)
    typer.echo(f"directory: {result.run_dir}")
    for j in result.jobs:
        tasks = f"  ({j.n_tasks} tasks)" if j.n_tasks > 1 else ""
        typer.echo(f"  {j.name:<30} {j.job_id}{tasks}")
    typer.echo(f"\nnext: binderforge status {result.run_id}")
