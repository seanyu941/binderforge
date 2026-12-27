"""The ``binderforge`` command.

A thin formatter over ``binderforge.api.Service``. Every command here does
three things: parse flags, call one service method, print the result. No logic
lives in this layer, which is what makes a future web front-end a matter of
writing a different formatter rather than refactoring the core.
"""

from __future__ import annotations

import json
from pathlib import Path

import typer

from binderforge.api import Service
from binderforge.errors import BinderforgeError, NotReadyError

app = typer.Typer(
    add_completion=False, no_args_is_help=True,
    help="Type a target and get ranked binders. Design, triage, fold, score.",
)

# Commands live in sibling modules to keep each file small and uniquely named.
from binderforge.cli import (  # noqa: E402
    cmd_doctor,
    cmd_inspect,
    cmd_resume,
    cmd_run,
    cmd_status,
)

app.command("doctor")(cmd_doctor.doctor)
app.command("run")(cmd_run.run)
app.command("status")(cmd_status.status)
app.command("results")(cmd_status.results)
app.command("runs")(cmd_status.list_runs)
app.command("cancel")(cmd_status.cancel)
app.command("resume")(cmd_resume.resume)
app.command("target")(cmd_inspect.target)
app.command("scaffold")(cmd_inspect.scaffold)
app.command("vocab")(cmd_inspect.vocab)
app.command("settings")(cmd_inspect.show_settings)


def main() -> int:
    try:
        app()
        return 0
    except NotReadyError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        for p in e.problems:
            typer.secho(f"  - {p}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(e.exit_code) from None
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None


def echo_json(payload) -> None:
    typer.echo(json.dumps(payload, indent=2, default=str))


def service(scheduler: str | None = None, jobs_dir: Path | None = None) -> Service:
    # None falls through to settings.cluster.scheduler (env, site profile, then
    # "auto"), so every command agrees on which scheduler a run belongs to.
    return Service(scheduler_name=scheduler, jobs_dir=jobs_dir)


if __name__ == "__main__":
    main()
