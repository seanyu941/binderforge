"""Read-only commands. None of these touch a scheduler or spend anything."""

from __future__ import annotations

import typer

from binderforge.api import Service
from binderforge.errors import BinderforgeError


def target(
    spec: str = typer.Argument(..., help="PDB id, alias, name=SEQUENCE, or a FASTA path."),
    json_out: bool = typer.Option(False, "--json"),
):
    """Resolve a target and show what would actually be designed against.

    Run this before a real submission. A PDB entry is often a fragment, and
    designing several hundred binders against the wrong domain wastes the
    whole pipeline.
    """
    from binderforge.cli.app import echo_json

    try:
        out = Service().resolve_target(spec)
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None
    if json_out:
        echo_json(out)
        return
    typer.echo(out["summary"])
    typer.echo(f"sequence ({out['target']['length']} aa):")
    seq = out["target"]["sequence"]
    for i in range(0, len(seq), 60):
        typer.echo(f"  {i + 1:>5}  {seq[i:i + 60]}")
    for w in out["warnings"]:
        typer.secho(f"! {w}", fg=typer.colors.YELLOW)


def scaffold(
    spec: str = typer.Argument(..., help='e.g. "90aa minibinder", "nanobody".'),
    json_out: bool = typer.Option(False, "--json"),
):
    """Resolve a scaffold phrase and show the canonical form that gets recorded."""
    from binderforge.cli.app import echo_json

    try:
        out = Service().resolve_scaffold(spec)
    except BinderforgeError as e:
        typer.secho(f"error: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(e.exit_code) from None
    if json_out:
        echo_json(out)
        return
    typer.echo(f"canonical:  {out['canonical']}")
    typer.echo(f"kind:       {out['kind']}  (antibody={out['is_antibody']})")
    typer.echo(f"shape:      {out['describe']}")
    typer.echo(f"seed 0:     {out['example_prompt']}")


def vocab(json_out: bool = typer.Option(False, "--json")):
    """List every scaffold phrase and target alias this build understands."""
    from binderforge.cli.app import echo_json

    v = Service().vocabulary()
    if json_out:
        echo_json(v)
        return
    typer.echo("scaffold kinds:   " + ", ".join(v["scaffolds"]["kinds"]))
    typer.echo("also accepted:    " + ", ".join(v["scaffolds"]["aliases"]))
    typer.echo("scfv frameworks:  " + ", ".join(v["scaffolds"]["scfv_frameworks"]))
    typer.echo("")
    typer.echo("target aliases (all resolve to a PDB id, like anything else):")
    for a in v["target_aliases"]:
        typer.echo(f"  {a['name']:<8} {a['pdb_id']} entity {a['entity']}  {a['note']}")
    typer.echo("")
    typer.echo('Anything else: a PDB id (1mkc), "name=SEQUENCE", or a FASTA path.')


def show_settings(json_out: bool = typer.Option(False, "--json"),
                  schema: bool = typer.Option(False, "--schema",
                                              help="Print the site-profile JSON Schema.")):
    """Show every setting and the environment variable that overrides it."""
    from binderforge.cli.app import echo_json
    from binderforge.settings import Settings, env_var_table, site_profile_schema

    if schema:
        echo_json(site_profile_schema())
        return

    s = Settings.load()
    if json_out:
        echo_json(s.describe())
        return
    current = s.describe()
    typer.echo(f"site profile: {s.site.name}  ({s.site.profile or 'none: neutral defaults'})")
    typer.echo("              choose with BINDERFORGE_SITE=<name or path.toml>\n")
    typer.echo(f"{'VARIABLE':<46} {'CURRENT':<34} DEFAULT")
    for var, default, key in env_var_table():
        now = str(current.get(key, ""))
        marker = " *" if now != default else ""
        typer.echo(f"{var:<46} {now[:33]:<34} {default}{marker}")
    typer.echo("\n* = differs from the built-in default: set by the site profile, "
               "an env var, or both")
