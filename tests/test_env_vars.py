"""Every documented BINDERFORGE_* variable reaches the field it names.

env_var_table() is the public surface: it is what ``doctor`` prints and what
users put in job scripts and shell profiles. Refactoring how settings are
loaded (site profiles, pydantic-settings) must not silently drop one. This
sets each variable to a value distinct from its default and checks it lands,
correctly typed, in the right field -- for all of them, not a sample.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from binderforge.settings import Settings, env_var_table, field_types

pytestmark = pytest.mark.unit

TABLE = env_var_table()


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("BINDERFORGE_"):
            monkeypatch.delenv(k, raising=False)


TYPES = field_types()


def _sample(var: str, typ: str, default: str, tmp: Path) -> tuple[str, object]:
    """A raw env value unlike the default, and what it should parse to."""
    base = typ.replace(" | None", "")
    if base == "bool":
        flipped = default != "True"
        return ("1" if flipped else "0"), flipped
    if base == "int":
        n = (int(default) if default not in ("None", "") else 0) + 7
        return str(n), n
    if base == "float":
        x = (float(default) if default not in ("None", "") else 0.0) + 0.25
        return repr(x), x
    if base == "Path":
        p = tmp / var.lower()
        return str(p), p
    return f"x-{var.lower()}", f"x-{var.lower()}"


PUBLISHED = Path(__file__).with_name("public_env_vars.txt")


def test_the_table_is_the_surface_we_think_it_is():
    assert set(TYPES) == {row[2] for row in TABLE}, "field_types() and the table disagree"
    names = [row[0] for row in TABLE]
    assert len(names) == len(set(names)), "two fields map to one variable"
    assert all(n.startswith("BINDERFORGE_") for n in names)


def test_no_published_variable_has_disappeared():
    """A count would hide a lost name behind a new one; the names are pinned."""
    published = {line for line in PUBLISHED.read_text(encoding="utf-8").splitlines()
                 if line and not line.startswith("#")}
    missing = sorted(published - {row[0] for row in TABLE})
    assert not missing, f"no longer resolvable: {missing}"


@pytest.mark.parametrize("var,default,where", TABLE, ids=[r[0] for r in TABLE])
def test_every_variable_resolves(monkeypatch, tmp_path, var, default, where):
    raw, want = _sample(var, TYPES[where], default, tmp_path)
    monkeypatch.setenv(var, raw)
    got = Settings.load().get(where)
    assert got == want, f"{var}={raw!r} gave {where}={got!r}, wanted {want!r}"
    assert type(got) is type(want), f"{var}: {type(got).__name__} not {type(want).__name__}"
