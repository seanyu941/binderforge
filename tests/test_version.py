"""The version has one source, the git tag, and the docs table leaks nothing."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import binderforge
from binderforge.settings import env_var_table, settings_markdown, splice_settings_table

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]


def test_no_version_is_written_by_hand():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert "version" not in project["project"]
    assert "version" in project["project"]["dynamic"]
    assert binderforge.__version__


def test_a_tree_without_git_does_not_claim_to_be_a_release():
    project = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert "+" in project["tool"]["setuptools_scm"]["fallback_version"]


def test_settings_table_lists_every_variable_and_no_home_directory():
    text = settings_markdown()
    assert all(f"| `{var}` |" in text for var, _, _ in env_var_table())
    assert str(Path.home()) not in text


def test_splicing_needs_its_markers():
    with pytest.raises(ValueError, match="markers"):
        splice_settings_table("no markers here")
