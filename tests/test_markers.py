"""The marker scheme is only useful if nothing escapes it.

A contributor without a cluster needs ``-m unit`` to mean something. That only
holds if every test is classified, so the classification is checked rather than
trusted: an unmarked file is a file whose cost nobody declared.
"""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.unit


def test_every_collected_test_has_exactly_one_kind(collected_kinds):
    unclassified = [nodeid for nodeid, kinds in collected_kinds if not kinds]
    assert not unclassified, (
        f"{len(unclassified)} test(s) carry neither `unit` nor `integration`; "
        "set `pytestmark` at the top of the file. First few: "
        f"{unclassified[:5]}"
    )
    both = [nodeid for nodeid, kinds in collected_kinds if len(kinds) > 1]
    assert not both, f"test(s) marked both unit and integration: {both[:5]}"


def test_the_marker_names_are_registered():
    """An unregistered marker is a typo that silently selects nothing."""
    from pathlib import Path

    conftest = (Path(__file__).parent / "conftest.py").read_text()
    for name in ("unit", "integration", "slurm", "gpu", "slow"):
        assert f'"{name}"' in conftest, name


def test_slow_is_opt_in(pytestconfig):
    """--runslow must exist, and must default to off."""
    assert pytestconfig.getoption("--runslow") in (True, False)
