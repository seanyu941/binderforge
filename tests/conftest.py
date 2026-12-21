"""Shared fixtures, cost markers, and the platform gates.

Markers
-------
Every test carries exactly one of ``unit`` or ``integration``; the rule is
enforced by ``test_markers.py`` against what was actually collected, so a new
file cannot quietly arrive unclassified.

* ``unit`` -- pure in-process Python. No subprocess, no scheduler.
* ``integration`` -- spawns a real ``bash`` or a second interpreter, or drives
  a scheduler end to end. Applied per *file*: a file with one subprocess test
  in it is integration, because the marker is a promise about what running the
  file costs and the expensive half sets that cost.

``slurm``, ``gpu`` and ``slow`` are additive and name a resource rather than a
kind. Nothing in the suite needs a cluster or a GPU today -- the markers exist
so that the first test that does cannot be mistaken for a free one. ``slow`` is
sized by *measured* cost and gated behind ``--runslow``.
"""
from __future__ import annotations

import pytest

from _platform import posix_modebits_available, symlinks_available

MARKERS = {
    "unit": "pure in-process Python; no subprocess, no scheduler",
    "integration": "spawns bash or another interpreter, or drives a scheduler",
    "slurm": "needs a real Slurm installation (sbatch/sacct/scancel)",
    "gpu": "needs a CUDA device",
    "slow": "measured at several seconds or more; run with --runslow",
}

#: Kind markers. Exactly one of these per test, enforced by test_markers.py.
KINDS = ("unit", "integration")

#: Filled during collection so a test can audit the markers of the whole run.
_COLLECTED: list[tuple[str, tuple[str, ...]]] = []


def pytest_configure(config):
    for name, description in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


def pytest_addoption(parser):
    parser.addoption(
        "--runslow", action="store_true", default=False,
        help="run tests marked slow (measured at several seconds or more)",
    )


def pytest_collection_modifyitems(config, items):
    _COLLECTED.clear()
    for item in items:
        _COLLECTED.append(
            (item.nodeid, tuple(k for k in KINDS if k in item.keywords))
        )
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="measured as slow; pass --runslow to include it")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def collected_kinds() -> list[tuple[str, tuple[str, ...]]]:
    """(nodeid, kind markers) for every test collected in this run."""
    return list(_COLLECTED)


# ------------------------------------------------------------- capabilities
# Every gate names, in its skip reason, the capability the test cannot have
# here. A reader of a skipped run should never have to guess.
#
# Two of the four gates are markers in _platform.py rather than fixtures:
# `requires_posix_shell`, because test_end_to_end needs it on `pytestmark` and
# a fixture cannot gate a module; and `requires_posix_paths`, because os.sep is
# a fact about the interpreter and there is nothing to probe. The two below are
# fixtures because they are questions for the filesystem, answered where the
# test runs. `set_fake_home` is a plain function, not a fixture, because the
# tests that need it already have a helper of their own to call it from.


@pytest.fixture
def symlinks():
    """Skip unless this process may create symlinks."""
    if not symlinks_available():
        pytest.skip(
            "needs the privilege to create symlinks "
            "(Windows SeCreateSymbolicLinkPrivilege: developer mode or elevation)"
        )


@pytest.fixture
def posix_modebits():
    """Skip unless chmod and os.stat round-trip owner-execute."""
    if not posix_modebits_available():
        pytest.skip(
            "needs POSIX permission bits (Windows chmod only toggles read-only, "
            "and os.stat reports S_IXUSR from PATHEXT, which excludes .sbatch)"
        )
