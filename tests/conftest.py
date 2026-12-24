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

import os

import pytest

from _platform import posix_modebits_available, posix_shell, symlinks_available

# Put the bash we PROBED first on PATH, for the whole session.
#
# Eighteen test files invoke bare "bash". posix_shell() finds an absolute path
# and checks it actually runs, but a bare name is resolved again by the OS --
# and on a GitHub Windows runner those are two different programs: Git Bash,
# which works, and C:\Windows\System32\bash.exe, the WSL launcher, which
# prints "...has no installed distributions" in UTF-16 and exits 1. The probe
# passed on one and every test ran the other, so 110 tests failed with
# unreadable output instead of skipping or passing.
#
# Fixing it here rather than in eighteen files keeps the rule in one place:
# the session uses the shell it checked.
_SHELL = posix_shell()
if _SHELL:
    _bindir = os.path.dirname(_SHELL)
    if _bindir and os.environ.get("PATH", "").split(os.pathsep)[:1] != [_bindir]:
        os.environ["PATH"] = _bindir + os.pathsep + os.environ.get("PATH", "")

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
    # The golden run compares triage's output with a committed table. When a
    # change to triage is deliberate, the table is regenerated rather than
    # hand-edited: see tests/test_golden_run.py.
    parser.addoption(
        "--regenerate-golden", action="store_true", default=False,
        help="rewrite tests/golden/design_triage.csv from the golden run",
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
            "and os.stat reports S_IXUSR from PATHEXT, which excludes .sh)"
        )
