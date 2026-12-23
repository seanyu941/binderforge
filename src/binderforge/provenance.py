"""What produced a run: the code, its environment, and where it ran.

A run's manifest already records the *settings* it used. Settings alone cannot
reproduce a result: the same settings over a different commit, a different
pandas, or a different image are a different experiment. This module collects
the rest, once, at submit time, into the manifest's ``provenance`` block:

* **code**     -- the binderforge version, and the git commit with whether the
  tree had uncommitted changes. Inside one of binderforge's images there is no
  ``.git``; the image records its commit at build time instead
  (``BINDERFORGE_GIT_COMMIT``), and says which image it is (``BINDERFORGE_IMAGE``).
* **python**   -- the interpreter version and the versions of the core
  packages that were actually imported -- not those the lockfile asked for,
  which is the difference this exists to catch.
* **locks**    -- a sha256 of each lockfile in the repository, so a run names
  the exact resolution it was meant to have.
* **weights**  -- for a run that loads AlphaFold 3's parameters, their file,
  size and sha256, and the label they are listed under in
  config/weights.sha256 if any (see fold/weights.py).

Everything here is a pure function of the code and environment, so two runs
submitted from the same checkout, environment and settings produce identical
blocks. ``tests/test_provenance.py`` holds that, which is what makes the block
comparable across runs at all: a field that changed on every call would make
every pair of runs look different.

Nothing here may fail a submission. Each field that cannot be determined is
recorded as unknown, with why, rather than raised.
"""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

#: The core environment, as imported -- pyproject.toml's dependencies and the
#: parquet extra, plus numpy, which pandas and pyarrow both pin against.
CORE_PACKAGES = ("pandas", "numpy", "biopython", "typer", "pydantic", "pyarrow")

#: Lockfiles a run may have been resolved from, relative to the repository.
LOCKFILES = ("uv.lock",)

UNKNOWN = "unknown"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return f"sha256:{h.hexdigest()}"


def git_state(repo: Path) -> dict[str, Any]:
    """The commit the code came from, and whether the tree matched it.

    ``dirty`` is the honest qualifier on ``commit``: a run from a tree with
    uncommitted edits was not produced by that commit, and nothing else in
    the manifest would say so.
    """
    baked = os.environ.get("BINDERFORGE_GIT_COMMIT", "")
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10)
        if commit.returncode == 0:
            status = subprocess.run(
                ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True, text=True, timeout=30)
            return {
                "commit": commit.stdout.strip(),
                "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
                "source": "git",
            }
    except (OSError, subprocess.TimeoutExpired):
        pass
    if baked:
        # An image: its commit was recorded when it was built, and it cannot
        # have been edited since -- its source is read-only by construction.
        return {"commit": baked, "dirty": False, "source": "image"}
    return {"commit": UNKNOWN, "dirty": None,
            "source": "neither a git checkout nor a binderforge image"}


def package_versions(names: tuple[str, ...] = CORE_PACKAGES) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def lock_digests(repo: Path) -> dict[str, str]:
    return {name: _sha256(repo / name) for name in LOCKFILES if (repo / name).is_file()}


def collect(repo: Path, *, af3_model_dir: Path | None = None,
            cache: Path | None = None, deterministic: bool = False) -> dict[str, Any]:
    """The provenance block for a run submitted from this process.

    ``af3_model_dir`` only for a run that will load the parameters: hashing a
    gigabyte for an MSA-only or design-only run would cost time to record a
    file the run never touches.
    """
    from binderforge import __version__
    from binderforge.design import determinism
    from binderforge.fold import weights

    try:
        installed = metadata.version("binderforge")
    except metadata.PackageNotFoundError:
        installed = UNKNOWN
    return {
        "binderforge": {"version": __version__, "installed_version": installed},
        "git": git_state(repo),
        "image": os.environ.get("BINDERFORGE_IMAGE") or None,
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
        },
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "packages": package_versions(),
        "locks": lock_digests(repo),
        "weights": {"af3": (weights.describe(af3_model_dir, cache)
                            if af3_model_dir is not None else None)},
        "deterministic": determinism.describe(deterministic),
    }
