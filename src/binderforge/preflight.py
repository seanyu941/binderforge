"""Graded environment checks.

Graded on purpose: an ``--stop-after triage`` run needs no AF3 weights and
must not be blocked for lacking them, because a check that blocks work it
needn't block is one people learn to bypass.

Every problem is a `Problem` with a fix line. "Something is wrong" is not a
useful message on a cluster where the same symptom has four causes.
"""

from __future__ import annotations

import os
import shutil
import site
import sys
from dataclasses import dataclass
from pathlib import Path

from binderforge.fold import lmod, weights
from binderforge.settings import Settings
from binderforge.stages import Plan, Stage


@dataclass(frozen=True)
class Problem:
    what: str
    fix: str
    fatal: bool = True

    def render(self) -> str:
        return f"{self.what}\n      fix: {self.fix}"


def check_python_env() -> list[Problem]:
    """Catch the environment mistakes that break installs on shared clusters."""
    out: list[Problem] = []
    prefix = Path(sys.prefix)
    if not os.access(prefix / "lib", os.W_OK) and not os.access(prefix, os.W_OK):
        out.append(Problem(
            f"sys.prefix is not writable ({prefix}); this looks like a shared "
            "module environment rather than your own.",
            "conda create -y -n binderforge python=3.12 && conda activate binderforge "
            "  (do NOT use pip's --user suggestion; ~/.local shadows every env)",
        ))
    if not os.environ.get("PYTHONNOUSERSITE"):
        try:
            user_site = Path(site.getusersitepackages())
            if user_site.exists() and any(user_site.iterdir()):
                out.append(Problem(
                    f"{user_site} has packages and PYTHONNOUSERSITE is unset, so they "
                    "shadow this environment.",
                    "export PYTHONNOUSERSITE=1  (also in any Jupyter kernel.json)",
                    fatal=False,
                ))
        except Exception:
            pass
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        out.append(Problem(
            "pyarrow is missing; ledgers and task outputs are parquet.",
            "conda install -c conda-forge pyarrow   (NOT pip: the PyPI wheel links "
            "against the system libstdc++ and fails with GLIBCXX_3.4.31 on RHEL 8)",
        ))
    except Exception as e:
        out.append(Problem(
            f"pyarrow fails to import ({type(e).__name__}: {e}).",
            "pip uninstall -y pyarrow && conda install -c conda-forge pyarrow",
        ))
    return out


def check_paths(s: Settings) -> list[Problem]:
    out: list[Problem] = []
    for label, p in (("run root", s.paths.root), ("HF cache", s.paths.hf_home)):
        try:
            Path(p).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            out.append(Problem(f"cannot create {label} at {p}: {e}",
                               "check your quota and group permissions"))
            continue
        if "scratch" in str(p).lower():
            out.append(Problem(
                f"{label} is under scratch ({p}); Bouchet purges scratch on a timer.",
                "point BINDERFORGE_PATHS_ROOT at project space instead",
                fatal=False,
            ))
    return out


def check_scheduler(s: Settings, scheduler) -> list[Problem]:
    return [Problem(p, "see the message above", fatal="not found" in p or "account" in p)
            for p in scheduler.preflight()]


def check_af3(s: Settings) -> list[Problem]:
    out: list[Problem] = []
    st = weights.locate(s.paths.af3_model_dir)
    if not st.present:
        out.extend(Problem(p, "request weights at github.com/google-deepmind/alphafold3, "
                              "then set BINDERFORGE_PATHS_AF3_MODEL_DIR") for p in st.problems)
    else:
        for p in st.problems:
            out.append(Problem(p, "see the message above", fatal=st.compressed))

    db, how = lmod.find_db_dir(s.paths.af3_db_dir, s.fold.af3_module)
    if db is None:
        out.append(Problem(
            "AF3 genetic databases not found (tried the setting, $DB_DIR, and the "
            f"module system for {s.fold.af3_module}).",
            "module load " + s.fold.af3_module + " && echo $DB_DIR, then set "
            "BINDERFORGE_PATHS_AF3_DB_DIR",
        ))
    elif not Path(db).is_dir():
        out.append(Problem(f"AF3 database directory {db} (from {how}) does not exist.",
                           "check the path, or unset it to re-detect"))
    return out


def check_design_env(s: Settings) -> list[Problem]:
    """The design environment is separate and cannot be imported from here."""
    out: list[Problem] = []
    if s.design.env_mode == "conda":
        # We cannot activate it, but we can see whether it exists.
        roots = [Path.home() / ".conda" / "envs", Path.home() / "envs"]
        found = any((r / s.design.conda_env).is_dir() for r in roots)
        if not found and shutil.which("conda"):
            out.append(Problem(
                f"conda environment {s.design.conda_env!r} not found under "
                f"{roots[0]}.",
                "bash env/design_bouchet.sh   (run it inside an interactive GPU job; "
                "flash-attn compiles from source and login nodes forbid that)",
            ))
    elif s.design.env_mode == "apptainer":
        if not s.design.sif_path or not Path(s.design.sif_path).exists():
            out.append(Problem(
                f"Apptainer image not found: {s.design.sif_path}",
                "apptainer build binderforge-design.sif env/design_apptainer.def "
                "(on a compute node -- Apptainer is not on Bouchet login nodes)",
            ))
    return out


def run(s: Settings, plan: Plan, scheduler=None) -> list[Problem]:
    """All checks relevant to the stages that will actually run."""
    problems = check_python_env() + check_paths(s)
    if scheduler is not None:
        problems += check_scheduler(s, scheduler)
    if plan.includes(Stage.DESIGN) and s.design.backend != "modal":
        problems += check_design_env(s)
    needs_af3 = any(plan.includes(x) for x in (Stage.MSA, Stage.APO, Stage.PREPARE,
                                               Stage.FOLD, Stage.SCORE))
    if needs_af3:
        # An MSA-only run never loads the weights, so do not demand them.
        weights_needed = any(plan.includes(x) for x in (Stage.APO, Stage.FOLD))
        for p in check_af3(s):
            if not weights_needed and "af3.bin" in p.what:
                continue
            problems.append(p)
    return problems


def fatal(problems: list[Problem]) -> list[Problem]:
    return [p for p in problems if p.fatal]
