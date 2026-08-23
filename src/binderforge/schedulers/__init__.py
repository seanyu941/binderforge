"""Compute schedulers.

``get_scheduler("slurm" | "local")`` returns something satisfying the
``Scheduler`` protocol. Modal is deliberately *not* a scheduler: it cannot
express ``afterok`` dependencies, and AF3 cannot run there at all (licensed
weights, ~630GB databases staged on the cluster). Instead the design stage
gets a Modal-flavoured job script that a Slurm proxy job runs -- see
``jobs/03_design_modal.sbatch`` and ``docs/modal.md``.
"""

from __future__ import annotations

import shutil

from binderforge.errors import UserError
from binderforge.schedulers.protocol import (
    Dependency,
    DependencyType,
    JobSpec,
    Scheduler,
    State,
    SubmittedJob,
)

SCHEDULERS = ("slurm", "local")


def get_scheduler(name: str, **kwargs) -> Scheduler:
    key = (name or "").lower()
    if key == "slurm":
        from binderforge.schedulers.slurm_sched import SlurmScheduler

        return SlurmScheduler(**kwargs)
    if key == "local":
        from binderforge.schedulers.local_sched import LocalScheduler

        return LocalScheduler(**{k: v for k, v in kwargs.items() if k in ("runner", "echo")})
    raise UserError(f"unknown scheduler {name!r}. Choose from {SCHEDULERS}.")


def detect_scheduler() -> str:
    """On a cluster login node, prefer Slurm."""
    return "slurm" if shutil.which("sbatch") else "local"


__all__ = [
    "SCHEDULERS",
    "Dependency",
    "DependencyType",
    "JobSpec",
    "Scheduler",
    "State",
    "SubmittedJob",
    "detect_scheduler",
    "get_scheduler",
]
