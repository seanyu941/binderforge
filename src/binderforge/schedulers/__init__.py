"""Compute schedulers.

``get_scheduler("slurm" | "local" | "kubernetes")`` returns something
satisfying the ``Scheduler`` protocol. Modal is deliberately *not* a scheduler: it cannot
express ``afterok`` dependencies, and AF3 cannot run there at all (licensed
weights, ~630GB databases staged on the cluster). Instead the design stage
gets a Modal-flavoured job script that a Slurm proxy job runs -- see
``jobs/03_design_modal.sh`` and ``docs/modal.md``.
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

SCHEDULERS = ("slurm", "local", "kubernetes")


def get_scheduler(name: str, **kwargs) -> Scheduler:
    key = (name or "").lower()
    if key == "slurm":
        from binderforge.schedulers.slurm_sched import SlurmScheduler

        return SlurmScheduler(**kwargs)
    if key == "local":
        from binderforge.schedulers.local_sched import LocalScheduler

        accepted = ("runner", "echo", "gpus", "cpu_slots")
        return LocalScheduler(**{k: v for k, v in kwargs.items() if k in accepted})
    if key in ("kubernetes", "k8s"):
        from binderforge.schedulers.k8s_sched import KubernetesScheduler

        return KubernetesScheduler(**kwargs)
    raise UserError(f"unknown scheduler {name!r}. Choose from {SCHEDULERS}.")


def detect_scheduler() -> str:
    """On a cluster login node, prefer Slurm.

    Never Kubernetes: running inside a pod is not evidence that the user
    wants Jobs created in its namespace, so that one is always asked for.
    """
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
