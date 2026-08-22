"""What a scheduler must be able to do.

The interface is deliberately small: submit a job (optionally an array,
optionally dependent on earlier jobs), report status, cancel. Everything above
this layer -- the pipeline, the CLI, a future HTTP service -- talks only to
this and never learns whether it got Slurm, a local subprocess, or Modal.

Dependencies are the reason this is not just "run a command". The whole
pipeline is queued in one shot and then left alone, which requires the
scheduler to understand "start stage 4 only if stage 3 succeeded".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Protocol, runtime_checkable


class State(str, Enum):
    """Normalised across backends so ``status`` reads the same everywhere."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    UNKNOWN = "UNKNOWN"

    @property
    def is_terminal(self) -> bool:
        return self in (State.SUCCESS, State.FAILED, State.CANCELLED)


class DependencyType(str, Enum):
    #: run only if the dependency succeeded
    AFTER_OK = "afterok"
    #: run once the dependency finishes, whatever the outcome. Used for
    #: scoring: two dead array tasks must not hide 126 good results.
    AFTER_ANY = "afterany"


@dataclass(frozen=True)
class Dependency:
    job_id: str
    kind: DependencyType = DependencyType.AFTER_OK


@dataclass(frozen=True)
class JobSpec:
    """One unit of scheduled work.

    ``script`` is a path to an executable job script; ``args`` are its
    arguments. Nothing else is passed, because a job script is a pure function
    of its arguments -- it reads a ``.env`` contract from the run directory
    rather than inheriting environment or working directory.
    """

    name: str
    script: Path
    args: list[str] = field(default_factory=list)
    #: sbatch directives, e.g. ["--partition=day", "--time=06:00:00"]
    directives: list[str] = field(default_factory=list)
    #: (first, last, max_concurrent) -> --array=first-last%max
    array: tuple[int, int, int] | None = None
    depends_on: list[Dependency] = field(default_factory=list)
    log_dir: Path | None = None
    account: str | None = None
    mail_user: str | None = None
    mail_type: str | None = None

    def array_spec(self) -> str | None:
        if not self.array:
            return None
        first, last, conc = self.array
        if last < first:
            raise ValueError(f"{self.name}: empty array range {first}-{last}")
        base = f"{first}-{last}"
        return f"{base}%{conc}" if conc and conc > 0 else base


@dataclass(frozen=True)
class SubmittedJob:
    job_id: str
    name: str
    n_tasks: int = 1

    def as_dependency(self, kind: DependencyType = DependencyType.AFTER_OK) -> Dependency:
        return Dependency(job_id=self.job_id, kind=kind)


@runtime_checkable
class Scheduler(Protocol):
    name: str

    def submit(self, spec: JobSpec) -> SubmittedJob: ...

    def states(self, job_ids: list[str]) -> dict[str, State]: ...

    def task_states(self, job_id: str) -> dict[int, State]: ...

    def cancel(self, job_id: str) -> None: ...

    def preflight(self) -> list[str]: ...
