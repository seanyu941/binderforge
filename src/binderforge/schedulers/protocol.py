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
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable


class State(StrEnum):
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


class DependencyType(StrEnum):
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
    #: An explicit, possibly sparse list of task indices, for a RESUMED array:
    #: --array=0,3,7%max. Mutually exclusive with ``array`` -- a spec says
    #: either "this range" or "exactly these", never both, because a reader
    #: reconciling the two would have to guess which one the backend obeyed.
    #:
    #: The indices are the ORIGINAL ones, not a renumbering. A task derives its
    #: work from its index by reading the ledger, so re-queueing index 7 as
    #: task 0 would fold the wrong candidate.
    array_indices: tuple[int, ...] = ()
    #: Throttle for ``array_indices``; ``array`` carries its own as the third
    #: element. 0 means no limit.
    array_concurrency: int = 0
    depends_on: list[Dependency] = field(default_factory=list)
    log_dir: Path | None = None
    account: str | None = None
    mail_user: str | None = None
    mail_type: str | None = None

    def __post_init__(self) -> None:
        if self.array and self.array_indices:
            raise ValueError(
                f"{self.name}: give either array or array_indices, not both"
            )
        if any(i < 0 for i in self.array_indices):
            raise ValueError(f"{self.name}: task indices must be non-negative")
        if len(set(self.array_indices)) != len(self.array_indices):
            raise ValueError(f"{self.name}: duplicate task index")

    def task_indices(self) -> list[int]:
        """The concrete indices this job will run, or ``[]`` if it is not an
        array.

        Every backend wants this rather than the range arithmetic, and each
        one having its own copy of ``last - first + 1`` is how a sparse array
        would get counted wrong in exactly one of them.
        """
        if self.array_indices:
            return sorted(self.array_indices)
        if self.array:
            return list(range(self.array[0], self.array[1] + 1))
        return []

    @property
    def is_array(self) -> bool:
        return bool(self.array or self.array_indices)

    @property
    def n_tasks(self) -> int:
        return len(self.task_indices()) or 1

    @property
    def concurrency(self) -> int:
        """Max tasks at once; 0 for no limit."""
        if self.array_indices:
            return max(0, self.array_concurrency)
        return max(0, self.array[2]) if self.array else 0

    def array_spec(self) -> str | None:
        """The ``--array=`` value: a range, or an explicit list for a resume.

        Slurm accepts both forms, and a comma list is how a resumed array asks
        for its original indices back -- ``--array=3,17,90%8`` re-queues three
        tasks that still read joblist positions 3, 17 and 90.
        """
        if self.array_indices:
            base = ",".join(str(i) for i in sorted(self.array_indices))
        elif self.array:
            first, last, _ = self.array
            if last < first:
                raise ValueError(f"{self.name}: empty array range {first}-{last}")
            base = f"{first}-{last}"
        else:
            return None
        conc = self.concurrency
        return f"{base}%{conc}" if conc else base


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
