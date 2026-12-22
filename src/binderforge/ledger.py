"""Ledgers: identity carried forward, never reconstructed.

Two ledgers, chained:

* ``design/plan.json`` -- one entry per *array task*: which seed, which
  scaffold, which prompt string. Written at submit time, so N is known before
  any GPU runs (Slurm needs the array size up front).
* ``screen/candidates.json`` -- one entry per *candidate*: array index to
  candidate id and sequence. Written after triage.

The join key is the candidate id, minted once at generation. Never re-derive
the link by matching sequences: two design tasks can converge on the same
sequence, and a sequence-match join would silently merge them and lose a row.

A ledger also records what was *expected*. That is the only way to notice that
2 of 128 tasks produced nothing -- walking an output directory can only ever
show you what succeeded.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from binderforge.errors import StateError, UserError
from binderforge.runs import write_json_atomic


@dataclass(frozen=True)
class DesignTask:
    """One array task: a batch of designs sharing a seed and a prompt."""
    task_id: int
    seed: int
    prompt: str
    scaffold_canonical: str
    is_antibody: bool
    batch_size: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DesignPlan:
    """The design ledger. ``n_tasks`` is what Slurm's --array is sized from."""
    run_id: str
    target_id: str
    scaffold_canonical: str
    tasks: list[DesignTask] = field(default_factory=list)
    created_at: str = ""
    n_requested: int = 0

    @property
    def n_tasks(self) -> int:
        return len(self.tasks)

    @property
    def n_designs(self) -> int:
        return sum(t.batch_size for t in self.tasks)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "target_id": self.target_id,
            "scaffold_canonical": self.scaffold_canonical,
            "created_at": self.created_at or datetime.now(UTC).isoformat(timespec="seconds"),
            "n_requested": self.n_requested,
            "n_tasks": self.n_tasks,
            "n_designs": self.n_designs,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    def write(self, path: Path) -> Path:
        from binderforge import records

        write_json_atomic(Path(path), records.check(records.DesignPlanRecord, self.to_dict()))
        return Path(path)

    @classmethod
    def read(cls, path: Path) -> DesignPlan:
        p = Path(path)
        if not p.exists():
            raise StateError(
                f"no design plan at {p} -- the run was not planned, or you are "
                "looking at a bring-your-own-candidates run."
            )
        d = json.loads(p.read_text())
        return cls(
            run_id=d["run_id"], target_id=d["target_id"],
            scaffold_canonical=d["scaffold_canonical"],
            created_at=d.get("created_at", ""), n_requested=d.get("n_requested", 0),
            tasks=[DesignTask(**t) for t in d["tasks"]],
        )

    def task(self, task_id: int) -> DesignTask:
        for t in self.tasks:
            if t.task_id == task_id:
                return t
        raise StateError(
            f"array task {task_id} is not in the plan (it has {self.n_tasks} tasks, "
            "0..%d). The job script and the ledger have diverged." % (self.n_tasks - 1)
        )


@dataclass(frozen=True)
class Candidate:
    """One designed (or supplied) binder sequence, on its way to AF3."""
    candidate_id: str
    sequence: str
    source: str  # "design" or "byo"
    seed: int | None = None
    task_id: int | None = None
    design_score: float | None = None
    is_antibody: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ScreenLedger:
    """array index -> candidate. Index N of ``entries`` is array task N."""
    run_id: str
    target_id: str
    entries: list[Candidate] = field(default_factory=list)
    created_at: str = ""

    @property
    def n(self) -> int:
        return len(self.entries)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "target_id": self.target_id,
            "created_at": self.created_at or datetime.now(UTC).isoformat(timespec="seconds"),
            "n": self.n,
            "entries": [
                {"array_index": i, **c.to_dict()} for i, c in enumerate(self.entries)
            ],
        }

    def write(self, path: Path) -> Path:
        from binderforge import records

        self._check_unique()
        write_json_atomic(Path(path), records.check(records.ScreenLedgerRecord, self.to_dict()))
        return Path(path)

    @classmethod
    def read(cls, path: Path) -> ScreenLedger:
        p = Path(path)
        if not p.exists():
            raise StateError(f"no screen ledger at {p} -- triage has not run yet.")
        d = json.loads(p.read_text())
        entries = []
        for entry in sorted(d["entries"], key=lambda x: x["array_index"]):
            fields = {k: v for k, v in entry.items() if k != "array_index"}
            entries.append(Candidate(**fields))
        return cls(run_id=d["run_id"], target_id=d["target_id"],
                   entries=entries, created_at=d.get("created_at", ""))

    def by_id(self) -> dict[str, Candidate]:
        return {c.candidate_id: c for c in self.entries}

    def at(self, array_index: int) -> Candidate:
        if not 0 <= array_index < self.n:
            raise StateError(
                f"array index {array_index} outside 0..{self.n - 1}. The fold array "
                "was sized from a different ledger than the one on disk."
            )
        return self.entries[array_index]

    def _check_unique(self) -> None:
        seen: set[str] = set()
        for c in self.entries:
            if c.candidate_id in seen:
                raise UserError(
                    f"duplicate candidate id {c.candidate_id!r} in the screen ledger. "
                    "Ids must be unique -- scoring joins on them."
                )
            seen.add(c.candidate_id)


def missing_outputs(ledger: ScreenLedger, produced_ids: set[str]) -> list[Candidate]:
    """What the ledger expected but the outputs do not contain.

    The point of recording expectations: a directory walk shows successes
    only, so silent losses are invisible without this comparison.
    """
    return [c for c in ledger.entries if c.candidate_id not in produced_ids]
