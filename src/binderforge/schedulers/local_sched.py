"""Local scheduler: run the whole pipeline in your terminal, no cluster.

Exists for three reasons: testing the stage graph without Slurm, running a
pilot on a workstation, and giving a future front-end something to talk to in
development. It honours dependencies by simply running jobs in order and
refusing to start a job whose ``afterok`` dependency failed.

It is deliberately synchronous. A background-process version would need its
own state store, and the point of this class is to be too simple to be wrong.
"""

from __future__ import annotations

import itertools
import os
import subprocess
from pathlib import Path

from binderforge.schedulers.protocol import (
    DependencyType,
    JobSpec,
    State,
    SubmittedJob,
)


class LocalScheduler:
    name = "local"

    def __init__(self, *, runner=subprocess.run, echo=None):
        self._run = runner
        self._echo = echo or (lambda msg: None)
        self._counter = itertools.count(1)
        self._states: dict[str, State] = {}
        self._tasks: dict[str, dict[int, State]] = {}

    def submit(self, spec: JobSpec) -> SubmittedJob:
        job_id = f"local-{next(self._counter)}"
        n = (spec.array[1] - spec.array[0] + 1) if spec.array else 1

        for dep in spec.depends_on:
            state = self._states.get(dep.job_id, State.UNKNOWN)
            if dep.kind is DependencyType.AFTER_OK and state is not State.SUCCESS:
                self._echo(f"[local] skipping {spec.name}: {dep.job_id} is {state.value}")
                self._states[job_id] = State.CANCELLED
                self._tasks[job_id] = {i: State.CANCELLED for i in range(n)}
                return SubmittedJob(job_id=job_id, name=spec.name, n_tasks=n)

        indices = range(spec.array[0], spec.array[1] + 1) if spec.array else [None]
        task_states: dict[int, State] = {}
        for idx in indices:
            # The BF_* names every backend exports; see jobs/_common.sh.
            env = dict(os.environ)
            env["BF_SCHEDULER"] = "local"
            env["BF_JOB_ID"] = job_id
            if idx is not None:
                env["BF_TASK_ID"] = str(idx)
                env["BF_TASK_COUNT"] = str(n)
            if spec.log_dir:
                suffix = f"_{idx}" if idx is not None else ""
                env["BF_LOG_FILE"] = str(Path(spec.log_dir) / f"{spec.name}{suffix}.err")
            self._echo(f"[local] {spec.name}" + (f" task {idx}" if idx is not None else ""))
            # Through bash for the same reason as the Slurm backend: the
            # executable bit is not a dependency worth having.
            proc = self._run(["bash", str(spec.script), *spec.args], env=env,
                             capture_output=True, text=True)
            state = State.SUCCESS if proc.returncode == 0 else State.FAILED
            task_states[idx if idx is not None else 0] = state
            if spec.log_dir:
                log = Path(spec.log_dir)
                log.mkdir(parents=True, exist_ok=True)
                suffix = f"_{idx}" if idx is not None else ""
                (log / f"{spec.name}{suffix}.out").write_text(proc.stdout or "")
                (log / f"{spec.name}{suffix}.err").write_text(proc.stderr or "")

        self._tasks[job_id] = task_states
        vals = list(task_states.values())
        every_task_succeeded = all(v is State.SUCCESS for v in vals)
        self._states[job_id] = (
            State.SUCCESS if every_task_succeeded else State.FAILED
        )
        return SubmittedJob(job_id=job_id, name=spec.name, n_tasks=n)

    def states(self, job_ids: list[str]) -> dict[str, State]:
        return {j: self._states.get(j, State.UNKNOWN) for j in job_ids}

    def task_states(self, job_id: str) -> dict[int, State]:
        return dict(self._tasks.get(job_id, {}))

    def cancel(self, job_id: str) -> None:
        self._states[job_id] = State.CANCELLED

    def preflight(self) -> list[str]:
        return []
