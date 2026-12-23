"""Local scheduler: run the whole pipeline in your terminal, no cluster.

Exists for three reasons: testing the stage graph without Slurm, running a
pilot on a workstation, and giving a future front-end something to talk to in
development. It honours dependencies by simply running jobs in order and
refusing to start a job whose ``afterok`` dependency failed.

Each job is still synchronous: ``submit`` returns when the job has finished,
so stages run in order and dependencies need no bookkeeping. A background
version would need its own state store, and the point of this class is to be
too simple to be wrong.

The tasks of one ARRAY run concurrently, though, and how many is decided by
what they need. Every array in this pipeline is a GPU stage (design, fold), so
a bound of "CPU count" would put four AlphaFold processes on a workstation's
one GPU and run it out of memory. A GPU array therefore runs one task per
visible GPU, each pinned to its own with CUDA_VISIBLE_DEVICES, and a machine
with no visible GPU runs them one at a time -- as before. A CPU array runs up
to min(cpu_count, 4). Either way, never more than the array's own cap (the %N
of --array=0-N%M), as under Slurm.
"""

from __future__ import annotations

import functools
import itertools
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from binderforge.schedulers.protocol import (
    DependencyType,
    JobSpec,
    State,
    SubmittedJob,
)


class LocalScheduler:
    name = "local"

    def __init__(self, *, runner=subprocess.run, echo=None,
                 gpus: list[str] | None = None, cpu_slots: int | None = None):
        self._run = runner
        self._echo = echo or (lambda msg: None)
        self._counter = itertools.count(1)
        self._states: dict[str, State] = {}
        self._tasks: dict[str, dict[int, State]] = {}
        #: The GPUs tasks may be pinned to; detected unless given.
        self.gpus = visible_gpus() if gpus is None else list(gpus)
        self.cpu_slots = cpu_slots or min(os.cpu_count() or 1, 4)
        self._lock = threading.Lock()

    def slots(self, spec: JobSpec) -> int:
        """How many of this job's tasks may run at once."""
        needs_gpu = any(d.startswith("--gpus=") for d in spec.directives)
        n = len(self.gpus) if needs_gpu else self.cpu_slots
        if spec.array and spec.array[2] and spec.array[2] > 0:
            n = min(n, spec.array[2])
        return max(n, 1)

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

        indices: list[int | None] = (list(range(spec.array[0], spec.array[1] + 1))
                                     if spec.array else [None])
        needs_gpu = any(d.startswith("--gpus=") for d in spec.directives)
        # A pool of GPU ids: a task takes one, runs pinned to it, gives it back.
        free_gpus = list(self.gpus)
        task_states: dict[int, State] = {}

        def run_task(idx: int | None) -> None:
            gpu = None
            if needs_gpu and free_gpus:
                with self._lock:
                    gpu = free_gpus.pop()
            try:
                state = self._run_one(spec, job_id, n, idx, gpu)
            finally:
                if gpu is not None:
                    with self._lock:
                        free_gpus.append(gpu)
            with self._lock:
                task_states[idx if idx is not None else 0] = state

        workers = min(self.slots(spec), len(indices))
        if workers == 1:
            for idx in indices:
                run_task(idx)
        else:
            self._echo(f"[local] {spec.name}: {len(indices)} tasks, {workers} at a time"
                       + (f" on GPUs {','.join(self.gpus)}" if needs_gpu else ""))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run_task, indices))

        self._tasks[job_id] = dict(sorted(task_states.items()))
        vals = list(task_states.values())
        every_task_succeeded = all(v is State.SUCCESS for v in vals)
        self._states[job_id] = (
            State.SUCCESS if every_task_succeeded else State.FAILED
        )
        return SubmittedJob(job_id=job_id, name=spec.name, n_tasks=n)

    def _run_one(self, spec: JobSpec, job_id: str, n: int, idx: int | None,
                 gpu: str | None) -> State:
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
        if gpu is not None:
            # Each concurrent task sees exactly one GPU, as a Slurm task
            # given --gpus=1 would.
            env["CUDA_VISIBLE_DEVICES"] = gpu
        self._echo(f"[local] {spec.name}" + (f" task {idx}" if idx is not None else "")
                   + (f" on GPU {gpu}" if gpu is not None else ""))
        # Through bash for the same reason as the Slurm backend: the
        # executable bit is not a dependency worth having.
        proc = self._run([bash_path(), str(spec.script), *spec.args], env=env,
                         capture_output=True, text=True)
        state = State.SUCCESS if proc.returncode == 0 else State.FAILED
        if spec.log_dir:
            log = Path(spec.log_dir)
            log.mkdir(parents=True, exist_ok=True)
            suffix = f"_{idx}" if idx is not None else ""
            (log / f"{spec.name}{suffix}.out").write_text(proc.stdout or "")
            (log / f"{spec.name}{suffix}.err").write_text(proc.stderr or "")
        return state

    def states(self, job_ids: list[str]) -> dict[str, State]:
        return {j: self._states.get(j, State.UNKNOWN) for j in job_ids}

    def task_states(self, job_id: str) -> dict[int, State]:
        return dict(self._tasks.get(job_id, {}))

    def cancel(self, job_id: str) -> None:
        self._states[job_id] = State.CANCELLED

    def preflight(self) -> list[str]:
        return []


@functools.lru_cache(maxsize=1)
def bash_path() -> str:
    """A bash that actually runs, as an absolute path.

    Not the bare name. On Windows, CreateProcess searches System32 *before*
    PATH, and System32 may hold bash.exe -- the WSL launcher, which prints
    "...has no installed distributions" and exits 1 whatever you ask it. So
    `["bash", script]` can reach a program that is not a shell at all, and no
    amount of PATH ordering changes it. Every candidate is run before it is
    trusted.

    Falls back to the bare name when nothing answers, so the failure is the
    familiar "bash not found" rather than something from this function.
    """
    seen: list[str] = []
    for name in ("bash", "sh"):
        found = shutil.which(name)
        if found and found not in seen:
            seen.append(found)
    if os.name == "nt":
        # Git for Windows, wherever it is, is a real bash.
        for guess in (r"C:\Program Files\Git\bin\bash.exe",
                      r"C:\Program Files (x86)\Git\bin\bash.exe"):
            if guess not in seen and Path(guess).is_file():
                seen.append(guess)
    for candidate in seen:
        try:
            probe = subprocess.run([candidate, "-c", "printf ok"],
                                   capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.stdout.strip() == "ok":
            return candidate
    return "bash"


def visible_gpus() -> list[str]:
    """The GPU ids this machine offers, as CUDA_VISIBLE_DEVICES would name them.

    CUDA_VISIBLE_DEVICES first: if something already restricted this process
    (a Slurm allocation, a container), those are the only GPUs it may use.
    Otherwise nvidia-smi's list. None found -- no NVIDIA driver, or a laptop
    -- means GPU arrays run one task at a time, which is what they always did.
    """
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g.strip() for g in env.split(",") if g.strip() and g.strip() != "-1"]
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    try:
        out = subprocess.run([smi, "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if out.returncode != 0:
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]
