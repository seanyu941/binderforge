"""Slurm scheduler.

Two details here are load-bearing and easy to get wrong.

**Arrays, never submit loops.** YCRC rate-limits job submission (roughly 190
per hour) and explicitly asks users to use job arrays or Dead Simple Queue
instead of looping over ``sbatch``. Every fan-out stage is one array job, so a
whole 7-stage pipeline costs about 7 submissions regardless of how many
designs or complexes it covers.

**Pending array tasks are reported as a collapsed range.** ``sacct`` prints
``12345_[3-31%8]`` for tasks that have not started, not one row per task, and
also emits ``.batch``/``.extern`` sub-steps that must be filtered out.
Expanding that range is the difference between "5 of 32 done" and "5 done, 27
missing".
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from binderforge.errors import ExternalError
from binderforge.schedulers.protocol import (
    Dependency,
    JobSpec,
    State,
    SubmittedJob,
)
from binderforge.units import parse_size

STATE_MAP = {
    "PENDING": State.PENDING,
    "CONFIGURING": State.PENDING,
    "REQUEUED": State.PENDING,
    "RESIZING": State.PENDING,
    "SUSPENDED": State.PENDING,
    "RUNNING": State.RUNNING,
    "COMPLETING": State.RUNNING,
    "COMPLETED": State.SUCCESS,
    "FAILED": State.FAILED,
    "TIMEOUT": State.FAILED,
    "OUT_OF_MEMORY": State.FAILED,
    "NODE_FAIL": State.FAILED,
    "BOOT_FAIL": State.FAILED,
    "DEADLINE": State.FAILED,
    "CANCELLED": State.CANCELLED,
    "PREEMPTED": State.CANCELLED,
}

_ARRAY_RANGE_RE = re.compile(r"^(\d+)_\[(.+?)\]$")
_ARRAY_TASK_RE = re.compile(r"^(\d+)_(\d+)$")


def parse_sacct(text: str) -> dict[str, State]:
    """Parse ``sacct --parsable2 --noheader --format=JobID,State``.

    Expands collapsed pending ranges and drops ``.batch``/``.extern`` steps.
    """
    out: dict[str, State] = {}
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        job_id, _, raw_state = line.partition("|")
        job_id = job_id.strip()
        if "." in job_id:  # .batch / .extern / .0 sub-steps
            continue
        # "CANCELLED by 12345" -> "CANCELLED"
        state = STATE_MAP.get(raw_state.strip().split()[0] if raw_state.strip() else "",
                              State.UNKNOWN)
        m = _ARRAY_RANGE_RE.match(job_id)
        if m:
            base, spec = m.groups()
            for raw_part in spec.split(","):
                part = raw_part.split("%")[0]  # 3-31%8 -> 3-31
                if "-" in part:
                    lo, _, hi = part.partition("-")
                    try:
                        for i in range(int(lo), int(hi) + 1):
                            out[f"{base}_{i}"] = state
                    except ValueError:
                        continue
                elif part.isdigit():
                    out[f"{base}_{part}"] = state
        else:
            out[job_id] = state
    return out


def build_script(spec: JobSpec, *, account: str | None = None,
                 mail_user: str | None = None, mail_type: str | None = None) -> str:
    """Render the sbatch wrapper. Returned as text so it can be inspected."""
    lines = ["#!/bin/bash", f"#SBATCH --job-name={spec.name}"]
    for d in spec.directives:
        lines.append(f"#SBATCH {d}")
    arr = spec.array_spec()
    if arr:
        lines.append(f"#SBATCH --array={arr}")
    acct = spec.account or account
    if acct:
        lines.append(f"#SBATCH --account={acct}")
    mu = spec.mail_user or mail_user
    if mu:
        lines.append(f"#SBATCH --mail-user={mu}")
        lines.append(f"#SBATCH --mail-type={spec.mail_type or mail_type or 'END,FAIL'}")
    log_dir = Path(spec.log_dir) if spec.log_dir else None
    if log_dir:
        pattern = "%A_%a" if arr else "%j"
        lines.append(f"#SBATCH --output={log_dir}/{spec.name}_{pattern}.out")
        lines.append(f"#SBATCH --error={log_dir}/{spec.name}_{pattern}.err")
    # The one place Slurm's variables are translated into the BF_* names the
    # stage scripts read; jobs/_common.sh documents them.
    exports = [
        "export BF_SCHEDULER=slurm",
        'export BF_JOB_ID="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-}}"',
        'export BF_CPUS="${SLURM_CPUS_PER_TASK:-1}"',
    ]
    if arr:
        exports += ['export BF_TASK_ID="${SLURM_ARRAY_TASK_ID}"',
                    'export BF_TASK_COUNT="${SLURM_ARRAY_TASK_COUNT}"']
    if log_dir:
        ids = '"${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"' if arr else '"${SLURM_JOB_ID}"'
        exports.append(f"export BF_LOG_FILE={_q(f'{log_dir}/{spec.name}_')}{ids}.err")
    lines += [
        "",
        "set -euo pipefail",
        *exports,
        'echo "[binderforge] host=$(hostname) job=${BF_JOB_ID:-none} '
        'task=${BF_TASK_ID:-none} started=$(date -Is)"',
        "",
        # Invoked through `bash`, deliberately, rather than executed directly.
        # Relying on the executable bit is fragile in ways that only surface
        # once the job is already queued: the bit does not survive downloading
        # files one at a time, some copy and archive paths drop it, and a
        # filesystem mounted noexec ignores it entirely. The failure is
        # `Permission denied` from inside the Slurm wrapper, hours later.
        " ".join(["exec", "bash", _q(str(spec.script))] + [_q(a) for a in spec.args]),
        "",
    ]
    return "\n".join(lines)


def _q(s: str) -> str:
    import shlex

    return shlex.quote(s)


def _dependency_flag(deps: list[Dependency]) -> str | None:
    if not deps:
        return None
    by_kind: dict[str, list[str]] = {}
    for d in deps:
        by_kind.setdefault(d.kind.value, []).append(d.job_id)
    return ",".join(f"{kind}:{':'.join(jids)}" for kind, jids in by_kind.items())


class SlurmScheduler:
    name = "slurm"

    def __init__(self, *, account: str | None = None, mail_user: str | None = None,
                 mail_type: str | None = None, script_dir: Path | None = None,
                 runner=subprocess.run, login_hint: str = "", account_hint: str = ""):
        self.account = account
        # Site-specific wording from the site profile, appended to neutral advice.
        self.login_hint = login_hint
        self.account_hint = account_hint
        self.mail_user = mail_user
        self.mail_type = mail_type
        self.script_dir = Path(script_dir) if script_dir else None
        self._run = runner

    # -------------------------------------------------------------- submit
    def submit(self, spec: JobSpec) -> SubmittedJob:
        script_text = build_script(
            spec, account=self.account, mail_user=self.mail_user, mail_type=self.mail_type
        )
        cmd = ["sbatch", "--parsable"]
        dep = _dependency_flag(spec.depends_on)
        if dep:
            cmd.append(f"--dependency={dep}")
            # Without this a dependency that can never be satisfied leaves the
            # job pending forever with reason DependencyNeverSatisfied.
            cmd.append("--kill-on-invalid-dep=yes")

        if self.script_dir:
            self.script_dir.mkdir(parents=True, exist_ok=True)
            path = self.script_dir / f"{spec.name}.sbatch"
            path.write_text(script_text)
            path.chmod(0o755)
            cmd.append(str(path))
            proc = self._run(cmd, capture_output=True, text=True)
        else:
            proc = self._run(cmd, input=script_text, capture_output=True, text=True)

        if proc.returncode != 0:
            raise ExternalError(
                f"sbatch failed for {spec.name}: {(proc.stderr or '').strip()}\n"
                "If this mentions a rate limit, you are submitting too many jobs; "
                "fan-out should be an array, not a loop."
            )
        job_id = (proc.stdout or "").strip().split(";")[0].strip()
        if not job_id:
            raise ExternalError(f"sbatch returned no job id for {spec.name}")
        n = 1
        if spec.array:
            n = spec.array[1] - spec.array[0] + 1
        return SubmittedJob(job_id=job_id, name=spec.name, n_tasks=n)

    # -------------------------------------------------------------- status
    def _sacct(self, job_ids: list[str]) -> dict[str, State]:
        if not job_ids:
            return {}
        proc = self._run(
            ["sacct", "-j", ",".join(job_ids), "--format=JobID,State",
             "--noheader", "--parsable2"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise ExternalError(f"sacct failed: {(proc.stderr or '').strip()}")
        return parse_sacct(proc.stdout or "")

    def states(self, job_ids: list[str]) -> dict[str, State]:
        raw = self._sacct(job_ids)
        out: dict[str, State] = {}
        for jid in job_ids:
            if jid in raw:
                out[jid] = raw[jid]
                continue
            # An array job has no bare row; roll its tasks up.
            tasks = [s for k, s in raw.items() if k.startswith(f"{jid}_")]
            out[jid] = _rollup(tasks) if tasks else State.UNKNOWN
        return out

    def task_states(self, job_id: str) -> dict[int, State]:
        raw = self._sacct([job_id])
        out: dict[int, State] = {}
        for k, v in raw.items():
            m = _ARRAY_TASK_RE.match(k)
            if m and m.group(1) == job_id:
                out[int(m.group(2))] = v
        return out

    def details(self, job_ids: list[str]) -> dict[str, dict]:
        """Aggregated sacct facts, for failures a job script cannot report.

        Array-aware on purpose. An earlier version merged every task of an
        array into one record with ``setdefault("state", ...)``, so it reported
        whichever row sacct happened to print first: an 84-task array with 3
        early failures and 80 still running was announced as "FAILED", while
        the rollup in ``states()`` correctly said RUNNING. The two contradicted
        each other in the same output, and the MaxRSS shown belonged to an
        ``.extern`` row of a task that had barely started.

        Returns per job: a rolled-up ``state``, ``task_states`` counts,
        ``n_tasks``, whether every task has finished, the largest MaxRSS seen
        and the exit codes of failing tasks.
        """
        if not job_ids:
            return {}
        proc = self._run(
            ["sacct", "-j", ",".join(job_ids),
             "--format=JobID,State,MaxRSS,ReqMem,Elapsed,ExitCode",
             "--noheader", "--parsable2"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            return {}

        # base -> task key -> fields. Task key is the array index, or None for
        # a non-array job.
        tasks: dict[str, dict[object, dict[str, str]]] = {}
        meta: dict[str, dict[str, str]] = {}

        for line in (proc.stdout or "").splitlines():
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 6:
                continue
            jid, state, maxrss, reqmem, elapsed, exitcode = parts[:6]
            step = "." in jid
            core = jid.split(".")[0]

            expanded: list[tuple[str, object]] = []
            m = _ARRAY_RANGE_RE.match(core)
            if m:
                base, spec = m.groups()
                for raw_part in spec.split(","):
                    part = raw_part.split("%")[0]
                    if "-" in part:
                        lo, _, hi = part.partition("-")
                        try:
                            expanded += [(base, i) for i in range(int(lo), int(hi) + 1)]
                        except ValueError:
                            continue
                    elif part.isdigit():
                        expanded.append((base, int(part)))
            else:
                m2 = _ARRAY_TASK_RE.match(core)
                if m2:
                    expanded.append((m2.group(1), int(m2.group(2))))
                else:
                    expanded.append((core, None))

            for base, task in expanded:
                slot = tasks.setdefault(base, {}).setdefault(task, {})
                info = meta.setdefault(base, {})
                # The parent row carries the authoritative State; .batch and
                # .extern carry MaxRSS. Never let .extern set the state.
                if state and not jid.endswith(".extern") and (
                        not step or "state" not in slot):
                    slot["state"] = state.split()[0]
                if exitcode and not jid.endswith(".extern") and not step:
                    slot["exit_code"] = exitcode
                if (maxrss and maxrss not in ("", "0")
                        and parse_size(maxrss) > parse_size(info.get("max_rss", ""))):
                    info["max_rss"] = maxrss
                if reqmem:
                    info.setdefault("req_mem", reqmem)
                if elapsed:
                    info.setdefault("elapsed", elapsed)

        out: dict[str, dict] = {}
        for base, by_task in tasks.items():
            raw = [f.get("state", "") for f in by_task.values() if f.get("state")]
            normalised = [STATE_MAP.get(r, State.UNKNOWN) for r in raw]
            counts: dict[str, int] = {}
            for r in raw:
                counts[r] = counts.get(r, 0) + 1
            failing = sorted({f.get("exit_code", "") for f in by_task.values()
                              if f.get("exit_code")
                              and STATE_MAP.get(f.get("state", ""), State.UNKNOWN)
                              is State.FAILED} - {""})
            out[base] = {
                **meta.get(base, {}),
                # RAW, not normalised. STATE_MAP folds OUT_OF_MEMORY and
                # TIMEOUT into FAILED, which is right for progress logic and
                # useless for diagnosis -- those two words are the entire
                # answer to "why". `normalised` carries the rollup separately.
                "state": _rollup_raw(raw),
                "normalised": _rollup(normalised).value if normalised else State.UNKNOWN.value,
                "task_states": counts,
                "n_tasks": len(by_task),
                "all_terminal": bool(normalised) and all(s.is_terminal for s in normalised),
                "n_failed": sum(1 for s in normalised if s is State.FAILED),
                "failing_exit_codes": failing,
            }
        return out

    def cancel(self, job_id: str) -> None:
        proc = self._run(["scancel", job_id], capture_output=True, text=True)
        if proc.returncode != 0:
            raise ExternalError(f"scancel failed: {(proc.stderr or '').strip()}")

    # ----------------------------------------------------------- preflight
    def preflight(self) -> list[str]:
        problems = []
        if not shutil.which("sbatch"):
            problems.append(" ".join(filter(None, (
                "sbatch not found -- you are not on a node that can submit Slurm jobs.",
                self.login_hint))))
        if not shutil.which("sacct"):
            problems.append("sacct not found; job status will be unavailable.")
        if not self.account:
            problems.append(" ".join(filter(None, (
                "no Slurm account set. Pass --account, or set "
                "BINDERFORGE_CLUSTER_ACCOUNT.",
                self.account_hint))))
        return problems


#: Which raw Slurm state to surface when tasks disagree. Ordered by how much
#: it tells you: a memory kill explains itself, a bare FAILED does not.
_RAW_PRECEDENCE = ("OUT_OF_MEMORY", "TIMEOUT", "NODE_FAIL", "BOOT_FAIL",
                   "DEADLINE", "FAILED", "CANCELLED", "PREEMPTED")


def _rollup_raw(raw: list[str]) -> str:
    """One raw state for a whole array, preserving the informative wording."""
    if not raw:
        return State.UNKNOWN.value
    # Anything still going means the array is still going.
    for live in ("RUNNING", "COMPLETING", "PENDING", "CONFIGURING", "REQUEUED"):
        if live in raw:
            return "RUNNING" if live in ("RUNNING", "COMPLETING") else live
    for candidate in _RAW_PRECEDENCE:
        if candidate in raw:
            return candidate
    if all(r == "COMPLETED" for r in raw):
        return "COMPLETED"
    return State.UNKNOWN.value


def _rollup(tasks: list[State]) -> State:
    """One state for a whole array: worst-but-not-yet-finished wins.

    SUCCESS requires that EVERY task succeeded. Falling through to SUCCESS
    when the states are merely unrecognised would report a stage as finished
    on the strength of output we could not parse -- the one wrong answer that
    is worse than saying "I do not know".
    """
    if not tasks:
        return State.UNKNOWN
    if any(t in (State.PENDING, State.RUNNING) for t in tasks):
        return State.RUNNING if State.RUNNING in tasks else State.PENDING
    if any(t is State.FAILED for t in tasks):
        return State.FAILED
    if any(t is State.CANCELLED for t in tasks):
        return State.CANCELLED
    if all(t is State.SUCCESS for t in tasks):
        return State.SUCCESS
    return State.UNKNOWN
