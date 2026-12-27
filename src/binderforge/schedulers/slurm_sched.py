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

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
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

#: `gres/gpu=8` inside a TRES list such as `cpu=48,gres/gpu=8,mem=200G`.
_TRES_GPU_RE = re.compile(r"(?:^|,)gres/gpu=(\d+)(?:,|$)")


@dataclass(frozen=True)
class Limits:
    """What the site will let one user have in flight, as `sacctmgr` says.

    Each field is None when nothing was discovered, which is not the same as
    "no limit": `sacctmgr` may be absent, the association may not be readable,
    or the field may be empty because the site never set it. A None is
    therefore reported as nothing at all, never as "unlimited".

    `max_submit` counts array *tasks*, not array jobs -- Slurm charges
    MaxSubmitJobs per task, which is the limit a 500-design screen meets first.
    """
    max_submit: int | None = None   # MaxSubmitJobs / MaxSubmitJobsPU
    max_jobs: int | None = None     # MaxJobs / MaxJobsPU: running at once
    max_gpus: int | None = None     # gres/gpu from GrpTRES / MaxTRESPU
    sources: tuple[str, ...] = ()   # which records these came from

    @property
    def empty(self) -> bool:
        return (self.max_submit, self.max_jobs, self.max_gpus) == (None, None, None)


def _tightest(a: int | None, b: int | None) -> int | None:
    """The binding one of two limits, ignoring the absent."""
    if a is None:
        return b
    if b is None:
        return a
    return min(a, b)


def _limit(raw: str) -> int | None:
    """One sacctmgr cell to an int, or None for "nothing said here".

    Slurm prints an unset limit as an empty cell. It never prints 0 for "no
    limit" -- 0 means nothing may run -- so a 0 is passed through as itself.
    """
    raw = raw.strip()
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _gpus_in_tres(raw: str) -> int | None:
    m = _TRES_GPU_RE.search(raw.strip())
    return int(m.group(1)) if m else None


_ARRAY_RANGE_RE = re.compile(r"^(\d+)_\[(.+?)\]$")
_ARRAY_TASK_RE = re.compile(r"^(\d+)_(\d+)$")


def expand_job_id(core: str) -> list[tuple[str, int | None]]:
    """One sacct JobID to the (base, array task) pairs it stands for.

    sacct collapses an array's pending tasks into ``123_[3-31%8]``, prints a
    running one as ``123_7``, and a plain job as ``123``. Three callers need
    this -- states(), details() and accounting -- and two of them used to
    carry their own copy of the expansion.
    """
    m = _ARRAY_RANGE_RE.match(core)
    if m:
        base, spec = m.groups()
        out: list[tuple[str, int | None]] = []
        for raw_part in spec.split(","):
            part = raw_part.split("%")[0]        # 3-31%8 -> 3-31
            if "-" in part:
                lo, _, hi = part.partition("-")
                try:
                    out += [(base, i) for i in range(int(lo), int(hi) + 1)]
                except ValueError:
                    continue
            elif part.isdigit():
                out.append((base, int(part)))
        return out
    m2 = _ARRAY_TASK_RE.match(core)
    if m2:
        return [(m2.group(1), int(m2.group(2)))]
    return [(core, None)]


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
        for base, task in expand_job_id(job_id):
            out[f"{base}_{task}" if task is not None else base] = state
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
        'task=${BF_TASK_ID:-none} started=$(date -Iseconds)"',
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


#: How a pending reason should be read, worst first. Slurm has dozens of
#: reason codes and they are not equally interesting: most runs sit at
#: Priority, which is the system working. The three that matter are the ones
#: that will never resolve on their own.
#:
#:   blocked   it will not start until somebody changes something
#:   limited   an account, QOS or partition limit is holding it back
#:   waiting   normal queueing; it will start
#:
#: Matched as a prefix, because Slurm appends detail to several of these
#: ("ReqNodeNotAvail, UnavailableNodes:a1132u18n03").
PENDING_REASONS: tuple[tuple[str, str, str], ...] = (
    # (prefix, severity, what to do about it)
    ("DependencyNeverSatisfied", "blocked",
     "an earlier stage failed, so this one can never run. Cancel the run."),
    ("JobHeldUser", "blocked",
     "held by you: `scontrol release <jobid>`."),
    ("JobHeldAdmin", "blocked",
     "held by an administrator; ask the cluster's support desk why."),
    ("launch failed requeued held", "blocked",
     "the launch failed and Slurm held it. Check the node, then "
     "`scontrol release <jobid>`."),
    ("BadConstraints", "blocked",
     "no node satisfies the constraint asked for; check the site profile."),
    ("PartitionTimeLimit", "blocked",
     "the time limit exceeds what this partition allows. Lower it."),
    ("PartitionNodeLimit", "blocked",
     "more nodes requested than this partition allows."),
    ("PartitionConfig", "blocked",
     "the request cannot be satisfied by this partition as configured."),
    ("PartitionDown", "blocked", "the partition is down."),
    ("InvalidAccount", "blocked",
     "the account is not valid here; set BINDERFORGE_CLUSTER_ACCOUNT."),
    ("InvalidQOS", "blocked", "the QOS is not valid for this account."),
    ("ReqNodeNotAvail", "limited",
     "the nodes it needs are unavailable -- usually a maintenance "
     "reservation. It will start when the window ends."),
    ("QOSMax", "limited",
     "a QOS limit is capping you; it will start as your other jobs finish."),
    ("QOSGrp", "limited", "a QOS group limit is capping this account."),
    ("AssocMax", "limited",
     "an association limit is capping you; it will start as others finish."),
    ("AssocGrp", "limited",
     "an account-level limit is capping this group -- often an exhausted "
     "allocation. `sshare -U -u $USER` shows which accounts you may use."),
    ("Dependency", "waiting",
     "an earlier stage has not finished. Expected: every stage is queued at "
     "once, so only the first competes for a slot."),
    ("Resources", "waiting",
     "waiting for nodes to free up."),
    ("Priority", "waiting",
     "queued behind higher-priority work."),
)

#: Ranked so an array whose tasks give different reasons reports the one worth
#: acting on, rather than whichever row squeue printed first.
_SEVERITY_RANK = {"waiting": 0, "limited": 1, "blocked": 2}


def classify_pending(reason: str) -> tuple[str, str]:
    """``(severity, advice)`` for a squeue reason. Unknown reasons are safe.

    An unrecognised code is reported as ``waiting`` with no advice rather
    than guessed at: Slurm's reason list grows, and inventing a diagnosis for
    a code this table has never seen would be worse than saying nothing.
    """
    for prefix, severity, advice in PENDING_REASONS:
        if reason.startswith(prefix):
            return severity, advice
    return "waiting", ""


def _reason_rank(reason: str) -> int:
    return _SEVERITY_RANK[classify_pending(reason)[0]]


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
        if spec.is_array:
            n = spec.n_tasks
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

    def pending(self, job_ids: list[str]) -> dict[str, dict]:
        """Why each still-queued job has not started, from ``squeue``.

        ``sacct`` says a job is PENDING and stops there, which is the whole
        of what ``status`` could previously report. A run can then sit for
        days looking identical to one submitted a minute ago -- the episode
        this exists for cost four days and had to be diagnosed by hand on the
        cluster, when ``squeue`` had the answer the entire time.

        Only queued and running jobs appear: ``squeue`` forgets a job once it
        finishes, and the absence of a row is not an error.

        Best effort, exactly as accounting is. No ``squeue`` on this host, a
        non-zero exit, unreadable output -- all return what was gathered so
        far. A status query must not fail because the scheduler was briefly
        unreachable; being unable to explain a wait is not itself a failure.
        """
        if not job_ids:
            return {}
        try:
            proc = self._run(
                # %r is the reason alone; %R is the reason OR the node list,
                # depending on state, which would need parsing back apart.
                ["squeue", "--jobs", ",".join(job_ids), "--noheader",
                 "--array", "--format=%i|%T|%r|%S|%E"],
                capture_output=True, text=True,
            )
        except OSError:
            return {}
        if proc.returncode != 0:
            return {}

        out: dict[str, dict] = {}
        for line in (proc.stdout or "").splitlines():
            parts = [p.strip() for p in line.split("|")]
            if len(parts) < 5:
                continue
            jid, state, reason, start, dependency = parts[:5]
            if state != "PENDING":
                continue
            # An array's queued tasks arrive collapsed as 38383163_[0-3%10]
            # and a single one as 38383163_7. expand_job_id already knows how
            # to read both -- its docstring notes that two callers used to
            # carry their own copy of this, so this is not a third.
            pairs = expand_job_id(jid)
            base = pairs[0][0]
            slot = out.setdefault(base, {
                "reason": reason, "start_time": "", "dependency": "",
                "n_pending": 0,
            })
            slot["n_pending"] = int(slot["n_pending"]) + len(pairs)
            if start and start not in ("N/A", "Unknown"):
                slot["start_time"] = start
            if dependency:
                slot["dependency"] = dependency
            # Across an array's rows, the reason that needs acting on wins
            # over the one that only means "waiting its turn".
            if _reason_rank(reason) > _reason_rank(str(slot["reason"])):
                slot["reason"] = reason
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

            for base, task in expand_job_id(core):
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

    # --------------------------------------------------------- site limits
    def limits(self) -> Limits:
        """Ask Slurm what this user may have in flight at once.

        The concurrency caps in `settings.py` were guesses -- someone's idea of
        a polite number. The site knows the real one, and will reject or queue
        a submission that exceeds it after the work of building it. So read it:
        the user's association (account-level) and the QOS it carries, taking
        the tighter of the two for each field.

        Never raises. A site with no accounting database, a `sacctmgr` that is
        not installed, or an association nobody may read all return an empty
        `Limits`, and an empty one is reported as silence rather than as
        permission.
        """
        if not shutil.which("sacctmgr"):
            return Limits()
        assoc = self._assoc()
        if assoc is None:
            return Limits()
        max_submit, max_jobs, max_gpus, qos_names = assoc
        sources = ["association"]
        for name in qos_names:
            q = self._qos(name)
            if q is None:
                continue
            max_submit = _tightest(max_submit, q[0])
            max_jobs = _tightest(max_jobs, q[1])
            max_gpus = _tightest(max_gpus, q[2])
            sources.append(f"QOS {name}")
        out = Limits(max_submit=max_submit, max_jobs=max_jobs, max_gpus=max_gpus,
                     sources=tuple(sources))
        return Limits() if out.empty else out

    def _sacctmgr(self, *args: str) -> list[list[str]]:
        """`sacctmgr -nP`, split into cells. [] on any trouble at all."""
        try:
            proc = self._run(["sacctmgr", "-nP", "show", *args],
                             capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.SubprocessError):
            return []
        if proc.returncode != 0:
            return []
        return [line.split("|") for line in (proc.stdout or "").splitlines() if line]

    def _assoc(self) -> tuple[int | None, int | None, int | None, tuple[str, ...]] | None:
        """This user's association under the account being charged.

        Several rows come back when the account has per-partition
        associations. The tightest cell of each column wins, because the
        binding limit is whichever one the next submission meets.
        """
        user = os.environ.get("USER") or os.environ.get("USERNAME") or ""
        if not user:
            return None
        args = ["assoc", f"user={user}",
                "format=MaxSubmitJobs,MaxJobs,GrpTRES,MaxTRESPerUser,QOS"]
        if self.account:
            args.insert(2, f"account={self.account}")
        rows = self._sacctmgr(*args)
        if not rows:
            return None
        submit = jobs = gpus = None
        qos: list[str] = []
        for r in rows:
            if len(r) < 5:
                continue
            submit = _tightest(submit, _limit(r[0]))
            jobs = _tightest(jobs, _limit(r[1]))
            gpus = _tightest(gpus, _tightest(_gpus_in_tres(r[2]),
                                             _gpus_in_tres(r[3])))
            qos += [q for q in r[4].split(",") if q.strip()]
        # Deduplicated, order kept: the message names them and a repeat reads
        # as two different limits.
        return submit, jobs, gpus, tuple(dict.fromkeys(q.strip() for q in qos))

    def _qos(self, name: str) -> tuple[int | None, int | None, int | None] | None:
        rows = self._sacctmgr(
            "qos", f"name={name}",
            "format=MaxSubmitJobsPerUser,MaxJobsPerUser,MaxTRESPerUser,GrpTRES")
        for r in rows:
            if len(r) < 4:
                continue
            return (_limit(r[0]), _limit(r[1]),
                    _tightest(_gpus_in_tres(r[2]), _gpus_in_tres(r[3])))
        return None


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
