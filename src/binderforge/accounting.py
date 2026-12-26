"""What a run cost, recorded when it finishes.

Stage 7 writes ``results/resources.json`` beside the scores: per stage, how
long it took, how much CPU and memory it actually used against what it asked
for, and what that was charged as. Three uses, in order of how soon they
matter:

* sizing the next run -- ``design.mem`` is a guess until a real job has run,
  and the class docstring in settings.py records a run lost to guessing low;
* explaining a failure after the fact, when the log says only that the job
  stopped;
* Phase 8's efficiency work, which needs measurements rather than estimates.

**Best effort, always.** Accounting is written after the scores and never
instead of them: a run whose results are good must not be reported as failed
because the accounting database was briefly unreachable, or because the
scheduler has no accounting at all. Every failure here is recorded in the
file as a reason and nowhere else.

**Fields are negotiated, not assumed.** ``sacct`` fails the whole query on
one unknown ``--format`` field, and the set differs across Slurm versions and
accounting configurations, so what it can report is asked for first
(``sacct --helpformat``) and the request is the intersection. Without that,
one wrong name would make this silently never work -- and "silently" is the
word that matters, since it is best-effort.

The efficiency numbers are computed here rather than taken from ``seff``:
``seff`` is a site-installed wrapper that is not everywhere, and the two
numbers it prints are a ratio of fields ``sacct`` already gives.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from binderforge.units import parse_size

#: What is worth having, in the order sacct should print it. Anything the
#: local sacct does not know is dropped before asking.
WANTED = (
    "JobID", "JobName", "State", "ExitCode", "Submit", "Start", "End",
    "Elapsed", "ElapsedRaw", "TotalCPU", "CPUTimeRAW", "AllocCPUS",
    "MaxRSS", "ReqMem", "AllocTRES", "Partition", "NodeList", "Priority",
)

#: Minimum worth writing a file about.
ESSENTIAL = ("JobID", "State")


def available_fields(run=subprocess.run, timeout: int = 30) -> set[str]:
    """What this sacct can report, lower-cased. Empty if it cannot be asked."""
    try:
        proc = run(["sacct", "--helpformat"], capture_output=True, text=True,
                   timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return set()
    if proc.returncode != 0:
        return set()
    return {w.strip().lower() for w in (proc.stdout or "").split() if w.strip()}


def _seconds(hms: str) -> float | None:
    """Slurm's elapsed/CPU time: [DD-]HH:MM:SS[.mmm], or None if unreadable."""
    text = (hms or "").strip()
    if not text:
        return None
    days = 0
    if "-" in text:
        d, _, text = text.partition("-")
        try:
            days = int(d)
        except ValueError:
            return None
    parts = text.split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    while len(nums) < 3:
        nums.insert(0, 0.0)
    if len(nums) != 3:
        return None
    h, m, s = nums
    return ((days * 24 + h) * 60 + m) * 60 + s


def _bytes(quantity: str) -> int | None:
    """sacct's MaxRSS/ReqMem as bytes, or None when there is nothing to read.

    Delegates to ``units.parse_size``, which is the one parser for this
    format. It used to be a second, independent implementation here -- correct,
    while the shared one read the same suffixes as decimal. One format with two
    parsers is one too many, and the wrong one was the shared one.

    The return type differs from ``parse_size`` on purpose: this module
    distinguishes "no measurement" from a number, and ``sacct`` writes an
    empty field or ``0`` for a step that recorded nothing.
    """
    value = parse_size(quantity)
    return int(value) if value else None


def efficiency(row: dict[str, Any]) -> dict[str, float | None]:
    """CPU and memory efficiency, as ``seff`` computes them.

    CPU: the CPU time actually burned over the CPU time reserved
    (elapsed x allocated CPUs). A design task that loads a model for ten
    minutes on eight cores and then uses one is visible here and nowhere else.
    Memory: peak RSS over what was requested.
    """
    out: dict[str, float | None] = {"cpu": None, "memory": None}
    total_cpu = _seconds(row.get("TotalCPU", ""))
    elapsed = _seconds(row.get("Elapsed", ""))
    try:
        ncpus = int(row.get("AllocCPUS") or 0)
    except ValueError:
        ncpus = 0
    if total_cpu is not None and elapsed and ncpus:
        out["cpu"] = round(total_cpu / (elapsed * ncpus), 4)
    used, asked = _bytes(row.get("MaxRSS", "")), _bytes(row.get("ReqMem", ""))
    if used is not None and asked:
        out["memory"] = round(used / asked, 4)
    return out


#: Fields where the job's value is the largest any of its steps reported,
#: with how to compare them.
_MAX_ACROSS_STEPS: dict[str, Any] = {
    "MaxRSS": lambda v: _bytes(v) or 0,
    "TotalCPU": lambda v: _seconds(v) or 0.0,
    "CPUTimeRAW": lambda v: float(v) if str(v).strip().isdigit() else 0.0,
}


def parse(text: str, fields: list[str]) -> dict[str, dict[str, Any]]:
    """Group ``sacct --parsable2`` rows by job, folding in their steps.

    A job's own row carries State, Elapsed and what was allocated; its
    ``.batch`` and ``.extern`` steps carry MaxRSS and TotalCPU, because that
    is where the work happened. Taking whichever row came first -- which an
    earlier version of the neighbouring ``details()`` did -- reports the
    memory of a step that had barely started.
    """
    from binderforge.schedulers.slurm_sched import expand_job_id

    jobs: dict[str, dict[str, Any]] = {}
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != len(fields):
            continue
        row = dict(zip(fields, parts, strict=True))
        raw = row.get("JobID", "")
        core, _, step = raw.partition(".")
        for base, task in expand_job_id(core):
            key = f"{base}_{task}" if task is not None else base
            slot = jobs.setdefault(key, {})
            for name, value in row.items():
                if not value:
                    continue
                # A step's row never overwrites the job's own State or name.
                if step and name in ("State", "JobName", "ExitCode"):
                    continue
                # A usage field is the largest any step reported. The work
                # happens in .batch, while .extern is bookkeeping and reports
                # a near-zero of everything -- and it comes last, so taking
                # the latest row would report a job that used no CPU at all.
                bigger = _MAX_ACROSS_STEPS.get(name)
                if (bigger is not None and slot.get(name)
                        and bigger(value) <= bigger(slot[name])):
                    continue
                slot[name] = value
    for key, job in jobs.items():
        job["job_id"] = key
        job["efficiency"] = efficiency(job)
        job["elapsed_seconds"] = _seconds(job.get("Elapsed", ""))
        job["max_rss_bytes"] = _bytes(job.get("MaxRSS", ""))
        job["req_mem_bytes"] = _bytes(job.get("ReqMem", ""))
    return jobs


def collect(job_ids: list[str], *, run=subprocess.run, timeout: int = 60
            ) -> dict[str, Any]:
    """Ask sacct about these jobs. Never raises: the reason is the result."""
    if not job_ids:
        return {"available": False, "reason": "the run recorded no job ids",
                "jobs": {}}
    have = available_fields(run=run)
    if not have:
        return {"available": False,
                "reason": "sacct is not available here (no Slurm accounting, or "
                          "not on a node that can reach it)", "jobs": {}}
    fields = [f for f in WANTED if f.lower() in have]
    if not all(e in fields for e in ESSENTIAL):
        return {"available": False,
                "reason": f"sacct reports none of {ESSENTIAL}", "jobs": {}}
    try:
        proc = run(["sacct", "-j", ",".join(job_ids), "--noheader", "--parsable2",
                    f"--format={','.join(fields)}"],
                   capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": f"sacct failed: {exc}", "jobs": {}}
    if proc.returncode != 0:
        return {"available": False,
                "reason": f"sacct exited {proc.returncode}: "
                          f"{(proc.stderr or '').strip()[:300]}", "jobs": {}}
    return {"available": True, "fields": fields, "jobs": parse(proc.stdout or "", fields)}


#: Slurm states in which a job is finished and its accounting is final.
#: Anything else means sacct was asked before the job stopped, so its elapsed
#: time, peak RSS and efficiency are partial -- see ``incomplete`` below.
TERMINAL_STATES = frozenset({
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
    "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
})


def by_stage(jobs_by_name: dict[str, str], accounting: dict[str, Any]) -> dict[str, Any]:
    """Re-key accounting from job id to stage name, as the manifest names them.

    An array's tasks are kept under the stage, because "how long did folding
    take" is a question about 128 tasks, not about one.

    **One stage is always incomplete: the one doing the asking.** This file is
    written by the score stage, so score's own row is whatever sacct knew
    while score was still running -- `State: RUNNING`, a few seconds elapsed,
    and `MaxRSS` absent because Slurm records it when the step ends. That is
    not a defect to fix by waiting (the writer cannot outlive itself), so it
    is labelled instead: any stage not in a terminal state carries
    ``incomplete`` saying so. Without the label the row reads as a measurement
    -- "scoring used 0% CPU" -- and the first use listed above is sizing the
    next run from exactly these numbers.
    """
    rows = accounting.get("jobs") or {}
    out: dict[str, Any] = {}
    for name, job_id in jobs_by_name.items():
        stage = name.split("-")[1] if name.count("-") >= 2 else name
        tasks = {k: v for k, v in rows.items()
                 if k == job_id or k.startswith(f"{job_id}_")}
        if not tasks:
            continue
        elapsed = [t["elapsed_seconds"] for t in tasks.values()
                   if t.get("elapsed_seconds") is not None]
        rss = [t["max_rss_bytes"] for t in tasks.values()
               if t.get("max_rss_bytes") is not None]
        cpu_eff = [t["efficiency"]["cpu"] for t in tasks.values()
                   if (t.get("efficiency") or {}).get("cpu") is not None]
        out[stage] = {
            "job_id": job_id,
            "n_tasks": len(tasks),
            "states": sorted({t.get("State", "") for t in tasks.values()}),
            "elapsed_seconds_max": max(elapsed) if elapsed else None,
            "elapsed_seconds_total": sum(elapsed) if elapsed else None,
            "max_rss_bytes": max(rss) if rss else None,
            "req_mem_bytes": next((t.get("req_mem_bytes") for t in tasks.values()
                                   if t.get("req_mem_bytes")), None),
            "cpu_efficiency_mean": (round(sum(cpu_eff) / len(cpu_eff), 4)
                                    if cpu_eff else None),
            "tasks": tasks,
        }
        note = memory_note(out[stage]["max_rss_bytes"], out[stage]["req_mem_bytes"])
        if note:
            out[stage]["memory_note"] = note
        unfinished = sorted({t.get("State", "") for t in tasks.values()}
                            - TERMINAL_STATES)
        if unfinished:
            out[stage]["incomplete"] = (
                f"still {', '.join(unfinished).lower()} when this file was "
                "written, so the numbers above are partial. Expected for the "
                "score stage, which writes this file while running; for any "
                "other stage it means accounting was read early."
            )
    return out


#: Above this fraction of the memory request, a stage is one unlucky task away
#: from being killed. 0.9 and not 0.95: the two design tasks of one Bouchet job
#: differed by 2x, so the gap between "fine" and "dead" is wider than 5%.
MEMORY_TIGHT = 0.9
#: Below this, the request is costing queue time for nothing. A large memory
#: request is as hard to backfill as a long time limit.
MEMORY_LOOSE = 0.15


def memory_note(peak: int | None, requested: int | None) -> str | None:
    """Flag a memory request that is dangerously tight, or wastefully loose.

    This closes the loop the accounting was built for. The 96 GiB design
    request that a Bouchet task missed by 60 MiB was visible in this file the
    whole time -- as two numbers eleven lines apart, which nobody compares
    unless they already suspect something. Saying it in words is the
    difference between a measurement and a warning.
    """
    if not peak or not requested:
        return None
    used = peak / requested
    if used >= MEMORY_TIGHT:
        return (f"used {used:.1%} of its memory request ({peak / 1024**3:.1f} "
                f"of {requested / 1024**3:.0f} GiB). Raise it: a task that "
                "peaks higher is killed, losing the whole stage.")
    if used <= MEMORY_LOOSE:
        return (f"used {used:.1%} of its memory request ({peak / 1024**3:.1f} "
                f"of {requested / 1024**3:.0f} GiB). Lowering it would shorten "
                "the queue wait; measure a larger target first, since this is "
                "one run's peak and not the worst case.")
    return None


def write(results_dir: Path, jobs_by_name: dict[str, str], *, run=subprocess.run
          ) -> Path | None:
    """Write results/resources.json. Returns the path, or None if nothing to say."""
    from binderforge.runs import write_json_atomic

    acct = collect(list(jobs_by_name.values()), run=run)
    payload = {"available": acct.get("available", False),
               "reason": acct.get("reason"),
               "stages": by_stage(jobs_by_name, acct) if acct.get("available") else {}}
    path = Path(results_dir) / "resources.json"
    try:
        Path(results_dir).mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, payload)
    except OSError:
        return None
    return path
