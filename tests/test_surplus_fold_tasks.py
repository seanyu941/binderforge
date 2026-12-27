"""A surplus fold task, arising the way it does in production.

The fold array is sized at *submit* time, from ``min(screen_top, n_designs)``
-- before triage has run. Triage can therefore keep fewer candidates than the
array has tasks, and the tasks past the end have nothing to fold. That is the
normal consequence of triage filtering anything, not an error, and it took out
a real pilot: task 3 of 4 raised StateError, blamed "a different ledger than
the one on disk", and the sticky failure marker turned one idle task into a
stage-wide FAILED.

``test_fold_pilot.py`` covers the script's behaviour, but it hand-builds a
two-candidate ledger and passes ``BF_TASK_COUNT=3``. Both numbers are the
test's. Here neither is: the array size comes from the real submit path and
the shortfall comes from the real triage filters, with the stub design engine
and the stub AF3 standing in for the GPU work. If the relationship between
those two numbers ever changes, this notices and the hand-built tests cannot.

No GPU, no AF3, no model weights.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from _platform import requires_posix_shell, sh_path
from binderforge import pipeline, runs
from binderforge.design import scaffold as scaffold_mod
from binderforge.ledger import ScreenLedger
from binderforge.settings import Settings
from binderforge.targets.resolver import Target

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[1]
JOBS = REPO / "jobs"
AF3_STUB = REPO / "tests" / "stubs" / "af3" / "run_alphafold.py"
ENGINE_STUB = REPO / "tests" / "stubs" / "design" / "stub_engine.py"
SRC = REPO / "src"

TARGET = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)

#: screen_top is set to n_designs on purpose, so the cap takes nothing and the
#: ONLY thing that can shorten the selection is the developability filter. The
#: stub engine makes one design in four lysine-rich, so 2 of 8 fail the pI
#: cutoff -- an array of 8 against 6 candidates, and 2 surplus tasks.
N_DESIGNS = 8
SCREEN_TOP = 8
EXPECTED_KEPT = 6


class _Recording:
    """Writes the run directory and contracts without queueing anything."""
    name = "recording"

    def __init__(self) -> None:
        self.specs: list = []

    def submit(self, spec):
        from binderforge.schedulers.protocol import SubmittedJob

        self.specs.append(spec)
        n = (spec.array[1] - spec.array[0] + 1) if spec.array else 1
        return SubmittedJob(job_id=f"rec-{len(self.specs)}", name=spec.name, n_tasks=n)

    def preflight(self) -> list[str]:
        return []


@pytest.fixture
def submitted(tmp_path):
    """A design run, submitted but not executed, with both stubs wired in."""
    for d in ("db", "model"):
        (tmp_path / d).mkdir()
    settings = Settings.load(site="local").with_overrides(
        paths={"root": tmp_path / "root", "af3_db_dir": tmp_path / "db",
               "af3_model_dir": tmp_path / "model"},
        cluster={"provider": "path"},
        design={"engine_path": ENGINE_STUB, "batch_size": 4},
        fold={"af3_exec": f"{sh_path(sys.executable)} {sh_path(AF3_STUB)}"},
    )
    sched = _Recording()
    result = pipeline.submit(
        pipeline.RunRequest(target=TARGET,
                            scaffold=scaffold_mod.parse("60aa minibinder"),
                            n_designs=N_DESIGNS, screen_top=SCREEN_TOP),
        settings, sched, jobs_dir=JOBS)
    return runs.RunDir(run_id=result.run_id, path=result.run_dir), sched, result


def _fold_array_size(sched) -> int:
    spec = next(s for s in sched.specs if "-fold-" in s.name)
    assert spec.array is not None, "fan-out must be an array, never a submit loop"
    return spec.array[1] - spec.array[0] + 1


def _python(module: str, *args: str) -> None:
    proc = subprocess.run([sys.executable, "-m", module, *args],
                          env={**os.environ, "PYTHONPATH": str(SRC)},
                          capture_output=True, text=True)
    assert proc.returncode == 0, \
        f"{module} exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}"


def _bash(rd, script: str, **extra: str) -> subprocess.CompletedProcess:
    from _platform import posix_shell

    env = {**os.environ, "BF_SCHEDULER": "local", "BF_JOB_ID": "pilot", **extra}
    out = subprocess.run([posix_shell(), sh_path(JOBS / script), str(rd.path)],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, \
        f"{script} exited {out.returncode}\n{out.stdout}\n{out.stderr}"
    return out


def _design_and_triage(rd):
    from binderforge.ledger import DesignPlan

    plan = DesignPlan.read(rd.design_plan_path)
    for task in plan.tasks:
        _python("binderforge.design.worker", "--run-dir", str(rd.path),
                "--task-id", str(task.task_id))
    _python("binderforge.design.triage_cli", "--run-dir", str(rd.path))


def test_the_array_is_sized_above_what_triage_keeps(submitted):
    """The premise, before anything downstream depends on it.

    If this stops being true the surplus path is dead code and the tests
    below would pass while testing nothing.
    """
    rd, sched, result = submitted
    assert _fold_array_size(sched) == N_DESIGNS
    assert result.n_candidates_expected == N_DESIGNS

    _design_and_triage(rd)
    kept = ScreenLedger.read(rd.screen_ledger_path).n
    assert kept == EXPECTED_KEPT, (
        f"the stub's pI-failing designs should leave {EXPECTED_KEPT} of "
        f"{N_DESIGNS}; got {kept}"
    )
    assert kept < _fold_array_size(sched), "no surplus task: this tests nothing"


@requires_posix_shell
def test_a_run_with_surplus_tasks_finishes_clean(submitted):
    """Every task runs, the stage is OK, and the surplus adds no rows."""
    rd, sched, _result = submitted
    _design_and_triage(rd)
    kept = ScreenLedger.read(rd.screen_ledger_path).n
    n_tasks = _fold_array_size(sched)

    _bash(rd, "01_msa.sh")
    _bash(rd, "05_prepare_screen.sh")

    idle = []
    for task_id in range(n_tasks):
        out = _bash(rd, "06_fold_array.sh",
                    BF_TASK_ID=str(task_id), BF_TASK_COUNT=str(n_tasks))
        if "nothing to fold" in out.stdout + out.stderr:
            idle.append(task_id)

    assert idle == list(range(kept, n_tasks)), (
        "the idle tasks must be the LAST ones: the joblist is read by "
        "position, so a gap anywhere else would mean a candidate was skipped"
    )
    assert rd.all_states()["fold"] == "ok", (
        "one idle task must not turn the stage FAILED -- markers are sticky, "
        "so this is the defect that took out a real pilot"
    )
    assert rd.unfinished_tasks("fold", n_tasks) == [], (
        "including the surplus: an index resume keeps re-queueing because "
        "nothing ever marks it is an index resume never finishes"
    )
    assert set(rd.task_states("fold").values()) == {"ok"}

    _bash(rd, "07_score.sh")
    scores = pd.read_csv(rd.results_dir / "scores.csv")
    assert len(scores) == kept, "the surplus tasks must not add or drop a row"

    import json
    report = json.loads((rd.results_dir / "report.json").read_text())
    assert report["n_expected"] == kept
    assert report["n_failed"] == 0, (
        "a task with nothing to fold is not a missing candidate; it must not "
        "appear in failures.csv"
    )
