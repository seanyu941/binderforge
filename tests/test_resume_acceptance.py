"""The phase-8 acceptance: resume a deliberately failed array for real.

`tests/test_resume.py` decides *what* should be re-queued, with a recording
scheduler. This runs the actual job scripts, lets one fold task fail the way a
node problem makes one fail, and then resumes -- so the per-task markers are
written by the real shell, read by the real planner, and the re-queued array is
executed by the real LocalScheduler against the stub AF3.

The thing that cannot be faked here: the re-queued task must fold the candidate
that belongs to *its own index*. A task reads its work from the joblist by
position, so an array renumbered to 0..k would quietly fold the wrong
candidates and file their scores under the right-looking ids.

No GPU, no AF3, no model weights.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from _platform import posix_shell, requires_posix_shell, sh_path
from binderforge import pipeline, runs
from binderforge import resume as resume_mod
from binderforge.design import scaffold as scaffold_mod
from binderforge.ledger import DesignPlan, ScreenLedger
from binderforge.settings import Settings
from binderforge.stages import Stage
from binderforge.targets.resolver import Target

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[1]
JOBS = REPO / "jobs"
AF3_STUB = REPO / "tests" / "stubs" / "af3" / "run_alphafold.py"
ENGINE_STUB = REPO / "tests" / "stubs" / "design" / "stub_engine.py"
SRC = REPO / "src"

TARGET = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)

#: Small enough to run in a test, big enough that "only the missing ones"
#: differs visibly from "all of them".
N_DESIGNS = 8
SCREEN_TOP = 8
#: One design in four is lysine-rich and fails the pI filter, so 6 survive.
EXPECTED_KEPT = 6
#: The index that will be made to fail. Not the last: a bug that re-queues
#: `0..k` instead of the original indices still produces the right answer for
#: index 0, so the failing index must be in the middle.
FAILING = 3


class _Recording:
    name = "recording"

    def __init__(self) -> None:
        self.specs: list = []

    def submit(self, spec):
        from binderforge.schedulers.protocol import SubmittedJob

        self.specs.append(spec)
        return SubmittedJob(job_id=f"rec-{len(self.specs)}", name=spec.name,
                            n_tasks=spec.n_tasks)

    def preflight(self) -> list[str]:
        return []


def _python(module: str, *args: str) -> None:
    proc = subprocess.run([sys.executable, "-m", module, *args],
                          env={**os.environ, "PYTHONPATH": str(SRC)},
                          capture_output=True, text=True)
    assert proc.returncode == 0, \
        f"{module} exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}"


def _bash(rd, script: str, expect_ok: bool = True,
          **extra: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "BF_SCHEDULER": "local", "BF_JOB_ID": "pilot", **extra}
    out = subprocess.run([posix_shell(), sh_path(JOBS / script), str(rd.path)],
                         capture_output=True, text=True, env=env)
    if expect_ok:
        assert out.returncode == 0, \
            f"{script} exited {out.returncode}\n{out.stdout}\n{out.stderr}"
    return out


@pytest.fixture
def folded(tmp_path):
    """A run taken through fold, with task FAILING deliberately broken.

    The failure is made the way a node problem makes one: AF3 itself exits
    non-zero for that one task. Nothing is hand-marked -- the markers under
    test are the ones the real scripts wrote.
    """
    for d in ("db", "model"):
        (tmp_path / d).mkdir()

    # An AF3 wrapper that fails for exactly one candidate id.
    victim_holder = tmp_path / "victim.txt"
    wrapper = tmp_path / "af3_flaky.py"
    wrapper.write_text(
        "import json, pathlib, sys, runpy\n"
        f"victim = pathlib.Path({str(victim_holder)!r}).read_text().strip()\n"
        "arg = next(a for a in sys.argv if a.startswith('--json_path='))\n"
        "name = json.loads(pathlib.Path(arg.split('=', 1)[1]).read_text())['name']\n"
        "if victim and name == victim:\n"
        "    sys.stderr.write(f'simulated node failure on {name}\\n')\n"
        "    sys.exit(1)\n"
        f"sys.argv[0] = {str(AF3_STUB)!r}\n"
        f"runpy.run_path({str(AF3_STUB)!r}, run_name='__main__')\n",
        encoding="utf-8")
    victim_holder.write_text("", encoding="utf-8")

    settings = Settings.load(site="local").with_overrides(
        paths={"root": tmp_path / "root", "af3_db_dir": tmp_path / "db",
               "af3_model_dir": tmp_path / "model"},
        cluster={"provider": "path"},
        design={"engine_path": ENGINE_STUB, "batch_size": 4},
        fold={"af3_exec": f"{sh_path(sys.executable)} {sh_path(wrapper)}"},
    )
    sched = _Recording()
    result = pipeline.submit(
        pipeline.RunRequest(target=TARGET,
                            scaffold=scaffold_mod.parse("60aa minibinder"),
                            n_designs=N_DESIGNS, screen_top=SCREEN_TOP),
        settings, sched, jobs_dir=JOBS)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)

    # Stages 3 and 4 are run through their Python entrypoints rather than
    # their job scripts: 03_design_array.sh activates a torch environment that
    # does not exist here. So their markers are written by hand, exactly as
    # the scripts would have. The leg under test is FOLD, whose markers come
    # from the real 06_fold_array.sh and are not touched here.
    plan = DesignPlan.read(rd.design_plan_path)
    for task in plan.tasks:
        _python("binderforge.design.worker", "--run-dir", str(rd.path),
                "--task-id", str(task.task_id))
        rd.mark_task(Stage.DESIGN.value, task.task_id, runs.OK)
    rd.mark(Stage.DESIGN.value, runs.OK)
    _python("binderforge.design.triage_cli", "--run-dir", str(rd.path))
    rd.mark(Stage.TRIAGE.value, runs.OK)
    _bash(rd, "01_msa.sh")
    _bash(rd, "05_prepare_screen.sh")

    led = ScreenLedger.read(rd.screen_ledger_path)
    assert led.n == EXPECTED_KEPT, led.n
    victim = led.entries[FAILING].candidate_id
    victim_holder.write_text(victim, encoding="utf-8")

    n_tasks = next(s for s in sched.specs if "-fold-" in s.name).n_tasks
    for task_id in range(n_tasks):
        _bash(rd, "06_fold_array.sh", expect_ok=(task_id != FAILING),
              BF_TASK_ID=str(task_id), BF_TASK_COUNT=str(n_tasks))

    return rd, settings, victim, victim_holder, n_tasks


# --------------------------------------------------------------- the state

@requires_posix_shell
def test_the_real_scripts_record_which_index_failed(folded):
    rd, *_ = folded
    states = rd.task_states("fold")
    assert states[FAILING] == runs.FAILED
    assert [i for i, s in states.items() if s == runs.FAILED] == [FAILING], \
        "one node problem must not be recorded against its siblings"
    assert rd.stage_state("fold") == runs.FAILED, "and the stage says so too"


@requires_posix_shell
def test_resume_asks_for_that_index_and_no_other(folded):
    """The acceptance, read off the plan."""
    rd, *_ = folded
    fold = next(s for s in resume_mod.plan_resume(rd).stages
                if s.stage is Stage.FOLD)
    assert fold.action == "rerun-tasks"
    assert fold.indices == (FAILING,), (
        f"{EXPECTED_KEPT - 1} folds are already paid for; re-running them is "
        "the entire cost resume exists to avoid"
    )


# ---------------------------------------------------------- the resumption

@requires_posix_shell
def test_resuming_folds_the_missing_candidate_and_completes_the_run(folded):
    """End to end: fix the cause, resume, and the run finishes correctly."""
    from binderforge.schedulers.local_sched import LocalScheduler

    rd, settings, victim, victim_holder, _ = folded

    # Whatever broke the node is over.
    victim_holder.write_text("", encoding="utf-8")

    result = resume_mod.resume(rd, settings, LocalScheduler(gpus=[]),
                               jobs_dir=JOBS)
    assert [j.n_tasks for j in result.jobs if "-fold-" in j.name] == [1], \
        "one task re-queued, not six"

    assert rd.task_states("fold")[FAILING] == runs.OK, \
        "the retried task must be able to clear its own failure"
    assert rd.unfinished_tasks("fold", EXPECTED_KEPT) == []

    scores = pd.read_csv(rd.results_dir / "scores.csv")
    assert len(scores) == EXPECTED_KEPT, \
        "the resumed fold has to appear in the table like any other"
    assert victim in set(scores["candidate_id"]), (
        "and it must be the candidate that belongs to index "
        f"{FAILING} -- a renumbered array would fold a different one"
    )
    report = json.loads((rd.results_dir / "report.json").read_text())
    assert report["n_failed"] == 0


@requires_posix_shell
def test_resuming_twice_is_a_no_op(folded):
    """Idempotence: the second resume must find nothing, or a cron job
    re-queueing a healthy run would spend the bill again."""
    from binderforge.schedulers.local_sched import LocalScheduler

    rd, settings, _, victim_holder, _ = folded
    victim_holder.write_text("", encoding="utf-8")
    resume_mod.resume(rd, settings, LocalScheduler(gpus=[]), jobs_dir=JOBS)

    again = resume_mod.resume(rd, settings, LocalScheduler(gpus=[]), jobs_dir=JOBS)
    assert again.plan.nothing_to_do
    assert again.jobs == []
