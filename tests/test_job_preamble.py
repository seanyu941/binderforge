"""Every job script must survive its own preamble.

Regression tests for a bug that took out the entire pipeline on the first real
run. `bf_mark` ended with::

    { date -Is; [[ $# -gt 0 ]] && printf '%s\\n' "$*"; } > "$file"

With no reason argument the test is false, `&&` short-circuits, and the
compound command returns 1. Under `set -euo pipefail` that killed the caller
on its second line -- and produced an EMPTY .err, because `set -e` prints
nothing when it terminates a script.

Every stage calls `bf_mark <stage> running`, so every stage died instantly.
The existing tests missed it because they always passed a reason.

exercise the scripts, not just the helpers.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from _platform import requires_posix_shell, sh_path
from binderforge import runs
from binderforge.targets.resolver import Target

pytestmark = pytest.mark.integration

JOBS = Path(__file__).resolve().parent.parent / "jobs"
SRC = Path(__file__).resolve().parent.parent / "src"

STAGE_CONTRACT = {
    "01_msa.sbatch": "run.env",
    "02_apo_predict.sbatch": "run.env",
    "03_design_array.sbatch": "design.env",
    "03_design_modal.sbatch": "design.env",
    "04_triage.sbatch": "design.env",
    "05_prepare_screen.sbatch": "screen.env",
    "06_fold_array.sbatch": "screen.env",
    "07_score.sbatch": "screen.env",
}


@pytest.fixture
def run_dir(tmp_path):
    rd = runs.allocate(tmp_path / "runs", "t")
    Target(id="rcsb:1mkc:1", label="1mkc", sequence="A" * 43,
           source="RCSB").write(rd.target_path)
    common = {
        "BINDERFORGE_RUN_ID": rd.run_id,
        "BINDERFORGE_RUN_DIR": str(rd.path),
        "BINDERFORGE_TARGET_JSON": str(rd.target_path),
        "BINDERFORGE_PYTHON": sys.executable,
    }
    runs.write_env_file(rd.run_env, {
        **common, "AF3_MODULE": "AlphaFold/3.0.1", "AF3_MODEL_DIR": "/tmp/af3",
        "AF3_DB_DIR": "/tmp/db", "MSA_DB_VERSION": "v1",
        "MSA_CACHE_DIR": str(rd.path / "_cache"),
    })
    runs.write_env_file(rd.design_env, {
        **common, "DESIGN_PLAN_JSON": str(rd.design_plan_path),
        "DESIGN_BACKEND": "slurm", "DESIGN_ENV_MODE": "none",
        "DESIGN_CONDA_ENV": "x", "DESIGN_SIF": "", "DESIGN_STEPS": 150,
        "DESIGN_LEARNING_RATE": 0.1, "DESIGN_COMPILE": False,
        "DESIGN_SCALING_CRITICS": True, "HF_HOME": "/tmp/hf",
        "MODAL_APP_NAME": "a", "MODAL_CLS_NAME": "b",
        "MODAL_ENVIRONMENT_NAME": "", "SCREEN_TOP": 4,
    })
    runs.write_env_file(rd.screen_env, {
        **common, "AF3_MODULE": "AlphaFold/3.0.1", "AF3_MODEL_DIR": "/tmp/af3",
        "AF3_DB_DIR": "/tmp/db", "CANDIDATES_DIR": str(rd.candidates_dir),
        "SCREEN_LEDGER": str(rd.screen_ledger_path), "SCREEN_TOP": 4,
        "HAVE_DESIGN": True,
    })
    return rd


# ------------------------------------------------------------- bf_mark

def _sh(run_dir, body: str, extra_path: str = ""):
    script = (f'set -euo pipefail\nsource {sh_path(JOBS / "_common.sh")} "$1"\n'
              f'{body}\n')
    p = Path(run_dir.path) / "t.sh"
    p.write_text(script)
    env = {"PATH": (extra_path + ":" if extra_path else "") + "/usr/bin:/bin",
           "PYTHONPATH": str(SRC)}
    return subprocess.run(["bash", str(p), str(run_dir.path)],
                          capture_output=True, text=True, env=env)


@pytest.mark.parametrize("call", [
    "bf_mark msa running",
    "bf_mark msa ok",
    "bf_mark msa failed",
    'bf_mark msa failed "with a reason"',
])
@requires_posix_shell
def test_bf_mark_returns_zero_under_set_e(run_dir, call):
    """The exact bug: a false `[[ ]] &&` made bf_mark return 1."""
    out = _sh(run_dir, f'{call}\necho SURVIVED')
    assert out.returncode == 0, f"{call} killed the script: {out.stderr}"
    assert "SURVIVED" in out.stdout


@requires_posix_shell
def test_bf_mark_running_then_ok_leaves_only_ok(run_dir):
    out = _sh(run_dir, "bf_mark msa running\nbf_mark msa ok\necho DONE")
    assert out.returncode == 0, out.stderr
    assert run_dir.stage_state("msa") == "ok"


@requires_posix_shell
def test_set_e_failure_is_not_silent_anymore(run_dir):
    """A script that dies must leave a marker even with no stderr."""
    out = _sh(run_dir, "bf_trap msa\nbf_mark msa running\nfalse\necho UNREACHABLE")
    assert out.returncode == 1
    assert "UNREACHABLE" not in out.stdout
    assert run_dir.stage_state("msa") == "failed"
    assert "exit 1" in run_dir.failure_reason("msa"), \
        "an empty .err must still leave a diagnosable marker"


# --------------------------------------------------- run-directory contract

def test_every_directory_a_job_writes_into_is_allocated(run_dir):
    """A shell redirect opens its target before the command runs, so a mkdir
    inside the Python that writes the file is too late."""
    for name in ("input", "msa", "logs", "status", "results",
                 "design/tasks", "screen/jobs"):
        assert (run_dir.path / name).is_dir(), f"{name} not created by allocate()"


def test_msa_input_redirect_target_exists(run_dir):
    body = (JOBS / "01_msa.sbatch").read_text()
    assert '> "$RUN_DIR/input/target.json"' in body
    assert (run_dir.path / "input").is_dir()


# ------------------------------------------------------- script preambles

@pytest.mark.parametrize("name", sorted(STAGE_CONTRACT))
@requires_posix_shell
def test_preamble_runs_without_dying(run_dir, name, tmp_path):
    """Source, load the contract, resolve python, mark running -- for real.

    Stops before the stage's actual work by making the heavy commands no-ops.
    This is the test that would have caught the bf_mark bug.
    """
    stage = name.split("_", 1)[1].replace(".sbatch", "").replace("_array", "")
    contract = STAGE_CONTRACT[name]
    body = (
        f"bf_load {contract}\n"
        "bf_core_python\n"
        f"bf_trap {stage}\n"
        f"bf_mark {stage} running\n"
        "echo PREAMBLE_OK\n"
    )
    out = _sh(run_dir, body)
    assert out.returncode == 0, f"{name} preamble died: {out.stderr or '(empty stderr)'}"
    assert "PREAMBLE_OK" in out.stdout


@pytest.mark.parametrize("name", sorted(STAGE_CONTRACT))
def test_script_marks_running_before_doing_work(name):
    body = (JOBS / name).read_text()
    assert "bf_mark" in body and "running" in body, name
    assert "bf_trap" in body, f"{name} must mark itself failed on an unexpected exit"


def test_no_helper_ends_in_a_conditional_and(name=None):
    """The `[[ ]] && cmd` shape at the end of a function is the hazard."""
    import re

    text = (JOBS / "_common.sh").read_text()
    for m in re.finditer(r"^(\w+)\(\) \{(.*?)^\}", text, re.S | re.M):
        fn, body = m.group(1), m.group(2)
        lines = [ln.strip() for ln in body.strip().splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
        if not lines:
            continue
        last = lines[-1]
        assert not re.match(r"^\[\[.*\]\] &&", last), (
            f"{fn}() ends in a conditional && -- it returns 1 when the test is "
            "false, which kills any caller running under set -e"
        )


# ------------------------------------------------------- doctor --fix scope


def test_fix_job_script_modes_restores_and_is_idempotent(tmp_path, posix_modebits):
    from binderforge import preflight

    d = tmp_path / "jobs"
    d.mkdir()
    for name in ("01_msa.sbatch", "07_score.sbatch"):
        p = d / name
        p.write_text("#!/bin/bash\ntrue\n")
        p.chmod(0o644)
    (d / "_common.sh").write_text("# sourced, not executed\n")

    changed = preflight.fix_job_script_modes(d)
    assert len(changed) == 2
    for name in ("01_msa.sbatch", "07_score.sbatch"):
        assert (d / name).stat().st_mode & 0o100
    assert preflight.fix_job_script_modes(d) == [], "must be a no-op the second time"


def test_fix_leaves_common_sh_alone(tmp_path):
    """_common.sh is sourced, never executed."""
    from binderforge import preflight

    d = tmp_path / "jobs"
    d.mkdir()
    (d / "_common.sh").write_text("# x\n")
    (d / "_common.sh").chmod(0o644)
    preflight.fix_job_script_modes(d)
    assert not (d / "_common.sh").stat().st_mode & 0o100


def test_fix_handles_a_missing_directory(tmp_path):
    from binderforge import preflight

    assert preflight.fix_job_script_modes(tmp_path / "nope") == []


def test_exec_bit_warning_offers_both_a_now_and_a_permanent_fix(tmp_path, posix_modebits):
    """Restoring the mode locally does not survive the next clone."""
    from binderforge import preflight
    from binderforge.stages import build_plan

    d = tmp_path / "jobs"
    d.mkdir()
    for name in ("01_msa.sbatch", "03_design_array.sbatch", "04_triage.sbatch",
                 "05_prepare_screen.sbatch", "06_fold_array.sbatch",
                 "07_score.sbatch", "_common.sh"):
        p = d / name
        p.write_text("#!/bin/bash\ntrue\n")
        p.chmod(0o644)
    problems = preflight.check_job_scripts(d, build_plan())
    problem = next((p for p in problems if "not executable" in p.what), None)
    assert problem is not None, f"no 'not executable' problem among {problems}"
    fix = problem.fix
    assert "doctor --fix" in fix
    assert "git update-index --chmod=+x" in fix, "otherwise it returns on every clone"


def test_doctor_fix_covers_weights_and_scripts():
    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "cli" / "cmd_doctor.py").read_text()
    assert "weights.secure" in src
    assert "fix_job_script_modes" in src


# ------------------------------------------------------ array marker races
# Failure mode: a 500-design run showed "design RUNNING" while its tasks were
# dying. Every task of an array writes to the same status marker, so task 6
# starting erased the failure task 5 had just recorded, and the final task's
# `ok` erased whatever was left.


@requires_posix_shell
def test_failure_survives_a_later_task_starting(run_dir):
    out = _sh(run_dir,
              'bf_mark design running\n'          # task 0
              'bf_mark design failed "task 5 died"\n'
              'bf_mark design running\n'          # task 6 starts
              'echo DONE')
    assert out.returncode == 0, out.stderr
    assert run_dir.stage_state("design") == "failed"
    assert "task 5 died" in run_dir.failure_reason("design")


@requires_posix_shell
def test_failure_survives_the_last_task_marking_ok(run_dir):
    out = _sh(run_dir,
              'bf_mark design failed "task 5 died"\n'
              'bf_mark design ok\n'
              'echo DONE')
    assert out.returncode == 0, out.stderr
    assert run_dir.stage_state("design") == "failed", \
        "the array's last task must not paper over an earlier failure"


@requires_posix_shell
def test_a_clean_array_still_reaches_ok(run_dir):
    out = _sh(run_dir,
              'bf_mark design running\nbf_mark design running\n'
              'bf_mark design ok\necho DONE')
    assert out.returncode == 0, out.stderr
    assert run_dir.stage_state("design") == "ok"


@requires_posix_shell
def test_running_does_not_overwrite_a_finished_stage(run_dir):
    _sh(run_dir, 'bf_mark design ok')
    _sh(run_dir, 'bf_mark design running')
    assert run_dir.stage_state("design") == "ok"


@requires_posix_shell
def test_failure_still_wins_after_ok(run_dir):
    """A task that fails late must still be recorded."""
    _sh(run_dir, 'bf_mark design ok')
    _sh(run_dir, 'bf_mark design failed "late failure"')
    assert run_dir.stage_state("design") == "failed"
    assert "late failure" in run_dir.failure_reason("design")


def test_stickiness_is_documented_in_place():
    body = (JOBS / "_common.sh").read_text()
    seg = body[body.index("bf_mark()"):body.index("bf_fail()")]
    assert "FAILURE IS STICKY" in seg
    assert "array" in seg
