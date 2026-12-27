"""How many times a run loaded the AlphaFold 3 parameters.

AF3 loads about a gigabyte of model parameters per process. Today one fold
task is one process, so a 128-candidate screen pays that cost 128 times, and
the case for batching several complexes into one process rests entirely on
making the number smaller. A claim like that needs a measurement, so stage 7
reports one: `af3_weight_loads` in `report.json`, counted from
`status/af3_loads/`.

Counted from files rather than from log lines because the backend, not
binderforge, names the log files -- and from one file per load rather than
lines appended to one file because fold tasks run concurrently.

The tally is deliberately *not* a marker: nothing reads it to decide anything,
so it never fails a stage and a failure to write it is swallowed.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from _platform import BASH, requires_posix_shell, sh_path
from binderforge import runs

# Integration: most of it runs a real shell, and tests/test_markers.py
# requires exactly one kind per file.
pytestmark = pytest.mark.integration

JOBS = Path(__file__).resolve().parent.parent / "jobs"


def _sh(run_dir: Path, body: str, **env_extra: str) -> subprocess.CompletedProcess:
    script = f'source {sh_path(JOBS / "_common.sh")}\n{body}\n'
    env = {**os.environ, "BINDERFORGE_PYTHON": "", **env_extra}
    return subprocess.run(
        [BASH, "-c", script, "bf-test", sh_path(run_dir)],
        capture_output=True, text=True, env=env,
    )


# `bf_run_af3` would exec the real thing; a stub on PATH-free AF3_EXEC is
# enough, because what is under test is the counting, not the folding.
STUB = "true"


# ----------------------------------------------------------------- counting

@requires_posix_shell
def test_an_inference_run_is_counted(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap fold\nbf_run_af3 --json_path=x\ntrap - EXIT",
            AF3_EXEC=STUB, BF_TASK_ID="3")
    assert p.returncode == 0, p.stderr
    assert rd.af3_weight_loads() == 1


@requires_posix_shell
def test_norun_inference_is_not_counted(tmp_path):
    """Stage 1 builds an alignment and never touches the parameters.

    Counting it would overstate the one thing the number exists to measure.
    """
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap msa\nbf_run_af3 --json_path=x --norun_inference\n"
                     "trap - EXIT", AF3_EXEC=STUB)
    assert p.returncode == 0, p.stderr
    assert rd.af3_weight_loads() == 0


@requires_posix_shell
def test_each_task_in_an_array_counts_once(tmp_path):
    """The number that matters: one fold task, one weight load, today."""
    rd = runs.allocate(tmp_path, "x")
    for i in range(4):
        p = _sh(rd.path, "bf_trap fold\nbf_run_af3 --json_path=x\ntrap - EXIT",
                AF3_EXEC=STUB, BF_TASK_ID=str(i))
        assert p.returncode == 0, p.stderr
    assert rd.af3_weight_loads() == 4


@requires_posix_shell
def test_a_retried_task_counts_again(tmp_path):
    """Resume re-runs a task; that task loads the weights a second time.

    So `af3_weight_loads` can exceed `n_expected`, and should -- it is what
    the run cost, not what it produced.
    """
    rd = runs.allocate(tmp_path, "x")
    for _ in range(2):
        _sh(rd.path, "bf_trap fold\nbf_run_af3 --json_path=x\ntrap - EXIT",
            AF3_EXEC=STUB, BF_TASK_ID="5")
    assert rd.af3_weight_loads() == 2


@requires_posix_shell
def test_the_log_says_which_stage_and_task(tmp_path):
    """A human reading one task's log should not have to count files."""
    rd = runs.allocate(tmp_path, "x")
    p = _sh(rd.path, "bf_trap fold\nbf_run_af3 --json_path=x\ntrap - EXIT",
            AF3_EXEC=STUB, BF_TASK_ID="9")
    assert "af3 weight load: stage=fold task=9" in p.stdout


@requires_posix_shell
def test_counting_does_not_fail_the_stage(tmp_path):
    """A tally nobody reads to decide anything must not be able to end a run."""
    rd = runs.allocate(tmp_path, "x")
    (rd.path / "status" / "af3_loads").write_text("not a directory\n")

    p = _sh(rd.path, "bf_trap fold\nbf_run_af3 --json_path=x\ntrap - EXIT",
            AF3_EXEC=STUB, BF_TASK_ID="1")

    assert p.returncode == 0, p.stderr


# ------------------------------------------------------------------- reading

def test_a_run_that_has_not_folded_reports_zero(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    assert rd.af3_weight_loads() == 0


def test_the_tally_lives_under_status(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    assert rd.af3_load_dir == rd.path / "status" / "af3_loads"


def test_stage_seven_reports_it(tmp_path):
    """The field is in report.json, which is what `binderforge results` reads."""
    import inspect

    from binderforge.fold import score_cli

    assert '"af3_weight_loads"' in inspect.getsource(score_cli.main)
