"""Stage programs run as their own Slurm steps (bf_step in jobs/_common.sh).

Why, measured on Bouchet (Slurm 25.11.9) with throwaway jobs:

* at a time limit, a batch script's FOREGROUND program was not signalled; the
  script's TERM trap was deferred until SIGKILL and never ran;
* with the program run as `srun <program>`, it got SIGTERM, ended, and the
  script's trap ran at +65 s, inside the 30 s KillWait;
* wrapping the whole stage script in one srun step did NOT work: the step's
  own process (the stage's bash) was signalled, its foreground program again
  was not;
* an srun step sees the job's CPUs (2 of 2) and its GPU (the same UUID).

These tests check the wiring with a fake srun; the behaviour itself is only
observable on a cluster, and was observed there.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from _platform import BASH, requires_posix_shell, sh_path

pytestmark = [pytest.mark.integration, requires_posix_shell]

JOBS = Path(__file__).resolve().parents[1] / "jobs"

FAKE_SRUN = """#!/bin/bash
echo "SRUN $*"
while [[ $# -gt 0 && "$1" == --* ]]; do shift; done
exec "$@"
"""


def _run(tmp_path: Path, body: str, env: dict[str, str], *, srun: bool = True):
    run_dir = tmp_path / "run"
    (run_dir / "status").mkdir(parents=True, exist_ok=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    if srun:
        f = bin_dir / "srun"
        f.write_text(FAKE_SRUN, encoding="utf-8")
        f.chmod(0o755)
    exports = "".join(f'export {k}="{v}"\n' for k, v in env.items())
    script = tmp_path / "t.sh"
    script.write_text(
        f'export PATH="{sh_path(bin_dir)}:$PATH"\n{exports}'
        f'source {sh_path(JOBS / "_common.sh")} "$1"\n{body}\n', encoding="utf-8")
    return subprocess.run([BASH, str(script), sh_path(run_dir)],
                          capture_output=True, text=True, timeout=60)


SLURM = {"BF_SCHEDULER": "slurm", "BF_SRUN": "1", "SLURM_CPUS_PER_TASK": "8"}


def test_under_slurm_the_program_is_its_own_step_with_the_jobs_cpus(tmp_path):
    out = _run(tmp_path, "bf_step echo hello", SLURM)
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == ["SRUN --ntasks=1 --cpus-per-task=8 echo hello", "hello"]


@pytest.mark.parametrize("env,why", [
    ({**SLURM, "BF_SRUN": "0"}, "turned off by the setting"),
    ({k: v for k, v in SLURM.items() if k != "BF_SRUN"}, "a contract from before BF_SRUN"),
    ({**SLURM, "BF_SCHEDULER": "local"}, "not under Slurm"),
    ({**SLURM, "BF_SCHEDULER": "kubernetes"}, "not under Slurm"),
])
def test_otherwise_the_program_runs_directly(tmp_path, env, why):
    out = _run(tmp_path, "bf_step echo hello", env)
    assert out.stdout.splitlines() == ["hello"], why


def test_without_srun_on_path_it_runs_directly_rather_than_failing(tmp_path):
    out = _run(tmp_path, "bf_step echo hello", SLURM, srun=False)
    assert out.returncode == 0 and out.stdout.strip() == "hello"


def test_the_programs_exit_code_comes_through(tmp_path):
    """Stages run under set -e, so a failed step ends the stage with the
    program's own code -- which is what bf_explain_exit then interprets."""
    out = _run(tmp_path, "bf_step bash -c 'exit 7'\necho unreachable", SLURM)
    assert out.returncode == 7
    assert "unreachable" not in out.stdout


def test_alphafold_runs_as_a_step(tmp_path):
    """Stages 1, 2 and 6 reach AF3 only through bf_run_af3."""
    out = _run(tmp_path, "bf_run_af3 --json_path=x.json",
               {**SLURM, "AF3_EXEC": "echo AF3"})
    assert "SRUN --ntasks=1 --cpus-per-task=8 echo AF3 --json_path=x.json" in out.stdout


def test_core_python_runs_as_a_step(tmp_path):
    out = _run(tmp_path, 'BF_PY=echo\nbf_py -m binderforge.thing', SLURM)
    assert "SRUN --ntasks=1 --cpus-per-task=8 echo -m binderforge.thing" in out.stdout


def test_design_python_runs_as_a_step(tmp_path):
    out = _run(tmp_path, 'BF_PY=echo\nbf_python -m binderforge.design.worker',
               {**SLURM, "DESIGN_ENV_MODE": "conda"})
    assert "SRUN --ntasks=1 --cpus-per-task=8 echo -m binderforge.design.worker" in out.stdout


def test_new_runs_ask_for_steps_and_the_setting_can_refuse(monkeypatch):
    from binderforge.settings import Settings

    assert Settings.load().cluster.srun is True
    monkeypatch.setenv("BINDERFORGE_CLUSTER_SRUN", "false")
    assert Settings.load().cluster.srun is False
