"""Stage scripts read BF_* task variables; each scheduler backend sets them.

Slurm's variables are translated in exactly one place -- the wrapper
slurm_sched.build_script() generates -- and the local scheduler sets BF_*
directly instead of impersonating Slurm. These run the real wrapper and the
real scheduler against a script that prints what it was given.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from _platform import requires_posix_shell, sh_path
from binderforge.schedulers.local_sched import LocalScheduler
from binderforge.schedulers.protocol import JobSpec
from binderforge.schedulers.slurm_sched import build_script

pytestmark = pytest.mark.integration

JOBS = Path(__file__).resolve().parents[1] / "jobs"
SHOW = ('for v in BF_SCHEDULER BF_JOB_ID BF_TASK_ID BF_TASK_COUNT BF_CPUS BF_LOG_FILE; do\n'
        '  echo "$v=${!v-<unset>}"; done\n')


def _probe(tmp_path: Path) -> Path:
    p = tmp_path / "probe.sh"
    p.write_text(SHOW, encoding="utf-8")
    return p


def _parse(stdout: str) -> dict[str, str]:
    return dict(line.split("=", 1) for line in stdout.splitlines() if "=" in line)


def _slurm_env(**slurm: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "BF_"))}
    return {**env, **slurm}


@requires_posix_shell
def test_the_slurm_wrapper_translates_an_array_task(tmp_path):
    spec = JobSpec(name="bf-fold", script=_probe(tmp_path), args=[],
                   array=(0, 7, 2), log_dir=tmp_path / "logs")
    wrapper = tmp_path / "w.sh"
    wrapper.write_text(build_script(spec), encoding="utf-8")
    out = subprocess.run(["bash", str(wrapper)], capture_output=True, text=True,
                         env=_slurm_env(SLURM_ARRAY_JOB_ID="900", SLURM_ARRAY_TASK_ID="3",
                                        SLURM_ARRAY_TASK_COUNT="8", SLURM_JOB_ID="903",
                                        SLURM_CPUS_PER_TASK="4"))
    assert out.returncode == 0, out.stderr
    got = _parse(out.stdout)
    assert got["BF_SCHEDULER"] == "slurm"
    assert got["BF_JOB_ID"] == "900", "the array's id, which names the log file"
    assert (got["BF_TASK_ID"], got["BF_TASK_COUNT"], got["BF_CPUS"]) == ("3", "8", "4")
    assert got["BF_LOG_FILE"].endswith("logs/bf-fold_900_3.err"), \
        "must match the --error pattern %A_%a the same wrapper asks Slurm for"


@requires_posix_shell
def test_the_slurm_wrapper_sets_no_task_for_a_single_job(tmp_path):
    spec = JobSpec(name="bf-score", script=_probe(tmp_path), args=[],
                   log_dir=tmp_path / "logs")
    wrapper = tmp_path / "w.sh"
    wrapper.write_text(build_script(spec), encoding="utf-8")
    out = subprocess.run(["bash", str(wrapper)], capture_output=True, text=True,
                         env=_slurm_env(SLURM_JOB_ID="42"))
    got = _parse(out.stdout)
    assert got["BF_TASK_ID"] == "<unset>" and got["BF_TASK_COUNT"] == "<unset>"
    assert got["BF_JOB_ID"] == "42" and got["BF_LOG_FILE"].endswith("logs/bf-score_42.err")


@requires_posix_shell
def test_the_local_scheduler_sets_bf_names_not_slurm_ones(tmp_path, monkeypatch):
    for k in list(os.environ):
        if k.startswith(("SLURM_", "BF_")):
            monkeypatch.delenv(k)
    seen: list[dict[str, str]] = []

    def runner(cmd, env, **kw):
        out = subprocess.run(cmd, env=env, capture_output=True, text=True)
        has_slurm = any(k.startswith("SLURM_") for k in env)
        seen.append(_parse(out.stdout) | {"slurm": str(has_slurm)})
        return out

    spec = JobSpec(name="bf-design", script=_probe(tmp_path), args=[],
                   array=(0, 2, 1), log_dir=tmp_path / "logs")
    LocalScheduler(runner=runner).submit(spec)
    assert [s["BF_TASK_ID"] for s in seen] == ["0", "1", "2"]
    assert {s["BF_TASK_COUNT"] for s in seen} == {"3"}
    assert {s["BF_SCHEDULER"] for s in seen} == {"local"}
    assert seen[1]["BF_LOG_FILE"].endswith("bf-design_1.err")
    assert {s["slurm"] for s in seen} == {"False"}, "local no longer impersonates Slurm"


@requires_posix_shell
def test_a_stage_under_a_foreign_slurm_wrapper_still_gets_its_index(tmp_path):
    """Without the fallback, every array task would quietly run as task 0."""
    run_dir = tmp_path / "run"
    (run_dir / "status").mkdir(parents=True)
    script = tmp_path / "t.sh"
    script.write_text(f'source {sh_path(JOBS / "_common.sh")} "$1"\n'
                      'echo "TASK=${BF_TASK_ID:-none} COUNT=${BF_TASK_COUNT:-none}"\n',
                      encoding="utf-8")
    out = subprocess.run(["bash", str(script), str(run_dir)], capture_output=True, text=True,
                         env=_slurm_env(SLURM_ARRAY_TASK_ID="5", SLURM_ARRAY_TASK_COUNT="9"))
    assert "TASK=5 COUNT=9" in out.stdout, out.stderr


@requires_posix_shell
def test_a_failure_marker_names_the_task_and_its_log(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "status").mkdir(parents=True)
    script = tmp_path / "t.sh"
    script.write_text(f'source {sh_path(JOBS / "_common.sh")} "$1"\n'
                      "bf_trap fold\nexit 3\n", encoding="utf-8")
    env = _slurm_env(BF_TASK_ID="4", BF_LOG_FILE="/logs/bf-fold_77_4.err")
    subprocess.run(["bash", str(script), str(run_dir)], capture_output=True, text=True, env=env)
    marker = (run_dir / "status" / "fold.failed").read_text()
    assert "(task 4)" in marker and "/logs/bf-fold_77_4.err" in marker
