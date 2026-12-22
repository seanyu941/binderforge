"""Job scripts must run without depending on the executable bit.

Regression tests for a real failure on Bouchet::

    /var/spool/slurmd/job23145146/slurm_script: line 16:
    /home/user/binderforge/jobs/03_design_array.sbatch: Permission denied

The bit does not survive downloading files one at a time, some copy and
archive paths drop it, and a filesystem mounted noexec ignores it. Relying on
it means finding out after the queue wait.
"""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest

from _platform import requires_posix_paths, requires_posix_shell, sh_path
from binderforge import preflight
from binderforge.schedulers.local_sched import LocalScheduler
from binderforge.schedulers.protocol import JobSpec, State
from binderforge.schedulers.slurm_sched import build_script
from binderforge.stages import Stage, build_plan

pytestmark = pytest.mark.integration

JOBS = Path(__file__).resolve().parent.parent / "jobs"


@requires_posix_paths
def test_generated_wrapper_invokes_through_bash():
    spec = JobSpec(name="j", script=Path("/x/03_design_array.sbatch"), args=["/run"])
    text = build_script(spec)
    assert "exec bash /x/03_design_array.sbatch /run" in text
    assert "\nexec /x/" not in text, "must not exec the script directly"


@requires_posix_shell
def test_non_executable_script_still_runs(tmp_path, posix_modebits):
    """The whole point: a script with mode 644 must still work."""
    script = tmp_path / "stage.sbatch"
    script.write_text("#!/bin/bash\necho ran with arg=$1\n")
    script.chmod(0o644)
    assert not os.access(script, os.X_OK)

    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(build_script(JobSpec(name="j", script=script, args=["hello"])))
    out = subprocess.run(["bash", str(wrapper)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "ran with arg=hello" in out.stdout


def test_local_scheduler_also_ignores_the_bit(tmp_path):
    script = tmp_path / "stage.sbatch"
    script.write_text("#!/bin/bash\nexit 0\n")
    script.chmod(0o600)
    sched = LocalScheduler()
    job = sched.submit(JobSpec(name="j", script=script, args=[str(tmp_path)]))
    assert sched.states([job.job_id])[job.job_id] is State.SUCCESS


@requires_posix_shell
def test_quoting_survives_the_bash_indirection(tmp_path):
    script = tmp_path / "s.sbatch"
    script.write_text('#!/bin/bash\nprintf "%s" "$1"\n')
    script.chmod(0o644)
    evil = 'a b"; rm -rf / #'
    wrapper = tmp_path / "w.sh"
    wrapper.write_text(build_script(JobSpec(name="j", script=script, args=[evil])))
    out = subprocess.run(["bash", str(wrapper)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    # The wrapper prints a banner first; the argument is what follows it.
    assert out.stdout.endswith(evil), out.stdout
    assert "rm -rf" not in out.stderr, "must be passed as data, never executed"


# ------------------------------------------------------------- preflight

def test_preflight_flags_missing_script(tmp_path):
    plan = build_plan()
    problems = preflight.check_job_scripts(tmp_path, plan)
    assert problems and all(p.fatal for p in problems)
    assert any("missing job script" in p.what for p in problems)


def test_preflight_flags_missing_directory(tmp_path):
    problems = preflight.check_job_scripts(tmp_path / "nope", build_plan())
    assert len(problems) == 1 and problems[0].fatal


def test_preflight_warns_but_does_not_block_on_lost_exec_bit(tmp_path, posix_modebits):
    """Not fatal: we run them through bash. Still worth saying."""
    for name in ("01_msa.sbatch", "03_design_array.sbatch", "04_triage.sbatch",
                 "05_prepare_screen.sbatch", "06_fold_array.sbatch",
                 "07_score.sbatch", "_common.sh"):
        p = tmp_path / name
        p.write_text("#!/bin/bash\ntrue\n")
        p.chmod(0o644)
    problems = preflight.check_job_scripts(tmp_path, build_plan())
    assert problems, "should mention it"
    assert not any(p.fatal for p in problems), "must not block submission"
    assert any("doctor --fix" in p.fix for p in problems), \
        "the warning must be actionable in one command"


def test_preflight_clean_when_everything_is_present(tmp_path):
    for name in ("01_msa.sbatch", "03_design_array.sbatch", "04_triage.sbatch",
                 "05_prepare_screen.sbatch", "06_fold_array.sbatch",
                 "07_score.sbatch", "_common.sh"):
        p = tmp_path / name
        p.write_text("#!/bin/bash\ntrue\n")
        p.chmod(0o755)
    assert preflight.check_job_scripts(tmp_path, build_plan()) == []


def test_preflight_only_checks_scripts_the_plan_uses(tmp_path):
    """A design-only run must not demand the AF3 stage scripts."""
    for name in ("03_design_array.sbatch", "04_triage.sbatch", "_common.sh"):
        p = tmp_path / name
        p.write_text("#!/bin/bash\ntrue\n")
        p.chmod(0o755)
    plan = build_plan(validate=False)
    assert plan.stages == (Stage.DESIGN, Stage.TRIAGE)
    assert preflight.check_job_scripts(tmp_path, plan) == []


# --------------------------------------------------------- shipped scripts

def test_shipped_scripts_are_executable_in_the_repo(posix_modebits):
    """They should ship with the bit set even though we no longer need it."""
    missing = [p.name for p in sorted(JOBS.glob("*.sbatch"))
               if not (p.stat().st_mode & stat.S_IXUSR)]
    assert not missing, f"not executable in the repo: {missing}"


@requires_posix_shell
def test_every_shipped_script_parses_as_bash():
    for p in [*sorted(JOBS.glob("*.sbatch")), JOBS / "_common.sh"]:
        assert subprocess.run(["bash", "-n", str(p)]).returncode == 0, p


@requires_posix_shell
def test_shipped_scripts_reject_a_missing_run_dir():
    """_common.sh must fail cleanly rather than acting on an empty path."""
    out = subprocess.run(["bash", str(JOBS / "04_triage.sbatch")],
                         capture_output=True, text=True)
    assert out.returncode == 64
    assert "usage" in out.stderr.lower()


# ------------------------------------------------- interpreter resolution
# Regression tests for a second real Bouchet failure:
#
#   /apps/software/2024a/.../Python/3.12.3/bin/python: Error while finding
#   module specification for 'binderforge.design.worker'
#   (ModuleNotFoundError: No module named 'binderforge')
#
# Slurm exports the submitting environment by default, so a Python module
# loaded on the login node follows the job and wins on PATH.

import sys as _sys


@requires_posix_paths
def test_contracts_record_the_submitting_interpreter(tmp_path, monkeypatch):
    from binderforge import runs
    from binderforge.api import Service
    from binderforge.settings import Settings

    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "forge"))
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    for name in ("01_msa.sbatch", "03_design_array.sbatch", "04_triage.sbatch",
                 "05_prepare_screen.sbatch", "06_fold_array.sbatch",
                 "07_score.sbatch", "_common.sh"):
        (jobs / name).write_text("#!/bin/bash\ntrue\n")

    class NullSched:
        name = "null"
        def submit(self, spec):
            from binderforge.schedulers.protocol import SubmittedJob
            return SubmittedJob("1", spec.name)
        def states(self, ids): return {}
        def task_states(self, j): return {}
        def cancel(self, j): pass
        def preflight(self): return []

    svc = Service(settings=Settings.load(), jobs_dir=jobs, scheduler_name="local")
    svc._scheduler = NullSched
    r = svc.create_run(target="t=" + "MKTVRQERLK" * 6, scaffold="60aa minibinder",
                       n=6, screen_top=3, skip_preflight=True)

    for contract in ("run.env", "design.env", "screen.env"):
        values = runs.read_env_file(r.run_dir / contract)
        assert values["BINDERFORGE_PYTHON"] == _sys.executable, contract
        assert values["BINDERFORGE_PYTHON"].startswith("/"), "must be absolute"


def _harness(tmp_path, body: str, env: dict | None = None):
    """Source _common.sh in a fake run dir and run some bash against it."""
    run_dir = tmp_path / "run"
    (run_dir / "status").mkdir(parents=True)
    lines = [f"{k}={v!r}".replace("'", '"') for k, v in (env or {}).items()]
    (run_dir / "test.env").write_text("\n".join(lines) + "\n")
    script = tmp_path / "t.sh"
    script.write_text(
        f'source {sh_path(JOBS / "_common.sh")} "$1"\nbf_load test.env\n{body}\n'
    )
    return subprocess.run(["bash", str(script), str(run_dir)],
                          capture_output=True, text=True)


@requires_posix_shell
def test_bf_core_python_uses_the_recorded_interpreter(tmp_path):
    out = _harness(tmp_path, 'bf_core_python\necho "PICKED=$BF_PY"',
                   {"BINDERFORGE_PYTHON": _sys.executable})
    assert out.returncode == 0, out.stderr
    assert f"PICKED={_sys.executable}" in out.stdout


@requires_posix_shell
def test_bf_core_python_ignores_a_shadowing_python_on_path(tmp_path, symlinks):
    """The failure mode a module Python earlier on PATH."""
    fake_bin = tmp_path / "fakemod" / "bin"
    fake_bin.mkdir(parents=True)
    shadow = fake_bin / "python3"
    shadow.write_text("#!/bin/bash\necho 'wrong interpreter' >&2\nexit 1\n")
    shadow.chmod(0o755)
    (fake_bin / "python").symlink_to(shadow)

    run_dir = tmp_path / "run"
    (run_dir / "status").mkdir(parents=True)
    (run_dir / "test.env").write_text(
        f'BINDERFORGE_PYTHON="{_sys.executable}"\n')
    script = tmp_path / "t.sh"
    script.write_text(
        f'export PATH="{sh_path(fake_bin)}:$PATH"\n'
        f'source {sh_path(JOBS / "_common.sh")} "$1"\nbf_load test.env\n'
        'bf_core_python\nbf_py -c "print(\'imported fine\')"\n'
    )
    out = subprocess.run(["bash", str(script), str(run_dir)],
                         capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(JOBS.parent / "src")})
    assert out.returncode == 0, out.stderr
    assert "imported fine" in out.stdout
    assert "wrong interpreter" not in out.stderr


@requires_posix_shell
def test_missing_binderforge_gives_an_actionable_error(tmp_path):
    """Not a bare ModuleNotFoundError from an interpreter nobody chose."""
    fake = tmp_path / "python"
    fake.write_text("#!/bin/bash\nexit 1\n")   # import always fails
    fake.chmod(0o755)
    out = _harness(tmp_path, "bf_core_python", {"BINDERFORGE_PYTHON": str(fake)})
    assert out.returncode == 69, "EX_UNAVAILABLE: an environment could not be loaded"
    assert "cannot import binderforge" in out.stderr
    assert "pip install -e" in out.stderr
    assert "module purge" in out.stderr or "--export=NONE" in out.stderr


@requires_posix_shell
def test_repo_src_is_added_to_pythonpath(tmp_path):
    out = _harness(tmp_path, 'bf_core_python\necho "PP=$PYTHONPATH"',
                   {"BINDERFORGE_PYTHON": _sys.executable})
    assert out.returncode == 0, out.stderr
    assert sh_path(JOBS.parent / "src") in out.stdout


def test_design_env_runs_the_provider_cleanup_before_activating():
    """Clearing inherited state is what stops a login-node module following the
    job. The purge itself is the lmod provider's -- tests/test_providers.py
    checks it precedes every load -- so here: the provider runs first."""
    text = (JOBS / "_common.sh").read_text()
    activate = text[text.index("bf_activate_design_env()"):]
    head = activate.split("case")[0]
    assert "bf_use_provider" in head and "bf_provider_activate_design" in head, \
        "the provider must prepare the environment before any mode is activated"


def test_every_stage_resolves_its_interpreter():
    """No job script may call a bare `python`."""
    import re
    for p in sorted(JOBS.glob("*.sbatch")):
        body = p.read_text()
        bad = re.findall(r"(?<![\w/\$])python[3]? ", body)
        assert not bad, f"{p.name} calls bare python: {bad}"
        if "binderforge." in body:
            assert ("bf_py " in body or "bf_python " in body), \
                f"{p.name} runs a module without a resolved interpreter"


def test_core_stages_call_bf_core_python_before_using_it():
    for name in ("01_msa.sbatch", "04_triage.sbatch", "05_prepare_screen.sbatch",
                 "06_fold_array.sbatch", "07_score.sbatch"):
        body = (JOBS / name).read_text()
        assert "bf_core_python" in body, name
        assert body.index("bf_core_python") < body.index("bf_py "), name


# ------------------------------------------------- module tree contamination
# Third real Bouchet failure, same root cause as the other two: the ambient
# environment leaking in.
#
#   Requirement already satisfied: pandas ... /apps/software/2024a/...
#   ERROR: Could not install packages due to an OSError: [Errno 13]
#   Permission denied: '/apps/.../rich-13.7.1.dist-info/'
#
# Loading an EasyBuild Python module sets PYTHONPATH; conda activate does not
# clear it; the read-only tree stays on sys.path inside the env.


@requires_posix_paths
def test_preflight_detects_pythonpath_into_a_module_tree(monkeypatch):
    from binderforge import preflight

    monkeypatch.setenv(
        "PYTHONPATH",
        "/apps/software/2024a/software/SciPy-bundle/lib/python3.12/site-packages")
    problems = preflight.check_module_contamination()
    assert problems and problems[0].fatal
    assert "read-only software" in problems[0].what
    assert "SciPy-bundle" in problems[0].what, "must name the offending module"
    assert "unset PYTHONPATH" in problems[0].fix


def test_preflight_quiet_on_a_clean_pythonpath(monkeypatch, tmp_path):
    from binderforge import preflight

    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert not any("read-only" in p.what
                   for p in preflight.check_module_contamination())


def test_preflight_quiet_when_pythonpath_unset(monkeypatch):
    from binderforge import preflight

    monkeypatch.delenv("PYTHONPATH", raising=False)
    assert not any("read-only" in p.what
                   for p in preflight.check_module_contamination())


@requires_posix_shell
def test_core_python_replaces_rather_than_extends_pythonpath(tmp_path):
    """An inherited PYTHONPATH must not survive into the job."""
    run_dir = tmp_path / "run"
    (run_dir / "status").mkdir(parents=True)
    (run_dir / "test.env").write_text(f'BINDERFORGE_PYTHON="{_sys.executable}"\n')
    script = tmp_path / "t.sh"
    script.write_text(
        'export PYTHONPATH=/apps/software/2024a/lib/python3.12/site-packages\n'
        f'source {sh_path(JOBS / "_common.sh")} "$1"\nbf_load test.env\n'
        'bf_core_python\necho "FINAL=$PYTHONPATH"\n'
    )
    out = subprocess.run(["bash", str(script), str(run_dir)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "/apps/" not in out.stdout.split("FINAL=")[1], \
        "the inherited module tree survived into the job"
    assert sh_path(JOBS.parent / "src") in out.stdout
    assert "dropping inherited PYTHONPATH" in out.stdout, "should say what it dropped"


def test_design_env_also_replaces_pythonpath():
    text = (JOBS / "_common.sh").read_text()
    activate = text[text.index("bf_activate_design_env()"):]
    assert 'export PYTHONPATH="${BF_REPO}/src"' in activate
    assert "${PYTHONPATH:+:$PYTHONPATH}" not in activate, \
        "must not append an inherited PYTHONPATH"


def test_setup_script_starts_from_a_clean_module_environment():
    setup = (JOBS.parent / "env" / "design_bouchet.sh").read_text()
    purge = setup.index("module purge")
    load = setup.index("module load miniconda")
    assert purge < load, "purge must precede the first module load"
    assert "unset PYTHONPATH" in setup
    assert setup.index("unset PYTHONPATH") < load
