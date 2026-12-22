import subprocess
from pathlib import Path

import pytest

from _platform import requires_posix_shell
from binderforge.errors import ExternalError
from binderforge.schedulers.protocol import (
    Dependency,
    DependencyType,
    JobSpec,
    State,
    SubmittedJob,
)
from binderforge.schedulers.slurm_sched import (
    SlurmScheduler,
    build_script,
    parse_sacct,
)

pytestmark = pytest.mark.integration


class FakeRunner:
    """Records commands and replays canned results."""
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((cmd, kw))
        rc, out, err = self.results.pop(0)
        return subprocess.CompletedProcess(cmd, rc, out, err)


# ------------------------------------------------------------- sacct parsing

def test_parse_sacct_expands_pending_range():
    text = "\n".join([
        "4821_0|COMPLETED",
        "4821_0.batch|COMPLETED",
        "4821_1|RUNNING",
        "4821_2|FAILED",
        "4821_[3-7%8]|PENDING",
    ])
    got = parse_sacct(text)
    assert got["4821_0"] is State.SUCCESS
    assert got["4821_1"] is State.RUNNING
    assert got["4821_2"] is State.FAILED
    for i in range(3, 8):
        assert got[f"4821_{i}"] is State.PENDING
    assert "4821_0.batch" not in got, ".batch sub-steps must be dropped"
    assert len(got) == 8


def test_parse_sacct_handles_comma_ranges_and_singletons():
    got = parse_sacct("99_[1-2,5,9-10]|PENDING")
    assert set(got) == {"99_1", "99_2", "99_5", "99_9", "99_10"}


def test_parse_sacct_cancelled_by_user():
    got = parse_sacct("55|CANCELLED by 1234")
    assert got["55"] is State.CANCELLED


def test_parse_sacct_unknown_state():
    assert parse_sacct("7|WEIRD_STATE")["7"] is State.UNKNOWN


def test_parse_sacct_empty():
    assert parse_sacct("") == {}
    assert parse_sacct("\n \n") == {}


# ------------------------------------------------------------ script render

@requires_posix_shell
def test_build_script_is_valid_bash(tmp_path):
    spec = JobSpec(
        name="bforge-msa", script=Path("/x/01_msa.sbatch"), args=[str(tmp_path)],
        directives=["--partition=day", "--time=06:00:00"], log_dir=tmp_path,
    )
    text = build_script(spec, account="pi_abc")
    p = tmp_path / "s.sbatch"
    p.write_text(text)
    assert subprocess.run(["bash", "-n", str(p)]).returncode == 0
    assert "#SBATCH --partition=day" in text
    assert "#SBATCH --account=pi_abc" in text
    assert "%j" in text and "%A_%a" not in text


def test_build_script_array_uses_array_log_pattern(tmp_path):
    spec = JobSpec(name="bforge-design", script=Path("/x/03.sbatch"),
                   array=(0, 31, 8), log_dir=tmp_path)
    text = build_script(spec)
    assert "#SBATCH --array=0-31%8" in text
    assert "%A_%a" in text


@requires_posix_shell
def test_build_script_quotes_arguments(tmp_path):
    spec = JobSpec(name="j", script=Path("/x/s.sbatch"),
                   args=["/a path/with spaces", 'evil"; rm -rf /'])
    text = build_script(spec)
    p = tmp_path / "s.sbatch"
    p.write_text(text.replace("exec ", "echo "))
    out = subprocess.run(["bash", str(p)], capture_output=True, text=True)
    assert out.returncode == 0
    assert "/a path/with spaces" in out.stdout
    assert 'evil"; rm -rf /' in out.stdout


def test_array_spec_without_concurrency():
    assert JobSpec(name="j", script=Path("/x"), array=(0, 5, 0)).array_spec() == "0-5"
    assert JobSpec(name="j", script=Path("/x"), array=(0, 5, 2)).array_spec() == "0-5%2"


def test_empty_array_range_rejected():
    with pytest.raises(ValueError, match="empty array range"):
        JobSpec(name="j", script=Path("/x"), array=(5, 4, 1)).array_spec()


# ----------------------------------------------------------------- submit

def test_submit_parses_job_id():
    r = FakeRunner([(0, "12345;bouchet\n", "")])
    s = SlurmScheduler(runner=r)
    job = s.submit(JobSpec(name="j", script=Path("/x/s.sbatch")))
    assert job.job_id == "12345" and job.n_tasks == 1
    assert r.calls[0][0][:2] == ["sbatch", "--parsable"]


def test_submit_array_reports_task_count():
    r = FakeRunner([(0, "777\n", "")])
    job = SlurmScheduler(runner=r).submit(
        JobSpec(name="j", script=Path("/x"), array=(0, 31, 8))
    )
    assert job.n_tasks == 32


def test_submit_builds_dependency_flag():
    r = FakeRunner([(0, "9\n", "")])
    s = SlurmScheduler(runner=r)
    s.submit(JobSpec(
        name="j", script=Path("/x"),
        depends_on=[Dependency("1", DependencyType.AFTER_OK),
                    Dependency("2", DependencyType.AFTER_OK),
                    Dependency("3", DependencyType.AFTER_ANY)],
    ))
    flags = [c for c in r.calls[0][0] if c.startswith("--dependency=")]
    assert flags == ["--dependency=afterok:1:2,afterany:3"]
    assert "--kill-on-invalid-dep=yes" in r.calls[0][0]


def test_submit_failure_is_explained():
    r = FakeRunner([(1, "", "sbatch: error: Job violates accounting policy")])
    with pytest.raises(ExternalError, match="accounting policy"):
        SlurmScheduler(runner=r).submit(JobSpec(name="j", script=Path("/x")))


@requires_posix_shell
def test_submit_writes_script_when_dir_given(tmp_path):
    r = FakeRunner([(0, "1\n", "")])
    s = SlurmScheduler(runner=r, script_dir=tmp_path)
    s.submit(JobSpec(name="bforge-msa", script=Path("/x/s.sbatch")))
    written = tmp_path / "bforge-msa.sbatch"
    assert written.exists()
    assert subprocess.run(["bash", "-n", str(written)]).returncode == 0
    assert str(written) in r.calls[0][0]


# ----------------------------------------------------------------- status

def test_states_rolls_up_array():
    r = FakeRunner([(0, "50_0|COMPLETED\n50_1|RUNNING\n", "")])
    got = SlurmScheduler(runner=r).states(["50"])
    assert got["50"] is State.RUNNING


def test_states_rollup_all_success():
    r = FakeRunner([(0, "50_0|COMPLETED\n50_1|COMPLETED\n", "")])
    assert SlurmScheduler(runner=r).states(["50"])["50"] is State.SUCCESS


def test_states_rollup_failure_after_completion():
    r = FakeRunner([(0, "50_0|COMPLETED\n50_1|FAILED\n", "")])
    assert SlurmScheduler(runner=r).states(["50"])["50"] is State.FAILED


def test_states_unknown_job():
    r = FakeRunner([(0, "", "")])
    assert SlurmScheduler(runner=r).states(["999"])["999"] is State.UNKNOWN


def test_task_states():
    r = FakeRunner([(0, "50_0|COMPLETED\n50_1|FAILED\n50_[2-3]|PENDING\n", "")])
    got = SlurmScheduler(runner=r).task_states("50")
    assert got == {0: State.SUCCESS, 1: State.FAILED, 2: State.PENDING, 3: State.PENDING}


def test_preflight_mentions_slurm_checkup_on_bouchet(monkeypatch):
    """The Bouchet profile carries the Bouchet advice; the code carries none."""
    from binderforge.settings import Settings

    monkeypatch.setattr("shutil.which", lambda x: "/usr/bin/" + x)
    hint = Settings.load(site="bouchet").site.account_hint
    problems = SlurmScheduler(account_hint=hint).preflight()
    assert any("slurm_checkup.sh" in p for p in problems)
    assert not SlurmScheduler(account="pi_x", account_hint=hint).preflight()


def test_preflight_account_advice_is_correct_without_a_site(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda x: "/usr/bin/" + x)
    (msg,) = SlurmScheduler().preflight()
    assert "--account" in msg and "BINDERFORGE_CLUSTER_ACCOUNT" in msg
    assert "slurm_checkup" not in msg and "bouchet" not in msg.lower()


def test_preflight_no_sbatch(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda x: None)
    problems = SlurmScheduler(account="pi_x").preflight()
    assert any("sbatch not found" in p for p in problems)


def test_state_is_terminal():
    assert State.SUCCESS.is_terminal and State.FAILED.is_terminal
    assert not State.RUNNING.is_terminal and not State.PENDING.is_terminal


def test_submitted_job_as_dependency():
    d = SubmittedJob("42", "j").as_dependency(DependencyType.AFTER_ANY)
    assert d.job_id == "42" and d.kind is DependencyType.AFTER_ANY
