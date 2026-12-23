"""The real fold-side stage scripts, end to end, against the AF3 stub.

tests/test_end_to_end.py replaces every stage script with a stub, so it
exercises the pipeline's wiring but never the scripts themselves. This runs
jobs/01_msa.sh, 05_prepare_screen.sh, 06_fold_array.sh and 07_score.sh as
written, with AF3 reached through BINDERFORGE_FOLD_AF3_EXEC, and checks a
ranked scores.csv comes out the other end.

It is the Phase 5a acceptance in miniature: no AlphaFold, no GPU, no module
system -- and nothing about the scripts changed to make it work.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from _platform import BASH, requires_posix_shell, sh_path
from binderforge import pipeline, runs
from binderforge.schedulers.protocol import SubmittedJob
from binderforge.settings import Settings
from binderforge.targets.resolver import Target

pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO = Path(__file__).resolve().parents[1]
JOBS = REPO / "jobs"
STUB = REPO / "tests" / "stubs" / "af3" / "run_alphafold.py"
TARGET = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)
CANDIDATES = {"cand_one": "DDEECCGGAAWWYY", "cand_two": "EEDDCCGGAAWWYY"}


class _Recording:
    """Writes the run directory and contracts without queueing anything."""
    name = "recording"

    def __init__(self) -> None:
        self.specs: list = []

    def submit(self, spec) -> SubmittedJob:
        self.specs.append(spec)
        n = (spec.array[1] - spec.array[0] + 1) if spec.array else 1
        return SubmittedJob(job_id=f"rec-{len(self.specs)}", name=spec.name, n_tasks=n)

    def preflight(self) -> list[str]:
        return []


@pytest.fixture
def pilot(tmp_path):
    """A submitted run whose AF3 is the stub, with nothing yet executed."""
    cand_dir = tmp_path / "candidates"
    cand_dir.mkdir()
    (cand_dir / "mine.fasta").write_text(
        "".join(f">{k}\n{v}\n" for k, v in CANDIDATES.items()), encoding="utf-8")
    for d in ("db", "model"):
        (tmp_path / d).mkdir()

    settings = Settings.load(site="local").with_overrides(
        paths={"root": tmp_path / "root", "af3_db_dir": tmp_path / "db",
               "af3_model_dir": tmp_path / "model"},
        cluster={"provider": "path"},
        # Two words, so this also covers bf_run_af3 splitting AF3_EXEC.
        fold={"af3_exec": f"{sh_path(sys.executable)} {sh_path(STUB)}"},
    )
    result = pipeline.submit(
        pipeline.RunRequest(target=TARGET, candidates_dir=cand_dir),
        settings, _Recording(), jobs_dir=JOBS)
    return runs.RunDir(run_id=result.run_id, path=result.run_dir)


def run_stage(rd, script: str, **extra: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "BF_SCHEDULER": "local", "BF_JOB_ID": "pilot", **extra}
    out = subprocess.run([BASH, sh_path(JOBS / script), str(rd.path)],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, f"{script} exited {out.returncode}\n{out.stdout}\n{out.stderr}"
    return out


@requires_posix_shell
def test_the_fold_half_runs_as_written_and_scores_both_candidates(pilot):
    run_stage(pilot, "01_msa.sh")
    assert pilot.path.joinpath("msa", pilot.run_id, f"{pilot.run_id}_data.json").is_file(), \
        "stage 2 and screening read this exact path"

    run_stage(pilot, "05_prepare_screen.sh")
    run_stage(pilot, "06_fold_array.sh", BF_TASK_ID="0", BF_TASK_COUNT="2")
    assert pilot.all_states()["fold"] == "running", \
        "only the last task may mark the stage ok; until then it stays running"
    run_stage(pilot, "06_fold_array.sh", BF_TASK_ID="1", BF_TASK_COUNT="2")
    run_stage(pilot, "07_score.sh")

    assert pilot.all_states() == {"msa": "ok", "prepare": "ok", "fold": "ok", "score": "ok"}

    scores = pd.read_csv(pilot.results_dir / "scores.csv")
    assert set(scores.candidate_id) == set(CANDIDATES)
    assert (scores.source == "byo").all()
    assert scores.interface_iptm.between(0, 1).all()
    assert scores.interface_iptm.is_monotonic_decreasing, "scores.csv is ranked"
    assert dict(zip(scores.candidate_id, scores.sequence, strict=True)) == {
        k: CANDIDATES[k] for k in scores.candidate_id}, "the join is on id, not sequence"


@requires_posix_shell
def test_a_cached_alignment_skips_af3_entirely(pilot, tmp_path):
    """The cache branch must not need AF3 at all -- that is its whole point."""
    run_stage(pilot, "01_msa.sh")

    second = pipeline.submit(
        pipeline.RunRequest(target=TARGET, candidates_dir=tmp_path / "candidates"),
        Settings.load(site="local").with_overrides(
            paths={"root": tmp_path / "root", "af3_db_dir": tmp_path / "db",
                   "af3_model_dir": tmp_path / "model"},
            cluster={"provider": "path"},
            fold={"af3_exec": "false"},   # any call to AF3 now fails the stage
        ), _Recording(), jobs_dir=JOBS)
    rd2 = runs.RunDir(run_id=second.run_id, path=second.run_dir)
    out = run_stage(rd2, "01_msa.sh")
    assert "cache hit" in out.stdout
    assert rd2.all_states()["msa"] == "ok"


# --------------------------------------------------- the array is an upper bound
# A real Bouchet pilot reported "fold FAILED, 1 of 4 tasks failed" on a run
# whose three candidates had all folded and scored. The fold array's size is
# fixed when the job is submitted -- min(screen_top, n_designs) -- which is
# before triage has run, so it can only be an upper bound. Triage kept 3 of the
# 4 it was sized for, and task 3 died on an index past the end of the joblist.
# Surplus tasks are always the last ones, and they have no work by design.


@requires_posix_shell
def test_a_task_past_the_last_candidate_is_not_a_failure(pilot):
    """Two candidates, an array sized for three: task 2 must exit clean."""
    run_stage(pilot, "01_msa.sh")
    run_stage(pilot, "05_prepare_screen.sh")
    run_stage(pilot, "06_fold_array.sh", BF_TASK_ID="0", BF_TASK_COUNT="3")
    run_stage(pilot, "06_fold_array.sh", BF_TASK_ID="1", BF_TASK_COUNT="3")

    # run_stage asserts returncode 0, which is the whole point of this test.
    out = run_stage(pilot, "06_fold_array.sh", BF_TASK_ID="2", BF_TASK_COUNT="3")
    assert "nothing to fold" in out.stdout + out.stderr, \
        "the log must say why the task did no work"

    assert pilot.all_states()["fold"] == "ok", \
        "the last task marks the stage ok even when it has no candidate"

    run_stage(pilot, "07_score.sh")
    scores = pd.read_csv(pilot.results_dir / "scores.csv")
    assert set(scores.candidate_id) == set(CANDIDATES), \
        "the surplus task must not add or drop a row"


@requires_posix_shell
def test_a_surplus_task_does_not_call_af3(pilot):
    """It has nothing to fold, so it must not spend a GPU slot finding out."""
    run_stage(pilot, "01_msa.sh")
    run_stage(pilot, "05_prepare_screen.sh")

    rd = pilot
    env = {"BINDERFORGE_FOLD_AF3_EXEC": "false"}  # any AF3 call fails the stage
    out = subprocess.run(
        [BASH, sh_path(JOBS / "06_fold_array.sh"), str(rd.path)],
        capture_output=True, text=True,
        env={**os.environ, "BF_SCHEDULER": "local", "BF_JOB_ID": "pilot",
             "BF_TASK_ID": "2", "BF_TASK_COUNT": "3", **env})
    assert out.returncode == 0, f"{out.stdout}\n{out.stderr}"


# The unit-level contract behind the two tests above. These need no shell, so
# they run on Windows too, where the job scripts are skipped.


def _joblist(tmp_path, n: int):
    d = tmp_path / "screen"
    d.mkdir(parents=True, exist_ok=True)
    (d / "joblist.txt").write_text(
        "".join(f"{tmp_path / f'j{i}.json'}\n" for i in range(n)), encoding="utf-8")
    return tmp_path


def test_an_index_past_the_joblist_is_none_not_an_error(tmp_path):
    from binderforge.fold import screening

    root = _joblist(tmp_path, 2)
    assert screening.job_path(root, 1) is not None
    assert screening.job_path(root, 2) is None, "surplus task, sized before triage"
    assert screening.job_path(root, 99) is None


def test_a_missing_or_empty_joblist_is_still_an_error(tmp_path):
    from binderforge.errors import StateError
    from binderforge.fold import screening

    with pytest.raises(StateError, match="stage 5 has not run"):
        screening.job_path(tmp_path, 0)

    root = _joblist(tmp_path, 0)
    with pytest.raises(StateError, match="nothing to fold"):
        screening.job_path(root, 0)


def test_a_negative_index_is_an_error(tmp_path):
    """Without this, -1 would silently fold the *last* candidate."""
    from binderforge.errors import StateError
    from binderforge.fold import screening

    with pytest.raises(StateError, match="negative"):
        screening.job_path(_joblist(tmp_path, 2), -1)


def test_the_cli_prints_nothing_for_a_surplus_task(tmp_path, capsys):
    """The job script reads empty stdout as "no candidate"."""
    from binderforge.fold import screen_cli

    root = _joblist(tmp_path, 2)
    assert screen_cli.main(["path", "--run-dir", str(root), "--index", "2"]) == 0
    assert capsys.readouterr().out == ""

    assert screen_cli.main(["path", "--run-dir", str(root), "--index", "0"]) == 0
    assert capsys.readouterr().out.strip().endswith("j0.json")
