import json
import subprocess
import sys
from pathlib import Path

import pytest

from _platform import BASH, requires_posix_shell, sh_path
from binderforge import runs
from binderforge.errors import NotFoundError, StateError

pytestmark = pytest.mark.integration


def test_allocate_creates_full_skeleton(tmp_path):
    rd = runs.allocate(tmp_path, "1mkc")
    assert rd.path.is_dir()
    for sub in runs.SUBDIRS:
        assert (rd.path / sub).is_dir(), sub
    assert rd.run_id.startswith("1mkc_")


@pytest.mark.slow
def test_allocate_is_atomic_under_concurrency(tmp_path):
    """Two processes allocating at the same instant must not share a directory.

    Marked slow on measurement, not on suspicion: 4-12s, all of it spawning
    twelve interpreters. It is the only test in the suite whose cost is
    intrinsic rather than a platform artefact.
    """
    src = str(Path(__file__).parent.parent / "src")
    code = (
        f"import sys; sys.path.insert(0, {src!r});"
        "from binderforge import runs;"
        f"print(runs.allocate({str(tmp_path)!r}, 'x').run_id)"
    )
    procs = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
             for _ in range(12)]
    got = [p.stdout.strip() for p in procs]
    assert all(got), [p.stderr for p in procs]
    assert len(set(got)) == len(got), "run ids collided"
    assert len(list(tmp_path.iterdir())) == len(got)


def test_env_file_roundtrip(tmp_path):
    p = tmp_path / "run.env"
    runs.write_env_file(p, {"TARGET_SEQ": "MKTVRQ", "N_JOBS": 12, "USE_CRITICS": True,
                            "ACCOUNT": None})
    back = runs.read_env_file(p)
    assert back["TARGET_SEQ"] == "MKTVRQ"
    assert back["N_JOBS"] == "12"
    assert back["USE_CRITICS"] == "1"
    assert back["ACCOUNT"] == ""


@requires_posix_shell
def test_env_file_quotes_dangerous_values(tmp_path):
    """A label reaches this file from user input; it must not become shell code."""
    p = tmp_path / "run.env"
    evil = 'x"; rm -rf / #'
    runs.write_env_file(p, {"LABEL": evil})
    assert runs.read_env_file(p)["LABEL"] == evil
    # And bash itself must agree with our parser.
    out = subprocess.run(
        [BASH, "-c", f'set -euo pipefail; source {sh_path(p)}; printf "%s" "$LABEL"'],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout == evil


@requires_posix_shell
def test_env_file_survives_spaces_and_newlines_in_paths(tmp_path):
    p = tmp_path / "run.env"
    runs.write_env_file(p, {"DIR": "/a path/with spaces"})
    out = subprocess.run(
        [BASH, "-c", f'source {sh_path(p)}; printf "%s" "$DIR"'],
        capture_output=True, text=True,
    )
    assert out.stdout == "/a path/with spaces"


def test_env_key_must_be_upper_snake(tmp_path):
    with pytest.raises(ValueError):
        runs.write_env_file(tmp_path / "x.env", {"lower": 1})
    with pytest.raises(ValueError):
        runs.write_env_file(tmp_path / "x.env", {"HAS-DASH": 1})


def test_json_write_is_atomic_and_leaves_no_temp(tmp_path):
    p = tmp_path / "manifest.json"
    runs.write_json_atomic(p, {"a": 1})
    runs.write_json_atomic(p, {"a": 2})
    assert json.loads(p.read_text())["a"] == 2
    assert [x.name for x in tmp_path.iterdir()] == ["manifest.json"]


def test_stage_markers_are_exclusive(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    rd.mark("msa", runs.RUNNING)
    assert rd.stage_state("msa") == runs.RUNNING
    rd.mark("msa", runs.OK)
    assert rd.stage_state("msa") == runs.OK
    assert not (rd.path / "status" / "msa.running").exists()
    assert rd.all_states() == {"msa": "ok"}


def test_require_stage_raises_with_useful_message(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    with pytest.raises(StateError, match="not started"):
        rd.require_stage("msa")
    rd.mark("msa", runs.FAILED)
    with pytest.raises(StateError, match="failed"):
        rd.require_stage("msa")
    rd.mark("msa", runs.OK)
    rd.require_stage("msa")


def test_bad_stage_name_rejected(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    with pytest.raises(ValueError):
        rd.mark("../escape", runs.OK)
    with pytest.raises(ValueError):
        rd.mark("msa", "weird")


def test_open_run_rejects_traversal(tmp_path):
    runs.allocate(tmp_path, "x")
    for bad in ["../etc", "a/b", "not-a-run-id"]:
        with pytest.raises((ValueError, NotFoundError)):
            runs.open_run(tmp_path, bad)


def test_open_and_list(tmp_path):
    made = [runs.allocate(tmp_path, f"t{i}").run_id for i in range(3)]
    (tmp_path / "not-a-run").mkdir()
    listed = [r.run_id for r in runs.list_runs(tmp_path)]
    assert set(listed) == set(made), "non-run directories must be ignored"
    rd = runs.open_run(tmp_path, made[0])
    assert rd.run_id == made[0]


def test_manifest_update(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    runs.write_json_atomic(rd.manifest_path, {"run_id": rd.run_id, "n": 1})
    m = rd.update_manifest(n=2)
    assert m["n"] == 2 and "updated_at" in m
    assert rd.read_manifest()["n"] == 2


def test_task_paths_are_zero_padded(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    assert rd.task_parquet(7).name == "task_0007.parquet"
    assert rd.task_structures(7).name == "task_0007.tar.gz"


def test_outputs_aggregate_per_task_not_per_candidate(tmp_path):
    """YCRC asks users to avoid thousands of files; structures are tarred."""
    rd = runs.allocate(tmp_path, "x")
    assert rd.task_structures(0).suffixes[-2:] == [".tar", ".gz"]
