"""A run records what produced it, and the record is comparable across runs.

The plan's acceptance for this: a dry run writes a manifest carrying the git
commit and lockfile hashes, without a cluster; and two runs submitted the same
way produce identical manifests except the fields that name the run itself.
That second property is the useful one -- a provenance block that varied
between identical submissions could not be used to compare runs at all.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from binderforge import manifest, provenance

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[1]
JOBS = REPO / "jobs"


# ------------------------------------------------------------- provenance --

def test_two_collections_are_identical():
    assert provenance.collect(REPO) == provenance.collect(REPO)


def test_in_a_checkout_the_commit_comes_from_git():
    git = provenance.git_state(REPO)
    if git["source"] != "git":
        pytest.skip("not a git checkout")
    assert re.fullmatch(r"[0-9a-f]{40}", git["commit"])
    assert isinstance(git["dirty"], bool)


def test_in_an_image_the_commit_is_the_one_it_was_built_from(tmp_path, monkeypatch):
    """No .git inside an image: the build records the commit instead."""
    monkeypatch.setenv("BINDERFORGE_GIT_COMMIT", "a" * 40)
    git = provenance.git_state(tmp_path)
    assert git == {"commit": "a" * 40, "dirty": False, "source": "image"}


def test_with_neither_the_commit_is_unknown_and_says_why(tmp_path, monkeypatch):
    monkeypatch.delenv("BINDERFORGE_GIT_COMMIT", raising=False)
    git = provenance.git_state(tmp_path)
    assert git["commit"] == "unknown" and git["dirty"] is None
    assert "neither" in git["source"]


def test_the_lockfile_is_named_by_its_digest():
    locks = provenance.lock_digests(REPO)
    expected = "sha256:" + hashlib.sha256((REPO / "uv.lock").read_bytes()).hexdigest()
    assert locks == {"uv.lock": expected}


def test_packages_are_those_actually_imported():
    import pandas

    assert provenance.package_versions()["pandas"] == pandas.__version__


# --------------------------------------------------------------- manifest --

def _valid() -> dict:
    return {
        "schema_version": manifest.SCHEMA_VERSION, "run_id": "r", "created_at": "t",
        "target": {}, "scaffold": None, "n_designs": 0, "screen_top": 4,
        "stages": ["msa"], "skipped": {}, "design_backend": "slurm",
        "scheduler": "local", "settings": {}, "notes": None,
        "provenance": provenance.collect(REPO),
    }


def test_a_complete_manifest_validates():
    assert manifest.validate(_valid()) == _valid()


def test_an_unknown_key_is_refused():
    """A misspelt key would otherwise be written, and silently never read."""
    with pytest.raises(ValidationError):
        manifest.validate({**_valid(), "screen_tpo": 4})


def test_a_missing_provenance_block_is_refused():
    data = _valid()
    del data["provenance"]
    with pytest.raises(ValidationError):
        manifest.validate(data)


def test_a_manifest_from_before_versioning_is_left_alone():
    """Old runs exist; updating one must not fail because it predates this."""
    old = {"run_id": "r", "anything": "goes"}
    assert manifest.validate(old) is old


def test_the_checked_in_schema_is_current():
    checked_in = json.loads((REPO / "config" / "schemas" / "manifest.schema.json")
                            .read_text(encoding="utf-8"))
    assert checked_in == json.loads(json.dumps(manifest.json_schema())), (
        "run `make schema` and commit config/schemas/manifest.schema.json")


# ------------------------------------------------------------- acceptance --

class _Recorder:
    name = "recording"

    def submit(self, spec):
        raise AssertionError("a dry run must not submit")

    def states(self, ids):
        return {}

    def task_states(self, job_id):
        return {}

    def cancel(self, job_id):
        pass

    def preflight(self):
        return []


def _dry_run(tmp_path: Path) -> dict:
    from binderforge import pipeline
    from binderforge.settings import Settings
    from binderforge.targets.resolver import Target

    cands = tmp_path / "cands"
    cands.mkdir(exist_ok=True)
    (cands / "c.fasta").write_text(">a\nMKTAYIAKQR\n", encoding="utf-8")
    req = pipeline.RunRequest(
        target=Target(id="fasta:t", label="t", sequence="MAAAKKKLLLEEE" * 8, source="test"),
        candidates_dir=cands, dry_run=True)
    result = pipeline.submit(req, Settings.load("generic-slurm"), _Recorder(), jobs_dir=JOBS)
    return json.loads((result.run_dir / "manifest.json").read_text())


def test_a_dry_run_records_the_commit_the_lockfile_and_the_weights(tmp_path, monkeypatch):
    """The plan's acceptance: git commit, lockfile hash and weight digest, from
    a dry run, with no cluster."""
    models = tmp_path / "models"
    models.mkdir()
    (models / "af3.bin").write_bytes(b"stand-in parameters")
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("BINDERFORGE_PATHS_AF3_MODEL_DIR", str(models))
    m = _dry_run(tmp_path)
    assert m["schema_version"] == manifest.SCHEMA_VERSION
    assert m["provenance"]["locks"]["uv.lock"].startswith("sha256:")
    assert m["provenance"]["git"]["commit"] != ""
    af3 = m["provenance"]["weights"]["af3"]
    assert af3["digest"] == "sha256:" + hashlib.sha256(b"stand-in parameters").hexdigest()


def test_an_older_schema_version_is_left_alone():
    """A version-1 manifest has no weights; updating one must not fail."""
    v1 = {**_valid(), "schema_version": 1}
    del v1["provenance"]["weights"]
    assert manifest.validate(v1) is v1


def test_two_identical_submissions_differ_only_where_they_must(tmp_path, monkeypatch):
    """created_at and run_id name the run itself; nothing else may differ.

    A subset, not equality: two submissions inside the same second share a
    created_at, and that is not a difference this test is about.
    """
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "root"))
    a, b = _dry_run(tmp_path), _dry_run(tmp_path)
    differ = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    assert "run_id" in differ, "two runs must not share an id"
    assert differ <= {"created_at", "run_id"}, differ
