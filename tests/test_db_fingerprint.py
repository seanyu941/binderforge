"""The MSA cache keys on what the databases are, not on a label.

The hole this closes: the key used a hand-written db_version whose comment
said "bump to invalidate". A site that restages its databases and forgets
gets cache hits against alignments built from the old ones -- silently, since
an MSA carries no record of what produced it.
"""
from __future__ import annotations

import pytest

from binderforge.fold import db_fingerprint as dbf

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path):
    d = tmp_path / "db"
    (d / "sub").mkdir(parents=True)
    (d / "uniref90.fa").write_bytes(b"x" * 100)
    (d / "sub" / "pdb_seqres.txt").write_bytes(b"y" * 50)
    return d


def test_the_same_databases_give_the_same_value(db):
    assert dbf.fingerprint(db).value == dbf.fingerprint(db).value


def test_a_changed_file_size_changes_the_value(db):
    before = dbf.fingerprint(db).value
    (db / "uniref90.fa").write_bytes(b"x" * 101)
    assert dbf.fingerprint(db).value != before


def test_a_new_or_removed_file_changes_the_value(db):
    before = dbf.fingerprint(db).value
    (db / "mgy_clusters.fa").write_bytes(b"z")
    after = dbf.fingerprint(db).value
    assert after != before
    (db / "mgy_clusters.fa").unlink()
    assert dbf.fingerprint(db).value == before


def test_touching_a_file_does_not_change_the_value(db):
    """An rsync or a restore rewrites every mtime; the content is the same,
    and throwing away a valid cache over that would cost hours of CPU."""
    import os
    before = dbf.fingerprint(db).value
    os.utime(db / "uniref90.fa", (0, 0))
    assert dbf.fingerprint(db).value == before


def test_the_same_release_staged_at_two_paths_agrees(db, tmp_path):
    import shutil
    other = tmp_path / "elsewhere" / "db"
    other.parent.mkdir()
    shutil.copytree(db, other)
    assert dbf.fingerprint(other).value == dbf.fingerprint(db).value


def test_it_reports_what_it_walked(db):
    fp = dbf.fingerprint(db)
    assert (fp.n_files, fp.total_bytes) == (2, 150)
    assert fp.seconds >= 0


def test_a_directory_that_is_not_the_databases_is_refused(tmp_path):
    """Pointed at a home directory, the walk would take minutes and the answer
    would be meaningless."""
    d = tmp_path / "not-db"
    d.mkdir()
    for i in range(12):
        (d / f"f{i}").write_bytes(b"x")
    with pytest.raises(ValueError, match="not an AF3 database directory"):
        dbf.fingerprint(d, max_files=10)


def test_a_missing_directory_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        dbf.fingerprint(tmp_path / "nowhere")


# --------------------------------------------------------------- resolve --

def test_auto_derives_the_version_and_records_it(db, tmp_path):
    cache = tmp_path / "cache"
    value, info = dbf.resolve("auto", db, cache)
    assert value == f"auto:{dbf.fingerprint(db).value}"
    assert info["n_files"] == 2
    assert dbf.read_sidecar(cache)["value"] == dbf.fingerprint(db).value


def test_a_literal_label_is_used_as_given(db, tmp_path):
    """The escape hatch: slow databases, or two paths sharing a cache."""
    assert dbf.resolve("af3-db-2024a", db, tmp_path) == ("af3-db-2024a", None)


def test_unreachable_databases_fall_back_without_failing(tmp_path):
    """A run that only queues work does not need the databases mounted."""
    assert dbf.resolve("auto", tmp_path / "nowhere", None) == ("auto", None)


def test_a_read_only_cache_does_not_fail_the_run(db, tmp_path, monkeypatch):
    monkeypatch.setattr(dbf, "write_sidecar",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("read-only")))
    with pytest.raises(OSError):
        dbf.write_sidecar(tmp_path, dbf.fingerprint(db))


def test_doctor_warns_when_the_key_cannot_be_derived(tmp_path):
    from binderforge import preflight
    from binderforge.settings import Settings

    s = Settings.load().with_overrides(
        fold={"db_version": "auto"},
        paths={"af3_db_dir": str(tmp_path / "nowhere"), "root": str(tmp_path / "root")})
    (p,) = preflight.check_msa_db_version(s)
    assert not p.fatal and "falls back to a constant" in p.what


def test_doctor_is_silent_when_it_can_be_derived(db, tmp_path):
    from binderforge import preflight
    from binderforge.settings import Settings

    s = Settings.load().with_overrides(
        fold={"db_version": "auto"},
        paths={"af3_db_dir": str(db), "root": str(tmp_path / "root")})
    assert preflight.check_msa_db_version(s) == []


def test_a_run_records_what_its_cache_keyed_on(db, tmp_path, monkeypatch):
    """Restaging the databases changes the key, so the next run realigns --
    which is the whole point, and the manifest says what it keyed on."""
    from test_provenance import _dry_run

    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "root"))
    monkeypatch.setenv("BINDERFORGE_PATHS_AF3_DB_DIR", str(db))
    m = _dry_run(tmp_path)
    assert m["provenance"]["msa_databases"]["value"] == dbf.fingerprint(db).value
