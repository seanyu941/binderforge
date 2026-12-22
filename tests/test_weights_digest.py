"""A run records the digest of the AF3 parameters it used.

There is no published checksum and there are two official variants, so the
repository cannot know the "right" digest; config/weights.sha256 ships empty
and a site lists what it has verified. These tests use a small stand-in file:
what matters is the bookkeeping, not the gigabyte.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from binderforge.fold import weights

pytestmark = pytest.mark.unit


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "models"
    d.mkdir()
    (d / "af3.bin").write_bytes(b"not really parameters" * 1000)
    return d


def _sha(p: Path) -> str:
    return "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest()


def test_describe_records_the_file_its_size_and_its_digest(model_dir):
    got = weights.describe(model_dir, known={})
    assert got == {"file": "af3.bin", "bytes": 21000,
                   "digest": _sha(model_dir / "af3.bin"), "known_as": None}


def test_absent_parameters_are_recorded_as_absent(tmp_path):
    assert weights.describe(tmp_path / "nowhere", known={}) is None


def test_a_listed_digest_is_recognised_by_its_label(model_dir):
    hexd = _sha(model_dir / "af3.bin").removeprefix("sha256:")
    got = weights.describe(model_dir, known={hexd: "standard, 2026-12-22"})
    assert got["known_as"] == "standard, 2026-12-22"


def test_the_allowlist_reads_sha256sum_format_and_ignores_comments(tmp_path):
    f = tmp_path / "w.sha256"
    f.write_text("# a comment\n\n" + "AB" * 32 + "  af3.bin, standard\n"
                 + "cd" * 32 + " *af3_synthid.bin  # binary-mode marker\n", encoding="utf-8")
    assert weights.known_digests(f) == {"ab" * 32: "af3.bin, standard",
                                        "cd" * 32: "af3_synthid.bin"}


def test_the_shipped_allowlist_is_empty_on_purpose():
    """No published digest exists; one written from memory would look pinned."""
    assert weights.known_digests() == {}


def test_the_digest_is_cached_and_a_new_copy_invalidates_it(model_dir, tmp_path, monkeypatch):
    cache = tmp_path / "cache" / "weights-digests.json"
    f = model_dir / "af3.bin"
    first = weights.file_digest(f, cache)
    assert json.loads(cache.read_text())  # written

    calls = []
    real = hashlib.sha256
    monkeypatch.setattr(weights.hashlib, "sha256", lambda *a: calls.append(1) or real(*a))
    assert weights.file_digest(f, cache) == first
    assert calls == [], "an unchanged file is not hashed again"

    f.write_bytes(b"a different copy")
    assert weights.file_digest(f, cache) == _sha(f) != first
    assert calls, "a changed file is"


def test_doctor_warns_about_unlisted_parameters_but_does_not_block(model_dir, tmp_path,
                                                                   monkeypatch):
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setattr(weights, "known_digests", lambda path=None: {"0" * 64: "other"})
    s = Settings.load().with_overrides(paths={"af3_model_dir": str(model_dir),
                                              "root": str(tmp_path / "root")})
    (p,) = preflight.check_af3_digest(s)
    assert not p.fatal and "not among those listed" in p.what


def test_doctor_says_nothing_when_no_digests_are_listed(model_dir, tmp_path):
    from binderforge import preflight
    from binderforge.settings import Settings

    s = Settings.load().with_overrides(paths={"af3_model_dir": str(model_dir),
                                              "root": str(tmp_path / "root")})
    assert preflight.check_af3_digest(s) == []
