"""A cache hit is served by symlink, and what that costs.

An alignment for a real target is gigabytes. Copying one out of the cache
writes those gigabytes a second time onto the same shared filesystem, to
produce a duplicate of data that can never change -- an entry is immutable
once its DONE marker is written. So a hit links.

The tests below pin the four things that makes true: the link points at the
cache, reading through it gets the payload, a path walk over the run directory
still finds the alignment, and a platform that refuses symlinks still gets a
working run directory.

That third one is why **files are linked and directories are recreated**.
`Path.rglob` does not descend into a symlinked directory, so linking
`msa/<run_id>/` hid the alignment from every walk over the run -- including
`load_target_msa`'s own fallback, which is the code that runs precisely when
something about AF3's naming has gone unexpected. A directory entry costs
nothing; the gigabytes are in the files.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from _platform import symlinks_available
from binderforge import records, runs, settings
from binderforge.fold import msa_cache, msa_cli

pytestmark = pytest.mark.unit

needs_symlinks = pytest.mark.skipif(
    not symlinks_available(),
    reason="this platform will not let the process create a symlink",
)

KEY = "k0"


def _cached(tmp_path: Path) -> Path:
    """A complete cache entry with a file and a subdirectory in it."""
    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "a3m.txt").write_text("alignment\n")
    (src / "sub" / "pair.txt").write_text("paired\n")
    return msa_cache.store(tmp_path / "cache", KEY, src).path


# ------------------------------------------------------------------- linking

@needs_symlinks
def test_a_hit_links_instead_of_copying(tmp_path):
    _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    assert (dest / "a3m.txt").is_symlink(), "the payload was copied, not linked"
    assert (dest / "sub" / "pair.txt").is_symlink(), "a nested file was copied"


def test_directories_are_recreated_not_linked(tmp_path):
    """So that a path walk over the run directory still finds what is in them.

    Not skipped where symlinks are unavailable: a directory is recreated
    whether or not the files inside it could be linked, so this holds on every
    platform and is the half of the fix that can be checked everywhere.
    """
    _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    assert (dest / "sub").is_dir()
    assert not (dest / "sub").is_symlink()


def test_an_rglob_over_the_run_directory_finds_the_payload(tmp_path):
    """The regression this shape exists for.

    `screening.load_target_msa` falls back to `rglob("*_data.json")`, and
    stage 1's output lives one directory down -- `msa/<run_id>/<run_id>_data.json`.
    With the directory linked, that glob returned nothing.
    """
    _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    assert [p.name for p in dest.rglob("pair.txt")] == ["pair.txt"]


@needs_symlinks
def test_the_link_points_into_the_cache(tmp_path):
    cached = _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    assert (dest / "a3m.txt").resolve() == (cached / "a3m.txt").resolve()


@needs_symlinks
def test_the_payload_reads_through_the_link(tmp_path):
    _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    # AF3 reads these paths; a link nothing can read through is no use.
    assert (dest / "a3m.txt").read_text() == "alignment\n"
    assert (dest / "sub" / "pair.txt").read_text() == "paired\n"


@needs_symlinks
def test_the_done_marker_is_not_restored(tmp_path):
    _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    # DONE belongs to the cache's own bookkeeping, not to the alignment.
    assert not (dest / msa_cache.DONE).exists()
    assert not (dest / msa_cache.DONE).is_symlink()


# -------------------------------------------------------------------- copying

def test_link_false_copies(tmp_path):
    _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa",
                             link=False)

    assert not (dest / "a3m.txt").is_symlink()
    assert (dest / "a3m.txt").read_text() == "alignment\n"
    assert (dest / "sub" / "pair.txt").read_text() == "paired\n"


def test_a_copy_survives_the_cache_being_pruned(tmp_path):
    """The reason --link=false exists: a run that has to stand on its own."""
    cached = _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa",
                             link=False)
    shutil.rmtree(cached)

    assert (dest / "a3m.txt").read_text() == "alignment\n"


def test_a_platform_that_refuses_symlinks_falls_back_to_copying(tmp_path, monkeypatch):
    def refuse(self, target, target_is_directory=False):
        raise OSError(1314, "A required privilege is not held by the client")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    assert not (dest / "a3m.txt").is_symlink()
    assert (dest / "a3m.txt").read_text() == "alignment\n"
    assert (dest / "sub" / "pair.txt").read_text() == "paired\n"


# ------------------------------------------------------------------ restoring

@needs_symlinks
def test_restoring_twice_is_idempotent(tmp_path):
    _cached(tmp_path)
    msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    assert (dest / "a3m.txt").read_text() == "alignment\n"


@needs_symlinks
def test_a_dangling_link_is_left_alone_not_collided_with(tmp_path):
    """exists() follows links, so a dangling one looks absent.

    Restoring over it must not raise FileExistsError from symlink_to. The run
    is already broken at that point -- the cache entry it pointed at is gone --
    but it has to fail where that is legible, not inside restore().
    """
    cached = _cached(tmp_path)
    dest = msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")
    (cached / "a3m.txt").unlink()
    assert (dest / "a3m.txt").is_symlink()
    assert not (dest / "a3m.txt").exists()

    msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")

    assert (dest / "a3m.txt").is_symlink()


def test_an_incomplete_entry_is_refused(tmp_path):
    (tmp_path / "cache" / KEY).mkdir(parents=True)
    (tmp_path / "cache" / KEY / "a3m.txt").write_text("half written\n")

    with pytest.raises(FileNotFoundError, match=KEY):
        msa_cache.restore(tmp_path / "cache", KEY, tmp_path / "run" / "msa")


# ----------------------------------------------------------------- the switch

def test_the_contract_carries_the_switch():
    """A job script must not fall back to a default nobody chose."""
    assert "MSA_CACHE_LINK" in records.RunEnv.__annotations__


def test_the_cli_passes_the_switch_through(tmp_path, monkeypatch):
    """The CLI, not the library, interprets the contract's value."""
    seen: dict[str, object] = {}

    def spy(cache_dir, key, dest, *, link=True):
        seen["link"] = link
        return Path(dest)

    monkeypatch.setattr(msa_cli.msa_cache, "restore", spy)
    rd = runs.RunDir(run_id="r", path=tmp_path)

    msa_cli.restore(rd, tmp_path / "cache", KEY, link=False)
    assert seen == {"link": False}

    msa_cli.restore(rd, tmp_path / "cache", KEY)
    assert seen == {"link": True}


def test_the_default_is_to_link():
    assert settings.FoldStage().msa_cache_link is True
