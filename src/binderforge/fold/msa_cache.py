"""Content-addressed MSA cache.

An alignment depends only on the sequences and the database version -- not on
the user, the run, or the PDB id that led you there. So key by
``sha256(sorted(sequences) + db_version)`` and a repeat lookup becomes a
two-second copy instead of a multi-hour CPU job.

Writes are atomic in the way that matters: the payload is assembled under a
temporary name and the ``DONE`` marker is written last, so a concurrent reader
sees either nothing or a complete entry, never a half-copied one.

A hit is served by **symlink**, not a copy. An alignment for a large target is
gigabytes, and copying it writes those gigabytes onto a shared filesystem to
produce a second copy of data that is already there and can never change --
an entry is immutable once ``DONE`` is written, which is what makes the link
safe. Not a hard link: the cache and the run root are routinely on different
filesystems, and a hard link cannot cross one.

**Files are linked; directories are recreated.** Linking a directory would be
one call instead of several, and it is wrong: ``Path.rglob`` and ``os.walk``
do not descend into a symlinked directory, so ``msa/<run_id>/`` as a link
hides the alignment from every path walk over the run directory -- including
``load_target_msa``'s own fallback, which is exactly the code that runs when
something about AF3's naming has gone unexpected. A directory entry costs
nothing; the gigabytes are in the files, and those are still linked.

The cost is that a restored run directory now *refers* to the cache instead of
containing it, so deleting a cache entry breaks any run still reading it. That
is the trade the plan chose; set ``BINDERFORGE_FOLD_MSA_CACHE_LINK=0`` for a
run that has to be self-contained -- archiving one, say -- and the copy comes
back. Platforms that refuse symlinks (Windows without the privilege) fall back
to copying on their own.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from binderforge import ids

DONE = "DONE"


@dataclass(frozen=True)
class CacheEntry:
    key: str
    path: Path

    @property
    def complete(self) -> bool:
        return (self.path / DONE).exists()


def key_for(sequences: list[str], db_version: str) -> str:
    return ids.content_key(sequences, db_version)


def entry(cache_dir: Path, key: str) -> CacheEntry:
    return CacheEntry(key=key, path=Path(cache_dir) / key)


def store(cache_dir: Path, key: str, source: Path) -> CacheEntry:
    """Copy ``source`` into the cache under ``key``. Idempotent."""
    e = entry(cache_dir, key)
    if e.complete:
        return e
    e.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = e.path.with_name(f".{key}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(source, tmp)
    if e.path.exists():
        # Another job won the race; theirs is as good as ours.
        shutil.rmtree(tmp)
        return e
    tmp.rename(e.path)
    (e.path / DONE).write_text("ok\n")
    return e


def restore(cache_dir: Path, key: str, dest: Path, *, link: bool = True) -> Path:
    """Materialise a cache entry at ``dest``.

    ``link`` symlinks each item rather than copying it. Pass False for a run
    directory that has to stand on its own after the cache is gone.
    """
    e = entry(cache_dir, key)
    if not e.complete:
        raise FileNotFoundError(f"no complete cache entry for {key} under {cache_dir}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for item in e.path.iterdir():
        if item.name == DONE:
            continue
        _restore_item(item, dest / item.name, link=link)
    return dest


def _restore_item(item: Path, target: Path, *, link: bool) -> None:
    """One entry item into place: a directory is walked, a file is linked."""
    if item.is_dir() and not item.is_symlink():
        if link:
            target.mkdir(parents=True, exist_ok=True)
            for child in item.iterdir():
                _restore_item(child, target / child.name, link=link)
        elif not target.exists():
            shutil.copytree(item, target)
        return
    # exists() follows symlinks, so a dangling one would look absent and then
    # collide on create. Both have to be asked about.
    if target.exists() or target.is_symlink():
        return
    if link and _symlink(item, target):
        return
    shutil.copy2(item, target)


def _symlink(item: Path, target: Path) -> bool:
    """Link ``target`` to ``item``; False if this platform will not.

    Absolute, because the run directory and the cache are not at a fixed
    relative distance -- the cache root is a setting and may be anywhere.
    """
    try:
        target.symlink_to(item.resolve())
    except (OSError, NotImplementedError, AttributeError):
        # Windows without the symlink privilege, a filesystem that has none,
        # or a race with another task restoring the same entry.
        return False
    return True
