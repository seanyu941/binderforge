"""Content-addressed MSA cache.

An alignment depends only on the sequences and the database version -- not on
the user, the run, or the PDB id that led you there. So key by
``sha256(sorted(sequences) + db_version)`` and a repeat lookup becomes a
two-second copy instead of a multi-hour CPU job.

Writes are atomic in the way that matters: the payload is assembled under a
temporary name and the ``DONE`` marker is written last, so a concurrent reader
sees either nothing or a complete entry, never a half-copied one.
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


def restore(cache_dir: Path, key: str, dest: Path) -> Path:
    e = entry(cache_dir, key)
    if not e.complete:
        raise FileNotFoundError(f"no complete cache entry for {key} under {cache_dir}")
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for item in e.path.iterdir():
        if item.name == DONE:
            continue
        target = dest / item.name
        if target.exists():
            continue
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    return dest
