"""What the AF3 genetic databases are, as a value the MSA cache can key on.

The MSA cache is keyed on the sequences and a *database version*, which until
now was a hand-written label (``BINDERFORGE_FOLD_DB_VERSION``, default
``af3-db-2024a``) whose comment read "bump to invalidate the MSA cache". That
works exactly as long as someone remembers. When a site restages the databases
and the label stays put, every later run gets a **cache hit against alignments
built from the old databases** -- silently, because an MSA carries no record of
what produced it. The run then reports success, and nothing anywhere says the
alignment is not what the current databases would give.

So the version is derived from the databases themselves:

    sha256 over sorted (relative path, size) of the files in the database
    directory, truncated to 16 hex characters.

**Sizes, not mtimes.** An rsync or a restore from tape rewrites every mtime
while the content is identical; keying on them would throw away a cache that
is still perfectly valid. Sizes change when the content does, which is what
the key is for. **Not content hashes**: these files total ~650 GB, and reading
them to decide whether to reuse an alignment would cost more than building one.

This is a *change detector*, not a proof of identity. Two different databases
with identical file names and sizes would collide; two copies of the same
release, staged at different paths, agree -- which is the behaviour a shared
cache wants.

The result is recorded in a sidecar beside the cache
(``<cache>/db-fingerprint.json``), so what changed is visible and a run can
say what it keyed on.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: Keep the walk from running away if it is pointed at a whole filesystem.
#: AF3's databases are a few dozen large files; a directory with far more than
#: this is not them, and finding out costs one message rather than ten minutes.
MAX_FILES = 10_000

SIDECAR = "db-fingerprint.json"


@dataclass(frozen=True)
class Fingerprint:
    value: str
    n_files: int
    total_bytes: int
    seconds: float
    db_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "n_files": self.n_files,
                "total_bytes": self.total_bytes,
                "seconds": round(self.seconds, 3), "db_dir": self.db_dir}


def fingerprint(db_dir: Path, *, max_files: int = MAX_FILES) -> Fingerprint:
    """Fingerprint the database directory. Raises if it is absent or too big."""
    d = Path(db_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"no AF3 database directory at {d}")
    started = time.monotonic()
    entries: list[tuple[str, int]] = []
    for root, dirnames, filenames in os.walk(d):
        dirnames.sort()
        for name in sorted(filenames):
            p = Path(root) / name
            try:
                size = p.stat().st_size
            except OSError:
                continue   # vanished mid-walk, or unreadable: not ours to fail on
            entries.append((p.relative_to(d).as_posix(), size))
            if len(entries) > max_files:
                raise ValueError(
                    f"{d} holds more than {max_files} files. That is not an AF3 "
                    "database directory; check BINDERFORGE_PATHS_AF3_DB_DIR, or "
                    "set BINDERFORGE_FOLD_DB_VERSION to a fixed label to skip this.")
    h = hashlib.sha256()
    for rel, size in sorted(entries):
        h.update(rel.encode())
        h.update(b"\x00")
        h.update(str(size).encode())
        h.update(b"\x00")
    return Fingerprint(
        value=h.hexdigest()[:16], n_files=len(entries),
        total_bytes=sum(s for _, s in entries),
        seconds=time.monotonic() - started, db_dir=str(d),
    )


def read_sidecar(cache_dir: Path) -> dict[str, Any] | None:
    p = Path(cache_dir) / SIDECAR
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_sidecar(cache_dir: Path, fp: Fingerprint) -> None:
    """Record what the databases looked like, beside the cache they keyed.

    Best effort: a cache whose sidecar cannot be written still works, and a
    run must not fail because a shared cache directory is read-only.
    """
    from binderforge.runs import write_json_atomic

    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        write_json_atomic(Path(cache_dir) / SIDECAR,
                          {**fp.to_dict(), "recorded_at": _now()})
    except OSError:
        pass


def _now() -> str:
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat(timespec="seconds")


def resolve(db_version: str, db_dir: Path | None, cache_dir: Path | None = None
            ) -> tuple[str, dict[str, Any] | None]:
    """The value the MSA cache keys on, and what was learned about it.

    ``db_version`` is the setting: ``auto`` derives it from the databases,
    anything else is used literally -- a site with databases too slow to walk,
    or one that wants two staging paths to share a cache deliberately, keeps
    the old behaviour by naming its own label.

    Falls back to the literal string ``auto`` if the directory cannot be
    walked: on a login node without the databases mounted, a run that only
    *queues* work should not fail for want of a fingerprint it will not use.
    The stage itself walks them again where they are mounted.
    """
    if db_version != "auto":
        return db_version, None
    if db_dir is None:
        return "auto", None
    try:
        fp = fingerprint(Path(db_dir))
    except (FileNotFoundError, ValueError, OSError):
        return "auto", None
    if cache_dir is not None:
        write_sidecar(Path(cache_dir), fp)
    return f"auto:{fp.value}", fp.to_dict()
