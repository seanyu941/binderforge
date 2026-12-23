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

    sha256 over the directory's TOP LEVEL: each file as (name, size), each
    subdirectory as (name, how many entries it holds), truncated to 16 hex
    characters.

**Sizes, not mtimes.** An rsync or a restore from tape rewrites every mtime
while the content is identical; keying on them would throw away a cache that
is still perfectly valid. Sizes change when the content does, which is what
the key is for. **Not content hashes**: these files total ~650 GB, and reading
them to decide whether to reuse an alignment would cost more than building one.

**The top level only, which is a correction.** The first version walked every
file, with a 10,000-file cap to stop it being pointed at a whole filesystem.
A real AF3 database directory, measured, is eight large FASTA files and one
``mmcif_files/`` holding ~196,000 entries -- so the cap rejected the real
thing and the key fell back to a constant, which is the behaviour this exists
to remove. The top level is what a restaging changes: a new release renames
and resizes the FASTA files, and a newer PDB snapshot changes the mmCIF count.
Counting that one directory took about 4 seconds; stat-ing 196,000 files on
every submission would have cost far more for no more information. The
numbers and the site they came from are in docs/sites/.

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

#: A guard against being pointed at a whole filesystem rather than at the
#: databases. This counts TOP-LEVEL entries, of which AF3's directory has
#: nine; a directory with thousands is not it.
MAX_ENTRIES = 1_000

#: How far to count inside a subdirectory before giving up and recording the
#: cap instead. mmcif_files holds ~196k and counts in about 4 seconds; this
#: stops a pathological directory from stalling a submission.
MAX_CHILDREN = 2_000_000

SIDECAR = "db-fingerprint.json"


@dataclass(frozen=True)
class Fingerprint:
    value: str
    n_files: int
    n_dirs: int
    total_bytes: int
    seconds: float
    db_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "n_files": self.n_files,
                "n_dirs": self.n_dirs, "total_bytes": self.total_bytes,
                "seconds": round(self.seconds, 3), "db_dir": self.db_dir}


def _count_children(d: Path, limit: int = MAX_CHILDREN) -> int:
    """How many entries a directory holds, without stat-ing any of them."""
    n = 0
    try:
        with os.scandir(d) as it:
            for _ in it:
                n += 1
                if n >= limit:
                    break
    except OSError:
        return -1       # unreadable: recorded as such, not guessed at
    return n


def fingerprint(db_dir: Path, *, max_entries: int = MAX_ENTRIES) -> Fingerprint:
    """Fingerprint the database directory's top level.

    Raises FileNotFoundError if it is absent, ValueError if it holds so many
    top-level entries that it cannot be a database directory.
    """
    d = Path(db_dir)
    if not d.is_dir():
        raise FileNotFoundError(f"no AF3 database directory at {d}")
    started = time.monotonic()
    parts: list[tuple[str, str]] = []
    n_files = n_dirs = 0
    total = 0
    try:
        listing = sorted(os.scandir(d), key=lambda e: e.name)
    except OSError as exc:
        raise FileNotFoundError(f"cannot read {d}: {exc}") from exc
    if len(listing) > max_entries:
        raise ValueError(
            f"{d} holds {len(listing)} top-level entries. That is not an AF3 "
            "database directory; check BINDERFORGE_PATHS_AF3_DB_DIR, or set "
            "BINDERFORGE_FOLD_DB_VERSION to a fixed label to skip this.")
    for entry in listing:
        try:
            if entry.is_dir(follow_symlinks=False):
                n_dirs += 1
                parts.append((entry.name + "/", str(_count_children(Path(entry.path)))))
            else:
                size = entry.stat(follow_symlinks=False).st_size
                n_files += 1
                total += size
                parts.append((entry.name, str(size)))
        except OSError:
            continue   # vanished mid-listing, or unreadable: not ours to fail on
    h = hashlib.sha256()
    for name, value in sorted(parts):
        h.update(name.encode())
        h.update(b"\x00")
        h.update(value.encode())
        h.update(b"\x00")
    return Fingerprint(
        value=h.hexdigest()[:16], n_files=n_files, n_dirs=n_dirs,
        total_bytes=total, seconds=time.monotonic() - started, db_dir=str(d),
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
