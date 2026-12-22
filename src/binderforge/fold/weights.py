"""Locate, sanity-check and identify the AF3 parameters.

The parameters are used under DeepMind's terms of use, which forbid publishing
or sharing them, so they are never in this repo, never in an image, and never
fetched automatically -- downloading them accepts those terms, and that is the
user's decision. How to get them:
https://github.com/google-deepmind/alphafold3#obtaining-model-parameters
(Earlier versions of this module said access was granted to a named requester
by a human; DeepMind now publishes a download link under the terms instead.)

There is no published checksum, and there are two official variants (the
standard parameters and a SynthID-watermarked set), so "the right digest" is
not something this repository can know in advance. What it can do is record
the digest of the file a run actually used (``describe``), and recognise the
digests a site has listed in ``config/weights.sha256``.

Checking them costs one ``stat()`` on a login node. Not checking costs a queue
wait plus N GPU allocations that each fail in three seconds. The check is
graded -- an MSA-only run proceeds without weights it will never load --
because a check that blocks work it needn't block is one people learn to
bypass.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The real file is ~1GB. Anything far smaller is a truncated download or a
#: git-lfs pointer, which otherwise fails much later and much less clearly.
MIN_PLAUSIBLE_BYTES = 100 * 1024 * 1024
CANDIDATE_NAMES = ("af3.bin", "af3.bin.zst")


@dataclass(frozen=True)
class WeightStatus:
    path: Path | None
    present: bool
    problems: list[str]
    compressed: bool = False


def secure(model_dir: Path) -> list[str]:
    """Tighten permissions on the AF3 parameters. Returns what changed.

    The terms forbid sharing the parameters, and a group- or world-readable
    file on a shared filesystem shares them. Doing this on request rather than
    automatically:
    silently changing modes on a user's files is not a thing a diagnostic
    should do.
    """
    d = Path(model_dir)
    changed: list[str] = []
    st = locate(d)
    if st.path is not None:
        mode = st.path.stat().st_mode & 0o777
        if mode != 0o400:
            st.path.chmod(0o400)
            changed.append(f"chmod 400 {st.path}  (was {oct(mode)})")
    if d.is_dir():
        dmode = d.stat().st_mode & 0o777
        if dmode != 0o700:
            d.chmod(0o700)
            changed.append(f"chmod 700 {d}  (was {oct(dmode)})")
    return changed


def locate(model_dir: Path) -> WeightStatus:
    d = Path(model_dir)
    problems: list[str] = []
    if not d.is_dir():
        return WeightStatus(None, False, [
            f"AF3 model directory {d} does not exist. Get the parameters as "
            "https://github.com/google-deepmind/alphafold3#obtaining-model-parameters "
            "describes (their terms of use apply), put af3.bin there, and set "
            "BINDERFORGE_PATHS_AF3_MODEL_DIR."
        ])

    found = None
    for name in CANDIDATE_NAMES:
        p = d / name
        if p.exists():
            found = p
            break
    if found is None:
        return WeightStatus(None, False, [
            f"no af3.bin in {d}. Expected one of {', '.join(CANDIDATE_NAMES)}."
        ])

    compressed = found.suffix == ".zst"
    if compressed:
        problems.append(
            f"{found} is still compressed. Decompress it first: zstd -d {found}"
        )

    size = found.stat().st_size
    if size < MIN_PLAUSIBLE_BYTES and not compressed:
        problems.append(
            f"{found} is only {size / 1e6:.1f} MB, which is too small to be the real "
            "parameters -- likely a truncated download or a git-lfs pointer."
        )

    mode = found.stat().st_mode
    if mode & (stat.S_IRGRP | stat.S_IROTH):
        problems.append(
            f"{found} is readable by others (mode {oct(mode & 0o777)}). The AF3 "
            "terms forbid sharing the parameters, and a group-readable file on a "
            f"shared filesystem shares them: chmod 400 {found} && chmod 700 {d}"
        )
    if not os.access(found, os.R_OK):
        problems.append(f"{found} exists but is not readable by you.")

    return WeightStatus(found, True, problems, compressed)


# ----------------------------------------------------------------- digests --

def known_digests(path: Path | None = None) -> dict[str, str]:
    """``config/weights.sha256``: digest -> label, in sha256sum's format.

    Lines are ``<64 hex digits>  <label>``; ``#`` starts a comment. Ships
    empty: there is no published digest to put in it (see the module
    docstring). A site that has verified its copy adds a line.
    """
    if path is None:
        from binderforge.settings import CONFIG_DIR
        path = CONFIG_DIR / "weights.sha256"
    out: dict[str, str] = {}
    if not Path(path).is_file():
        return out
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        digest, _, label = line.partition(" ")
        out[digest.lower()] = label.strip().lstrip("*") or "(unlabelled)"
    return out


def file_digest(path: Path, cache: Path | None = None) -> str:
    """sha256 of the file, cached by (real path, size, mtime).

    The parameters are about a gigabyte, so hashing them on every submission
    would cost seconds on a login node for an answer that has not changed. A
    changed size or mtime -- a new copy, a redownload -- invalidates the entry.
    """
    p = Path(path).resolve()
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    entries: dict[str, str] = {}
    if cache is not None and cache.is_file():
        try:
            entries = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            entries = {}
        if key in entries:
            return entries[key]
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    digest = f"sha256:{h.hexdigest()}"
    if cache is not None:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            entries[key] = digest
            tmp = cache.with_name(cache.name + f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps(entries, indent=1), encoding="utf-8")
            os.replace(tmp, cache)
        except OSError:
            pass   # a cache that cannot be written is only slower
    return digest


def describe(model_dir: Path, cache: Path | None = None,
             known: dict[str, str] | None = None) -> dict[str, Any] | None:
    """What the run's manifest records about the parameters, or None if absent.

    ``known_as`` is the label from config/weights.sha256, or None when the
    digest is not listed -- which, with an empty list, is every digest.
    """
    st = locate(model_dir)
    if st.path is None:
        return None
    digest = file_digest(st.path, cache)
    known = known_digests() if known is None else known
    return {
        "file": st.path.name,
        "bytes": st.path.stat().st_size,
        "digest": digest,
        "known_as": known.get(digest.removeprefix("sha256:")),
    }

