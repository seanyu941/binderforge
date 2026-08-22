"""Locate and sanity-check the AF3 parameters.

The weights are licensed to a named requester and are **not redistributable**,
so they are never in this repo and never fetched automatically. Request them
at https://github.com/google-deepmind/alphafold3 (a human approves it).

Checking them costs one ``stat()`` on a login node. Not checking costs a queue
wait plus N GPU allocations that each fail in three seconds. The check is
graded -- an MSA-only run proceeds without weights it will never load --
because a check that blocks work it needn't block is one people learn to
bypass.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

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


def locate(model_dir: Path) -> WeightStatus:
    d = Path(model_dir)
    problems: list[str] = []
    if not d.is_dir():
        return WeightStatus(None, False, [
            f"AF3 model directory {d} does not exist. Request the weights at "
            "https://github.com/google-deepmind/alphafold3, then put af3.bin there "
            "and set BINDERFORGE_PATHS_AF3_MODEL_DIR."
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
            f"licence is to you personally: chmod 400 {found} && chmod 700 {d}"
        )
    if not os.access(found, os.R_OK):
        problems.append(f"{found} exists but is not readable by you.")

    return WeightStatus(found, True, problems, compressed)
