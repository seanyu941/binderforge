"""Identifier minting and validation.

Three kinds of identifier, each created exactly once and then carried:

  run id        1mkc_20260822_141203_a3f21b9c
  candidate id  d_a3f21b9c_s07_003
  content key   sha256 over sorted sequences + a version string

Rules that matter:

* Identifiers are filesystem- and shell-safe: ``[A-Za-z0-9._-]`` only. They
  become directory names, Slurm job names, and FASTA headers, and a target
  label arrives from user input.
* The run id is also the AF3 job name. AF3 derives its output directory from
  the input JSON ``name`` field, so making that the run id means later stages
  can be *told* where to look instead of globbing.
* Candidate ids embed seed and index zero-padded, so lexical sort equals
  numeric sort and a hit traces back to its design task with no lookup.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from datetime import datetime, timezone

SAFE_RE = re.compile(r"^[A-Za-z0-9._-]+$")
RUN_ID_RE = re.compile(
    r"^(?P<slug>[A-Za-z0-9-]+)_(?P<stamp>\d{8}_\d{6})_(?P<rand>[0-9a-f]{8})$"
)
CANDIDATE_ID_RE = re.compile(r"^d_(?P<rand>[0-9a-f]{8})_s(?P<seed>\d+)_(?P<idx>\d+)$")

# squeue truncates long job names; keep slugs short so "bforge-<slug>" reads.
MAX_SLUG = 24


def slugify(text: str) -> str:
    """Make an arbitrary label safe for filenames and Slurm job names."""
    s = re.sub(r"[^A-Za-z0-9-]+", "-", str(text).strip().lower()).strip("-")
    s = re.sub(r"-{2,}", "-", s)
    return (s or "run")[:MAX_SLUG].rstrip("-") or "run"


def new_run_id(label: str, *, now: datetime | None = None, rand: str | None = None) -> str:
    """Mint a run id.

    Randomness plus an atomic ``mkdir(exist_ok=False)`` is what prevents
    collisions; the timestamp is for humans reading ``ls``, not for uniqueness.
    """
    now = now or datetime.now(timezone.utc)
    rand = rand or secrets.token_hex(4)
    if not re.fullmatch(r"[0-9a-f]{8}", rand):
        raise ValueError(f"rand must be 8 lowercase hex chars, got {rand!r}")
    return f"{slugify(label)}_{now.strftime('%Y%m%d_%H%M%S')}_{rand}"


def parse_run_id(run_id: str) -> dict[str, str]:
    m = RUN_ID_RE.match(run_id or "")
    if not m:
        raise ValueError(
            f"{run_id!r} is not a run id. Expected <label>_<YYYYmmdd_HHMMSS>_<8 hex>."
        )
    return m.groupdict()


def run_suffix(run_id: str) -> str:
    """The 8 random hex characters, short enough to embed in candidate ids."""
    return parse_run_id(run_id)["rand"]


def new_candidate_id(run_id: str, seed: int, index: int) -> str:
    """Stable identity for one designed sequence.

    Minted at generation and carried into the FASTA header, the design ledger
    and the screen ledger. Scoring joins on this string and never on the
    sequence itself -- two design tasks can legitimately converge on the same
    sequence, and matching on sequence would silently merge them.
    """
    if seed < 0 or index < 0:
        raise ValueError("seed and index must be non-negative")
    return f"d_{run_suffix(run_id)}_s{seed:02d}_{index:03d}"


def parse_candidate_id(candidate_id: str) -> dict[str, int | str]:
    m = CANDIDATE_ID_RE.match(candidate_id or "")
    if not m:
        raise ValueError(f"{candidate_id!r} is not a candidate id.")
    d = m.groupdict()
    return {"rand": d["rand"], "seed": int(d["seed"]), "index": int(d["idx"])}


def is_safe(name: str) -> bool:
    return bool(name) and bool(SAFE_RE.match(name)) and ".." not in name


def require_safe(name: str, *, what: str = "identifier") -> str:
    if not is_safe(name):
        raise ValueError(
            f"unsafe {what}: {name!r}. Only letters, digits, dot, underscore and "
            "hyphen are allowed -- these become file paths and Slurm job names."
        )
    return name


def content_key(parts: list[str], version: str) -> str:
    """Content-addressed key, independent of the order of ``parts``.

    Used for the MSA cache: an alignment depends only on the sequences and the
    database version, never on who asked or which run wanted it.
    """
    h = hashlib.sha256()
    for p in sorted(x.strip().upper() for x in parts):
        h.update(p.encode())
        h.update(b"\x00")
    h.update(version.encode())
    return h.hexdigest()
