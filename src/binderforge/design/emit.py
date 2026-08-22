"""The seam: turn triage winners into a directory of FASTA files.

This is the entire integration surface between the two halves of the
pipeline. The fold half already accepts "a plain folder of FASTA files --
whatever your design pipeline emits", so the design half writes exactly that
and stage 5 needs no knowledge of how the sequences were made.

Two properties are load-bearing:

* The candidate id is the FASTA record id, so identity survives the hand-off
  as data rather than as a filename convention.
* Output is chunked, not one file per candidate. YCRC asks users to avoid
  workflows that create thousands of files on the shared filesystem, and a
  500-candidate screen with one file each would do exactly that.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from binderforge import seqio
from binderforge.errors import UserError
from binderforge.ledger import Candidate, ScreenLedger

#: Records per FASTA file. 100 keeps file counts low while staying small
#: enough to open in an editor when something looks wrong.
CHUNK = 100


def candidates_from_selection(df: pd.DataFrame, *, source: str = "design") -> list[Candidate]:
    """Build ledger entries from a triage result."""
    if df.empty:
        return []
    out: list[Candidate] = []
    for row in df.itertuples():
        seq = seqio.clean(getattr(row, "binder_sequence", "") or "")
        if not seq:
            continue
        out.append(
            Candidate(
                candidate_id=str(row.candidate_id),
                sequence=seq,
                source=source,
                seed=_opt_int(getattr(row, "seed", None)),
                task_id=_opt_int(getattr(row, "task_id", None)),
                design_score=_opt_float(getattr(row, "selection_score", None)),
                is_antibody=bool(getattr(row, "is_antibody", False)),
            )
        )
    return out


def candidates_from_fasta_dir(directory: Path) -> list[Candidate]:
    """Bring-your-own path: a user-supplied folder becomes ledger entries.

    Record ids become candidate ids, so they must be unique and safe --
    ``seqio.read_fasta_dir`` already enforces uniqueness across files.
    """
    from binderforge import ids

    records = seqio.read_fasta_dir(directory)
    out = []
    for r in records:
        if not ids.is_safe(r.id):
            raise UserError(
                f"{directory}: record id {r.id!r} contains characters that cannot be "
                "used in file paths or job names. Rename it to use only letters, "
                "digits, dot, underscore and hyphen."
            )
        out.append(
            Candidate(
                candidate_id=r.id,
                sequence=seqio.validate_protein(r.sequence, label=r.id),
                source="byo",
            )
        )
    return out


def write_candidates(directory: Path, candidates: list[Candidate],
                     *, chunk: int = CHUNK) -> list[Path]:
    """Write candidates as chunked FASTA. Returns the files written."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for stale in directory.glob("candidates_*.fasta"):
        stale.unlink()
    if not candidates:
        return []

    written = []
    n_chunks = math.ceil(len(candidates) / chunk)
    width = max(3, len(str(n_chunks)))
    for i in range(n_chunks):
        part = candidates[i * chunk : (i + 1) * chunk]
        records = [
            seqio.Record(
                id=c.candidate_id,
                description=_describe(c),
                sequence=c.sequence,
            )
            for c in part
        ]
        path = directory / f"candidates_{i:0{width}d}.fasta"
        seqio.write_fasta(path, records)
        written.append(path)
    return written


def _describe(c: Candidate) -> str:
    bits = [f"len={len(c.sequence)}", f"source={c.source}"]
    if c.design_score is not None:
        bits.append(f"score={c.design_score:.4f}")
    if c.seed is not None:
        bits.append(f"seed={c.seed}")
    if c.is_antibody:
        bits.append("antibody")
    return " ".join(bits)


def build_ledger(run_id: str, target_id: str, candidates: list[Candidate]) -> ScreenLedger:
    return ScreenLedger(run_id=run_id, target_id=target_id, entries=list(candidates))


def _opt_int(v):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


def _opt_float(v):
    try:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return None
        return float(v)
    except (TypeError, ValueError):
        return None
