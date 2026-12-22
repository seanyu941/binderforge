"""Sequence parsing and validation. **The only FASTA parser in this project.**

Having two FASTA readers is how a pipeline ends up with two different opinions
about whether ``*`` is a valid residue, and the disagreement surfaces three
stages later as an unexplained empty result. Everything that reads or writes
FASTA imports from here.

Kept dependency-free (no BioPython) so it can be imported on a login node, in
the design environment, and inside a job script's Python without pulling a
scientific stack along.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from binderforge.errors import UserError

#: The 20 canonical amino acids. Anything else is rejected rather than silently
#: mapped -- AF3 and ESMFold2 disagree about non-standard residues, and a
#: silent substitution would change what you designed against.
CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

#: Marks a designable position in a binder scaffold template.
MUTABLE_TOKEN = "#"

#: Ambiguity codes people paste in by accident, with what they mean.
_AMBIGUOUS = {
    "X": "unknown residue",
    "B": "asparagine or aspartate",
    "Z": "glutamine or glutamate",
    "J": "leucine or isoleucine",
    "U": "selenocysteine",
    "O": "pyrrolysine",
    "*": "stop codon",
    "-": "alignment gap",
}

_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Record:
    """One FASTA record. ``id`` is the first whitespace-delimited token."""
    id: str
    description: str
    sequence: str

    def to_fasta(self, width: int = 60) -> str:
        header = f">{self.id}" + (f" {self.description}" if self.description else "")
        body = "\n".join(
            self.sequence[i : i + width] for i in range(0, len(self.sequence), width)
        ) or ""
        return f"{header}\n{body}\n"


def clean(seq: str) -> str:
    """Strip all whitespace (including FASTA line wrapping) and uppercase."""
    return _WS.sub("", seq or "").upper()


def explain_bad_residues(bad: list[str]) -> str:
    notes = [f"{b} ({_AMBIGUOUS[b]})" for b in bad if b in _AMBIGUOUS]
    other = [b for b in bad if b not in _AMBIGUOUS]
    parts = notes + [repr(o) for o in other]
    return ", ".join(parts)


def validate_protein(seq: str, *, label: str = "sequence", max_len: int | None = None) -> str:
    """Return a cleaned sequence or raise ``UserError`` naming the problem."""
    s = clean(seq)
    if not s:
        raise UserError(f"{label}: empty sequence")
    bad = sorted(set(s) - CANONICAL_AA)
    if bad:
        raise UserError(
            f"{label}: non-standard residues {explain_bad_residues(bad)}. "
            "Only the 20 canonical amino acids are supported -- strip His-tags "
            "with unknown residues, alignment gaps, or stop codons first."
        )
    if max_len is not None and len(s) > max_len:
        raise UserError(
            f"{label}: {len(s)} residues exceeds the {max_len} limit. Crop to the "
            "domain you actually want bound; long targets inflate VRAM and MSA "
            "time on every downstream stage."
        )
    return s


def validate_template(tmpl: str, *, label: str = "scaffold") -> str:
    """Validate a binder template: canonical residues plus ``#`` placeholders."""
    s = clean(tmpl)
    if not s:
        raise UserError(f"{label}: empty template")
    bad = sorted(set(s) - CANONICAL_AA - {MUTABLE_TOKEN})
    if bad:
        raise UserError(
            f"{label}: unexpected characters {explain_bad_residues(bad)}. Use the "
            f"20 amino acids for fixed positions and {MUTABLE_TOKEN!r} for "
            "designable ones."
        )
    if MUTABLE_TOKEN not in s:
        raise UserError(
            f"{label}: no designable positions. Mark residues to design with "
            f"{MUTABLE_TOKEN!r} -- an all-fixed template has nothing to optimise."
        )
    return s


def parse_fasta(text: str, *, label: str = "input") -> list[Record]:
    """Parse FASTA text. Tolerates blank lines, CRLF, and wrapped sequences."""
    records: list[Record] = []
    header: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        if header is None:
            return
        ident, _, desc = header.partition(" ")
        records.append(
            Record(id=ident.strip(), description=desc.strip(), sequence=clean("".join(chunks)))
        )

    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            header = line[1:].strip()
            if not header:
                raise UserError(f"{label}: a FASTA record has an empty header")
            chunks = []
        else:
            if header is None:
                raise UserError(
                    f"{label}: sequence data before the first '>' header. If this "
                    "is a bare sequence, pass it directly instead of as FASTA."
                )
            chunks.append(line)
    flush()

    if not records:
        raise UserError(f"{label}: no FASTA records found")
    dupes = _duplicates([r.id for r in records])
    if dupes:
        raise UserError(
            f"{label}: duplicate record ids {sorted(dupes)}. Ids become candidate "
            "identifiers and must be unique."
        )
    for r in records:
        if not r.sequence:
            raise UserError(f"{label}: record {r.id!r} has a header but no sequence")
    return records


def read_fasta(path: str | Path) -> list[Record]:
    p = Path(path)
    if not p.exists():
        raise UserError(f"no such file: {p}")
    return parse_fasta(p.read_text(), label=str(p))


def read_fasta_dir(directory: str | Path) -> list[Record]:
    """Read every FASTA in a directory, one or many records per file."""
    d = Path(directory)
    if not d.is_dir():
        raise UserError(f"not a directory: {d}")
    files = sorted(
        p for p in d.iterdir()
        if p.is_file() and p.suffix.lower() in {".fa", ".fasta", ".faa", ".fas", ".seq"}
    )
    if not files:
        raise UserError(
            f"{d}: no FASTA files (looked for .fa .fasta .faa .fas .seq)"
        )
    out: list[Record] = []
    for f in files:
        out.extend(parse_fasta(f.read_text(), label=str(f)))
    dupes = _duplicates([r.id for r in out])
    if dupes:
        raise UserError(f"{d}: duplicate record ids across files: {sorted(dupes)}")
    return out


def write_fasta(path: str | Path, records: list[Record], width: int = 60) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text("".join(r.to_fasta(width) for r in records))
    tmp.replace(p)
    return p


def _duplicates(items: list[str]) -> set[str]:
    seen: set[str] = set()
    dupes: set[str] = set()
    for i in items:
        (dupes if i in seen else seen).add(i)
    return dupes


def _crc64_table() -> tuple[int, ...]:
    poly = 0xD800000000000000  # ISO 3309, as SWISS-PROT and UniProt use it
    table = []
    for i in range(256):
        part = i
        for _ in range(8):
            part = (part >> 1) ^ poly if part & 1 else part >> 1
        table.append(part)
    return tuple(table)


_CRC64 = _crc64_table()


def crc64(sequence: str) -> str:
    """UniProt's CRC64 of a protein sequence, as 16 upper-case hex digits.

    The same checksum UniProt prints for every entry, so a target's value can
    be compared directly with UniProt's record: equal means the sequences are
    identical, without comparing hundreds of residues by eye. Checked against
    UniProt's own values in tests/test_target_provenance.py.
    """
    crc = 0
    for ch in sequence:
        crc = _CRC64[(crc ^ ord(ch)) & 0xFF] ^ (crc >> 8)
    return f"{crc:016X}"
