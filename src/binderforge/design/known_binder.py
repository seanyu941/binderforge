"""The positive control: a binder already known to bind this target.

The negative arm (``design/controls.py``) answers "is this score better than
noise?". It cannot answer "is this pipeline capable of recognising a binder at
all?" -- if AF3 scored *everything* poorly on a given target, a design arm
beating scrambles would still look like success while the run was measuring
nothing.

A positive control closes that. It is a sequence someone has already shown
binds this target, folded in the same batch, under the same settings, and
reported as a third arm. Two readings, both useful:

* the positive control scores **well** -- the assay works, so a design arm
  below it is a statement about the designs;
* the positive control scores **badly** -- the pipeline cannot recognise a
  binder for this target, and nothing else in the run can be trusted. That is
  a result about the method, and it is the one you would otherwise miss.

Where the sequence comes from is the user's call, so both routes are
supported and both are resolved by the *same* code as a target, because a
known binder is just a protein sequence from one of the places targets come
from:

    --known-binder 7x9y:2         polymer entity 2 of a PDB entry
    --known-binder ./binder.fa    a FASTA file
    --known-binder pembro=QVQL... a labelled sequence
    --known-binder QVQLVQSGAE...  a bare sequence

The PDB route is the one with provenance worth having: it records the entry,
the entity and the deposition revision, so a run says exactly which deposited
chain it was compared against rather than "some sequence someone pasted".
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from binderforge import seqio
from binderforge.errors import UserError
from binderforge.targets import aliases as alias_table
from binderforge.targets import rcsb_client, resolver

#: A binder is short by construction. The target ceiling (1200) would let a
#: whole receptor through as a "binder", which would fold as something quite
#: different and quietly dominate the arm comparison.
MAX_BINDER_LEN = 600
#: Below this it is a peptide, not a miniprotein. Allowed, but worth saying:
#: AF3 handles short peptides differently and the comparison is less direct.
SHORT_BINDER_WARN = 20


@dataclass(frozen=True)
class KnownBinder:
    """A positive control and where it came from."""
    sequence: str
    label: str
    source: str
    spec: str
    pdb_id: str | None = None
    entity_id: int | None = None
    description: str | None = None
    source_url: str | None = None
    source_revision: str | None = None
    source_revision_date: str | None = None
    retrieved_at: str | None = None

    @property
    def length(self) -> int:
        return len(self.sequence)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["length"] = self.length
        return d

    @classmethod
    def from_dict(cls, d: dict) -> KnownBinder:
        d = dict(d)
        d.pop("length", None)
        return cls(**d)

    def write(self, path: Path) -> Path:
        from binderforge.runs import write_json_atomic

        write_json_atomic(Path(path), self.to_dict())
        return Path(path)

    @classmethod
    def read(cls, path: Path) -> KnownBinder:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def summary(self) -> str:
        bits = [self.label, f"{self.length} aa", self.source]
        if self.source_revision:
            bits.append(f"rev {self.source_revision}")
        return "  ".join(bits)


def _looks_like_bare_sequence(spec: str) -> bool:
    """A run of canonical residues that is not one of the structured forms.

    Every structured form is ruled out first, because several of them are
    spellable in residue letters. A PDB id always begins with a digit so it
    could never collide, but an alias can: ``ALLELE`` is six valid residues,
    and an alias table that grew one would silently start folding its name as
    a peptide. Asking the table is cheap; guessing is not reversible.
    """
    s = spec.strip()
    if not s or len(s) < 6:
        return False
    if "=" in s or "/" in s or "\\" in s or s.endswith(_FASTA_SUFFIXES):
        return False
    if Path(s).exists():
        return False
    base = s.partition(":")[0]
    if alias_table.lookup(base) is not None:
        return False
    if rcsb_client.looks_like_pdb_id(base):
        return False
    return set(s.upper()) <= seqio.CANONICAL_AA


#: As ``resolver`` spells them, so the two agree about what a path looks like.
_FASTA_SUFFIXES = (".fa", ".fasta", ".faa", ".fas", ".seq")


def resolve_known_binder(spec: str, *, fetch=None,
                         timeout: int | None = None) -> KnownBinder:
    """Resolve ``--known-binder`` by every route a target accepts, plus one.

    Delegates to ``targets.resolver`` rather than reimplementing PDB entity
    lookup, FASTA reading and sequence validation. The only form added here
    is a bare sequence, which a target does not accept (a target needs a
    label for the run id; a binder is labelled by its candidate id).
    """
    if not spec or not spec.strip():
        raise UserError("empty --known-binder")
    spec = spec.strip()
    if "@" in spec:
        raise UserError(
            "--known-binder does not take hotspots: '@' selects an epitope on "
            "the TARGET, and a binder has none to select."
        )

    if _looks_like_bare_sequence(spec):
        seq = _validate(spec, label="known-binder")
        return KnownBinder(sequence=seq, label="known-binder",
                           source="user sequence", spec=spec)

    kw = {"fetch": fetch}
    if timeout is not None:
        kw["timeout"] = timeout
    target = resolver.resolve(spec, **kw)
    seq = _validate(target.sequence, label=target.label)
    return KnownBinder(
        sequence=seq,
        label=target.label,
        source=target.source,
        spec=spec,
        pdb_id=target.pdb_id,
        entity_id=target.entity_id,
        description=target.description,
        source_url=target.source_url,
        source_revision=target.source_revision,
        source_revision_date=target.source_revision_date,
        retrieved_at=target.retrieved_at,
    )


def _validate(seq: str, *, label: str) -> str:
    out = seqio.validate_protein(seq, label=label, max_len=MAX_BINDER_LEN)
    if len(out) > MAX_BINDER_LEN:  # pragma: no cover - validate_protein raises
        raise UserError(f"{label}: {len(out)} residues is not a binder")
    return out


def warnings_for(binder: KnownBinder, target_length: int) -> list[str]:
    """Things worth saying before the run is queued, not after it is scored."""
    out = []
    if binder.length < SHORT_BINDER_WARN:
        out.append(
            f"the known binder is {binder.length} aa -- a peptide rather than "
            "a miniprotein. AF3 treats short peptides differently, so the "
            "comparison with the design arm is less direct."
        )
    if binder.length > target_length:
        out.append(
            f"the known binder ({binder.length} aa) is longer than the target "
            f"({target_length} aa). Check the entity: a complex's entity 1 is "
            "often the target itself, not its binder."
        )
    return out


def as_candidate(binder: KnownBinder, run_id: str):
    """The positive control as a ledger entry.

    The id is ``k_<run suffix>_000``, in the same shape as a control's and
    for the same reason: ``scoring`` matches AF3 output paths against known
    candidate ids by *substring*, so an id derived from the binder's label
    could be a substring of a design's, or contain one.

    ``design_score`` stays None. A known binder was never triaged, and
    putting a number there would invite a comparison with the designs'
    selection scores that means nothing.
    """
    from binderforge.ids import run_suffix
    from binderforge.ledger import KNOWN_SOURCE, Candidate

    return Candidate(
        candidate_id=f"k_{run_suffix(run_id)}_000",
        sequence=binder.sequence,
        source=KNOWN_SOURCE,
    )
