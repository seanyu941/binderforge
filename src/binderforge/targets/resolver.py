"""Resolve whatever the user typed into one ``Target`` record.

``target.json`` is *the* integration point between the two halves of this
pipeline. The design stage reads it to know what to design against; the fold
stage reads it to build complexes. There is no shared database and no API
between them -- one file, written once at stage 1, read by everything after.

Accepted forms::

    pd-l1                     a built-in alias -> a PDB id
    1mkc                      a PDB id
    1mkc:2                    a PDB id, polymer entity 2
    1mkc@A56,A121             restrict design to an epitope
    ./antigen.fasta           first record of a FASTA file
    name=MKTVRQ...            a raw sequence with a label

A note on why this matters more than it used to: when the target list was a
hardcoded table, picking the wrong domain only affected what you folded. Now
it decides what several hundred binders are designed *against*, so the
resolver reports the entity, length and residue range and callers are expected
to show it before spending GPU hours.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from binderforge import seqio
from binderforge.errors import UserError
from binderforge.targets import aliases as alias_table
from binderforge.targets import rcsb_client

#: Long targets inflate VRAM in design and MSA time in folding. The built-in
#: presets are 115-190 aa; this ceiling is generous but catches "I pasted the
#: whole 2000-residue receptor" before it costs anything.
MAX_TARGET_LEN = 1200

#: Below this, an MSA is usually shallow and predictions weak.
SHORT_TARGET_WARN = 40


@dataclass(frozen=True)
class Target:
    """What the binders are designed against. Serialised to ``target.json``."""
    id: str
    label: str
    sequence: str
    source: str
    pdb_id: str | None = None
    entity_id: int | None = None
    uniprot: str | None = None
    organism: str | None = None
    residue_range: tuple[int, int] | None = None
    hotspots: tuple[str, ...] = ()
    n_entities: int | None = None
    description: str | None = None
    # Where the sequence came from, and which version of it. Remote targets
    # only: a FASTA or a literal sequence is its own record.
    source_url: str | None = None
    source_revision: str | None = None
    source_revision_date: str | None = None
    retrieved_at: str | None = None

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def crc64(self) -> str:
        """UniProt's checksum of the sequence -- comparable with any UniProt
        record. Derived, so it cannot disagree with the sequence it names."""
        return seqio.crc64(self.sequence)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["length"] = self.length
        d["crc64"] = self.crc64
        d["residue_range"] = list(self.residue_range) if self.residue_range else None
        d["hotspots"] = list(self.hotspots)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Target:
        d = dict(d)
        d.pop("length", None)
        d.pop("crc64", None)   # derived; recomputed from the sequence
        rr = d.get("residue_range")
        d["residue_range"] = tuple(rr) if rr else None
        d["hotspots"] = tuple(d.get("hotspots") or ())
        return cls(**d)

    def write(self, path: Path) -> Path:
        from binderforge import records
        from binderforge.runs import write_json_atomic

        write_json_atomic(Path(path), records.check(records.TargetRecord, self.to_dict()))
        return Path(path)

    @classmethod
    def read(cls, path: Path) -> Target:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def summary(self) -> str:
        bits = [f"{self.label}", f"{self.length} aa", self.source]
        if self.entity_id is not None:
            bits.insert(1, f"entity {self.entity_id}")
        if self.uniprot:
            bits.append(self.uniprot)
        if self.residue_range:
            bits.append(f"residues {self.residue_range[0]}-{self.residue_range[1]}")
        if self.hotspots:
            bits.append(f"hotspots {','.join(self.hotspots)}")
        return " · ".join(bits)

    def warnings(self) -> list[str]:
        """Things worth showing the user before they spend GPU hours."""
        out = []
        if self.residue_range and self.uniprot:
            lo, hi = self.residue_range
            out.append(
                f"This is a FRAGMENT: residues {lo}-{hi} of {self.uniprot}, not the "
                f"whole protein. {self.length} aa will be designed against. If you "
                "wanted a different domain, pass an explicit entity or sequence."
            )
        elif self.n_entities and self.n_entities > 1:
            out.append(
                f"{self.pdb_id} has {self.n_entities} polymer entities; entity "
                f"{self.entity_id} was used. Append ':N' to pick another."
            )
        if self.length < SHORT_TARGET_WARN:
            out.append(
                f"Only {self.length} residues. Short queries give shallow MSAs and "
                "weak predictions -- check the MSA depth reported by the fold stage."
            )
        return out


def _split_hotspots(text: str) -> tuple[str, tuple[str, ...]]:
    base, sep, hs = text.partition("@")
    if not sep:
        return text, ()
    spots = tuple(x.strip() for x in hs.split(",") if x.strip())
    for s in spots:
        if not s[:1].isalpha() or not s[1:].isdigit():
            raise UserError(
                f"hotspot {s!r} should be a chain letter followed by a residue "
                "number, e.g. A56."
            )
    return base, spots


def resolve(spec: str, *, fetch=None, timeout: int = rcsb_client.DEFAULT_TIMEOUT) -> Target:
    """Turn one user-supplied string into a ``Target``."""
    if not spec or not spec.strip():
        raise UserError("empty target specification")
    spec = spec.strip()
    spec, hotspots = _split_hotspots(spec)

    # name=SEQUENCE  (checked first: a sequence may contain no other delimiter)
    if "=" in spec:
        label, _, value = spec.partition("=")
        label = label.strip()
        if not label:
            raise UserError(f"{spec!r}: missing label before '='")
        seq = seqio.validate_protein(value, label=label, max_len=MAX_TARGET_LEN)
        return Target(
            id=f"seq:{label}", label=label, sequence=seq, source="user sequence",
            hotspots=hotspots,
        )

    # a path to a FASTA
    p = Path(spec)
    if spec.endswith((".fa", ".fasta", ".faa", ".fas", ".seq")) or p.exists():
        records = seqio.read_fasta(p)
        if len(records) > 1:
            raise UserError(
                f"{p}: {len(records)} records. A run has one target -- pass the "
                "record the intent is as 'name=SEQUENCE', or split the file."
            )
        r = records[0]
        seq = seqio.validate_protein(r.sequence, label=r.id, max_len=MAX_TARGET_LEN)
        return Target(
            id=f"fasta:{r.id}", label=r.id, sequence=seq,
            source=f"FASTA {p.name}", description=r.description or None,
            hotspots=hotspots,
        )

    # alias or PDB id, optionally with :entity
    base, _, entity_txt = spec.partition(":")
    entity = None
    if entity_txt:
        if not entity_txt.isdigit():
            raise UserError(f"{spec!r}: entity must be a number, got {entity_txt!r}")
        entity = int(entity_txt)

    alias = alias_table.lookup(base)
    if alias is not None:
        info = rcsb_client.fetch_entity(
            alias.pdb_id, entity if entity is not None else alias.entity,
            timeout=timeout, fetch=fetch,
        )
        return _from_entity(info, label=alias.name, hotspots=hotspots,
                            source=f"alias {alias.name} -> RCSB {info.pdb_id}")

    if rcsb_client.looks_like_pdb_id(base):
        info = rcsb_client.fetch_entity(
            base, entity if entity is not None else 1, timeout=timeout, fetch=fetch
        )
        return _from_entity(info, label=info.pdb_id, hotspots=hotspots,
                            source=f"RCSB {info.pdb_id}")

    raise UserError(
        f"could not interpret target {spec!r}. Use a PDB id (1mkc), an alias "
        f"({', '.join(alias_table.names())}), a path to a FASTA, or "
        "'name=SEQUENCE'."
    )


def _from_entity(info: rcsb_client.EntityInfo, *, label: str,
                 hotspots: tuple[str, ...], source: str) -> Target:
    seq = seqio.validate_protein(
        info.sequence, label=f"{info.pdb_id} entity {info.entity_id}",
        max_len=MAX_TARGET_LEN,
    )
    return Target(
        id=f"rcsb:{info.pdb_id}:{info.entity_id}", label=label, sequence=seq,
        source=source, pdb_id=info.pdb_id, entity_id=info.entity_id,
        uniprot=info.uniprot, organism=info.organism,
        residue_range=info.residue_range, hotspots=hotspots,
        n_entities=info.n_entities, description=info.description,
        source_url=info.source_url, source_revision=info.revision,
        source_revision_date=info.revision_date,
        retrieved_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def resolve_many(specs: list[str], **kw) -> list[Target]:
    return [resolve(s, **kw) for s in specs]


def with_hotspots(target: Target, hotspots: list[str]) -> Target:
    return replace(target, hotspots=tuple(hotspots))
