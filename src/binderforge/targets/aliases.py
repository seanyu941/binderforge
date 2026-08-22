"""Friendly names for common targets.

These replace binderlab's hardcoded ``TARGET_SEQUENCES`` table. The important
change is that an alias resolves to a *PDB id*, not to a pasted sequence, so
presets and user input travel the same code path -- fetch, validate, record
provenance. One code path means the fragment warning in ``resolver`` fires for
presets too.

``entity`` selects which polymer entity of the structure to use, because most
of these entries are complexes and the target is only one chain of them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Alias:
    name: str
    pdb_id: str
    entity: int
    note: str


ALIASES: dict[str, Alias] = {
    "pd-l1": Alias("pd-l1", "5C3T", 1, "PD-L1 IgV domain in complex with an antibody"),
    "pdl1": Alias("pdl1", "5C3T", 1, "alias of pd-l1"),
    "ctla-4": Alias("ctla-4", "1I8L", 1, "CTLA-4 ectodomain"),
    "ctla4": Alias("ctla4", "1I8L", 1, "alias of ctla-4"),
    "egfr": Alias("egfr", "1IVO", 1, "EGFR extracellular domains I-III"),
    "cd45": Alias("cd45", "5FN7", 1, "CD45 membrane-proximal domains"),
    "pdgfr": Alias("pdgfr", "3MJG", 2, "PDGFR-beta D1-D3"),
}


def lookup(name: str) -> Alias | None:
    return ALIASES.get(name.strip().lower())


def names() -> list[str]:
    return sorted(ALIASES)
