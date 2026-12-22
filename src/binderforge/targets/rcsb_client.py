"""Fetch polymer entity sequences from RCSB.

Uses the public REST API, which returns one JSON document per entity. We ask
for the *entity* rather than parsing a structure file because the entity
record carries exactly what we need -- the one-letter sequence, the source
organism, the UniProt cross-reference, and the residue range the entry
actually covers -- without pulling a several-megabyte mmCIF over the wire.

Network access is optional at import time: nothing here runs unless a target
is resolved from a PDB id, so ``binderforge scaffold`` and the tests work
offline.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from binderforge.errors import ExternalError, NotFoundError, UserError

ENTRY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
ENTITY_URL = "https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{entity}"

#: 4-character classic ids, and the 12-character extended form.
PDB_ID_RE = re.compile(r"^(?:[0-9][A-Za-z0-9]{3}|pdb_[0-9a-zA-Z]{8})$")

DEFAULT_TIMEOUT = 30


@dataclass(frozen=True)
class EntityInfo:
    pdb_id: str
    entity_id: int
    sequence: str
    description: str
    organism: str | None
    uniprot: str | None
    residue_range: tuple[int, int] | None
    n_entities: int
    #: Which version of the deposition this is. RCSB revises entries --
    #: remediation, corrected sequences -- and a run should say which one it
    #: designed against.
    revision: str | None = None
    revision_date: str | None = None
    source_url: str | None = None


def looks_like_pdb_id(text: str) -> bool:
    return bool(PDB_ID_RE.match((text or "").strip()))


def normalise_pdb_id(text: str) -> str:
    """``pdb_00001mkc`` and ``1MKC`` both become ``1mkc``."""
    t = (text or "").strip().lower()
    if not looks_like_pdb_id(t):
        raise UserError(
            f"{text!r} is not a PDB id. Expected 4 characters like '1mkc', or the "
            "extended form 'pdb_00001mkc'."
        )
    if t.startswith("pdb_"):
        t = t[4:].lstrip("0") or t[4:]
        t = t[-4:]
    return t


def _get(url: str, timeout: int) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json",
                                               "User-Agent": "binderforge"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise NotFoundError(f"RCSB has no record at {url}") from e
        raise ExternalError(f"RCSB returned HTTP {e.code} for {url}") from e
    except urllib.error.URLError as e:
        raise ExternalError(
            f"could not reach RCSB ({e.reason}). On a compute node this usually "
            "means no outbound network -- resolve the target on a login node "
            "first, or pass the sequence directly."
        ) from e


def fetch_entity(pdb_id: str, entity: int = 1, *, timeout: int = DEFAULT_TIMEOUT,
                 fetch=None) -> EntityInfo:
    """Fetch one polymer entity. ``fetch`` is injectable for tests."""
    getter = fetch or (lambda url: _get(url, timeout))
    pid = normalise_pdb_id(pdb_id)

    entry = getter(ENTRY_URL.format(pdb_id=pid))
    acc = entry.get("rcsb_accession_info") or {}
    revision = None
    if acc.get("major_revision") is not None:
        revision = f"{acc['major_revision']}.{acc.get('minor_revision', 0)}"
    revision_date = (acc.get("revision_date") or "")[:10] or None
    entity_ids = (entry.get("rcsb_entry_container_identifiers", {})
                  .get("polymer_entity_ids") or [])
    n_entities = len(entity_ids)
    if entity_ids and str(entity) not in [str(e) for e in entity_ids]:
        raise UserError(
            f"{pid} has no polymer entity {entity}. Available: "
            f"{', '.join(str(e) for e in entity_ids)}."
        )

    doc = getter(ENTITY_URL.format(pdb_id=pid, entity=entity))
    poly = doc.get("entity_poly", {}) or {}
    seq = (poly.get("pdbx_seq_one_letter_code_can")
           or poly.get("pdbx_seq_one_letter_code") or "")
    if not seq:
        raise UserError(
            f"{pid} entity {entity} has no one-letter sequence -- it may be a "
            "nucleic acid or a non-polymer entity."
        )

    names = doc.get("rcsb_polymer_entity", {}) or {}
    description = names.get("pdbx_description") or f"{pid} entity {entity}"

    organism = None
    src = doc.get("rcsb_entity_source_organism") or []
    if src:
        organism = src[0].get("scientific_name")

    uniprot = None
    rng: tuple[int, int] | None = None
    aligns = doc.get("rcsb_polymer_entity_align") or []
    for a in aligns:
        if (a.get("reference_database_name") or "").upper() == "UNIPROT":
            uniprot = a.get("reference_database_accession")
            regions = a.get("aligned_regions") or []
            if regions:
                r = regions[0]
                beg, length = r.get("ref_beg_seq_id"), r.get("length")
                if beg is not None and length:
                    rng = (int(beg), int(beg) + int(length) - 1)
            break

    return EntityInfo(
        pdb_id=pid, entity_id=int(entity), sequence=seq, description=description,
        organism=organism, uniprot=uniprot, residue_range=rng, n_entities=n_entities,
        revision=revision, revision_date=revision_date,
        source_url=ENTITY_URL.format(pdb_id=pid, entity=entity),
    )
