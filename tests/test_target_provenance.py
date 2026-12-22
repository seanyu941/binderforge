"""A target says where its sequence came from, and which version of it.

CRC64 is UniProt's own checksum, so a target's value can be set beside any
UniProt record: equal means the sequences are identical. The vectors below
are real UniProt entries, with the checksums UniProt publishes for them --
the implementation is checked against UniProt, not against itself.
"""
from __future__ import annotations

import json
from datetime import datetime

import pytest

from binderforge import seqio
from binderforge.targets import rcsb_client, resolver

pytestmark = pytest.mark.unit

#: (accession, UniProt's published CRC64, sequence), from rest.uniprot.org.
UNIPROT = [
    ("P69905", "15E13666573BBBAE",
     "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDD"
     "MPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR"),
    ("P01308", "C2C3B23B85E520E5",
     "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGS"
     "LQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"),
]


@pytest.mark.parametrize("acc,expected,seq", UNIPROT, ids=[u[0] for u in UNIPROT])
def test_crc64_matches_the_value_uniprot_publishes(acc, expected, seq):
    assert seqio.crc64(seq) == expected


def test_one_residue_changes_the_checksum():
    seq = UNIPROT[0][2]
    assert seqio.crc64(seq) != seqio.crc64(seq[:-1] + "A")


def test_every_target_carries_its_checksum_and_it_cannot_go_stale():
    t = resolver.resolve(f"hba={UNIPROT[0][2]}")
    d = t.to_dict()
    assert d["crc64"] == UNIPROT[0][1]
    # Derived on the way out, dropped on the way in: a hand-edited value in a
    # target.json can never disagree with the sequence beside it.
    d["crc64"] = "0" * 16
    assert resolver.Target.from_dict(d).crc64 == UNIPROT[0][1]


def test_a_target_json_from_before_this_still_reads():
    old = {"id": "x", "label": "x", "sequence": "MKTAYIAKQR", "source": "test", "length": 10}
    t = resolver.Target.from_dict(old)
    assert t.source_url is None and t.retrieved_at is None


def _fetch_with_revision(url: str) -> dict:
    if "/core/entry/" in url:
        return {"rcsb_entry_container_identifiers": {"polymer_entity_ids": ["1"]},
                "rcsb_accession_info": {"major_revision": 1, "minor_revision": 5,
                                        "revision_date": "2024-11-06T00:00:00.000+00:00"}}
    return {"entity_poly": {"pdbx_seq_one_letter_code_can": "MKTAYIAKQRQISFVKSHFSRQ"},
            "rcsb_polymer_entity": {"pdbx_description": "test"}}


def test_an_rcsb_target_records_the_entry_revision_and_where_it_came_from():
    """1MKC is at revision 1.5 of 2024-11-06 -- the shape RCSB returns."""
    t = resolver.resolve("1mkc", fetch=_fetch_with_revision)
    assert t.source_revision == "1.5"
    assert t.source_revision_date == "2024-11-06"
    assert t.source_url == rcsb_client.ENTITY_URL.format(pdb_id="1mkc", entity=1)
    when = datetime.fromisoformat(t.retrieved_at)
    assert when.utcoffset().total_seconds() == 0, "retrieved_at is UTC"


def test_an_rcsb_record_without_revision_information_still_resolves():
    """Not every response carries rcsb_accession_info; absence is not an error."""
    def fetch(url):
        d = _fetch_with_revision(url)
        d.pop("rcsb_accession_info", None)
        return d
    t = resolver.resolve("1mkc", fetch=fetch)
    assert t.source_revision is None and t.source_url is not None


def test_a_local_sequence_claims_no_remote_source():
    t = resolver.resolve("myAg=MKTAYIAKQR")
    assert t.source_url is None and t.retrieved_at is None
    assert json.loads(json.dumps(t.to_dict()))["crc64"] == seqio.crc64("MKTAYIAKQR")
