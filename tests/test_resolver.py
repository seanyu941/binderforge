import json

import pytest

from binderforge.errors import NotFoundError, UserError
from binderforge.targets import aliases, rcsb_client, resolver

pytestmark = pytest.mark.unit

# A sequence literal; wrapping it would make it harder to compare with RCSB.
MIDKINE = (
    "AKKKDKVKKGGPGSECAEWAWGPCTPSSKDCGVGFREGTCGAQTQRIRCRVPCNWKKEFGADCKYKFENWGACDGGTGTKVRQGTLKKARYNAQCQETIRVTKPCTPKTKAKAKAKKGKGKD"
)


def fake_rcsb(entities=("1",), sequence=MIDKINE, uniprot="P21741",
              beg=84, length=None):
    """Returns a fetch() callable that answers both RCSB endpoints."""
    length = length if length is not None else len(sequence)

    def fetch(url: str) -> dict:
        if "/core/entry/" in url:
            return {"rcsb_entry_container_identifiers": {"polymer_entity_ids": list(entities)}}
        if "/core/polymer_entity/" in url:
            doc = {
                "entity_poly": {"pdbx_seq_one_letter_code_can": sequence},
                "rcsb_polymer_entity": {"pdbx_description": "Midkine"},
                "rcsb_entity_source_organism": [{"scientific_name": "Homo sapiens"}],
            }
            if uniprot:
                doc["rcsb_polymer_entity_align"] = [{
                    "reference_database_name": "UniProt",
                    "reference_database_accession": uniprot,
                    "aligned_regions": [{"ref_beg_seq_id": beg, "length": length}],
                }]
            return doc
        raise AssertionError(f"unexpected url {url}")

    return fetch


# ---------------------------------------------------------------- pdb ids

@pytest.mark.parametrize("raw,expected", [
    ("1mkc", "1mkc"), ("1MKC", "1mkc"), (" 1mkc ", "1mkc"),
    ("pdb_00001mkc", "1mkc"),
])
def test_normalise_pdb_id(raw, expected):
    assert rcsb_client.normalise_pdb_id(raw) == expected


@pytest.mark.parametrize("bad", ["mkc", "12345", "", "abcd", "1mk"])
def test_bad_pdb_id_rejected(bad):
    assert not rcsb_client.looks_like_pdb_id(bad)


# ---------------------------------------------------------------- resolve

def test_resolve_pdb_id():
    t = resolver.resolve("1mkc", fetch=fake_rcsb())
    assert t.pdb_id == "1mkc" and t.entity_id == 1
    assert t.uniprot == "P21741"
    assert t.sequence == MIDKINE
    assert t.id == "rcsb:1mkc:1"
    assert "RCSB" in t.source


def test_resolve_alias_goes_through_rcsb():
    t = resolver.resolve("pd-l1", fetch=fake_rcsb())
    assert t.label == "pd-l1"
    assert t.pdb_id == aliases.lookup("pd-l1").pdb_id.lower()
    assert "alias" in t.source


def test_resolve_entity_selection():
    t = resolver.resolve("1mkc:2", fetch=fake_rcsb(entities=("1", "2")))
    assert t.entity_id == 2


def test_unknown_entity_lists_available():
    with pytest.raises(UserError, match="Available: 1, 2"):
        resolver.resolve("1mkc:5", fetch=fake_rcsb(entities=("1", "2")))


def test_resolve_raw_sequence():
    t = resolver.resolve("myAg=MKTVRQ")
    assert t.sequence == "MKTVRQ" and t.label == "myAg"
    assert t.pdb_id is None and t.source == "user sequence"


def test_resolve_fasta(tmp_path):
    p = tmp_path / "ag.fasta"
    p.write_text(">myAg some notes\nMKTVRQ\n")
    t = resolver.resolve(str(p))
    assert t.sequence == "MKTVRQ" and t.label == "myAg"


def test_multi_record_fasta_rejected(tmp_path):
    p = tmp_path / "ag.fasta"
    p.write_text(">a\nMKT\n>b\nAAA\n")
    with pytest.raises(UserError, match="one target"):
        resolver.resolve(str(p))


def test_hotspots_parse():
    t = resolver.resolve("myAg=MKTVRQ@A12,A15")
    assert t.hotspots == ("A12", "A15")


def test_bad_hotspot_rejected():
    with pytest.raises(UserError, match="chain letter"):
        resolver.resolve("myAg=MKTVRQ@12A")


def test_hotspots_on_pdb_id():
    t = resolver.resolve("1mkc@A56,A121", fetch=fake_rcsb())
    assert t.hotspots == ("A56", "A121") and t.pdb_id == "1mkc"


def test_unresolvable_input_suggests_options():
    with pytest.raises(UserError, match="could not interpret"):
        resolver.resolve("what even is this")


def test_bad_sequence_named_by_label():
    with pytest.raises(UserError, match="myAg"):
        resolver.resolve("myAg=MKTVXZ")


def test_overlong_target_rejected():
    with pytest.raises(UserError, match="exceeds"):
        resolver.resolve("big=" + "A" * (resolver.MAX_TARGET_LEN + 1))


# ---------------------------------------------------------------- warnings

def test_fragment_warning_fires():
    t = resolver.resolve("1mkc", fetch=fake_rcsb(beg=84))
    w = " ".join(t.warnings())
    assert "FRAGMENT" in w and "P21741" in w


def test_multi_entity_warning_when_no_uniprot():
    t = resolver.resolve("1mkc", fetch=fake_rcsb(entities=("1", "2", "3"), uniprot=None))
    assert any("3 polymer entities" in x for x in t.warnings())


def test_short_target_warning():
    t = resolver.resolve("tiny=MKTVRQERLKSIV")
    assert any("shallow MSA" in x for x in t.warnings())


def test_no_spurious_warnings_for_plain_sequence():
    t = resolver.resolve("ok=" + "M" * 150)
    assert t.warnings() == []


# ---------------------------------------------------------------- record io

def test_target_roundtrip(tmp_path):
    t = resolver.resolve("1mkc@A56", fetch=fake_rcsb())
    p = t.write(tmp_path / "target.json")
    back = resolver.Target.read(p)
    assert back == t
    d = json.loads(p.read_text())
    assert d["length"] == len(MIDKINE)
    assert d["hotspots"] == ["A56"]


def test_summary_mentions_provenance():
    t = resolver.resolve("1mkc", fetch=fake_rcsb())
    s = t.summary()
    assert "entity 1" in s and "P21741" in s and "aa" in s


def test_missing_pdb_entry_is_not_found():
    def fetch(url):
        raise NotFoundError("nope")

    with pytest.raises(NotFoundError):
        resolver.resolve("9zzz", fetch=fetch)
