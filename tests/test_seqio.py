import pytest

from binderforge import seqio
from binderforge.errors import UserError

pytestmark = pytest.mark.unit


def test_clean_strips_wrapping():
    assert seqio.clean("MKT\nVRQ\r\n ") == "MKTVRQ"
    assert seqio.clean("mkt vrq") == "MKTVRQ"


def test_validate_protein_ok():
    assert seqio.validate_protein("mkt\nvrq") == "MKTVRQ"


@pytest.mark.parametrize("bad,hint", [
    ("MKTX", "unknown residue"),
    ("MKT*", "stop codon"),
    ("MKT-A", "alignment gap"),
    ("MKTB", "asparagine"),
])
def test_validate_protein_explains_the_character(bad, hint):
    with pytest.raises(UserError, match=hint):
        seqio.validate_protein(bad)


def test_validate_protein_empty_and_long():
    with pytest.raises(UserError, match="empty"):
        seqio.validate_protein("")
    with pytest.raises(UserError, match="exceeds"):
        seqio.validate_protein("A" * 50, max_len=10)


def test_validate_template_requires_designable_positions():
    assert seqio.validate_template("AC#DE") == "AC#DE"
    with pytest.raises(UserError, match="no designable positions"):
        seqio.validate_template("ACDE")
    with pytest.raises(UserError, match="unexpected characters"):
        seqio.validate_template("AC#X")


def test_parse_fasta_basic():
    recs = seqio.parse_fasta(">a desc here\nMKT\nVRQ\n>b\nAAA\n")
    assert [r.id for r in recs] == ["a", "b"]
    assert recs[0].description == "desc here"
    assert recs[0].sequence == "MKTVRQ"


def test_parse_fasta_rejects_duplicates_and_junk():
    with pytest.raises(UserError, match="duplicate"):
        seqio.parse_fasta(">a\nMKT\n>a\nAAA\n")
    with pytest.raises(UserError, match="before the first"):
        seqio.parse_fasta("MKT\n>a\nAAA\n")
    with pytest.raises(UserError, match="no FASTA records"):
        seqio.parse_fasta("\n\n")
    with pytest.raises(UserError, match="empty header"):
        seqio.parse_fasta(">\nMKT\n")
    with pytest.raises(UserError, match="no sequence"):
        seqio.parse_fasta(">a\n>b\nMKT\n")


def test_fasta_roundtrip(tmp_path):
    recs = [seqio.Record("x", "note", "M" * 130)]
    p = seqio.write_fasta(tmp_path / "o.fasta", recs)
    back = seqio.read_fasta(p)
    assert back[0].sequence == recs[0].sequence
    assert back[0].id == "x" and back[0].description == "note"
    assert max(len(ln) for ln in p.read_text().splitlines()[1:]) <= 60


def test_read_fasta_dir(tmp_path):
    (tmp_path / "a.fasta").write_text(">a\nMKT\n")
    (tmp_path / "b.fa").write_text(">b\nAAA\n")
    (tmp_path / "notes.txt").write_text("ignored")
    recs = seqio.read_fasta_dir(tmp_path)
    assert [r.id for r in recs] == ["a", "b"]


def test_read_fasta_dir_errors(tmp_path):
    with pytest.raises(UserError, match="no FASTA files"):
        seqio.read_fasta_dir(tmp_path)
    (tmp_path / "a.fasta").write_text(">dup\nMKT\n")
    (tmp_path / "b.fasta").write_text(">dup\nAAA\n")
    with pytest.raises(UserError, match="duplicate"):
        seqio.read_fasta_dir(tmp_path)
