import pytest

from binderforge.design import scaffold
from binderforge.errors import UserError
from binderforge.seqio import MUTABLE_TOKEN

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("text,canonical", [
    ("90aa minibinder", "minibinder:len=90"),
    ("minibinder 90aa", "minibinder:len=90"),
    ("90 minibinder", "minibinder:len=90"),
    ("60-120aa minibinder", "minibinder:len=60-120"),
    ("60 - 120 aa minibinder", "minibinder:len=60-120"),
    ("minibinder", "minibinder:len=60-200"),
    ("mini", "minibinder:len=60-200"),
    ("nanobody", "vhh:cdr=default"),
    ("VHH", "vhh:cdr=default"),
    ("single-domain", "vhh:cdr=default"),
    ("scfv", "scfv:framework=trastuzumab"),
    ("antibody", "scfv:framework=trastuzumab"),
    ("scfv from atezolizumab", "scfv:framework=atezolizumab"),
    ("15aa peptide", "peptide:len=15"),
    ("peptide", "peptide:len=10-25"),
])
def test_plain_language_resolves(text, canonical):
    assert scaffold.parse(text).canonical == canonical


def test_case_and_spacing_insensitive():
    a = scaffold.parse("90AA   MiniBinder").canonical
    assert a == scaffold.parse("90aa minibinder").canonical


def test_canonical_form_is_idempotent():
    """Feeding the recorded form back in must give the same scaffold."""
    for text in ["90aa minibinder", "nanobody", "scfv from ocankitug", "15aa peptide",
                 "20-30aa nanobody"]:
        s1 = scaffold.parse(text)
        s2 = scaffold.parse(s1.canonical)
        assert s2.canonical == s1.canonical
        assert s2.template == s1.template
        assert s2.length_ranges == s1.length_ranges


def test_reproducible_sampling():
    s = scaffold.parse("60-120aa minibinder")
    assert s.sample(7) == s.sample(7), "same seed must give the same prompt"
    assert len({s.sample(i) for i in range(20)}) > 1, "seeds must vary"
    assert all(60 <= len(s.sample(i)) <= 120 for i in range(50))


def test_sampling_is_stable_across_processes():
    """Seeded on the canonical string, not on global random state."""
    import random
    random.seed(1234)
    a = scaffold.parse("60-120aa minibinder").sample(3)
    random.seed(9999)
    b = scaffold.parse("60-120aa minibinder").sample(3)
    assert a == b


def test_fixed_length_is_exact():
    s = scaffold.parse("90aa minibinder")
    assert len(s.sample(0)) == 90
    assert s.sample(0) == MUTABLE_TOKEN * 90


def test_antibody_flags():
    assert scaffold.parse("nanobody").is_antibody is True
    assert scaffold.parse("scfv").is_antibody is True
    assert scaffold.parse("90aa minibinder").is_antibody is False
    assert scaffold.parse("15aa peptide").is_antibody is False


def test_vhh_is_single_domain():
    s = scaffold.parse("nanobody")
    assert "lcdr1" not in s.length_ranges, "a VHH has no light chain"
    assert set(s.length_ranges) == {"hcdr1", "hcdr2", "hcdr3"}
    assert "GGGSGGGS" not in s.template, "a VHH has no scFv linker"
    assert s.sample(0).count(MUTABLE_TOKEN) > 0


def test_scfv_has_both_chains():
    s = scaffold.parse("scfv")
    assert {"hcdr1", "hcdr2", "hcdr3", "lcdr1", "lcdr2", "lcdr3"} == set(s.length_ranges)
    assert "GGGSGGGSGGGSGGGS" in s.template


def test_sizing_a_nanobody_sizes_its_cdr3():
    s = scaffold.parse("18-22aa nanobody")
    assert s.length_ranges["hcdr3"] == (18, 22)
    assert s.canonical == "vhh:cdr3=18-22"


def test_explicit_template():
    s = scaffold.parse("template=EVQLV###WGQGTLVTVSS")
    assert s.kind == "custom" and s.canonical.startswith("custom:sha=")
    assert s.sample(0) == s.template


def test_template_from_file(tmp_path):
    p = tmp_path / "s.txt"
    p.write_text("EVQLV###WGQGT\n")
    s = scaffold.parse(f"@{p}")
    assert s.template == "EVQLV###WGQGT"


def test_template_must_have_designable_positions():
    with pytest.raises(UserError, match="no designable positions"):
        scaffold.parse("template=EVQLVWGQGT")


def test_antibody_autodetect_needs_two_motifs():
    assert scaffold.looks_like_antibody("QVQLV###WGQGTLVTVSS") is True
    assert scaffold.looks_like_antibody("AAAA###AAAA") is False


@pytest.mark.parametrize("bad,msg", [
    ("", "empty"),
    ("banana", "could not read scaffold"),
    ("90aa", "could not read scaffold"),
    ("90aa minibinder nonsense", "did not understand"),
    ("90aa 100aa minibinder", "two sizes"),
    ("minibinder nanobody", "two binder kinds"),
    ("5aa minibinder", "outside the supported range"),
    ("9999aa minibinder", "outside the supported range"),
    ("scfv from nosuchframework", "unknown scFv framework"),
    ("90aa minibinder from trastuzumab", "no framework"),
    ("nanobody from llama", "not built in"),
])
def test_bad_input_is_explained(bad, msg):
    with pytest.raises(UserError, match=msg):
        scaffold.parse(bad)


def test_missing_scaffold_file():
    with pytest.raises(UserError, match="no scaffold file"):
        scaffold.parse("@/nonexistent/path.txt")


def test_describe_is_human_readable():
    assert "minibinder:len=90" in scaffold.parse("90aa minibinder").describe()
    assert "hcdr3" in scaffold.parse("nanobody").describe()


def test_vocabulary_lists_everything():
    v = scaffold.vocabulary()
    assert "vhh" in v["kinds"] and "minibinder" in v["kinds"]
    assert "nanobody" in v["aliases"]
    assert "trastuzumab" in v["scfv_frameworks"]


def test_all_templates_are_valid():
    """Every built-in framework must survive its own validator once filled."""
    from binderforge import seqio

    for name in scaffold.SCFV_FRAMEWORKS:
        s = scaffold.build("scfv", framework=name)
        seqio.validate_template(s.sample(0), label=name)
    seqio.validate_template(scaffold.build("vhh").sample(0), label="vhh")
