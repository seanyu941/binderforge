from datetime import UTC, datetime

import pytest

from binderforge import ids

pytestmark = pytest.mark.unit


def test_run_id_roundtrip():
    rid = ids.new_run_id(
        "1mkc", now=datetime(2026, 8, 22, 14, 12, 3, tzinfo=UTC), rand="a3f21b9c"
    )
    assert rid == "1mkc_20260822_141203_a3f21b9c"
    assert ids.parse_run_id(rid)["slug"] == "1mkc"
    assert ids.run_suffix(rid) == "a3f21b9c"


def test_same_second_run_ids_do_not_collide():
    now = datetime(2026, 8, 22, 14, 12, 3, tzinfo=UTC)
    seen = {ids.new_run_id("x", now=now) for _ in range(500)}
    assert len(seen) == 500


@pytest.mark.parametrize(
    "label,expected",
    [
        ("1mkc", "1mkc"),
        ("PD-L1", "pd-l1"),
        ("my target/../etc", "my-target-etc"),
        ("  spaces  here ", "spaces-here"),
        ("!!!", "run"),
        ("", "run"),
        ("a" * 80, "a" * 24),
    ],
)
def test_slugify(label, expected):
    assert ids.slugify(label) == expected


def test_slug_never_produces_unsafe_run_id():
    junk = ["../../etc/passwd", "a b;rm -rf /", "unicode-\u00fc\u00f1\u00ee",
            "", "%%%", "-"]
    for label in junk:
        rid = ids.new_run_id(label)
        assert ids.is_safe(rid), rid
        assert "/" not in rid and ".." not in rid
        ids.parse_run_id(rid)  # must still round-trip


def test_candidate_id_roundtrip():
    rid = "1mkc_20260822_141203_a3f21b9c"
    cid = ids.new_candidate_id(rid, seed=7, index=3)
    assert cid == "d_a3f21b9c_s07_003"
    p = ids.parse_candidate_id(cid)
    assert (p["seed"], p["index"], p["rand"]) == (7, 3, "a3f21b9c")


def test_candidate_id_lexical_order_matches_numeric():
    rid = "x_20260822_141203_a3f21b9c"
    got = sorted(ids.new_candidate_id(rid, s, i) for s in (1, 10, 2) for i in (1, 10, 2))
    assert got[0].endswith("s01_001")
    assert got[-1].endswith("s10_010")


def test_bad_ids_rejected():
    with pytest.raises(ValueError):
        ids.parse_run_id("not-a-run-id")
    with pytest.raises(ValueError):
        ids.parse_run_id("")
    with pytest.raises(ValueError):
        ids.parse_candidate_id("d_xxx")
    with pytest.raises(ValueError):
        ids.new_run_id("x", rand="nothex!!")
    with pytest.raises(ValueError):
        ids.new_candidate_id("x_20260822_141203_a3f21b9c", -1, 0)


def test_require_safe():
    assert ids.require_safe("ok_id-1.2")
    for bad in ["../x", "a/b", "a b", "", "a\x00b", "x/../y"]:
        with pytest.raises(ValueError):
            ids.require_safe(bad)


def test_content_key_is_order_and_case_independent():
    a = ids.content_key(["MKT", "AAA"], "v1")
    assert a == ids.content_key(["AAA", "MKT"], "v1")
    assert a == ids.content_key([" aaa ", "mkt"], "v1")
    assert a != ids.content_key(["AAA", "MKT"], "v2")
