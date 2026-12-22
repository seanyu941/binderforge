import pandas as pd
import pytest

from binderforge import ids, ledger, seqio
from binderforge.design import emit, planner, scaffold, triage
from binderforge.errors import StateError, UserError
from binderforge.settings import Triage
from binderforge.targets.resolver import Target

pytestmark = pytest.mark.unit

RUN_ID = "1mkc_20260822_141203_a3f21b9c"
TARGET = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 5,
                source="RCSB 1mkc")


# ------------------------------------------------------------------ planner

def test_plan_splits_exactly():
    p = planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("90aa minibinder"),
                             n_designs=500, batch_size=6)
    assert p.n_designs == 500, "must produce exactly what was asked for"
    assert p.n_tasks == 84
    assert p.tasks[-1].batch_size == 500 - 83 * 6


def test_plan_single_design():
    p = planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("nanobody"),
                             n_designs=1, batch_size=6)
    assert p.n_tasks == 1 and p.tasks[0].batch_size == 1


def test_plan_prompts_are_recorded_and_reproducible():
    sc = scaffold.parse("60-120aa minibinder")
    a = planner.plan_designs(run_id=RUN_ID, target=TARGET, scaffold=sc,
                             n_designs=30, batch_size=3)
    b = planner.plan_designs(run_id=RUN_ID, target=TARGET, scaffold=sc,
                             n_designs=30, batch_size=3)
    assert [t.prompt for t in a.tasks] == [t.prompt for t in b.tasks]
    assert len({t.prompt for t in a.tasks}) > 1, "seeds must vary the prompt"
    assert all(seqio.MUTABLE_TOKEN in t.prompt for t in a.tasks)


def test_plan_seeds_are_distinct():
    p = planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("90aa minibinder"),
                             n_designs=40, batch_size=4)
    assert len({t.seed for t in p.tasks}) == p.n_tasks


@pytest.mark.parametrize("n,bs,msg", [
    (0, 6, "at least 1"),
    (-5, 6, "at least 1"),
    (10, 0, "batch-size"),
    (999_999, 6, "guard rail"),
])
def test_plan_rejects_nonsense(n, bs, msg):
    with pytest.raises(UserError, match=msg):
        planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("90aa minibinder"),
                             n_designs=n, batch_size=bs)


def test_plan_force_overrides_guard_rail():
    p = planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("90aa minibinder"),
                             n_designs=25_000, batch_size=50, force=True)
    assert p.n_designs == 25_000


def test_estimate_scales_with_concurrency():
    p = planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("90aa minibinder"),
                             n_designs=480, batch_size=6)
    tight = planner.estimate(p, max_concurrent=1)
    wide = planner.estimate(p, max_concurrent=80)
    assert tight["gpu_hours"] == wide["gpu_hours"], "total GPU work is the same"
    assert wide["wall_clock_hours_if_no_queue"] < tight["wall_clock_hours_if_no_queue"]
    # What GPU time costs is a site fact (test_site_profiles covers Bouchet's
    # "free"); the advice to re-time the first task holds everywhere.
    assert "--minutes-per-task" in wide["note"]


# ------------------------------------------------------------------ ledger

def test_design_plan_roundtrip(tmp_path):
    p = planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("nanobody"),
                             n_designs=12, batch_size=5)
    path = p.write(tmp_path / "plan.json")
    back = ledger.DesignPlan.read(path)
    assert back.n_tasks == p.n_tasks and back.n_designs == p.n_designs
    assert back.tasks[0].prompt == p.tasks[0].prompt
    assert back.task(1).seed == p.tasks[1].seed


def test_design_plan_missing_task_is_explained(tmp_path):
    p = planner.plan_designs(run_id=RUN_ID, target=TARGET,
                             scaffold=scaffold.parse("nanobody"),
                             n_designs=3, batch_size=3)
    with pytest.raises(StateError, match="diverged"):
        p.task(99)


def test_missing_plan_file(tmp_path):
    with pytest.raises(StateError, match="no design plan"):
        ledger.DesignPlan.read(tmp_path / "nope.json")


def test_screen_ledger_roundtrip_and_index(tmp_path):
    cands = [ledger.Candidate(ids.new_candidate_id(RUN_ID, 0, i), "MKT" * 10, "design")
             for i in range(5)]
    lg = ledger.ScreenLedger(RUN_ID, TARGET.id, cands)
    path = lg.write(tmp_path / "candidates.json")
    back = ledger.ScreenLedger.read(path)
    assert back.n == 5
    assert back.at(3).candidate_id == cands[3].candidate_id
    assert set(back.by_id()) == {c.candidate_id for c in cands}


def test_screen_ledger_rejects_duplicate_ids(tmp_path):
    c = ledger.Candidate("dup", "MKT", "design")
    with pytest.raises(UserError, match="duplicate candidate id"):
        ledger.ScreenLedger(RUN_ID, TARGET.id, [c, c]).write(tmp_path / "x.json")


def test_screen_ledger_out_of_range_index(tmp_path):
    lg = ledger.ScreenLedger(RUN_ID, TARGET.id, [ledger.Candidate("a", "M", "design")])
    with pytest.raises(StateError, match="outside"):
        lg.at(5)


def test_missing_outputs_detects_silent_losses():
    cands = [ledger.Candidate(f"c{i}", "MKT", "design") for i in range(5)]
    lg = ledger.ScreenLedger(RUN_ID, TARGET.id, cands)
    missing = ledger.missing_outputs(lg, {"c0", "c1", "c4"})
    assert [c.candidate_id for c in missing] == ["c2", "c3"]


# ------------------------------------------------------------------ triage

def make_rows(n=6, antibody=False, acidic=True):
    """Two critics per candidate: one hero (iptm), one scaling (proxy)."""
    seq = ("DDDEEECCC" if acidic else "KKKRRRHHH") * 4
    rows = []
    for i in range(n):
        cid = ids.new_candidate_id(RUN_ID, 0, i)
        base = dict(candidate_id=cid, binder_sequence=seq, is_antibody=antibody,
                    seed=0, task_id=0)
        rows.append({**base, "critic_name": "ESMFold2-Cutoff2025",
                     "iptm": 0.9 - i * 0.1, "distogram_iptm_proxy": None,
                     "cdr_distogram_iptm_proxy": None})
        rows.append({**base, "critic_name": "ESMFold2-Fast-base300M-step250k",
                     "iptm": None, "distogram_iptm_proxy": 0.8 - i * 0.1,
                     "cdr_distogram_iptm_proxy": 0.7 - i * 0.1})
    return pd.DataFrame(rows)


def test_triage_ranks_and_truncates():
    out = triage.select(make_rows(6), Triage(screen_top=3, apply_pi_filter=False))
    assert len(out) == 3
    assert out.selection_score.is_monotonic_decreasing
    assert out.iloc[0].candidate_id.endswith("_000")


def test_triage_carries_sequence_for_the_emitter():
    out = triage.select(make_rows(3), Triage(apply_pi_filter=False))
    assert "binder_sequence" in out.columns
    assert out.binder_sequence.notna().all()


def test_triage_uses_cdr_proxy_for_antibodies():
    ab = triage.select(make_rows(1, antibody=True), Triage(apply_pi_filter=False))
    mini = triage.select(make_rows(1, antibody=False), Triage(apply_pi_filter=False))
    assert ab.iloc[0].iptm_proxy_score == pytest.approx(0.7)
    assert mini.iloc[0].iptm_proxy_score == pytest.approx(0.8)


def test_pi_filter_drops_basic_minibinders():
    basic = make_rows(4, acidic=False)
    kept = triage.select(basic, Triage(apply_pi_filter=True))
    assert kept.empty, "basic minibinders should fail a pI<6 cutoff"
    assert not triage.select(basic, Triage(apply_pi_filter=False)).empty


def test_antibodies_bypass_the_pi_filter():
    basic_ab = make_rows(4, antibody=True, acidic=False)
    assert not triage.select(basic_ab, Triage(apply_pi_filter=True)).empty


def test_n_critics_is_reported_so_partial_coverage_is_visible():
    out = triage.select(make_rows(2), Triage(apply_pi_filter=False))
    assert (out.n_critics == 2).all()


def test_triage_empty_input():
    empty = pd.DataFrame(columns=list(triage.REQUIRED_COLUMNS))
    assert triage.select(empty, Triage()).empty


def test_triage_missing_columns_is_explicit():
    with pytest.raises(ValueError, match="missing columns"):
        triage.select(pd.DataFrame({"candidate_id": ["a"]}), Triage())


def test_load_task_outputs_skips_dead_tasks(tmp_path):
    good = tmp_path / "task_0000.parquet"
    make_rows(2).to_parquet(good, index=False)
    df = triage.load_task_outputs([good, tmp_path / "task_0001.parquet"])
    assert len(df) == 4, "a missing task file must not be fatal"


# -------------------------------------------------------------------- emit

def test_emit_writes_chunked_fasta(tmp_path):
    cands = [ledger.Candidate(ids.new_candidate_id(RUN_ID, 0, i), "MKT" * 10, "design",
                              design_score=0.5)
             for i in range(250)]
    files = emit.write_candidates(tmp_path, cands, chunk=100)
    assert len(files) == 3, "must chunk, not write one file per candidate"
    recs = seqio.read_fasta_dir(tmp_path)
    assert len(recs) == 250
    assert recs[0].id == cands[0].candidate_id
    assert "score=" in recs[0].description


def test_emit_clears_stale_files(tmp_path):
    emit.write_candidates(tmp_path, [ledger.Candidate("a", "MKT", "design")])
    emit.write_candidates(tmp_path, [ledger.Candidate("b", "AAA", "design")])
    recs = seqio.read_fasta_dir(tmp_path)
    assert [r.id for r in recs] == ["b"], "a rerun must not leave old candidates behind"


def test_emit_empty_selection(tmp_path):
    assert emit.write_candidates(tmp_path, []) == []


def test_candidates_from_selection_roundtrip(tmp_path):
    sel = triage.select(make_rows(4), Triage(apply_pi_filter=False))
    cands = emit.candidates_from_selection(sel)
    assert len(cands) == 4
    assert all(c.source == "design" for c in cands)
    assert cands[0].design_score is not None
    emit.write_candidates(tmp_path, cands)
    assert len(seqio.read_fasta_dir(tmp_path)) == 4


def test_byo_candidates(tmp_path):
    (tmp_path / "a.fasta").write_text(">binder_one\nMKTVRQ\n>binder_two\nAAACCC\n")
    cands = emit.candidates_from_fasta_dir(tmp_path)
    assert [c.candidate_id for c in cands] == ["binder_one", "binder_two"]
    assert all(c.source == "byo" for c in cands)


def test_byo_rejects_unsafe_record_ids(tmp_path):
    (tmp_path / "a.fasta").write_text(">../evil\nMKTVRQ\n")
    with pytest.raises(UserError, match="cannot be used in file paths"):
        emit.candidates_from_fasta_dir(tmp_path)


def test_byo_rejects_bad_residues(tmp_path):
    (tmp_path / "a.fasta").write_text(">b1\nMKTVXZ\n")
    with pytest.raises(UserError, match="non-standard"):
        emit.candidates_from_fasta_dir(tmp_path)


def test_full_design_to_ledger_chain(tmp_path):
    """plan -> task output -> triage -> candidates -> fasta -> ledger, with ids intact."""
    sel = triage.select(make_rows(10), Triage(screen_top=4, apply_pi_filter=False))
    cands = emit.candidates_from_selection(sel)
    emit.write_candidates(tmp_path / "candidates", cands)
    lg = emit.build_ledger(RUN_ID, TARGET.id, cands)
    path = lg.write(tmp_path / "candidates.json")

    back = ledger.ScreenLedger.read(path)
    fasta_ids = [r.id for r in seqio.read_fasta_dir(tmp_path / "candidates")]
    assert fasta_ids == [c.candidate_id for c in back.entries], \
        "array index N must map to FASTA record N"
    for c in back.entries:
        parsed = ids.parse_candidate_id(c.candidate_id)
        assert parsed["rand"] == ids.run_suffix(RUN_ID)
