"""Negative controls: composition-preserving scrambles folded as a null arm.

What a control has to be, to be worth the AF3 time it costs:

* the same length and the same amino-acid multiset as its parent, so a score
  difference cannot be explained by composition -- pI, charge and hydrophobic
  fraction are all held fixed;
* a *different* sequence, since an unshuffled "control" scores like a design
  and silently destroys the comparison;
* reproducible from the run id and the parent id, so a re-run of the same
  triage output yields the same null arm;
* an ordinary candidate everywhere downstream, because a control that is
  handled specially is a control you cannot trust.

Each of those is a test below.
"""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from binderforge.design import controls
from binderforge.ledger import CONTROL_SOURCE, SOURCES, Candidate
from binderforge.units import is_missing

pytestmark = pytest.mark.unit

RUN_ID = "1mkc_20261223_222541_94de72cc"


def _parents(n: int = 3) -> list[Candidate]:
    seqs = ["MKTVRQERLKSIVRILERSKEPVSGAQL",
            "WWYYCCGGAADDEEFFHHIIKKLLMMNN",
            "QPLASTVRENDMKGHIWYFCQPLASTVR"]
    return [Candidate(f"d_94de72cc_s00_{i:03d}", seqs[i % len(seqs)], "design")
            for i in range(n)]


# --------------------------------------------------------------- the shuffle


def test_a_scramble_preserves_length_and_composition():
    parent = _parents(1)[0]
    out = controls.scramble(parent.sequence, seed=1234)
    assert out is not None
    assert len(out) == len(parent.sequence)
    assert Counter(out) == Counter(parent.sequence), \
        "same multiset: pI, charge and hydrophobic fraction must not move"


def test_a_scramble_is_not_the_parent():
    """An unshuffled control would score like a design and look like a null."""
    parent = _parents(1)[0]
    for seed in range(50):
        assert controls.scramble(parent.sequence, seed=seed) != parent.sequence


def test_a_single_residue_sequence_has_no_control():
    """'AAAA' has only itself as a permutation. Returning it would be a lie,
    so the caller is told there is none."""
    assert controls.scramble("AAAAAAAA", seed=1) is None
    assert controls.scramble("A", seed=1) is None


def test_two_distinct_residues_are_enough():
    out = controls.scramble("AB", seed=7)
    assert out == "BA"


def test_the_same_inputs_give_the_same_scramble():
    seq = _parents(1)[0].sequence
    assert controls.scramble(seq, seed=99) == controls.scramble(seq, seed=99)


def test_different_seeds_give_different_scrambles():
    seq = _parents(1)[0].sequence
    outs = {controls.scramble(seq, seed=s) for s in range(20)}
    assert len(outs) > 1, "a seed that changes nothing is not a seed"


# ------------------------------------------------------------- the candidates


def test_controls_are_built_one_per_parent_in_order():
    made, notes = controls.make_controls(_parents(3), 3, run_id=RUN_ID)
    assert notes == []
    assert [c.control_of for c in made] == [p.candidate_id for p in _parents(3)]


def test_controls_cycle_when_more_are_asked_for_than_there_are_parents():
    """Spread across the selection rather than piling onto one design."""
    made, _ = controls.make_controls(_parents(2), 5, run_id=RUN_ID)
    assert len(made) == 5
    assert Counter(c.control_of for c in made) == {
        "d_94de72cc_s00_000": 3, "d_94de72cc_s00_001": 2}


def test_control_ids_are_unique_and_cannot_be_confused_with_a_design():
    """scoring matches AF3 output paths against known candidate ids by
    substring, so a control id that contained a design id -- say
    d_..._000_ctrl -- could be attributed to the wrong candidate."""
    made, _ = controls.make_controls(_parents(3), 6, run_id=RUN_ID)
    ids = [c.candidate_id for c in made]
    assert len(set(ids)) == len(ids)
    for cid in ids:
        assert cid.startswith("c_")
        for parent in _parents(3):
            assert parent.candidate_id not in cid
            assert cid not in parent.candidate_id


def test_a_control_carries_the_source_the_record_accepts():
    made, _ = controls.make_controls(_parents(1), 1, run_id=RUN_ID)
    assert made[0].source == CONTROL_SOURCE
    assert CONTROL_SOURCE in SOURCES, \
        "the ledger must accept what the control builder writes"


def test_a_control_records_its_seed():
    made, _ = controls.make_controls(_parents(1), 1, run_id=RUN_ID)
    assert isinstance(made[0].seed, int)


def test_controls_are_reproducible_across_calls():
    a, _ = controls.make_controls(_parents(3), 4, run_id=RUN_ID)
    b, _ = controls.make_controls(_parents(3), 4, run_id=RUN_ID)
    assert [c.sequence for c in a] == [c.sequence for c in b]
    assert [c.candidate_id for c in a] == [c.candidate_id for c in b]


def test_two_runs_do_not_share_a_scramble():
    """The same design selected twice must not yield the same control, or two
    runs would look like better agreement than they are."""
    other = "1mkc_20261224_090000_ffffffff"
    a, _ = controls.make_controls(_parents(1), 1, run_id=RUN_ID)
    b, _ = controls.make_controls(_parents(1), 1, run_id=other)
    assert a[0].sequence != b[0].sequence


def test_every_control_preserves_its_own_parents_composition():
    parents = _parents(3)
    by_id = {p.candidate_id: p for p in parents}
    made, _ = controls.make_controls(parents, 6, run_id=RUN_ID)
    for c in made:
        assert Counter(c.sequence) == Counter(by_id[c.control_of].sequence), c.candidate_id


def test_a_skipped_parent_does_not_cost_a_control():
    """Asking for 3 must give 3 even when one parent cannot be scrambled."""
    parents = [*_parents(2), Candidate("d_94de72cc_s00_099", "AAAAAAAA", "design")]
    made, notes = controls.make_controls(parents, 3, run_id=RUN_ID)
    assert len(made) == 3
    assert any("no distinct permutation" in n for n in notes)
    assert "d_94de72cc_s00_099" not in {c.control_of for c in made}


def test_no_parent_can_be_scrambled_at_all():
    parents = [Candidate("d_94de72cc_s00_000", "AAAA", "design")]
    made, notes = controls.make_controls(parents, 2, run_id=RUN_ID)
    assert made == []
    assert notes, "a silently empty control arm is worse than none"


def test_asking_for_none_builds_none():
    assert controls.make_controls(_parents(3), 0, run_id=RUN_ID) == ([], [])
    assert controls.make_controls([], 5, run_id=RUN_ID) == ([], [])


# ------------------------------------------------------- through the pipeline
# The array is sized at submit time, before triage has produced any sequence to
# scramble, so the room for the controls has to be reserved there. If it is
# not, the controls are built and then have no array task to run in.


def test_the_fold_array_reserves_room_for_the_controls(tmp_path, monkeypatch):
    from binderforge import pipeline
    from binderforge.settings import Settings
    from binderforge.targets.resolver import Target

    class Recording:
        name = "recording"

        def __init__(self):
            self.specs = []

        def submit(self, spec):
            from binderforge.schedulers.protocol import SubmittedJob

            self.specs.append(spec)
            n = (spec.array[1] - spec.array[0] + 1) if spec.array else 1
            return SubmittedJob(job_id=f"r{len(self.specs)}", name=spec.name, n_tasks=n)

        def preflight(self):
            return []

    target = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                    source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)
    settings = Settings.load(site="local").with_overrides(
        paths={"root": tmp_path / "root"}, cluster={"provider": "path"})

    from pathlib import Path

    from binderforge.design.scaffold import parse as parse_scaffold

    def submit(n_controls):
        return pipeline.submit(
            pipeline.RunRequest(target=target, scaffold=parse_scaffold("90aa minibinder"),
                                n_designs=8, screen_top=4, n_controls=n_controls),
            settings, Recording(), jobs_dir=Path(__file__).resolve().parents[1] / "jobs")

    plain = submit(0)
    withc = submit(3)
    assert plain.n_candidates_expected == 4
    assert withc.n_candidates_expected == 7, \
        "4 designs + 3 controls, or the controls have nowhere to run"
    assert withc.n_controls == 3
    assert withc.to_dict()["n_controls"] == 3, "the manifest must record the arm"


def test_the_contract_carries_the_control_count(tmp_path):
    """Triage reads N_CONTROLS from the contract, written once at submit."""
    from binderforge.records import CONTRACTS

    assert "N_CONTROLS" in CONTRACTS["design.env"].model_fields


def test_supplied_candidates_get_controls_at_submit_time(tmp_path):
    """--candidates skips triage entirely, so its controls cannot be built
    there. The sequences are already in hand, so they are built at submit."""
    from pathlib import Path

    from binderforge import pipeline, runs
    from binderforge.ledger import ScreenLedger
    from binderforge.schedulers.protocol import SubmittedJob
    from binderforge.settings import Settings
    from binderforge.targets.resolver import Target

    class Recording:
        name = "recording"

        def submit(self, spec):
            return SubmittedJob(job_id="r1", name=spec.name, n_tasks=1)

        def preflight(self):
            return []

    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    (cand_dir / "mine.fasta").write_text(
        ">one\nDDEECCGGAAWWYY\n>two\nEEDDCCGGAAWWYY\n", encoding="utf-8")
    for d in ("db", "model"):
        (tmp_path / d).mkdir()

    result = pipeline.submit(
        pipeline.RunRequest(
            target=Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                          source="RCSB 1mkc", pdb_id="1mkc", entity_id=1),
            candidates_dir=cand_dir, n_controls=2),
        Settings.load(site="local").with_overrides(
            paths={"root": tmp_path / "root", "af3_db_dir": tmp_path / "db",
                   "af3_model_dir": tmp_path / "model"},
            cluster={"provider": "path"}),
        Recording(), jobs_dir=Path(__file__).resolve().parents[1] / "jobs")

    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    led = ScreenLedger.read(rd.screen_ledger_path)
    assert result.n_candidates_expected == 4, "2 supplied + 2 controls"
    sources = [e.source for e in led.entries]
    assert sources == ["byo", "byo", CONTROL_SOURCE, CONTROL_SOURCE], \
        "controls are appended, so a supplied candidate keeps its array index"
    for entry in led.entries[2:]:
        parent = next(e for e in led.entries if e.candidate_id == entry.control_of)
        assert Counter(entry.sequence) == Counter(parent.sequence)


def test_results_report_the_arms_separately():
    """The plan's acceptance: a report distinguishes designs from controls."""
    import pandas as pd

    from binderforge.api.service import _summarise_arms

    df = pd.DataFrame({
        "candidate_id": ["d_x_s00_000", "d_x_s00_001", "c_x_000", "c_x_001"],
        "source": ["design", "design", CONTROL_SOURCE, CONTROL_SOURCE],
        "interface_iptm": [0.47, 0.31, 0.12, 0.08],
        "min_pae_interface": [3.7, 8.1, 19.0, 22.5],
    })
    arms = {a["source"]: a for a in _summarise_arms(df)}
    assert set(arms) == {"design", CONTROL_SOURCE}
    assert arms["design"]["n"] == 2
    assert arms["design"]["best_interface_iptm"] == 0.47
    assert arms[CONTROL_SOURCE]["best_interface_iptm"] == 0.12
    # Best for an error metric is the SMALLEST, not the largest.
    assert arms["design"]["best_min_pae_interface"] == 3.7
    assert arms[CONTROL_SOURCE]["best_min_pae_interface"] == 19.0


def test_one_arm_is_not_summarised():
    """A comparison of one thing against nothing is noise in the output."""
    import pandas as pd

    from binderforge.api.service import _summarise_arms

    df = pd.DataFrame({"source": ["design"] * 3, "interface_iptm": [0.4, 0.3, 0.2]})
    assert _summarise_arms(df) == []


# ------------------------------------------------- the control link in results

def test_scores_carry_the_parent_of_each_control():
    """A control is only interpretable next to the design it scrambles.

    `source` supports comparing arm medians, which is the weaker claim. The
    paired comparison -- this design against its own scramble, same length and
    same composition -- needs the link, and needs it in the table people read
    rather than only in screen/candidates.json.
    """
    import json

    from binderforge.fold import scoring
    from binderforge.ledger import Candidate, ScreenLedger

    parent = Candidate(candidate_id="d_abc12345_s00_000", sequence="DEADBEEF",
                       source="design", seed=0)
    control = Candidate(candidate_id="c_abc12345_000", sequence="EDBAEFDB",
                        source="control-scramble", seed=0,
                        control_of="d_abc12345_s00_000")
    ledger = ScreenLedger(run_id="r_abc12345", target_id="t",
                          entries=[parent, control])

    with tempfile.TemporaryDirectory() as tmp:
        fold = Path(tmp)
        for cid, iptm in ((parent.candidate_id, 0.54), (control.candidate_id, 0.08)):
            d = fold / cid
            d.mkdir(parents=True)
            (d / f"{cid}_summary_confidences.json").write_text(json.dumps(
                {"ranking_score": iptm, "iptm": iptm,
                 "chain_pair_iptm": [[0.9, iptm], [iptm, 0.9]]}))
        scores, _failures = scoring.collect(fold, ledger)

    assert "control_of" in scores.columns, (
        "scores.csv must say which design each control was scrambled from"
    )
    by_id = scores.set_index("candidate_id")["control_of"].to_dict()
    assert by_id["c_abc12345_000"] == "d_abc12345_s00_000"
    # is_missing, not `is None`: this column is string-or-absent, and pandas
    # represents the absent half as NaN or None depending on the inferred
    # dtype and the pandas version. It reaches a CSV as an empty cell either
    # way, which is what a reader has to handle.
    assert is_missing(by_id["d_abc12345_s00_000"]), "a design is nobody's control"


def test_the_control_link_survives_ranking():
    """rank() reorders and truncates; the column must come through intact."""
    from binderforge.fold import scoring

    df = pd.DataFrame([
        {"candidate_id": "d_1", "interface_iptm": 0.5, "control_of": None},
        {"candidate_id": "c_1", "interface_iptm": 0.1, "control_of": "d_1"},
    ])
    ranked = scoring.rank(df, sort_by="interface_iptm")
    assert list(ranked["candidate_id"]) == ["d_1", "c_1"], "best first"
    linked = list(ranked["control_of"])
    assert is_missing(linked[0]) and linked[1] == "d_1"
