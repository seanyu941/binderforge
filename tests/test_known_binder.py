"""The positive control: a binder already known to bind this target.

The scrambles answer "is this score better than noise?". They cannot answer
"could this run have recognised a binder at all?" -- and if the answer to the
second question is no, the first one is meaningless. A design arm beating the
scrambles when AF3 scored *everything* on this target poorly looks exactly
like success.

So the positive arm has to hold, and these are the properties it rests on:

* every route to a sequence resolves, and the structured routes are tried
  before the bare-sequence guess, because several of them are spellable in
  residue letters;
* it occupies a fold array slot reserved at submit, like a scramble, since
  the array is sized before triage runs;
* its candidate id cannot be confused with a design's or a control's, because
  scoring matches AF3 output paths by substring;
* it is counted as itself -- not folded into the control count -- wherever a
  run reports its arms.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from binderforge.design import known_binder as kb
from binderforge.errors import NotFoundError, UserError
from binderforge.ledger import KNOWN_SOURCE, SOURCES
from test_resolver import MIDKINE, fake_rcsb

pytestmark = pytest.mark.unit

RUN_ID = "1mkc_20261226_101500_94de72cc"
JOBS = Path(__file__).resolve().parents[1] / "jobs"
#: A real anti-PD-1 heavy-chain opening; long enough to pass the bare-sequence
#: floor and composed only of canonical residues.
BINDER = "QVQLVQSGAEVKKPGASVKVSCKASGYTFTNYYMYWVRQAPGQGLEWMG"


# ------------------------------------------------------------------ routes

def test_a_bare_sequence_is_accepted():
    out = kb.resolve_known_binder(BINDER)
    assert out.sequence == BINDER
    assert out.source == "user sequence"
    assert out.pdb_id is None, "a pasted sequence has no provenance to claim"


def test_a_bare_sequence_is_normalised():
    out = kb.resolve_known_binder("  qvqlvqsgaevkkpgas\n")
    assert out.sequence == "QVQLVQSGAEVKKPGAS"


def test_a_labelled_sequence_keeps_its_label():
    out = kb.resolve_known_binder(f"pembro={BINDER}")
    assert out.sequence == BINDER
    assert out.label == "pembro", "the '=' form is a target spec, not a sequence"


def test_a_fasta_path_is_read(tmp_path):
    p = tmp_path / "binder.fasta"
    p.write_text(f">pembro heavy\n{BINDER}\n", encoding="utf-8")
    out = kb.resolve_known_binder(str(p))
    assert out.sequence == BINDER


def test_a_pdb_entity_carries_its_provenance():
    out = kb.resolve_known_binder("1mkc:1", fetch=fake_rcsb())
    assert out.sequence == MIDKINE
    assert out.pdb_id == "1mkc"
    assert out.entity_id == 1
    assert out.description == "Midkine"
    assert "1mkc" in out.source.lower()


def test_an_unknown_pdb_entry_is_an_error():
    def fetch(url):
        raise NotFoundError("no such entry")

    with pytest.raises(NotFoundError):
        kb.resolve_known_binder("9zzz", fetch=fetch)


# The bare-sequence guess is the last resort, not the first, because an alias
# can be spelled in residue letters. If the order were reversed an alias table
# that grew a name like ALLELE would start folding its own name as a peptide,
# silently and with no way to notice from the output.

def test_an_alias_wins_over_the_bare_sequence_guess(monkeypatch):
    from binderforge.targets import aliases

    monkeypatch.setattr(aliases, "lookup",
                        lambda name: "1mkc" if name.upper() == "ALLELE" else None)
    assert not kb._looks_like_bare_sequence("ALLELE")
    assert not kb._looks_like_bare_sequence("allele")


def test_a_pdb_id_is_never_a_sequence():
    # No PDB id can be spelled in residues (they start with a digit), but the
    # check is asserted anyway: it is the one that must not be dropped.
    assert not kb._looks_like_bare_sequence("1mkc")
    assert not kb._looks_like_bare_sequence("1mkc:2")


def test_an_existing_file_is_never_a_sequence(tmp_path, monkeypatch):
    p = tmp_path / "WYCGAK"          # six valid residues, and a real file
    p.write_text(f">x\n{BINDER}\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert not kb._looks_like_bare_sequence("WYCGAK")


@pytest.mark.parametrize("spec", ["", "   ", None])
def test_an_empty_spec_is_an_error(spec):
    with pytest.raises(UserError):
        kb.resolve_known_binder(spec)


def test_hotspots_are_refused():
    """'@' selects an epitope on the target. A binder has none to select, so
    accepting it silently would resolve something the user did not ask for."""
    with pytest.raises(UserError, match="hotspot"):
        kb.resolve_known_binder("1mkc@A56")


def test_a_whole_receptor_is_not_a_binder():
    with pytest.raises(UserError):
        kb.resolve_known_binder("huge=" + "ACDEFGHIKLMNPQRSTVWY" * 40)


def test_a_nonsense_sequence_is_an_error():
    with pytest.raises(UserError):
        kb.resolve_known_binder("pembro=QVQLBBBJJJZZZXXX")


# ------------------------------------------------------------- the record

def test_the_record_round_trips(tmp_path):
    out = kb.resolve_known_binder("1mkc:1", fetch=fake_rcsb())
    p = out.write(tmp_path / "known_binder.json")
    back = kb.KnownBinder.read(p)
    assert back == out, "triage reads this file; it must survive the trip"
    assert back.length == len(MIDKINE)


def test_the_summary_says_what_was_folded():
    out = kb.resolve_known_binder(BINDER)
    s = out.summary()
    assert str(len(BINDER)) in s and "aa" in s


# ------------------------------------------------------------- warnings

def test_a_peptide_is_flagged():
    out = kb.resolve_known_binder("short=WYCGAKDEF")
    assert any("peptide" in w for w in kb.warnings_for(out, target_length=120))


def test_a_binder_longer_than_its_target_is_flagged():
    """The common mistake: entity 1 of a complex is usually the target."""
    out = kb.resolve_known_binder("1mkc:1", fetch=fake_rcsb())
    ws = kb.warnings_for(out, target_length=40)
    assert any("longer than the target" in w for w in ws)


def test_an_ordinary_binder_warns_about_nothing():
    out = kb.resolve_known_binder(BINDER)
    assert kb.warnings_for(out, target_length=120) == []


# ------------------------------------------------------------ the candidate

def test_the_candidate_carries_a_source_the_ledger_accepts():
    c = kb.as_candidate(kb.resolve_known_binder(BINDER), RUN_ID)
    assert c.source == KNOWN_SOURCE
    assert KNOWN_SOURCE in SOURCES


def test_the_candidate_id_cannot_be_confused_with_any_other_arm():
    """``scoring`` finds a candidate id inside an AF3 output path by substring,
    so an id that contains another arm's -- or is contained by one -- would
    attribute a fold to the wrong arm."""
    from binderforge.design import controls
    from binderforge.ledger import Candidate

    designs = [Candidate(f"d_94de72cc_s00_{i:03d}", BINDER, "design")
               for i in range(4)]
    made, _ = controls.make_controls(designs, 2, run_id=RUN_ID)
    k = kb.as_candidate(kb.resolve_known_binder(BINDER), RUN_ID)

    ids = [c.candidate_id for c in (*designs, *made, k)]
    assert len(set(ids)) == len(ids)
    for other in ids:
        if other == k.candidate_id:
            continue
        assert k.candidate_id not in other
        assert other not in k.candidate_id


def test_the_candidate_has_no_design_score():
    """A known binder was never triaged. A number there would invite a
    comparison with the designs' selection scores that means nothing."""
    c = kb.as_candidate(kb.resolve_known_binder(BINDER), RUN_ID)
    assert c.design_score is None
    assert c.control_of is None


# ------------------------------------------------------------ at submit time

class _Recording:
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


def _target():
    from binderforge.targets.resolver import Target

    return Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                  source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)


def test_the_fold_array_reserves_a_slot_for_the_positive_control(tmp_path):
    """The array is sized before triage runs, so the slot has to be reserved
    at submit -- otherwise the control is built with nowhere to fold."""
    from binderforge import pipeline
    from binderforge.design.scaffold import parse as parse_scaffold
    from binderforge.settings import Settings

    settings = Settings.load(site="local").with_overrides(
        paths={"root": tmp_path / "root"}, cluster={"provider": "path"})

    def submit(**kw):
        return pipeline.submit(
            pipeline.RunRequest(target=_target(),
                                scaffold=parse_scaffold("90aa minibinder"),
                                n_designs=8, screen_top=4, **kw),
            settings, _Recording(), jobs_dir=JOBS)

    plain = submit()
    both = submit(n_controls=3, known_binder=kb.resolve_known_binder(BINDER))

    assert plain.n_candidates_expected == 4
    assert plain.n_known == 0
    assert both.n_candidates_expected == 8, "4 designs + 3 scrambles + 1 binder"
    assert both.n_known == 1
    assert both.to_dict()["n_known"] == 1, "the run record must name the arm"


def test_the_contract_carries_the_positive_control_count():
    """Triage reads N_KNOWN from the contract, written once at submit."""
    from binderforge.records import CONTRACTS

    assert "N_KNOWN" in CONTRACTS["design.env"].model_fields


def test_the_record_is_written_where_triage_looks_for_it(tmp_path):
    from binderforge import pipeline, runs
    from binderforge.design.scaffold import parse as parse_scaffold
    from binderforge.settings import Settings

    binder = kb.resolve_known_binder("1mkc:1", fetch=fake_rcsb())
    result = pipeline.submit(
        pipeline.RunRequest(target=_target(),
                            scaffold=parse_scaffold("90aa minibinder"),
                            n_designs=8, screen_top=4, known_binder=binder),
        Settings.load(site="local").with_overrides(
            paths={"root": tmp_path / "root"}, cluster={"provider": "path"}),
        _Recording(), jobs_dir=JOBS)

    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    assert rd.known_binder_path.exists()
    assert kb.KnownBinder.read(rd.known_binder_path).sequence == MIDKINE


def test_the_warnings_reach_the_user_before_the_run_is_queued(tmp_path):
    from binderforge import pipeline
    from binderforge.design.scaffold import parse as parse_scaffold
    from binderforge.settings import Settings

    result = pipeline.submit(
        pipeline.RunRequest(target=_target(),
                            scaffold=parse_scaffold("90aa minibinder"),
                            n_designs=8, screen_top=4,
                            known_binder=kb.resolve_known_binder("short=WYCGAKDEF")),
        Settings.load(site="local").with_overrides(
            paths={"root": tmp_path / "root"}, cluster={"provider": "path"}),
        _Recording(), jobs_dir=JOBS)
    assert any("peptide" in w for w in result.warnings)


def test_supplied_candidates_get_the_positive_control_at_submit_time(tmp_path):
    """--candidates skips triage, so the arm cannot be appended there."""
    from binderforge import pipeline, runs
    from binderforge.ledger import ScreenLedger
    from binderforge.settings import Settings

    cand_dir = tmp_path / "cands"
    cand_dir.mkdir()
    (cand_dir / "mine.fasta").write_text(
        ">one\nDDEECCGGAAWWYY\n>two\nEEDDCCGGAAWWYY\n", encoding="utf-8")
    for d in ("db", "model"):
        (tmp_path / d).mkdir()

    result = pipeline.submit(
        pipeline.RunRequest(target=_target(), candidates_dir=cand_dir, n_controls=2,
                            known_binder=kb.resolve_known_binder(BINDER)),
        Settings.load(site="local").with_overrides(
            paths={"root": tmp_path / "root", "af3_db_dir": tmp_path / "db",
                   "af3_model_dir": tmp_path / "model"},
            cluster={"provider": "path"}),
        _Recording(), jobs_dir=JOBS)

    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    sources = [e.source for e in ScreenLedger.read(rd.screen_ledger_path).entries]
    assert sources == ["byo", "byo", "control-scramble", "control-scramble",
                       KNOWN_SOURCE], \
        "the positive control goes last, so nothing else loses its array index"
    assert result.n_candidates_expected == 5


# ----------------------------------------------------------------- reading

def test_a_run_reports_three_arms_separately():
    import pandas as pd

    from binderforge.api.service import _summarise_arms

    df = pd.DataFrame([
        {"source": "design", "interface_iptm": 0.54},
        {"source": "design", "interface_iptm": 0.27},
        {"source": "control-scramble", "interface_iptm": 0.08},
        {"source": KNOWN_SOURCE, "interface_iptm": 0.71},
    ])
    arms = {a["source"]: a for a in _summarise_arms(df)}
    assert set(arms) == {"design", "control-scramble", KNOWN_SOURCE}
    assert arms[KNOWN_SOURCE]["n"] == 1
    assert arms[KNOWN_SOURCE]["best_interface_iptm"] == pytest.approx(0.71)


# ------------------------------------------------------------- through triage
# Triage is where the designed arm, the null arm and the positive arm are
# finally put in one ledger. Everything above is a unit; this runs the real
# stage-4 entrypoint over a real submit, because the three arms only have to
# agree with each other here.


def _run_through_triage(tmp_path, *, n_controls, known_binder):
    import pandas as pd

    from binderforge import pipeline, runs
    from binderforge.design import triage_cli
    from binderforge.design.scaffold import parse as parse_scaffold
    from binderforge.ids import new_candidate_id
    from binderforge.ledger import DesignPlan
    from binderforge.settings import Settings

    result = pipeline.submit(
        pipeline.RunRequest(target=_target(),
                            scaffold=parse_scaffold("90aa minibinder"),
                            n_designs=6, screen_top=3, n_controls=n_controls,
                            known_binder=known_binder),
        Settings.load(site="local").with_overrides(
            paths={"root": tmp_path / "root"}, cluster={"provider": "path"}),
        _Recording(), jobs_dir=JOBS)

    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    plan = DesignPlan.read(rd.design_plan_path)
    # One acidic design per planned candidate, two critics each, so selection
    # has something real to rank and the pI filter keeps everything.
    rows = []
    for t in plan.tasks:
        for i in range(t.batch_size):
            cid = new_candidate_id(rd.run_id, t.seed, i)
            for critic, iptm in (("ESMFold2-hero", 0.5 + 0.01 * i), ("ESMC-Fast-base", 0.4)):
                rows.append({"candidate_id": cid, "task_id": t.task_id,
                             "binder_sequence": "DDEECCGGAAWWYYDDEECCGGAAWWYY",
                             "critic_name": critic, "iptm": iptm,
                             "plddt": 80.0, "seed": t.seed, "is_antibody": False})
    df = pd.DataFrame(rows)
    for t in plan.tasks:
        out = rd.task_parquet(t.task_id)
        out.parent.mkdir(parents=True, exist_ok=True)
        df[df["task_id"] == t.task_id].to_parquet(out, index=False)

    assert triage_cli.main(["--run-dir", str(rd.path)]) == 0
    summary = json.loads((rd.results_dir / "triage_summary.json").read_text())
    return rd, summary


def test_triage_appends_the_positive_control_after_the_other_arms(tmp_path):
    from binderforge.ledger import ScreenLedger

    rd, _ = _run_through_triage(
        tmp_path, n_controls=2, known_binder=kb.resolve_known_binder(BINDER))

    sources = [e.source for e in ScreenLedger.read(rd.screen_ledger_path).entries]
    assert sources == ["design"] * 3 + ["control-scramble"] * 2 + [KNOWN_SOURCE], \
        "designs then scrambles then the binder: everything keeps its index"
    assert len(sources) == 6, \
        "and that is exactly the array the submit path sized"


def test_triage_counts_the_arms_apart(tmp_path):
    """``n_controls`` in the summary is the null arm's size. Counting the
    positive control there would overstate the null and understate the
    positive, in the one file that says how the arms were built."""
    _, summary = _run_through_triage(
        tmp_path, n_controls=2, known_binder=kb.resolve_known_binder(BINDER))
    assert summary["n_selected"] == 3
    assert summary["n_controls"] == 2
    assert summary["n_known"] == 1


def test_triage_without_a_positive_control_is_unchanged(tmp_path):
    from binderforge.ledger import ScreenLedger

    rd, summary = _run_through_triage(tmp_path, n_controls=2, known_binder=None)
    sources = [e.source for e in ScreenLedger.read(rd.screen_ledger_path).entries]
    assert KNOWN_SOURCE not in sources
    assert summary["n_known"] == 0
    assert summary["n_controls"] == 2


def test_the_positive_control_folds_without_any_designs(tmp_path):
    """--candidates and no controls: the arm still has to arrive."""
    from binderforge.ledger import ScreenLedger

    rd, summary = _run_through_triage(
        tmp_path, n_controls=0, known_binder=kb.resolve_known_binder(BINDER))
    led = ScreenLedger.read(rd.screen_ledger_path)
    assert led.entries[-1].source == KNOWN_SOURCE
    assert led.entries[-1].sequence == BINDER
    assert summary["n_controls"] == 0 and summary["n_known"] == 1
