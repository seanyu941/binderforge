import pytest

from binderforge.stages import (
    EDGES,
    ENVIRONMENT,
    SCRIPTS,
    Stage,
    all_stages,
    build_plan,
    parse_stage,
)

pytestmark = pytest.mark.unit


def test_stage_numbers_are_sequential():
    assert [s.number for s in all_stages()] == list(range(1, 8))


def test_every_stage_has_a_script_and_an_environment():
    for s in all_stages():
        assert s in SCRIPTS and s in ENVIRONMENT
    assert len(set(SCRIPTS.values())) == len(SCRIPTS), "script names must be unique"


def test_only_design_needs_the_torch_environment():
    heavy = [s for s, e in ENVIRONMENT.items() if e == "design"]
    assert heavy == [Stage.DESIGN]


def test_default_plan_is_the_full_pipeline_minus_apo():
    p = build_plan()
    assert p.includes(Stage.DESIGN) and p.includes(Stage.FOLD) and p.includes(Stage.SCORE)
    assert not p.includes(Stage.APO), "apo is a GPU job nobody reads during a screen"
    assert "not requested" in p.skipped[Stage.APO]


def test_design_depends_on_nothing_and_runs_concurrently_with_msa():
    """ESMFold2 is a language-model folder and uses no alignment, so design
    must not wait behind a multi-hour MSA."""
    p = build_plan(apo=True)
    assert p.dependencies(Stage.DESIGN) == []
    assert p.includes(Stage.MSA) and p.includes(Stage.DESIGN)


def test_score_tolerates_partial_fold_failure():
    p = build_plan()
    edge = next(iter(p.dependencies(Stage.SCORE)))
    assert edge.upstream is Stage.FOLD
    assert edge.require_success is False, "2 dead tasks must not hide 126 good results"


def test_triage_tolerates_partial_design_failure():
    p = build_plan()
    edge = next(iter(p.dependencies(Stage.TRIAGE)))
    assert edge.require_success is False


def test_prepare_requires_both_msa_and_triage():
    p = build_plan()
    deps = {e.upstream for e in p.dependencies(Stage.PREPARE)}
    assert deps == {Stage.MSA, Stage.TRIAGE}


def test_byo_candidates_skips_design_and_triage():
    p = build_plan(design=False)
    assert not p.includes(Stage.DESIGN) and not p.includes(Stage.TRIAGE)
    assert p.includes(Stage.PREPARE) and p.includes(Stage.FOLD)
    deps = {e.upstream for e in p.dependencies(Stage.PREPARE)}
    assert deps == {Stage.MSA}


def test_no_validation_skips_the_msa_too():
    """Nothing in a design-only run reads an alignment."""
    p = build_plan(validate=False)
    assert p.stages == (Stage.DESIGN, Stage.TRIAGE)
    for s in (Stage.MSA, Stage.PREPARE, Stage.FOLD, Stage.SCORE):
        assert not p.includes(s)


def test_no_design_no_validation_skips_msa_too():
    p = build_plan(design=False, validate=False)
    assert p.stages == ()


def test_stop_after():
    p = build_plan(stop_after=Stage.DESIGN)
    assert p.includes(Stage.DESIGN)
    assert not p.includes(Stage.TRIAGE)
    assert "--stop-after design" in p.skipped[Stage.TRIAGE]


def test_stop_after_score_is_a_noop():
    assert build_plan(stop_after=Stage.SCORE).stages == build_plan().stages


def test_dependency_bypass_keeps_weakest_requirement():
    """Skipping a tolerant edge must not silently strengthen it to afterok."""
    p = build_plan(design=True, validate=True, stop_after=None)
    # Force a bypass by removing TRIAGE from the plan artificially.
    from binderforge.stages import Plan

    reduced = Plan(stages=tuple(s for s in p.stages if s is not Stage.TRIAGE))
    deps = {e.upstream: e for e in reduced.dependencies(Stage.PREPARE)}
    assert Stage.DESIGN in deps
    assert deps[Stage.DESIGN].require_success is False


def test_describe_mentions_every_stage():
    lines = "\n".join(build_plan().describe())
    for s in all_stages():
        assert s.value in lines


def test_parse_stage():
    assert parse_stage("DESIGN") is Stage.DESIGN
    assert parse_stage(" fold ") is Stage.FOLD
    with pytest.raises(ValueError, match="unknown stage"):
        parse_stage("nonsense")


def test_graph_is_acyclic_and_forward():
    for e in EDGES:
        assert e.upstream.number < e.downstream.number, f"{e} goes backwards"


def test_msa_cache_hit_is_recorded_but_stage_remains():
    p = build_plan(have_msa=True)
    assert p.includes(Stage.MSA)
    assert "cache hit" in p.skipped[Stage.MSA]
