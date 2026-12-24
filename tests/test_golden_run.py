"""The golden run: stage 3 and stage 4 against a committed expected table.

What it protects. Triage is the narrow end of the funnel -- it decides which
designs are worth AF3's time, and AF3 is where the money goes. A change that
shifts which candidates it selects, or the order it ranks them in, changes
every downstream result, and nothing else in the suite would notice: the unit
tests check the pieces against hand-written frames, and the end-to-end test
stubs stage 3 out entirely with a formula of its own.

So this test runs the *shipped* stage 3 worker, the *shipped* parquet writer
and the *shipped* triage CLI over a fixed input, and compares the result with
``tests/golden/design_triage.csv``, which is committed. If the table moves,
this test fails, and the diff is the review: either the change was intended
and the golden file is regenerated in the same commit with the reason in the
message, or something was broken.

What it costs: no GPU, no AF3, no model weights, no licensed parameters, two
subprocesses and a fraction of a second. The design engine is the stub at
``tests/stubs/design/stub_engine.py``, reached through the ``DESIGN_ENGINE``
contract value exactly as a real site would reach its own engine.

Regenerating, when a change to triage is deliberate::

    python -m pytest tests/test_golden_run.py --regenerate-golden

Tolerances, and why they differ by column:

* ``candidate_id`` membership and order: **exact**. This is the thing the
  test exists to pin, and it is discrete -- "nearly the same five candidates"
  is not a meaningful statement.
* ``selection_score`` and the two component scores: **1e-2**. They cross a
  parquet round-trip and a pandas groupby mean; pinning more digits than that
  would make a pandas upgrade a failure without telling us anything about
  triage.
* ``binder_sequence``: **exact**. The stub's sequences are sha256-derived, so
  any drift here means the stub or the plan changed, not arithmetic.

Note that ``candidate_id`` embeds the run's random suffix, which is minted per
run and cannot be fixed from outside. It is normalised to ``XXXXXXXX`` before
comparison; the seed and index halves -- which *are* reproducible, and which
say which design task produced the candidate -- are compared as they stand.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from binderforge import ids, runs
from binderforge.api import Service
from binderforge.ledger import DesignPlan
from binderforge.settings import Settings, Triage

# Three interpreters are spawned per golden run; nothing here needs a shell.
# `slow` by measurement, not by guess: the two runs take about 25 seconds
# between them, almost all of it interpreter startup and provenance capture.
# CI passes --runslow, so the acceptance gate still runs on every push.
pytestmark = [pytest.mark.integration, pytest.mark.slow]

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
STUB_ENGINE = REPO / "tests" / "stubs" / "design" / "stub_engine.py"
GOLDEN = REPO / "tests" / "golden" / "design_triage.csv"

#: The fixed input. A 60-aa target and a 60-aa minibinder scaffold, 8 designs
#: in 2 tasks of 4, keeping the best 5. Chosen so the run exercises both the
#: developability filter and the ``screen_top`` cap: the stub makes one design
#: in four lysine-rich, so 2 of the 8 fail the pI filter, 6 survive, and 5 of
#: those 6 are kept. A run where nothing was filtered and nothing was cut
#: would pin neither.
TARGET_SEQUENCE = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVAT"[:60]
SCAFFOLD = "60aa minibinder"
N_DESIGNS = 8
BATCH_SIZE = 4
SCREEN_TOP = 5

#: Triage knobs the golden table was produced under. Asserted rather than
#: assumed: a site profile or a changed default that moved any of these would
#: otherwise look like a triage regression.
EXPECTED_TRIAGE = {
    "max_isoelectric_point": 6.0,
    "apply_pi_filter": True,
    "iptm_weight": 0.5,
    "iptm_proxy_weight": 0.5,
    "scaling_checkpoint_marker": "Fast-base",
}

SCORE_COLUMNS = ("iptm_score", "iptm_proxy_score", "selection_score")
TOLERANCE = 1e-2


def _normalise(df: pd.DataFrame, run_suffix: str) -> pd.DataFrame:
    """Drop what is per-run, keep what is reproducible."""
    out = df.copy()
    out["candidate_id"] = out["candidate_id"].str.replace(
        run_suffix, "XXXXXXXX", regex=False)
    keep = ["candidate_id", "binder_sequence", "n_critics", "seed", "task_id",
            *SCORE_COLUMNS]
    return out[[c for c in keep if c in out.columns]]


@pytest.fixture(scope="module")
def environment(tmp_path_factory):
    """The golden run's environment, set once for the whole module.

    Module-scoped because a golden run costs four subprocesses and the tests
    below want the same one; ``monkeypatch`` is function-scoped, so the
    context manager is driven by hand here.
    """
    root = tmp_path_factory.mktemp("golden")
    # An EMPTY site profile, not the default one: the golden table is a
    # property of the shipped defaults, and must not move because a developer
    # has BINDERFORGE_SITE set, or because config/default-site names a site
    # that later acquires a [triage] table.
    empty = root / "no-site.toml"
    empty.write_text("# deliberately empty: see tests/test_golden_run.py\n")

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("BINDERFORGE_DESIGN_ENGINE_PATH", str(STUB_ENGINE))
        mp.setenv("BINDERFORGE_DESIGN_BATCH_SIZE", str(BATCH_SIZE))
        mp.setenv("BINDERFORGE_SITE", str(empty))
        yield mp, root


@pytest.fixture(scope="module")
def golden_run(environment):
    """Run stages 3 and 4 as shipped, and return the normalised triage table."""
    mp, root = environment
    mp.setenv("BINDERFORGE_PATHS_ROOT", str(root / "forge"))

    settings = Settings.load()
    assert {k: getattr(settings.triage, k) for k in EXPECTED_TRIAGE} == EXPECTED_TRIAGE, (
        "the golden table was produced under different triage settings; "
        "regenerate it in the same commit that changed them"
    )
    return _drive_one_run()


def _drive_one_run():
    """Create a run's contracts, then run the worker per task and triage once.

    ``dry_run`` writes every contract and queues nothing, so no scheduler is
    involved: the two stages are driven directly, which is what keeps this
    test free of bash, Slurm and the local scheduler's own behaviour. Those
    are covered by test_end_to_end.py; this test is about the science.
    """
    svc = Service(settings=Settings.load(), jobs_dir=REPO / "jobs",
                  scheduler_name="local")
    result = svc.create_run(
        target="golden=" + TARGET_SEQUENCE, scaffold=SCAFFOLD, n=N_DESIGNS,
        screen_top=SCREEN_TOP, batch_size=BATCH_SIZE, validate=False,
        skip_preflight=True, dry_run=True,
    )
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    plan = DesignPlan.read(rd.design_plan_path)
    assert plan.n_designs == N_DESIGNS and plan.n_tasks == 2

    env = {**os.environ, "PYTHONPATH": str(SRC)}
    for task in plan.tasks:
        _run_module("binderforge.design.worker", "--run-dir", str(rd.path),
                    "--task-id", str(task.task_id), env=env)
    _run_module("binderforge.design.triage_cli", "--run-dir", str(rd.path), env=env)

    table = pd.read_csv(rd.results_dir / "design_triage.csv")
    return _normalise(table, ids.run_suffix(result.run_id)), rd


def _run_module(module: str, *args: str, env: dict) -> None:
    proc = subprocess.run([sys.executable, "-m", module, *args], env=env,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise AssertionError(
            f"{module} exited {proc.returncode}\n--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}"
        )


def test_golden_run_matches_committed_table(golden_run, request):
    actual, _rd = golden_run

    if request.config.getoption("--regenerate-golden", default=False):
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        with GOLDEN.open("w", encoding="utf-8", newline="\n") as fh:
            actual.round(4).to_csv(fh, index=False)
        pytest.skip(f"regenerated {GOLDEN.relative_to(REPO)}")

    expected = pd.read_csv(GOLDEN)

    # Membership and order, exactly. Reported as lists rather than a frame
    # comparison: a candidate that moved by one place should say so.
    assert list(actual["candidate_id"]) == list(expected["candidate_id"]), (
        "triage selected a different set of candidates, or ranked them "
        "differently. If that was intended, regenerate the golden table:\n"
        "  python -m pytest tests/test_golden_run.py --regenerate-golden"
    )
    assert list(actual["binder_sequence"]) == list(expected["binder_sequence"])

    for column in SCORE_COLUMNS:
        pd.testing.assert_series_equal(
            actual[column], expected[column], check_exact=False,
            atol=TOLERANCE, rtol=0,
        )


def test_golden_run_selects_the_documented_number(golden_run):
    """The funnel narrowed for the two reasons the fixture claims it does."""
    actual, _rd = golden_run
    assert len(actual) == SCREEN_TOP, (
        "the golden input is meant to leave more survivors than screen_top, so "
        "the cap is exercised"
    )
    assert set(actual["seed"]) == {0, 1}, "both design tasks must be represented"


def test_golden_run_is_reproducible(environment, golden_run):
    """Two runs of the same input agree, ids aside.

    Without this, a stable golden table could still be hiding a stub whose
    output depends on something incidental -- hash seed, clock, path. The run
    root moves, so this also catches an absolute path leaking into a score.
    """
    first, _rd = golden_run
    mp, root = environment
    mp.setenv("BINDERFORGE_PATHS_ROOT", str(root / "forge2"))
    try:
        second, _rd2 = _drive_one_run()
    finally:
        mp.setenv("BINDERFORGE_PATHS_ROOT", str(root / "forge"))
    pd.testing.assert_frame_equal(first.reset_index(drop=True),
                                  second.reset_index(drop=True))


def test_stub_engine_is_not_the_real_one(golden_run):
    """A guard against the stub quietly becoming unreachable.

    If DESIGN_ENGINE stopped being honoured, the worker would fall back to the
    vendored engine, fail to import torch, and this file would fail with a
    confusing error rather than this one.
    """
    _actual, rd = golden_run
    env = runs.read_env_file(rd.design_env)
    assert Path(env["DESIGN_ENGINE"]).name == "stub_engine.py"


def test_default_triage_matches_the_golden_assumptions():
    """Fails on a defaults change even if nobody runs the golden run itself."""
    t = Triage()
    assert {k: getattr(t, k) for k in EXPECTED_TRIAGE} == EXPECTED_TRIAGE
