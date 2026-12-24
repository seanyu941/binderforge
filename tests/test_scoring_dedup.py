"""One row per candidate, not one per diffusion sample.

Failure mode: a 4-candidate pilot reported `scored: 24 of 4`. AF3 writes a
summary_confidences.json for every (seed, sample) -- five samples per seed by
default -- plus one at the job root, and the glob matched all six. Keeping them
would multiply-count each binder in any downstream ranking.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from binderforge.fold import scoring
from binderforge.ledger import Candidate, ScreenLedger

pytestmark = pytest.mark.unit


def build(tmp_path, n_candidates=4, n_samples=5, with_top=True, seeds=(1,)):
    fold = tmp_path / "fold"
    cands = [Candidate(f"d_abc_s00_{i:03d}", "MKT" * 10, "design") for i in range(n_candidates)]
    for i, c in enumerate(cands):
        d = fold / c.candidate_id
        d.mkdir(parents=True)
        if with_top:
            (d / f"{c.candidate_id}_summary_confidences.json").write_text(json.dumps({
                "ranking_score": 0.90 - i * 0.1,
                "chain_pair_iptm": [[0.9, 0.80 - i * 0.05], [0.0, 0.9]]}))
        for seed in seeds:
            for s in range(n_samples):
                sd = d / f"seed-{seed}_sample-{s}"
                sd.mkdir()
                (sd / "summary_confidences.json").write_text(json.dumps({
                    "ranking_score": 0.90 - i * 0.1 - s * 0.01,
                    "chain_pair_iptm": [[0.9, 0.80 - i * 0.05 - s * 0.01], [0.0, 0.9]]}))
    return fold, ScreenLedger("r", "t", cands)


def test_one_row_per_candidate(tmp_path):
    fold, lg = build(tmp_path)
    scores, failures = scoring.collect(fold, lg)
    assert len(scores) == 4, "was 24 -- five samples plus a top-level file each"
    assert scores.candidate_id.is_unique
    assert failures.empty


def test_sample_count_is_kept(tmp_path):
    """A candidate scored from one sample is not the same as one from five."""
    fold, lg = build(tmp_path, n_samples=5)
    scores, _ = scoring.collect(fold, lg)
    # 5, not 6: the top-level file is AF3's copy of the best sample, not a
    # sample of its own. Counting every row overcounted by one on every run.
    assert (scores.n_samples == 5).all()


def test_best_sample_wins(tmp_path):
    fold, lg = build(tmp_path, n_candidates=1, with_top=False, n_samples=5)
    scores, _ = scoring.collect(fold, lg)
    assert len(scores) == 1
    assert scores.iloc[0].ranking_score == pytest.approx(0.90)


def test_top_level_file_preferred_on_a_tie(tmp_path):
    """AF3 nominates that file; prefer it when scores are equal."""
    fold = tmp_path / "fold"
    c = Candidate("d_abc_s00_000", "MKT" * 10, "design")
    d = fold / c.candidate_id
    d.mkdir(parents=True)
    payload = {"ranking_score": 0.8, "chain_pair_iptm": [[0.9, 0.7], [0.0, 0.9]]}
    (d / f"{c.candidate_id}_summary_confidences.json").write_text(json.dumps(payload))
    sd = d / "seed-1_sample-0"
    sd.mkdir()
    (sd / "summary_confidences.json").write_text(json.dumps(payload))
    scores, _ = scoring.collect(fold, ScreenLedger("r", "t", [c]))
    assert len(scores) == 1
    assert scores.iloc[0]["sample"] == "top"


def test_multiple_seeds_still_collapse(tmp_path):
    fold, lg = build(tmp_path, n_candidates=2, n_samples=3, seeds=(1, 2))
    scores, _ = scoring.collect(fold, lg)
    assert len(scores) == 2
    assert (scores.n_samples == 6).all()   # 2 seeds x 3 samples; top excluded


def test_missing_candidates_still_reported(tmp_path):
    fold, lg = build(tmp_path, n_candidates=2)
    lg.entries.append(Candidate("d_abc_s00_099", "AAA", "design"))
    scores, failures = scoring.collect(fold, lg)
    assert len(scores) == 2
    assert list(failures.candidate_id) == ["d_abc_s00_099"]


def test_sample_label(tmp_path):
    assert scoring._sample_label(Path("/x/job/seed-1_sample-3/summary_confidences.json")) \
        == "seed-1_sample-3"
    assert scoring._sample_label(Path("/x/job/job_summary_confidences.json")) == "top"


def test_empty_input(tmp_path):
    (tmp_path / "fold").mkdir()
    scores, failures = scoring.collect(tmp_path / "fold",
                                       ScreenLedger("r", "t", []))
    assert scores.empty and failures.empty


def test_ranking_is_still_sorted(tmp_path):
    fold, lg = build(tmp_path, n_candidates=4)
    scores, _ = scoring.collect(fold, lg)
    assert scores.interface_iptm.is_monotonic_decreasing


# ------------------------------------------------------------- sort direction
# `rank` sorted every key descending. interface_iptm and ranking_score are
# confidences, where that is right, but min_pae_interface is a predicted error
# in angstroms, where smaller is better -- so `--sort-by min_pae_interface`
# ranked the worst candidates first. `--top` keeps the head of that order, so
# it did not merely display the table upside down: it discarded every good
# candidate and kept the bad ones.


def _frame():
    """The three candidates from the 2026-12-23 Bouchet pilot."""
    import pandas as pd

    return pd.DataFrame({
        "candidate_id": ["d_94de72cc_s00_001", "d_94de72cc_s00_000",
                         "d_94de72cc_s01_001"],
        "sequence": ["MKT" * 10] * 3,
        "source": ["design"] * 3,
        "n_samples": [5, 5, 5],
        "interface_iptm": [0.47, 0.22, 0.17],
        "min_pae_interface": [3.72, 10.29, 11.29],
    })


def test_an_error_metric_ranks_smallest_first():
    ranked = scoring.rank(_frame(), sort_by="min_pae_interface")
    assert list(ranked.min_pae_interface) == [3.72, 10.29, 11.29]
    assert ranked.iloc[0].candidate_id == "d_94de72cc_s00_001"


def test_a_confidence_metric_still_ranks_largest_first():
    ranked = scoring.rank(_frame(), sort_by="interface_iptm")
    assert list(ranked.interface_iptm) == [0.47, 0.22, 0.17]


def test_top_keeps_the_best_candidate_not_the_worst():
    """The damaging half: --top slices the head of whatever order rank made."""
    best = scoring.rank(_frame(), sort_by="min_pae_interface", top=1)
    assert best.iloc[0].min_pae_interface == 3.72, \
        "--top 1 used to return the candidate with the WORST interface error"


def test_both_sort_keys_agree_on_the_winner_here():
    """Not guaranteed in general, but a useful sanity check on this data."""
    by_pae = scoring.rank(_frame(), sort_by="min_pae_interface").iloc[0]
    by_iptm = scoring.rank(_frame(), sort_by="interface_iptm").iloc[0]
    assert by_pae.candidate_id == by_iptm.candidate_id


def test_the_order_check_no_longer_exempts_error_metrics():
    """It used to skip these columns, because rank sorted them backwards and an
    honest check would have failed every such run."""
    import pandas as pd

    backwards = _frame().sort_values("min_pae_interface", ascending=False)
    with pytest.raises(ValueError, match="not ranked by min_pae_interface"):
        scoring.check_scores(backwards, sort_by="min_pae_interface")

    ok = scoring.rank(_frame(), sort_by="min_pae_interface")
    scoring.check_scores(ok, sort_by="min_pae_interface")
    assert isinstance(ok, pd.DataFrame)


def test_every_lower_is_better_metric_sorts_ascending():
    for col in scoring.SCORES_LOWER_IS_BETTER:
        assert scoring.best_first_is_ascending(col), col
    for col in ("interface_iptm", "ranking_score", "iptm", "ptm"):
        assert not scoring.best_first_is_ascending(col), col


def test_sample_count_ignores_the_top_file_at_any_sample_count(tmp_path):
    """The overcount was exactly one, so a single case could not distinguish
    'excludes the top file' from 'subtracts one'."""
    for n in (1, 3, 5):
        fold, lg = build(tmp_path / f"n{n}", n_samples=n)
        scores, _ = scoring.collect(fold, lg)
        assert (scores.n_samples == n).all(), n


def test_a_candidate_with_no_per_sample_files_counts_one(tmp_path):
    """AF3 wrote that top-level file from a sample; the per-sample output is
    simply not on disk. Zero would read as 'scored from nothing'."""
    fold, lg = build(tmp_path, n_candidates=1, n_samples=0, with_top=True)
    scores, _ = scoring.collect(fold, lg)
    assert len(scores) == 1
    assert scores.iloc[0].n_samples == 1
