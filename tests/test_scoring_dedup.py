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
    assert (scores.n_samples == 6).all()   # 5 samples + the top-level file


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
    assert (scores.n_samples == 7).all()   # 2 seeds x 3 samples + top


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
