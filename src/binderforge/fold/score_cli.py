"""Stage 7 entrypoint: collect metrics, rank, write results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from binderforge import accounting, runs, seqio
from binderforge.fold import scoring
from binderforge.ledger import ScreenLedger


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score AF3 outputs and rank hits.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--sort-by", default=scoring.DEFAULT_SORT)
    ap.add_argument("--top", type=int, default=None)
    ap.add_argument("--min-ranking-score", type=float, default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    rd = runs.RunDir(run_id=run_dir.name, path=run_dir)
    ledger = ScreenLedger.read(rd.screen_ledger_path)

    scores, failures = scoring.collect(rd.path / "fold", ledger)
    ranked = scoring.rank(scores, sort_by=args.sort_by, top=args.top,
                          min_score=args.min_ranking_score)

    rd.results_dir.mkdir(parents=True, exist_ok=True)
    # Checked before it is written: a malformed scores.csv is the end of the
    # pipeline, and the first thing anyone reads.
    scoring.check_scores(ranked, sort_by=args.sort_by)
    ranked.to_csv(rd.results_dir / "scores.csv", index=False)
    failures.to_csv(rd.results_dir / "failures.csv", index=False)
    if not ranked.empty:
        seqio.write_fasta(rd.results_dir / "top_hits.fasta",
                          scoring.to_fasta_records(ranked, top=args.top or 50))

    report = {
        "run_id": rd.run_id,
        "n_expected": ledger.n,
        "n_scored": len(scores),
        "n_failed": len(failures),
        # How many times this run loaded the AF3 parameters. Equal to
        # n_expected while one fold task is one AF3 process; the point of
        # recording it is that batching has to make it smaller, and a claim
        # that it did needs a number that was measured rather than argued.
        "af3_weight_loads": rd.af3_weight_loads(),
        "sort_by": args.sort_by,
        "top": (ranked.head(10).to_dict("records") if not ranked.empty else []),
    }
    # What the run cost, beside what it produced. After the scores and never
    # instead of them: a run whose results are good must not be reported as
    # failed because the accounting database was briefly unreachable.
    try:
        manifest = rd.read_manifest()
        written = accounting.write(rd.results_dir, manifest.get("jobs") or {})
        if written is not None:
            report["resources"] = str(written)
    except Exception as exc:
        print(f"[score] accounting not recorded: {type(exc).__name__}: {exc}",
              file=sys.stderr)

    (rd.results_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "top"}, indent=2))
    if failures.shape[0]:
        print(f"[score] {len(failures)} candidates produced no output; see "
              f"{rd.results_dir / 'failures.csv'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
