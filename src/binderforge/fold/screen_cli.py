"""Stages 5 and 6 helper: materialise complex JSONs, look up one by index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from binderforge import runs
from binderforge.fold import screening


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Screen preparation helpers.")
    ap.add_argument("command", choices=["materialize", "path", "count"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--index", type=int, default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    if args.command == "materialize":
        # Where stage 1's alignment is was decided at submit and written into
        # run.env. Read, not rebuilt: see screening.load_target_msa.
        recorded = runs.read_env_file(run_dir / "run.env").get("MSA_DATA_JSON") \
            if (run_dir / "run.env").exists() else None
        paths = screening.materialize(
            run_dir, msa_data_json=Path(recorded) if recorded else None)
        print(f"wrote {len(paths)} complex inputs", file=sys.stderr)
        print(len(paths))
    elif args.command == "path":
        if args.index is None:
            ap.error("--index is required for 'path'")
        path = screening.job_path(run_dir, args.index)
        # Nothing on stdout means "no candidate for this task". The fold array
        # is sized before triage runs, so its last tasks may have no work; the
        # job script reads empty output as nothing to fold, not as a failure.
        if path is not None:
            print(path)
    elif args.command == "count":
        joblist = run_dir / "screen" / "joblist.txt"
        print(len([ln for ln in joblist.read_text().splitlines() if ln.strip()]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
