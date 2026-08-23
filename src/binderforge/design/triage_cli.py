"""Stage 4 entrypoint: score the designs, pick the winners, write the seam."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from binderforge import runs
from binderforge.design import emit, triage
from binderforge.ledger import DesignPlan
from binderforge.settings import Settings
from binderforge.targets.resolver import Target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score designs and select candidates.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--screen-top", type=int, default=None)
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    rd = runs.RunDir(run_id=run_dir.name, path=run_dir)
    env = runs.read_env_file(rd.design_env)
    plan = DesignPlan.read(rd.design_plan_path)
    target = Target.read(rd.target_path)

    top = args.screen_top or int(env.get("SCREEN_TOP") or Settings().triage.screen_top)
    cfg = Settings.load().triage
    cfg = type(cfg)(**{**cfg.__dict__, "screen_top": top})

    paths = [rd.task_parquet(t.task_id) for t in plan.tasks]
    df = triage.load_task_outputs(paths)
    found_tasks = sorted({int(t) for t in df.get("task_id", [])}) if not df.empty else []
    dead = [t.task_id for t in plan.tasks if t.task_id not in found_tasks]
    if dead:
        print(f"[triage] {len(dead)} of {plan.n_tasks} design tasks produced nothing: "
              f"{dead[:10]}{'...' if len(dead) > 10 else ''}", flush=True)

    selection = triage.select(df, cfg)
    rd.results_dir.mkdir(parents=True, exist_ok=True)
    selection.to_csv(rd.results_dir / "design_triage.csv", index=False)

    candidates = emit.candidates_from_selection(selection)
    files = emit.write_candidates(rd.candidates_dir, candidates)
    emit.build_ledger(rd.run_id, target.id, candidates).write(rd.screen_ledger_path)

    summary = {
        "n_designs_found": int(df.candidate_id.nunique()) if not df.empty else 0,
        "n_designs_expected": plan.n_designs,
        "dead_tasks": dead,
        "n_selected": len(candidates),
        "fasta_files": [str(f) for f in files],
    }
    (rd.results_dir / "triage_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if not candidates:
        print("[triage] nothing survived selection; the fold stage will have "
              "nothing to do. Check the pI filter and critic coverage.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
