"""Stage 4 entrypoint: score the designs, pick the winners, write the seam."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from binderforge import runs
from binderforge.design import controls, emit, triage
from binderforge.ledger import DesignPlan
from binderforge.settings import Settings
from binderforge.targets.resolver import Target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score designs and select candidates.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--screen-top", type=int, default=None)
    ap.add_argument("--controls", type=int, default=None,
                    help="Composition-preserving scrambles to fold as a null "
                         "arm. Default: N_CONTROLS from the contract.")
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
    n_designs_selected = len(candidates)

    # Controls go in here, after selection: they are scrambles of the designs
    # that were actually chosen, so they cannot exist before this point. The
    # fold array was sized at submit time with room for them (N_CONTROLS), and
    # they are appended rather than inserted so a design keeps its array index.
    n_controls = args.controls
    if n_controls is None:
        n_controls = int(env.get("N_CONTROLS") or 0)
    control_notes: list[str] = []
    if n_controls and candidates:
        made, control_notes = controls.make_controls(
            candidates, n_controls, run_id=rd.run_id)
        candidates = candidates + made
        for note in control_notes:
            print(f"[triage] control: {note}", file=sys.stderr)
    elif n_controls:
        control_notes = ["no designs survived selection, so there is nothing "
                         "to scramble; no controls were built"]
        print(f"[triage] control: {control_notes[0]}", file=sys.stderr)

    # The positive control, resolved at submit and waiting in the run
    # directory. Appended last, after the designs and the scrambles, so both
    # of those keep the array indices the submit path reserved for them.
    n_known = 0
    if int(env.get("N_KNOWN") or 0) and rd.known_binder_path.exists():
        from binderforge.design import known_binder as kb_mod

        kb = kb_mod.KnownBinder.read(rd.known_binder_path)
        candidates = [*candidates, kb_mod.as_candidate(kb, rd.run_id)]
        n_known = 1
        print(f"[triage] positive control: {kb.summary()}", file=sys.stderr)

    files = emit.write_candidates(rd.candidates_dir, candidates)
    emit.build_ledger(rd.run_id, target.id, candidates).write(rd.screen_ledger_path)

    summary = {
        "n_designs_found": int(df.candidate_id.nunique()) if not df.empty else 0,
        "n_designs_expected": plan.n_designs,
        "dead_tasks": dead,
        "n_selected": n_designs_selected,
        "n_controls_requested": n_controls,
        "n_controls": len(candidates) - n_designs_selected - n_known,
        "n_known": n_known,
        "control_notes": control_notes,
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
