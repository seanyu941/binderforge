"""Stage 3, Modal variant: spawn Modal work from inside a Slurm job, and wait.

Why a proxy rather than a "Modal scheduler": Modal has no notion of
``afterok``. Polling it from the login node would break submit-and-log-off,
and YCRC asks people not to run long processes on login nodes anyway. Wrapping
it in a 1-CPU Slurm job keeps the dependency graph identical -- stage 4 still
depends on stage 3 -- and makes Modal an implementation detail of one script.

The cost is a CPU allocation held for the design wall-clock. That is cheap on
the ``day`` partition and worth it to keep one dependency model.

**This requires outbound network from compute nodes.** Verify before relying
on it::

    srun --partition devel --time 5:00 \
        curl -sS -o /dev/null -w '%{http_code}\n' https://api.modal.com
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from binderforge import runs
from binderforge.design.worker import write_task_output
from binderforge.errors import ExternalError, NotReadyError
from binderforge.ledger import DesignPlan
from binderforge.targets.resolver import Target

POLL_SECONDS = 20


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run stage 3 on Modal from a Slurm proxy.")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--poll", type=int, default=POLL_SECONDS)
    ap.add_argument("--check-only", action="store_true",
                    help="Verify Modal is reachable and the app is deployed, then exit.")
    args = ap.parse_args(argv)

    run_dir = Path(args.run_dir)
    rd = runs.RunDir(run_id=run_dir.name, path=run_dir)
    env = runs.read_env_file(rd.design_env)

    try:
        import modal
    except ImportError as e:
        raise NotReadyError(
            "modal is not installed in this environment. pip install modal, or "
            "switch to --design-on slurm."
        ) from e

    app_name = env.get("MODAL_APP_NAME") or "binderforge-design"
    cls_name = env.get("MODAL_CLS_NAME") or "DesignService"
    # Environments are separate namespaces and MODAL_ENVIRONMENT is read at
    # import time, which a job script's shell may never have set. Pass it.
    environment = env.get("MODAL_ENVIRONMENT_NAME") or None
    kwargs = {"environment_name": environment} if environment else {}

    try:
        cls = modal.Cls.from_name(app_name, cls_name, **kwargs)
    except Exception as e:
        raise ExternalError(
            f"cannot find Modal app {app_name!r}/{cls_name!r} in environment "
            f"{environment or 'main (default)'} ({type(e).__name__}). Check BOTH "
            "`modal app list` and `modal app list --env=<name>` -- an app deployed "
            "to one environment is invisible from another."
        ) from e

    if args.check_only:
        print(json.dumps({"app": app_name, "cls": cls_name,
                          "environment": environment or "main"}, indent=2))
        return 0

    plan = DesignPlan.read(rd.design_plan_path)
    target = Target.read(rd.target_path)
    service = cls(use_scaling_critics=env.get("DESIGN_SCALING_CRITICS", "1") == "1")

    print(f"[modal-proxy] spawning {plan.n_tasks} tasks for {plan.n_designs} designs",
          flush=True)
    calls = {}
    for task in plan.tasks:
        calls[task.task_id] = service.design.spawn(
            target_sequence=target.sequence,
            binder_prompt=task.prompt,
            is_antibody=task.is_antibody,
            seed=task.seed,
            batch_size=task.batch_size,
            hotspots=list(target.hotspots) or None,
        )

    pending = dict(calls)
    done, failed = 0, []
    while pending:
        for task_id, call in list(pending.items()):
            try:
                results = call.get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:
                failed.append({"task_id": task_id, "error": f"{type(e).__name__}: {e}"})
                pending.pop(task_id)
                continue
            write_task_output(rd, plan.run_id, plan.task(task_id), results)
            pending.pop(task_id)
            done += 1
            print(f"[modal-proxy] {done}/{plan.n_tasks} complete", flush=True)
        if pending:
            time.sleep(args.poll)

    summary = {"n_tasks": plan.n_tasks, "completed": done, "failed": failed}
    (rd.results_dir / "modal_proxy.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    # A partial failure is not fatal: triage depends on this stage with
    # afterany, and the ledger reports what is missing.
    return 0


if __name__ == "__main__":
    sys.exit(main())
