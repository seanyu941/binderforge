"""Turn "I want N binders" into an array of design tasks.

Planning happens on the login node at submit time, for two reasons. Slurm
needs the array size before any job runs, and resolving the variable-length
regions here means the exact prompt for every task lands in the ledger -- so a
hit can be reproduced instead of re-sampled and hoped for.

Batching matters more on Slurm than on Modal. Each array task is a fresh
process that reloads several gigabytes of model weights; Modal keeps a
container warm and amortises that across calls. So on Slurm the intent is fewer,
fatter tasks, and ``batch_size`` is the dial.
"""

from __future__ import annotations

import math

from binderforge.design.scaffold import Scaffold
from binderforge.errors import UserError
from binderforge.ledger import DesignPlan, DesignTask
from binderforge.targets.resolver import Target

#: Guard rails. The upper bound is not a hard technical limit -- it is a
#: "did you mean to do that?" gate, overridable with force=True.
MIN_DESIGNS = 1
MAX_DESIGNS = 20_000


def plan_designs(
    *,
    run_id: str,
    target: Target,
    scaffold: Scaffold,
    n_designs: int,
    batch_size: int = 6,
    seed_offset: int = 0,
    force: bool = False,
) -> DesignPlan:
    """Split ``n_designs`` into array tasks of ``batch_size``.

    The last task is short rather than over-producing, so ``n_designs`` is
    exact and the cost estimate does not lie.
    """
    if n_designs < MIN_DESIGNS:
        raise UserError(f"--n must be at least {MIN_DESIGNS}, got {n_designs}")
    if n_designs > MAX_DESIGNS and not force:
        raise UserError(
            f"--n {n_designs} exceeds the {MAX_DESIGNS} guard rail. Pass --force if "
            "you mean it, but check the cost estimate first."
        )
    if batch_size < 1:
        raise UserError(f"--batch-size must be at least 1, got {batch_size}")

    n_tasks = math.ceil(n_designs / batch_size)
    tasks: list[DesignTask] = []
    remaining = n_designs
    for i in range(n_tasks):
        size = min(batch_size, remaining)
        remaining -= size
        seed = seed_offset + i
        tasks.append(
            DesignTask(
                task_id=i,
                seed=seed,
                prompt=scaffold.sample(seed),
                scaffold_canonical=scaffold.canonical,
                is_antibody=scaffold.is_antibody,
                batch_size=size,
            )
        )
    assert remaining == 0
    return DesignPlan(
        run_id=run_id,
        target_id=target.id,
        scaffold_canonical=scaffold.canonical,
        tasks=tasks,
        n_requested=n_designs,
    )


def estimate(plan: DesignPlan, *, minutes_per_task: float = 6.0,
             max_concurrent: int = 8, cost_note: str = "") -> dict:
    """Rough wall-clock and GPU-hour estimate.

    The 6-minute default comes from a measured ESMFold2 run: about 5 minutes
    for one job at batch_size=1 with compilation off, on an H100. Larger
    batches and the full scaling-critic set push it up. Re-time your own first
    task and pass the real number.
    """
    gpu_minutes = plan.n_tasks * minutes_per_task
    waves = math.ceil(plan.n_tasks / max(1, max_concurrent))
    return {
        "n_designs": plan.n_designs,
        "n_tasks": plan.n_tasks,
        "gpu_hours": round(gpu_minutes / 60, 2),
        "wall_clock_hours_if_no_queue": round(waves * minutes_per_task / 60, 2),
        "waves": waves,
        # What a GPU-hour costs is a fact about the site, so it comes from the
        # site profile's cost_note; the advice after it holds everywhere.
        "note": " ".join(filter(None, (
            cost_note,
            "Re-time your first task and pass --minutes-per-task."))),
    }
