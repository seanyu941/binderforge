"""The stage graph: what runs, in what order, under what dependency.

Seven stages from a PDB id to a ranked table. The graph is data, not control
flow, so it can be printed by ``--dry-run``, rendered by a front-end, and
tested without a scheduler.

::

    1 msa        CPU, hours   fold env    fills/reads the MSA cache
    2 apo        GPU          fold env    target alone (optional)
    3 design     GPU x N      design env  <- binderlab
    4 triage     CPU, seconds core env    cheap critics -> top M
    5 prepare    CPU, minutes fold env    build M complex JSONs
    6 fold       GPU x M      fold env    AF3
    7 score      CPU, seconds fold env    rank hits

Two edges are worth their own explanation.

**Stage 3 depends on nothing.** ESMFold2/ESMC are language-model folders --
they take a single sequence and use no alignment at all. The design stage
needs only ``target.json``, which the pipeline writes at submit time, so it
starts immediately and runs *concurrently* with the MSA rather than behind it.
On a target whose alignment takes four hours that is four hours of wall clock
saved, and it is why stages 1 and 3 rejoin only at stage 5.

**Stage 7 depends on stage 6 with ``afterany``, not ``afterok``.** At 128
array tasks a couple will die to node problems. Two dead tasks must not hide
126 good results, so scoring runs regardless and the ledger reports what is
missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class Stage(StrEnum):
    MSA = "msa"
    APO = "apo"
    DESIGN = "design"
    TRIAGE = "triage"
    PREPARE = "prepare"
    FOLD = "fold"
    SCORE = "score"

    @property
    def number(self) -> int:
        return _ORDER.index(self) + 1


_ORDER = [
    Stage.MSA, Stage.APO, Stage.DESIGN, Stage.TRIAGE,
    Stage.PREPARE, Stage.FOLD, Stage.SCORE,
]

#: Which environment each stage runs in. Only DESIGN needs torch; the fold
#: stages `module load` AF3 inside their job scripts and need nothing special
#: from Python; core stages run in the login-node environment.
ENVIRONMENT = {
    Stage.MSA: "fold",
    Stage.APO: "fold",
    Stage.DESIGN: "design",
    Stage.TRIAGE: "core",
    Stage.PREPARE: "fold",
    Stage.FOLD: "fold",
    Stage.SCORE: "fold",
}

#: Job script filename per stage. Numbered so `ls jobs/` reads in run order.
SCRIPTS = {
    Stage.MSA: "01_msa.sbatch",
    Stage.APO: "02_apo_predict.sbatch",
    Stage.DESIGN: "03_design_array.sbatch",
    Stage.TRIAGE: "04_triage.sbatch",
    Stage.PREPARE: "05_prepare_screen.sbatch",
    Stage.FOLD: "06_fold_array.sbatch",
    Stage.SCORE: "07_score.sbatch",
}

#: Alternative design script when the work is pushed to Modal. It is a 1-CPU
#: Slurm job that spawns Modal functions and waits, so the dependency graph is
#: unchanged -- Modal becomes an implementation detail inside one script.
MODAL_DESIGN_SCRIPT = "03_design_modal.sbatch"


@dataclass(frozen=True)
class Edge:
    upstream: Stage
    downstream: Stage
    #: afterany where a partial failure must not block the next stage
    require_success: bool = True


EDGES: tuple[Edge, ...] = (
    Edge(Stage.MSA, Stage.APO),
    # NO edge from MSA to DESIGN: ESMFold2 uses no alignment. The two halves
    # run concurrently and rejoin at PREPARE, which needs both.
    Edge(Stage.DESIGN, Stage.TRIAGE, require_success=False),
    Edge(Stage.MSA, Stage.PREPARE),
    Edge(Stage.TRIAGE, Stage.PREPARE),
    Edge(Stage.PREPARE, Stage.FOLD),
    Edge(Stage.FOLD, Stage.SCORE, require_success=False),
)


@dataclass(frozen=True)
class Plan:
    """Which stages will run this time, and why the others will not."""
    stages: tuple[Stage, ...]
    skipped: dict[Stage, str] = field(default_factory=dict)

    def includes(self, stage: Stage) -> bool:
        return stage in self.stages

    def dependencies(self, stage: Stage) -> list[Edge]:
        """Upstream edges, with skipped stages transitively bypassed."""
        out: list[Edge] = []
        for e in EDGES:
            if e.downstream is not stage:
                continue
            if e.upstream in self.stages:
                out.append(e)
            else:
                # Bypass: inherit the skipped stage's own dependencies, keeping
                # the weaker of the two success requirements.
                for up in self.dependencies(e.upstream):
                    out.append(
                        Edge(up.upstream, stage,
                             require_success=up.require_success and e.require_success)
                    )
        # de-duplicate, keeping the weakest requirement per upstream
        best: dict[Stage, Edge] = {}
        for e in out:
            prev = best.get(e.upstream)
            if prev is None or (prev.require_success and not e.require_success):
                best[e.upstream] = e
        return [best[s] for s in _ORDER if s in best]

    def describe(self) -> list[str]:
        lines = []
        for s in _ORDER:
            if s in self.stages:
                deps = [e.upstream.value for e in self.dependencies(s)]
                dep = f"  after {', '.join(deps)}" if deps else ""
                lines.append(f"{s.number}. {s.value:<8} [{ENVIRONMENT[s]}]{dep}")
            else:
                lines.append(f"{s.number}. {s.value:<8} SKIPPED -- {self.skipped.get(s, '')}")
        return lines


def build_plan(
    *,
    design: bool = True,
    apo: bool = False,
    validate: bool = True,
    stop_after: Stage | None = None,
    have_msa: bool = False,
) -> Plan:
    """Decide which stages run.

    design    generate binders (False = bring-your-own candidates)
    apo       also fold the target alone; off by default, it is a GPU job
              nobody reads when the point is a screen
    validate  run the AF3 half at all
    stop_after end the pipeline after this stage
    have_msa  a cache hit; stage 1 becomes a no-op but stays in the graph so
              downstream dependencies remain expressible
    """
    chosen: list[Stage] = []
    skipped: dict[Stage, str] = {}

    for s in _ORDER:
        reason = None
        if s is Stage.APO and not apo:
            reason = "not requested (--apo to fold the target alone)"
        elif s is Stage.DESIGN and not design:
            reason = "using supplied candidates (--candidates)"
        elif s is Stage.TRIAGE and not design:
            reason = "nothing to triage; candidates were supplied"
        elif s in (Stage.PREPARE, Stage.FOLD, Stage.SCORE) and not validate:
            reason = "AF3 validation disabled"
        elif s is Stage.MSA and not validate:
            # ESMFold2 needs no alignment, so a design-only run needs no MSA.
            reason = "AF3 validation disabled; design needs no alignment"
        if reason:
            skipped[s] = reason
        else:
            chosen.append(s)

    if stop_after is not None:
        if stop_after not in _ORDER:
            raise ValueError(f"unknown stage {stop_after!r}")
        cut = _ORDER.index(stop_after)
        for s in _ORDER[cut + 1:]:
            if s in chosen:
                chosen.remove(s)
                skipped[s] = f"--stop-after {stop_after.value}"

    if have_msa:
        skipped.setdefault(Stage.MSA, "MSA cache hit (kept in graph as a no-op)")

    return Plan(stages=tuple(chosen), skipped=skipped)


def parse_stage(text: str) -> Stage:
    try:
        return Stage(text.strip().lower())
    except ValueError:
        raise ValueError(
            f"unknown stage {text!r}. Choose from: {', '.join(s.value for s in _ORDER)}"
        ) from None


def all_stages() -> list[Stage]:
    return list(_ORDER)
