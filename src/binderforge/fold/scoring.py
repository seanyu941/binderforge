"""Stage 7: collect AF3 confidence metrics and join them to the ledger.

Metrics AF3 emits per prediction, and what each is for:

  ranking_score        AF3's own overall ranking; the default sort
  iptm                 interface predicted TM, all chains
  interface_iptm       the A-B pair specifically
  ptm                  global predicted TM
  min_pae_interface    lowest predicted aligned error across the interface
  has_clash            steric clash flag
  fraction_disordered

**Prefer interface_iptm over global iptm here.** Global ipTM is influenced by
size asymmetry, and a designed minibinder against a small target is exactly
the asymmetric case -- the number would flatter or punish designs for their
length rather than their binding. Also glance at min_pae_interface: it catches
the failure ipTM misses, a binder confidently placed but barely touching.

The join is a dict lookup on candidate id, never a fuzzy match on sequence.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pandas as pd

from binderforge.ledger import SOURCES, ScreenLedger, missing_outputs
from binderforge.units import is_missing

METRIC_KEYS = (
    "ranking_score", "iptm", "interface_iptm", "ptm",
    "fraction_disordered", "has_clash", "num_recycles",
)

DEFAULT_SORT = "interface_iptm"


def read_confidence(path: Path) -> dict:
    """Read one AF3 confidence/summary JSON into a flat metric dict."""
    raw = json.loads(Path(path).read_text())
    out: dict[str, float | bool | None] = {}
    for k in METRIC_KEYS:
        if k in raw:
            out[k] = raw[k]
    # chain_pair_iptm is a matrix; the A-B entry is the interface we care about
    matrix = raw.get("chain_pair_iptm")
    if isinstance(matrix, list) and len(matrix) >= 2 and isinstance(matrix[0], list):
        with contextlib.suppress(TypeError, ValueError, IndexError):
            out.setdefault("interface_iptm", float(matrix[0][1]))
    pae = raw.get("chain_pair_pae_min")
    if isinstance(pae, list) and len(pae) >= 2 and isinstance(pae[0], list):
        with contextlib.suppress(TypeError, ValueError, IndexError):
            out["min_pae_interface"] = float(pae[0][1])
    return out


def collect(fold_dir: Path, ledger: ScreenLedger,
            *, pattern: str = "*summary_confidences.json") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk AF3 outputs and join to the ledger.

    Returns ``(scores, failures)``. Failures come from comparing the ledger's
    expectations against what was produced -- a directory walk alone can only
    show successes, so silent losses would be invisible.
    """
    fold_dir = Path(fold_dir)
    by_id = ledger.by_id()
    rows: list[dict] = []
    produced: set[str] = set()

    for path in sorted(fold_dir.rglob(pattern)):
        cid = _candidate_id_for(path, set(by_id))
        if cid is None:
            continue
        try:
            metrics = read_confidence(path)
        except (json.JSONDecodeError, OSError):
            continue
        produced.add(cid)
        c = by_id[cid]
        rows.append({
            "candidate_id": cid,
            "sample": _sample_label(path),
            "sequence": c.sequence,
            "length": len(c.sequence),
            "source": c.source,
            "seed": c.seed,
            "design_score": c.design_score,
            "is_antibody": c.is_antibody,
            # The design this candidate was scrambled from, for a control; None
            # otherwise. Carried into the results table and not left in the
            # ledger alone: a composition-matched control exists to be compared
            # with ITS OWN parent, and `source` alone only supports comparing
            # arm medians. Without this column that paired comparison means
            # re-reading screen/candidates.json and joining by hand.
            "control_of": c.control_of,
            **metrics,
        })

    scores = pd.DataFrame(rows)
    scores = _best_per_candidate(scores)
    if not scores.empty:
        sort_key = DEFAULT_SORT if DEFAULT_SORT in scores.columns else "ranking_score"
        if sort_key in scores.columns:
            scores = scores.sort_values(sort_key, ascending=False).reset_index(drop=True)

    lost = missing_outputs(ledger, produced)
    failures = pd.DataFrame([
        {"candidate_id": c.candidate_id, "sequence": c.sequence, "source": c.source,
         "reason": "no confidence output found"}
        for c in lost
    ])
    return scores, failures


def _sample_label(path: Path) -> str:
    """Which diffusion sample a confidence file belongs to.

    AF3 writes one ``summary_confidences.json`` per (seed, sample) in a
    subdirectory like ``seed-1_sample-3/``, plus one at the job root for the
    best-ranked sample. The root file has no such parent.
    """
    parent = path.parent.name
    return parent if parent.startswith("seed-") else "top"


def _count_samples(scores: pd.DataFrame) -> pd.Series:
    """How many diffusion samples a candidate was scored from.

    The per-sample files are the samples. The top-level file duplicates the
    best of them, so counting every row overcounts by exactly one whenever AF3
    wrote both -- which is the normal case.

    A candidate with *only* a top-level file still rests on one sample, not
    zero: AF3 wrote that file from a sample, the per-sample files are simply
    not on disk (``--norun_data_pipeline`` runs, or output that was cleaned up).
    """
    if "sample" not in scores.columns:
        return scores.groupby("candidate_id")["candidate_id"].transform("size")
    per_sample = scores["sample"] != "top"
    counts = per_sample.groupby(scores["candidate_id"]).transform("sum").astype(int)
    # No per-sample file at all: the top-level file is the one sample we know of.
    return counts.where(counts > 0, 1)


def _best_per_candidate(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate: the best sample.

    AF3 produces five diffusion samples per seed by default, and every one of
    them writes a file matching the glob -- so a 4-candidate screen yielded 24
    rows and reported "scored: 24 of 4". Keeping them all is not merely
    cosmetic: it would multiply-count each binder in any downstream ranking.

    The best sample is the honest summary, which is what AF3's own top-level
    file records. ``n_samples`` is carried through so a candidate scored from
    one sample is distinguishable from one scored from five.

    ``n_samples`` counts *diffusion samples*, so it must not count the
    top-level file: that is AF3's copy of whichever sample ranked best, not a
    sample of its own. Counting rows reported 6 for a default 5-sample run and
    7 for two seeds of three -- every count one too high.
    """
    if scores.empty or "candidate_id" not in scores.columns:
        return scores
    scores = scores.assign(n_samples=_count_samples(scores))

    key = "ranking_score" if "ranking_score" in scores.columns else DEFAULT_SORT
    if key not in scores.columns:
        return scores.drop_duplicates("candidate_id").reset_index(drop=True)

    # Prefer AF3's own top-level summary on ties: it is the file AF3 nominates.
    order = scores.assign(_is_top=(scores["sample"] == "top").astype(int))
    order = order.sort_values([key, "_is_top"], ascending=[False, False])
    return (order.drop_duplicates("candidate_id")
            .drop(columns=["_is_top"])
            .reset_index(drop=True))


def _candidate_id_for(path: Path, known: set[str]) -> str | None:
    """AF3 names outputs after the job name; find the candidate id in the path."""
    parts = [*list(path.parts), path.stem]
    for part in reversed(parts):
        if part in known:
            return part
        for k in known:
            if k in part:
                return k
    return None


#: Metrics where a SMALLER value is better: a predicted error, in angstroms.
#: Everything else here is a confidence, where larger is better. `rank` used to
#: sort every key descending, so `--sort-by min_pae_interface` returned the
#: WORST candidates first, and `--top` then kept exactly those.
SCORES_LOWER_IS_BETTER = ("min_pae_interface", "pae_interface", "min_pae")


def best_first_is_ascending(sort_by: str) -> bool:
    """Which sort direction puts the best candidate first for this metric."""
    return sort_by in SCORES_LOWER_IS_BETTER


def rank(scores: pd.DataFrame, *, sort_by: str = DEFAULT_SORT, top: int | None = None,
         min_score: float | None = None) -> pd.DataFrame:
    """Best candidate first, whichever direction that is for ``sort_by``.

    The direction matters twice over: it decides the order of scores.csv, and
    `--top` keeps the head of that order, so a backwards sort does not merely
    present the table upside down -- it discards every good candidate.
    """
    if scores.empty:
        return scores
    df = scores
    if min_score is not None and "ranking_score" in df.columns:
        df = df[df["ranking_score"] >= min_score]
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=best_first_is_ascending(sort_by))
    return (df.head(top) if top else df).reset_index(drop=True)


def to_fasta_records(scores: pd.DataFrame, top: int | None = None):
    from binderforge import seqio

    df = scores.head(top) if top else scores
    out = []
    for r in df.itertuples():
        bits = []
        for k in ("interface_iptm", "ranking_score", "min_pae_interface"):
            v = getattr(r, k, None)
            if not is_missing(v):
                bits.append(f"{k}={float(v):.4f}")
        out.append(seqio.Record(id=str(r.candidate_id), description=" ".join(bits),
                                sequence=str(r.sequence)))
    return out


#: What a downstream reader of scores.csv may rely on. Checked by hand, not
#: with a dataframe-schema library: a new dependency on a login node to check
#: a handful of columns is a poor trade (see the plan's Phase 6 notes).
SCORES_REQUIRED = ("candidate_id", "sequence", "source", "n_samples")
#: AF3 bounds these to [0, 1]; ranking_score is not bounded (clashes subtract).
SCORES_UNIT_INTERVAL = ("iptm", "ptm", "interface_iptm")


def check_scores(df: pd.DataFrame, *, sort_by: str) -> None:
    """Raise ValueError unless ``df`` is a scores.csv readers can rely on.

    An empty table is valid: every candidate failing is a result, recorded in
    failures.csv, not a malformed scores file.
    """
    if df.empty:
        return
    missing = [c for c in (*SCORES_REQUIRED, sort_by) if c not in df.columns]
    if missing:
        raise ValueError(f"scores.csv would lack {missing}")
    if df["candidate_id"].duplicated().any():
        raise ValueError("scores.csv would have more than one row for a candidate; "
                         "it must hold each candidate's best sample once")
    bad = set(df["source"]) - set(SOURCES)
    if bad:
        raise ValueError(f"scores.csv has unknown source(s) {sorted(bad)}")
    for col in SCORES_UNIT_INTERVAL:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if not vals.between(0, 1).all():
                raise ValueError(f"scores.csv {col} outside [0, 1]")
    key = pd.to_numeric(df[sort_by], errors="coerce").dropna()
    # Best first, which for an error metric means ascending. This check used to
    # exempt those columns entirely, because `rank` sorted them backwards and an
    # honest check would have failed every such run.
    ordered = (key.is_monotonic_increasing if best_first_is_ascending(sort_by)
               else key.is_monotonic_decreasing)
    if not ordered:
        raise ValueError(f"scores.csv is not ranked by {sort_by}")

