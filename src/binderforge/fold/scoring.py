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

from binderforge.ledger import ScreenLedger, missing_outputs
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


def _best_per_candidate(scores: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate: the best sample.

    AF3 produces five diffusion samples per seed by default, and every one of
    them writes a file matching the glob -- so a 4-candidate screen yielded 24
    rows and reported "scored: 24 of 4". Keeping them all is not merely
    cosmetic: it would multiply-count each binder in any downstream ranking.

    The best sample is the honest summary, which is what AF3's own top-level
    file records. ``n_samples`` is carried through so a candidate scored from
    one sample is distinguishable from one scored from five.
    """
    if scores.empty or "candidate_id" not in scores.columns:
        return scores
    counts = scores.groupby("candidate_id")["candidate_id"].transform("size")
    scores = scores.assign(n_samples=counts)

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


def rank(scores: pd.DataFrame, *, sort_by: str = DEFAULT_SORT, top: int | None = None,
         min_score: float | None = None) -> pd.DataFrame:
    if scores.empty:
        return scores
    df = scores
    if min_score is not None and "ranking_score" in df.columns:
        df = df[df["ranking_score"] >= min_score]
    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)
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
#: Metrics where a SMALLER value is better: a predicted error, in angstroms.
#: `rank` sorts every key descending, so sorting by one of these puts the
#: worst candidates first -- a pre-existing defect, recorded in the plan for
#: Phase 9 (it changes what a reported ranking means). Until then the
#: ordering check below does not pretend such a table is correctly ranked.
SCORES_LOWER_IS_BETTER = ("min_pae_interface", "pae_interface", "min_pae")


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
    bad = set(df["source"]) - {"design", "byo"}
    if bad:
        raise ValueError(f"scores.csv has unknown source(s) {sorted(bad)}")
    for col in SCORES_UNIT_INTERVAL:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").dropna()
            if not vals.between(0, 1).all():
                raise ValueError(f"scores.csv {col} outside [0, 1]")
    if sort_by not in SCORES_LOWER_IS_BETTER:
        key = pd.to_numeric(df[sort_by], errors="coerce").dropna()
        if not key.is_monotonic_decreasing:
            raise ValueError(f"scores.csv is not ranked by {sort_by}")

