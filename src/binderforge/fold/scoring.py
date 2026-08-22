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

import json
from pathlib import Path

import pandas as pd

from binderforge.ledger import ScreenLedger, missing_outputs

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
        try:
            out.setdefault("interface_iptm", float(matrix[0][1]))
        except (TypeError, ValueError, IndexError):
            pass
    pae = raw.get("chain_pair_pae_min")
    if isinstance(pae, list) and len(pae) >= 2 and isinstance(pae[0], list):
        try:
            out["min_pae_interface"] = float(pae[0][1])
        except (TypeError, ValueError, IndexError):
            pass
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
            "sequence": c.sequence,
            "length": len(c.sequence),
            "source": c.source,
            "seed": c.seed,
            "design_score": c.design_score,
            "is_antibody": c.is_antibody,
            **metrics,
        })

    scores = pd.DataFrame(rows)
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


def _candidate_id_for(path: Path, known: set[str]) -> str | None:
    """AF3 names outputs after the job name; find the candidate id in the path."""
    parts = list(path.parts) + [path.stem]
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
            if v is not None and v == v:
                bits.append(f"{k}={float(v):.4f}")
        out.append(seqio.Record(id=str(r.candidate_id), description=" ".join(bits),
                                sequence=str(r.sequence)))
    return out
