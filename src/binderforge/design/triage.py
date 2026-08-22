"""Stage 4: which designs are worth AF3's time.

This is the narrow end of the funnel and the cheapest place to be wrong, so it
stays pure pandas -- no torch, no scheduler, no filesystem beyond reading a
parquet. That makes it testable in milliseconds, which matters because it is
the part you will revise most as real assay data comes back.

Two scoring systems exist on purpose and must not be merged. The ESMFold2
critics here are cheap and correlated with the generator that produced the
designs; AF3 downstream is expensive and orthogonal, and the orthogonality is
the entire reason to spend on it. Folding everything would be the single
largest waste of GPU hours in the pipeline.
"""

from __future__ import annotations

import pandas as pd

from binderforge.settings import Triage

#: Columns a design task is expected to emit, one row per (design, critic).
REQUIRED_COLUMNS = ("candidate_id", "binder_sequence", "critic_name")


def add_isoelectric_point(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pI per designed binder. Imported lazily: BioPython is not
    needed to read or write a ledger, and this module is imported by the CLI."""
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    df = df.copy()
    df["isoelectric_point"] = [
        ProteinAnalysis(str(s)).isoelectric_point() for s in df["binder_sequence"]
    ]
    return df


def apply_filters(df: pd.DataFrame, cfg: Triage) -> pd.DataFrame:
    """Developability filters. Antibody scaffolds bypass the pI rule: their
    framework fixes most of the charge and the published frameworks would fail
    a cutoff tuned for de novo minibinders."""
    if not cfg.apply_pi_filter or df.empty:
        return df
    if "isoelectric_point" not in df.columns:
        df = add_isoelectric_point(df)
    is_ab = df.get("is_antibody", pd.Series(False, index=df.index)).fillna(False)
    return df[is_ab.astype(bool) | df["isoelectric_point"].lt(cfg.max_isoelectric_point)]


def score(df: pd.DataFrame, cfg: Triage) -> pd.DataFrame:
    """Average ipTM from hero critics and the distogram proxy from scaling ones.

    ``fillna(0)`` is deliberate but blunt: a design never seen by one critic
    family scores 0 for that half rather than being dropped. That penalises
    partial critic coverage, which is the safe direction (a design we know
    less about should not outrank one we know is good), but it is worth
    revisiting once there is assay data to calibrate against. ``n_critics``
    is carried through so the penalty is visible rather than silent.
    """
    if df.empty:
        return pd.DataFrame(columns=["candidate_id", "iptm_score", "iptm_proxy_score",
                                     "n_critics", "selection_score"])
    df = df.copy()
    is_scaling = df["critic_name"].astype(str).str.contains(
        cfg.scaling_checkpoint_marker, regex=False, na=False
    )
    is_ab = df.get("is_antibody", pd.Series(False, index=df.index)).fillna(False).astype(bool)

    proxy = df.get("distogram_iptm_proxy", pd.Series(pd.NA, index=df.index))
    cdr_proxy = df.get("cdr_distogram_iptm_proxy", pd.Series(pd.NA, index=df.index))
    proxy = proxy.where(~is_ab, cdr_proxy)

    df["_iptm"] = df.get("iptm", pd.Series(pd.NA, index=df.index)).where(~is_scaling)
    df["_proxy"] = proxy.where(is_scaling)

    scores = df.groupby("candidate_id", as_index=False).agg(
        iptm_score=("_iptm", "mean"),
        iptm_proxy_score=("_proxy", "mean"),
        n_critics=("critic_name", "nunique"),
    )
    scores["selection_score"] = (
        cfg.iptm_weight * scores["iptm_score"].fillna(0)
        + cfg.iptm_proxy_weight * scores["iptm_proxy_score"].fillna(0)
    )
    return scores


def select(df: pd.DataFrame, cfg: Triage | None = None) -> pd.DataFrame:
    """filter -> score -> keep the best ``screen_top``.

    Returns one row per surviving candidate, sorted best first, carrying the
    binder sequence so the emitter needs no second join.
    """
    cfg = cfg or Triage()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"triage input is missing columns: {missing}")

    filtered = apply_filters(df, cfg)
    if filtered.empty:
        return _empty()

    scored = score(filtered, cfg)
    per_candidate = (
        filtered.sort_values("candidate_id")
        .groupby("candidate_id", as_index=False)
        .first()[[c for c in ("candidate_id", "binder_sequence", "is_antibody", "seed",
                              "task_id", "isoelectric_point")
                  if c in filtered.columns]]
    )
    out = scored.merge(per_candidate, on="candidate_id", how="left")
    out = out.sort_values(["selection_score", "candidate_id"], ascending=[False, True])
    return out.head(max(0, cfg.screen_top)).reset_index(drop=True)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=["candidate_id", "iptm_score", "iptm_proxy_score",
                                 "n_critics", "selection_score", "binder_sequence"])


def load_task_outputs(paths: list) -> pd.DataFrame:
    """Concatenate per-task parquet files. Missing files are skipped, not fatal:
    a couple of dead array tasks is normal at scale, and the ledger is what
    reports them."""
    frames = []
    for p in paths:
        try:
            frames.append(pd.read_parquet(p))
        except (FileNotFoundError, OSError):
            continue
    if not frames:
        return _empty()
    return pd.concat(frames, ignore_index=True)
