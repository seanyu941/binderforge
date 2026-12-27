"""Build AF3 complex inputs: target chain A, binder chain B.

The screen is *planned* at submit time and *materialised* after the MSA
exists, because those are two different facts. Slurm needs the array size up
front, and the candidate count is known as soon as triage finishes; only the
file contents are blocked on stage 1.

Where stage 1's alignment is does not get reconstructed here. The run id is
AF3's job name, so the path is deterministic -- which is exactly why it is
*recorded* in ``run.env`` as ``MSA_DATA_JSON`` at submit and read from there,
rather than rebuilt by every stage that wants it.

One subtlety that will otherwise crash every task in the array identically:
under ``--norun_data_pipeline`` AF3 rejects any chain with no MSA fields. So
"blank the candidate's MSA" and "skip the data pipeline" must agree. The mode
is decided once, in Python, recorded in ``screen.env``, and read by the job
script -- never two switches a user can set inconsistently.
"""

from __future__ import annotations

import json
from pathlib import Path

from binderforge.errors import StateError
from binderforge.ledger import Candidate, ScreenLedger

TARGET_CHAIN = "A"
BINDER_CHAIN = "B"


def load_target_msa(msa_dir: Path, run_id: str, *,
                    recorded: Path | None = None) -> dict:
    """Read stage 1's output.

    ``recorded`` is ``MSA_DATA_JSON`` from ``run.env``: the path decided at
    submit, which is the one to use. Reconstructing AF3's naming here as well
    is how two spellings of the same convention drift apart, and they had --
    this function and ``jobs/02_apo_predict.sh`` each spelled it out.

    The fallbacks remain, in order, because the contract is a statement of
    where the file *should* be and AF3 is the one that writes it: a version
    that cases the directory differently would otherwise take down every task
    in the array identically, with a message naming a path that looks right.
    """
    candidates = [Path(recorded)] if recorded else []
    candidates.append(Path(msa_dir) / run_id / f"{run_id}_data.json")
    for path in candidates:
        if path.exists():
            return json.loads(path.read_text())
    matches = sorted(Path(msa_dir).rglob("*_data.json"))
    if not matches:
        raise StateError(
            f"no MSA output under {msa_dir}. Stage 1 has not finished, or it "
            "failed -- check status/msa.* and the msa log."
        )
    return json.loads(matches[0].read_text())


def target_protein_block(msa_doc: dict) -> dict:
    """Pull the target's protein entry (with its alignments) out of stage 1."""
    for entry in msa_doc.get("sequences", []):
        if "protein" in entry:
            return dict(entry["protein"])
    raise StateError("stage 1 output has no protein entry; the MSA is unusable.")


def complex_input(run_id: str, candidate: Candidate, target_block: dict,
                  *, seeds: list[int] | None = None) -> dict:
    """One AF3 job: the target with its MSA, plus the binder with blank MSAs."""
    target = dict(target_block)
    target["id"] = TARGET_CHAIN
    binder = {
        "id": BINDER_CHAIN,
        "sequence": candidate.sequence,
        # Empty strings, not absent keys: absent fields are what AF3 rejects
        # under --norun_data_pipeline.
        "unpairedMsa": "",
        "pairedMsa": "",
        "templates": [],
    }
    return {
        "name": candidate.candidate_id,
        "modelSeeds": seeds or [1],
        "sequences": [{"protein": target}, {"protein": binder}],
        "dialect": "alphafold3",
        "version": 1,
    }


def materialize(run_dir: Path, *, seeds: list[int] | None = None,
                msa_data_json: Path | None = None) -> list[Path]:
    """Write one JSON per candidate. Returns paths in array-index order.

    ``msa_data_json`` is the contract's ``MSA_DATA_JSON``; the CLI reads it
    from ``run.env`` and passes it in, so this function is not the second
    place that knows how AF3 names its output.
    """
    run_dir = Path(run_dir)
    ledger = ScreenLedger.read(run_dir / "screen" / "candidates.json")
    msa_doc = load_target_msa(run_dir / "msa", run_dir.name,
                              recorded=msa_data_json)
    block = target_protein_block(msa_doc)

    out_dir = run_dir / "screen" / "jobs"
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, cand in enumerate(ledger.entries):
        doc = complex_input(run_dir.name, cand, block, seeds=seeds)
        p = out_dir / f"{i:05d}_{cand.candidate_id}.json"
        p.write_text(json.dumps(doc, indent=2))
        paths.append(p)
    (run_dir / "screen" / "joblist.txt").write_text(
        "\n".join(str(p) for p in paths) + "\n"
    )
    return paths


def job_path(run_dir: Path, index: int) -> Path | None:
    """Line N of the joblist is array task N. Explicit, not glob-ordered.

    ``None`` means *this task has no candidate*, which is normal rather than an
    error. The fold array's size is fixed when the job is submitted, before
    triage has run, so it can only be an upper bound: ``min(screen_top,
    n_designs)``. Triage then keeps however many designs pass its filters,
    which is usually fewer. The surplus tasks are always the last ones, since
    the joblist is read by position, so an index at or past the end means the
    array was sized for candidates that triage did not keep.

    Treating that as a failure marked a whole run FAILED when every real
    candidate had folded and scored.

    An absent or empty joblist is still an error: that means triage kept
    nothing, or stage 5 never ran, and neither should reach this point.
    """
    joblist = Path(run_dir) / "screen" / "joblist.txt"
    if not joblist.exists():
        raise StateError(f"no joblist at {joblist}; stage 5 has not run.")
    lines = [ln for ln in joblist.read_text().splitlines() if ln.strip()]
    if not lines:
        raise StateError(
            f"the joblist at {joblist} is empty; triage kept no candidates, so "
            "there is nothing to fold."
        )
    if index < 0:
        raise StateError(f"array index {index} is negative.")
    if index >= len(lines):
        return None
    return Path(lines[index])
