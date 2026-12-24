"""Negative controls: composition-preserving scrambles of selected designs.

Without a null arm a confidence score has nothing to be measured against. An
``interface_iptm`` of 0.47 is only meaningful next to what the same target,
the same length and the same amino-acid composition score when the *order* of
the residues carries no design information.

That is what makes the shuffle the right control. A random sequence of the
same length would differ in composition too, so a difference in score could
be explained by hydrophobicity or charge rather than by the design. Permuting
a design's own residues holds everything else fixed:

* same length,
* same amino-acid multiset, so identical pI, charge and hydrophobic fraction,
* same target, same AF3 settings, same databases, folded in the same array.

Controls are ordinary candidates. They are folded, scored and ranked by the
same code as the designs, with ``source="control-scramble"`` and
``control_of`` naming the design they came from, so the two arms can be
separated when the results are read but nothing downstream needs a special
case. A control that is handled specially is a control you cannot trust.

Determinism: each control's permutation is seeded from the run id, its
parent's candidate id and its own index, so re-running the same triage output
produces the same controls. The seed is recorded on the candidate.
"""

from __future__ import annotations

import hashlib
import random

from binderforge.ledger import CONTROL_SOURCE, Candidate

__all__ = ["CONTROL_SOURCE", "make_controls", "scramble"]

#: How many permutations to try before giving up on finding one that differs
#: from the parent. With two or more distinct residues a distinct permutation
#: always exists, so this only guards against an unlucky streak.
_ATTEMPTS = 32


def _derive_seed(run_id: str, parent_id: str, index: int) -> int:
    """A reproducible seed for one control.

    Keyed on the run as well as the parent, so the same design selected in two
    runs does not yield the same scramble -- that would make two runs look
    like better agreement than they are.
    """
    key = f"{run_id}:{parent_id}:{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


def scramble(sequence: str, *, seed: int) -> str | None:
    """A permutation of ``sequence`` that is not ``sequence``.

    ``None`` when no such permutation exists -- a sequence of one repeated
    residue has only itself. The caller must skip that parent rather than
    carry the original sequence as though it had been shuffled: an unshuffled
    "control" would score like a design and quietly destroy the comparison.
    """
    chars = list(sequence)
    if len(set(chars)) < 2:
        return None
    rng = random.Random(seed)
    for _ in range(_ATTEMPTS):
        rng.shuffle(chars)
        out = "".join(chars)
        if out != sequence:
            return out
    return None


def make_controls(parents: list[Candidate], n: int, *, run_id: str,
                  ) -> tuple[list[Candidate], list[str]]:
    """Build ``n`` controls from ``parents``.

    Returns the controls and a list of human-readable notes about parents that
    had to be skipped, so the caller can report them rather than leaving the
    count silently short.

    Parents are used in order and cycled if ``n`` exceeds how many there are,
    which keeps the controls spread across the selection instead of piling
    onto one design. ``parents`` arrives in triage's selection order, so the
    first controls scramble the best designs -- the ones whose scores a reader
    will actually want a null for.
    """
    if n <= 0 or not parents:
        return [], []

    from binderforge import ids

    suffix = ids.run_suffix(run_id)
    out: list[Candidate] = []
    notes: list[str] = []
    attempt = 0
    # Walk parents repeatedly rather than once: a skipped parent must not cost
    # a control, or asking for 8 controls could silently yield 6.
    while len(out) < n and attempt < n + len(parents):
        parent = parents[attempt % len(parents)]
        index = len(out)
        seed = _derive_seed(run_id, parent.candidate_id, index)
        seq = scramble(parent.sequence, seed=seed)
        attempt += 1
        if seq is None:
            notes.append(
                f"{parent.candidate_id}: no distinct permutation exists "
                f"(its {len(parent.sequence)} residues are all the same), "
                "so it has no control"
            )
            continue
        out.append(Candidate(
            candidate_id=f"c_{suffix}_{index:03d}",
            sequence=seq,
            source=CONTROL_SOURCE,
            seed=seed,
            control_of=parent.candidate_id,
            is_antibody=parent.is_antibody,
        ))
    if len(out) < n:
        notes.append(f"{len(out)} of {n} controls were built; "
                     "see the reasons above")
    return out, notes
