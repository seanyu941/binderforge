#!/usr/bin/env python3
"""A stand-in for the ESMFold2/ESMC design engine, for tests and golden runs.

It designs nothing. It presents the interface that
``binderforge.design.engine.DesignEngine`` presents to
``binderforge.design.worker`` -- the same constructor keywords, ``load()``,
and a ``design()`` returning one dict per design with its critics nested --
so the real stage 3 script, worker, parquet writer and stage 4 triage can all
run on a laptop with no GPU, no torch and no model weights.

It is the design-side counterpart of ``tests/stubs/af3/run_alphafold.py``, and
is reached the same way: by a contract value, ``DESIGN_ENGINE``, rather than
by monkeypatching, so the thing under test is the shipped code path.

What it guarantees, because the golden run depends on all three:

* **Determinism.** Every sequence and every critic number is a function of
  (target sequence, binder prompt, seed, index-in-batch) through sha256.
  No ``random`` module state, no clock, no dict ordering, no PYTHONHASHSEED
  dependence. The same task twice gives the same bytes on any platform.
* **A spread of scores.** Candidates must rank differently, or a test that
  pins ranking order pins nothing.
* **Something for every filter to do.** One design in four is deliberately
  lysine-rich, so its isoelectric point lands above the default cutoff of 6
  and triage's pI filter has a real row to remove. A stub whose designs all
  pass would let the filter break silently.

Standard library only, and no import of binderforge: it has to load in
whatever interpreter the worker is already running.
"""
from __future__ import annotations

import hashlib

#: Residues drawn for an ordinary design. Acidic and neutral, so the
#: isoelectric point lands below triage's default cutoff of 6.
ACIDIC_POOL = "ADEFGILNPQSTVWY"
#: Residues drawn for the one-in-four design meant to FAIL the pI filter.
BASIC_POOL = "KRHKRGASKR"
#: Designs at these positions in a batch get BASIC_POOL.
FILTERED_EVERY = 4

#: Critic names. "Fast-base" is the scaling-checkpoint marker
#: (``Triage.scaling_checkpoint_marker``), so the third one lands in the
#: proxy half of the selection score and the first two in the ipTM half.
#: Changing these names changes what the golden run measures.
HERO_CRITICS = ("ESMFold2-hero", "ESMC-hero")
SCALING_CRITICS = ("ESMC-Fast-base",)

#: Designed binder length. Short on purpose: the golden run folds nothing, and
#: a 55-mer keeps the committed golden table small.
BINDER_LENGTH = 55


class DesignEngineNotInstalled(ImportError):
    """Present only so a caller can catch the same name as the real module."""


def _stream(*parts: object) -> _Bytes:
    return _Bytes(":".join(str(p) for p in parts).encode())


class _Bytes:
    """A deterministic byte stream: sha256 of the key, then of each digest.

    Not ``random.Random``: its stream is a Python implementation detail, and
    pinning a golden table to it would make a CPython upgrade a test failure.
    """

    def __init__(self, key: bytes):
        self._digest = hashlib.sha256(key).digest()
        self._pos = 0

    def byte(self) -> int:
        if self._pos == len(self._digest):
            self._digest = hashlib.sha256(self._digest).digest()
            self._pos = 0
        self._pos += 1
        return self._digest[self._pos - 1]

    def below(self, n: int) -> int:
        return self.byte() % n

    def unit(self) -> float:
        """A value in [0, 1) with four digits of resolution."""
        return (self.byte() * 256 + self.byte()) / 65536.0


def sequence_for(target_sequence: str, binder_prompt: str, seed: int,
                 index: int) -> str:
    """The binder this stub 'designs' for one slot of one task."""
    pool = BASIC_POOL if index % FILTERED_EVERY == FILTERED_EVERY - 1 else ACIDIC_POOL
    stream = _stream("seq", target_sequence, binder_prompt, seed, index)
    length = max(1, len(binder_prompt)) if binder_prompt else BINDER_LENGTH
    return "".join(pool[stream.below(len(pool))] for _ in range(length))


def _score(kind: str, sequence: str, seed: int, index: int, critic: str,
           low: float, high: float) -> float:
    """A critic's number: in range, spread out, and a function of the design.

    Rounded to four places so the parquet, the golden table and any CSV
    round-trip agree exactly rather than to within a float repr.
    """
    stream = _stream(kind, sequence, seed, index, critic)
    return round(low + (high - low) * stream.unit(), 4)


def _mmcif_for(sequence: str) -> str:
    """A syntactically valid CA-only mmCIF, so the worker's tarball path runs.

    mmCIF rather than PDB because that is what the real engine produces and
    what AlphaFold 3 writes downstream; a stub that emitted PDB would exercise
    only the fallback leg of the worker's naming.
    """
    lines = [
        "data_binderforge_design_stub",
        "# NOT A PREDICTED STRUCTURE",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.type_symbol",
    ]
    for i, _residue in enumerate(sequence, start=1):
        lines.append(
            f"ATOM {i} CA GLY B {i} {i * 3.8:.3f} 0.000 0.000 1.00 0.00 C"
        )
    lines.append("#")
    return "\n".join(lines) + "\n"


class DesignEngine:
    """The stub. Same keywords as the real engine; none change its output.

    The keywords are accepted and recorded rather than ignored silently: a
    test that sets ``steps`` and sees no difference should be able to read
    here that there is no difference to see.
    """

    def __init__(self, *, steps: int = 150, learning_rate: float = 0.1,
                 compile_model: bool = False, use_scaling_critics: bool = True,
                 epitope_contact_distance: float = 12.0):
        self.steps = steps
        self.learning_rate = learning_rate
        self.compile_model = compile_model
        self.use_scaling_critics = use_scaling_critics
        self.epitope_contact_distance = epitope_contact_distance
        self._loaded = False

    def load(self) -> DesignEngine:
        print("[engine] binderforge design STUB -- no model is loaded and "
              "nothing is predicted", flush=True)
        self._loaded = True
        return self

    def design(self, *, target_sequence: str, binder_prompt: str,
               is_antibody: bool, seed: int, batch_size: int,
               hotspots: list[str] | None = None) -> list[dict]:
        if not self._loaded:
            raise RuntimeError("call load() before design()")

        designs = []
        for index in range(batch_size):
            seq = sequence_for(target_sequence, binder_prompt, seed, index)
            critics = []
            for name in HERO_CRITICS:
                critics.append({
                    "critic_name": name,
                    "iptm": _score("iptm", seq, seed, index, name, 0.20, 0.90),
                    "ptm": _score("ptm", seq, seed, index, name, 0.30, 0.95),
                })
            if self.use_scaling_critics:
                for name in SCALING_CRITICS:
                    row = {
                        "critic_name": name,
                        "distogram_iptm_proxy": _score(
                            "proxy", seq, seed, index, name, 0.10, 0.80),
                    }
                    if is_antibody:
                        # Triage reads this one instead for antibody scaffolds.
                        row["cdr_distogram_iptm_proxy"] = _score(
                            "cdr", seq, seed, index, name, 0.10, 0.80)
                    critics.append(row)
            designs.append({
                "binder_sequence": seq,
                "designed_sequence": f"{target_sequence}|{seq}",
                "target_sequence": target_sequence,
                "structure": _mmcif_for(seq),
                "structure_format": "mmcif",
                "critics": critics,
            })
        return designs
