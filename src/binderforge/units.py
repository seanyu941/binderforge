"""Small numeric helpers shared across layers.

Slurm reports memory as a bare number with a single-letter suffix (``96G``,
``51203204K``) in several places, and both the scheduler adapter and the
status renderer need to compare those values. Putting the parser here keeps
the CLI from importing a private helper out of a scheduler backend.
"""

from __future__ import annotations

import math

#: Slurm's size suffixes are BINARY: 96G in ReqMem is 96 GiB, not 96 GB.
#: This was decimal until 2026-12-26, which understated every G value by 6.9%.
_UNITS = {"K": 1024.0, "M": 1024.0**2, "G": 1024.0**3,
          "T": 1024.0**4, "P": 1024.0**5}


def is_missing(value) -> bool:
    """True for None and NaN.

    ``value != value`` is the canonical NaN test and reads as a typo, which is
    why it is behind a name. Non-numeric values are not missing.
    """
    if value is None:
        return True
    try:
        return math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def parse_size(text: str | None) -> float:
    """Bytes from a Slurm size string. Returns 0.0 for anything unparseable.

    Slurm is inconsistent about the suffix -- ``MaxRSS`` is usually kilobytes
    with a ``K``, ``ReqMem`` is often gigabytes with a ``G``, and either can
    arrive bare. Returning 0.0 rather than raising is deliberate: these values
    are used for reporting, and a malformed field should not abort a status
    query.

    **The suffixes are binary.** ``96G`` is 96 GiB. This read them as decimal
    until 2026-12-26, which understated a ``G`` value by 6.9% and disagreed
    with ``accounting``, which had its own correct parser for the same format.

    **``ReqMem`` carries a trailing ``n`` or ``c``** -- per node, or per CPU --
    on most Slurm versions. That tag used to make the whole string
    unparseable, so every real ``ReqMem`` returned 0.0 silently. It is
    stripped; which of the two it is does not change the size, only what the
    size is *per*, and no caller here divides by anything.
    """
    if not text:
        return 0.0
    text = text.strip().rstrip("nNcC")
    if not text:
        return 0.0
    suffix = text[-1].upper()
    if suffix in _UNITS:
        number, multiplier = text[:-1], _UNITS[suffix]
    else:
        number, multiplier = text, 1.0
    try:
        return float(number) * multiplier
    except ValueError:
        return 0.0
