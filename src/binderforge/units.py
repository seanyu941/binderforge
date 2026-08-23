"""Small numeric helpers shared across layers.

Slurm reports memory as a bare number with a single-letter suffix (``96G``,
``51203204K``) in several places, and both the scheduler adapter and the
status renderer need to compare those values. Putting the parser here keeps
the CLI from importing a private helper out of a scheduler backend.
"""

from __future__ import annotations

import math

_UNITS = {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12, "P": 1e15}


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
    """
    if not text:
        return 0.0
    text = text.strip()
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


def format_size(num_bytes: float) -> str:
    """Human-readable size, for messages that quote a measured value."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num_bytes) < 1000 or unit == "TB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{int(num_bytes)} B"
        num_bytes /= 1000
    return f"{num_bytes:.1f} TB"
