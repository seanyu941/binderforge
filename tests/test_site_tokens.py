"""No site's name, paths or partitions in code that every site runs.

The rule and its severities are in tests/_site_tokens.py. Values and
user-facing strings must be clean; comments and docstrings are held to
tests/site_tokens_baseline.txt so that each new one is a decision.
"""
from __future__ import annotations

import pytest

from _site_tokens import REPO, SITE_SCOPED, classify, scope

pytestmark = pytest.mark.integration  # runs `git ls-files`

BASELINE = REPO / "tests" / "site_tokens_baseline.txt"


def _hits(severity: str) -> list[tuple[str, int, str]]:
    return [(f, n, t) for f in scope() for sev, n, t in classify(f) if sev == severity]


def test_no_site_token_in_a_value_or_user_facing_string():
    bad = _hits("FAIL")
    assert not bad, (
        "site-specific value or message in site-neutral code; move it to "
        "config/sites/<name>.toml (see settings.Site):\n"
        + "\n".join(f"  {f}:{n}: {t}" for f, n, t in bad))


def test_prose_mentions_match_the_baseline():
    """Line numbers are left out of the baseline: they move on every edit."""
    found = sorted({f"{f}\t{t}" for f, _, t in _hits("warn")})
    recorded = sorted(line for line in BASELINE.read_text(encoding="utf-8").splitlines()
                      if line and not line.startswith("#"))
    new = sorted(set(found) - set(recorded))
    gone = sorted(set(recorded) - set(found))
    assert not new and not gone, (
        "site tokens in comments/docstrings changed. If deliberate, update "
        f"{BASELINE.relative_to(REPO)}.\n"
        + "".join(f"  + {x}\n" for x in new) + "".join(f"  - {x}\n" for x in gone))


def test_site_scoped_files_still_exist():
    """An allowance for a file that is gone would silently cover its successor."""
    for path, why in SITE_SCOPED.items():
        assert (REPO / path).is_file(), f"{path} ({why}) is listed but missing"
