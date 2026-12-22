"""The published site-token rule, and a classifier that grades each hit.

See docs/plans/reproducibility-and-portability.md ("Site-token regex"). The
rule is published, not a count: counts are what rot. Two severities:

* a hit in a **value or user-facing string** fails -- it would reach a user at
  a site that is not the one named;
* a hit in a **comment or docstring** warns, and is held to a checked-in
  baseline so new ones are deliberate.
"""
from __future__ import annotations

import io
import re
import subprocess
import tokenize
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

PARTITIONS = r"(day|week|gpu|gpu_devel|gpu_h200|mpi|scavenge)"
SITE_TOKEN_RE = re.compile(
    r"\b(yale|bouchet|mccleary|grace|ycrc|getquota|slurm_checkup|gpu_h200|palmer|roberts)\b"
    r"|(?<![a-z_])pi_[a-z0-9]+|/vast/|/gpfs/|\$HOME/project"
    # An annotated default, as the plan published it ...
    rf'|^\s*\w*partition\w*:?\s*str\s*=\s*"{PARTITIONS}"'
    # ... and a keyword argument, which the published rule missed
    # (pipeline.py built SlurmResources(partition="day") for the Modal proxy).
    rf'|(?<![a-z_])\w*partition\w*\s*=\s*"{PARTITIONS}"',
    re.I | re.M,
)

SCOPE_DIRS = ("src", "jobs", "env", "docs")
SCOPE_EXCLUDE = ("docs/sites/", "docs/plans/")
SUFFIXES = (".py", ".sh", ".sbatch", ".md")

#: Files whose whole purpose is one site. They are site-scoped by nature, like
#: docs/sites/, so their site tokens are not a coupling defect.
SITE_SCOPED = {
    "env/design_bouchet.sh": "the Bouchet design-environment installer",
    "env/migrate_home_to_project.sh": "a YCRC home-to-project storage migration",
}


def scope() -> list[str]:
    out = subprocess.run(["git", "ls-files", *SCOPE_DIRS], cwd=REPO,
                         capture_output=True, text=True, check=True).stdout.split()
    return sorted(f for f in out if f.endswith(SUFFIXES)
                  and not f.startswith(SCOPE_EXCLUDE) and f not in SITE_SCOPED)


def _python_views(text: str) -> tuple[list[str], list[str]]:
    """Per line: the code with prose blanked, and the prose alone.

    Prose is comments plus any statement that is nothing but a string literal
    (docstrings, and the bare strings some modules use as section notes).
    """
    lines = text.splitlines()
    code = [list(line) for line in lines]
    prose = [[" "] * len(line) for line in lines]

    def move(tok):
        (r0, c0), (r1, c1) = tok.start, tok.end
        for r in range(r0, r1 + 1):
            if r - 1 >= len(lines):
                break
            a = c0 if r == r0 else 0
            b = c1 if r == r1 else len(lines[r - 1])
            for c in range(a, b):
                prose[r - 1][c] = lines[r - 1][c]
                code[r - 1][c] = " "

    toks = list(tokenize.generate_tokens(io.StringIO(text).readline))
    logical: list[tokenize.TokenInfo] = []
    skip = {tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING}
    for tok in toks:
        if tok.type == tokenize.COMMENT:
            move(tok)
        elif tok.type in (tokenize.NEWLINE, tokenize.ENDMARKER):
            if logical and all(t.type == tokenize.STRING for t in logical):
                for t in logical:
                    move(t)
            logical = []
        elif tok.type not in skip:
            logical.append(tok)
    return ["".join(c) for c in code], ["".join(p) for p in prose]


def classify(path: str) -> list[tuple[str, int, str]]:
    """(severity, line number, stripped line) for every hit in *path*."""
    text = (REPO / path).read_text(encoding="utf-8")
    lines = text.splitlines()
    out = []
    if path.endswith(".py"):
        code, prose = _python_views(text)
        for i, (c, p) in enumerate(zip(code, prose, strict=True), 1):
            if SITE_TOKEN_RE.search(c):
                out.append(("FAIL", i, lines[i - 1].strip()))
            elif SITE_TOKEN_RE.search(p):
                out.append(("warn", i, lines[i - 1].strip()))
        return out
    for i, line in enumerate(lines, 1):
        if not SITE_TOKEN_RE.search(line):
            continue
        s = line.lstrip()
        is_comment = s.startswith("#") and not s.startswith(("#SBATCH", "#!"))
        sev = "warn" if path.endswith(".md") or is_comment else "FAIL"
        out.append((sev, i, line.strip()))
    return out
