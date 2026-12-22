"""Ask the module system where the AF3 databases live.

The genetic databases are ~630 GB and managed clusters stage them centrally,
so the right answer is almost never "download them". Bouchet exports
``$DB_DIR`` when you ``module load AlphaFold/...``; we ask the module system
what it would export rather than making the user copy a path around.

Resolution order:  explicit setting -> $DB_DIR in the shell -> ask Lmod.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

_ASSIGN_RE = re.compile(
    r"""^\s*(?:setenv|export)\s+\(?\s*["']?(\w+)["']?\s*[,=]\s*["']?([^"',)]+)"""
)


def module_command() -> str | None:
    for exe in ("lmod", "modulecmd"):
        if shutil.which(exe):
            return exe
    if Path("/usr/share/lmod/lmod/libexec/lmod").exists():
        return "/usr/share/lmod/lmod/libexec/lmod"
    return None


def show_module(name: str, *, runner=subprocess.run) -> str:
    """Return the text of ``module show <name>``, or '' if unavailable."""
    cmd = module_command()
    if not cmd:
        return ""
    try:
        proc = runner([cmd, "bash", "show", name], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    # Lmod writes `module show` output to stderr.
    return (proc.stderr or "") + (proc.stdout or "")


def parse_env_assignments(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        m = _ASSIGN_RE.match(line)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out


def find_db_dir(
    explicit: Path | None, module_name: str, *, runner=subprocess.run
) -> tuple[Path | None, str]:
    """Return (path, how_it_was_found)."""
    if explicit:
        return Path(explicit), "setting"
    env = os.environ.get("DB_DIR")
    if env:
        return Path(env), "$DB_DIR"
    if not module_name:  # not an lmod site, or no module named
        return None, "not found"
    assigns = parse_env_assignments(show_module(module_name, runner=runner))
    for key in ("DB_DIR", "ALPHAFOLD_DB_DIR", "AF3_DB_DIR"):
        if key in assigns:
            return Path(assigns[key]), f"module {module_name} ({key})"
    return None, "not found"
