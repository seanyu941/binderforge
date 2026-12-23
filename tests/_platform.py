"""Platform capabilities this suite borrows, and the line where it stops.

Much of binderforge is shell. The tests that matter most drive ``jobs/_common.sh``
through a real ``bash`` against a real run directory, because that is where the
historical bugs lived -- ``bf_mark`` with no reason argument took out a whole
pipeline and only a test that *ran the script* could have caught it. Keeping
those tests running off-POSIX is therefore worth some effort in the harness.

Two kinds of effort, and the distinction is the whole point of this module:

1. **Translate at the boundary.** A Windows path handed to ``bash -c "source
   C:\\x\\y"`` loses its backslashes to escape processing and the file is not
   found. That is a harness bug, not a product bug: the same shell body runs
   fine when the path is written the way the shell spells paths. `sh_path`
   does that conversion, and is the identity on POSIX.
2. **Admit the capability is absent.** Owner-execute mode bits, ``os.sep ==
   "/"`` and the privilege to create symlinks cannot be borrowed. Tests that
   need them skip, and the skip reason names the capability so nobody has to
   rediscover why.

Nothing here changes what any test asserts.
"""
from __future__ import annotations

import functools
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path

import pytest

WINDOWS = os.name == "nt"


# --------------------------------------------------------------- posix shell

@functools.lru_cache(maxsize=1)
def posix_shell() -> str | None:
    """Absolute path to a POSIX shell, or None if there is none on PATH.

    Git Bash satisfies this on Windows: it is a real bash and runs the job
    scripts verbatim. Only its *path syntax* differs, which `sh_path` handles.
    """
    bash = shutil.which("bash")
    if not bash:
        return None
    probe = subprocess.run([bash, "-c", "printf ok"], capture_output=True, text=True)
    return bash if probe.stdout.strip() == "ok" else None


HAS_POSIX_SHELL = posix_shell() is not None

#: The shell tests must INVOKE. Not the bare name "bash": on Windows,
#: CreateProcess searches System32 before PATH, and System32 may hold
#: bash.exe -- the WSL launcher, which prints "...has no installed
#: distributions" and exits 1 whatever you ask it. No PATH ordering changes
#: that, so the absolute path is the only thing that works. It cost 110
#: failures on the first Windows CI run to find out.
BASH = posix_shell() or "bash"

#: For the ~40 tests that run a job script, a contract file or a wrapper
#: through a real shell -- directly, or via LocalScheduler, which invokes
#: `bash <script>` by design. Without this they fail rather than skip on a
#: machine with no shell at all (plain Windows without Git Bash, a stripped
#: container), which reads as 40 broken tests instead of one absent tool.
requires_posix_shell = pytest.mark.skipif(
    not HAS_POSIX_SHELL,
    reason="needs a POSIX shell (no working `bash` on PATH)",
)


@functools.lru_cache(maxsize=1)
def _cygpath() -> str | None:
    """``cygpath`` belonging to the bash on PATH, if it ships one."""
    bash = posix_shell()
    if bash:
        local = Path(bash).with_name("cygpath.exe")
        if local.exists():
            return str(local)
    return shutil.which("cygpath")


@functools.lru_cache(maxsize=1)
def _drive_prefix() -> str:
    """What the shell on PATH calls the root of a drive.

    Asked, not assumed: MSYS2/Git Bash says ``/c/``, Cygwin ``/cygdrive/c/``
    and WSL ``/mnt/c/``. Guessing wrong turns every shell test into a silent
    "No such file or directory", which is exactly the failure this module
    exists to stop.
    """
    tool = _cygpath()
    if tool:
        out = subprocess.run([tool, "-u", "C:\\"], capture_output=True, text=True)
        root = out.stdout.strip()
        # root is '<prefix><letter>/'; keep the prefix and drop the letter.
        if out.returncode == 0 and len(root) >= 3 and root.endswith("/"):
            return root[:-2]
    return "/"


@functools.cache
def sh_path(path: object) -> str:
    """Render *path* as a word a POSIX shell will resolve.

    On POSIX this is ``str(path)`` unchanged, so call sites read the same on
    both platforms and a conversion bug cannot hide on the OS that matters.
    """
    text = str(path)
    if not WINDOWS:
        return text
    tool = _cygpath()
    if tool:
        out = subprocess.run([tool, "-u", text], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    drive, rest = os.path.splitdrive(text)
    if len(drive) == 2 and drive[1] == ":":
        return _drive_prefix() + drive[0].lower() + rest.replace("\\", "/")
    return text.replace("\\", "/")


# ---------------------------------------------------------------------- home

def set_fake_home(monkeypatch, path) -> Path:
    """Point *every* interpretation of "the user's home" at *path*.

    ``monkeypatch.setenv("HOME", ...)`` alone is a no-op on Windows:
    `os.path.expanduser`, and so `pathlib.Path.home`, reads ``USERPROFILE``
    first and falls back to ``HOMEDRIVE`` + ``HOMEPATH``. A test that sets only
    HOME therefore measures the developer's real home directory and reports
    whatever happens to be in it.
    """
    path = Path(path)
    monkeypatch.setenv("HOME", str(path))
    if WINDOWS:
        drive, rest = os.path.splitdrive(str(path))
        monkeypatch.setenv("USERPROFILE", str(path))
        monkeypatch.setenv("HOMEDRIVE", drive)
        monkeypatch.setenv("HOMEPATH", rest or "\\")
    return path


# ------------------------------------------------------------------ symlinks

@functools.lru_cache(maxsize=1)
def symlinks_available() -> bool:
    """Can this process create a symlink at all?

    On Windows this needs ``SeCreateSymbolicLinkPrivilege``, which arrives with
    Developer Mode or elevation; without it `os.symlink` raises WinError 1314.
    Probed rather than inferred from the platform, so the tests do run on a
    Windows machine that has the privilege.
    """
    with tempfile.TemporaryDirectory() as d:
        target = Path(d) / "target"
        target.mkdir()
        try:
            (Path(d) / "link").symlink_to(target)
        except (OSError, NotImplementedError):
            return False
    return True


# ----------------------------------------------------------------- mode bits

@functools.lru_cache(maxsize=1)
def posix_modebits_available() -> bool:
    """Does `chmod` set owner-execute independently of group and other?

    Windows `chmod` only toggles the read-only attribute: 0o644 leaves a file
    reporting as executable and 0o400 reports as 0o444. `os.stat` reports
    S_IXUSR purely from the extension (PATHEXT), and ``.sh`` is not one, so
    a committed execute bit is invisible here in both directions.
    """
    if WINDOWS:
        return False
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "probe"
        p.write_text("x")
        p.chmod(0o644)
        if p.stat().st_mode & stat.S_IXUSR or os.access(p, os.X_OK):
            return False
        p.chmod(0o700)
        return bool(p.stat().st_mode & stat.S_IXUSR)


# --------------------------------------------------------------- path syntax
# Probed capabilities get a fixture; this one is a compile-time fact about the
# interpreter, so it is a marker. The tests behind it compare a POSIX literal
# -- '/apps/software/...', or the repo root as bash spells it -- against a
# constructed `Path`. On Windows `str(Path("/apps/x"))` is '\\apps\\x' and
# `pwd` reports '/c/...', so neither side can be made to match the other
# without changing what the test asserts. They run on POSIX, including CI.

requires_posix_paths = pytest.mark.skipif(
    os.sep != "/",
    reason="needs POSIX path syntax (os.sep == '/'): a POSIX literal such as "
           "'/apps/...' stringifies as '\\apps\\...' here, and the shell spells "
           "the repo root '/c/...', so the comparison cannot hold",
)


# ------------------------------------------------------------- sparse files

def make_sparse(path, size: int) -> None:
    """Create a file of logical size *size* without writing *size* bytes.

    ``open(p, "wb").truncate(n)`` is free on ext4 and xfs. On NTFS it is not:
    CPython's truncate goes through ``_chsize_s``, which zero-fills, so the
    five preflight quota tests physically wrote ~17 GB and cost ~55-115s of a
    ~105s suite. Marking them `slow` would have hidden that coverage from
    Linux, where it is already free, so the allocation is removed instead:
    ask NTFS for a sparse file, then extend it by writing its last byte.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if WINDOWS and size > 1:
        path.write_bytes(b"")
        flagged = subprocess.run(
            ["fsutil", "sparse", "setflag", str(path)],
            capture_output=True, text=True,
        ).returncode == 0
        if flagged:
            with open(path, "r+b") as f:
                f.seek(size - 1)
                f.write(b"\0")
            if path.stat().st_size == size:
                return
    # POSIX, or a filesystem that would not take the sparse flag.
    with open(path, "wb") as f:
        f.truncate(size)


__all__ = [
    "BASH",
    "HAS_POSIX_SHELL",
    "WINDOWS",
    "make_sparse",
    "posix_modebits_available",
    "posix_shell",
    "requires_posix_paths",
    "requires_posix_shell",
    "set_fake_home",
    "sh_path",
    "symlinks_available",
]
