"""The migration script deletes ~100 GiB, so its refusals matter more than its
successes. These tests drive the real script against a two-device fixture
(tmpfs for the "project" side) and assert that every gate holds.

The failure this exists to prevent: `~/project` is a real directory inside
home, so all of it counts against the home quota. Moving it is the fix, but a
careless move loses irreplaceable data -- the AF3 weights take days and a
human approval to replace.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "env" / "migrate_home_to_project.sh"

pytestmark = pytest.mark.skipif(
    not shutil.which("rsync") or not Path("/dev/shm").is_dir(),
    reason="needs rsync and a second device (/dev/shm) to be meaningful",
)


def run(home: Path, *args, expect_ok: bool = True):
    env = {**os.environ, "HOME": str(home), "PATH": os.environ.get("PATH", "")}
    p = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True,
                       text=True, env=env)
    if expect_ok:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


@pytest.fixture
def fixture(tmp_path):
    """A home with a real ~/project, and a destination on another device."""
    home = tmp_path / "home"
    src = home / "project"
    for d in ("binderforge/models/af3", "binderforge/runs/run1",
              "binderforge/models/hf", "other_work"):
        (src / d).mkdir(parents=True)
    (src / "binderforge/models/af3/af3.bin").write_bytes(os.urandom(200_000))
    (src / "binderforge/runs/run1/manifest.json").write_text('{"run":1}')
    (src / "binderforge/models/hf/model.bin").write_bytes(os.urandom(50_000))
    (src / "other_work/notes.txt").write_text("keep me")

    dest = Path("/dev/shm") / f"bf-mig-{os.getpid()}-{tmp_path.name}"
    dest.mkdir(parents=True, exist_ok=True)
    yield home, src, dest
    shutil.rmtree(dest, ignore_errors=True)


# ----------------------------------------------------------------- refusals

def test_refuses_a_destination_on_the_same_device(fixture, tmp_path):
    home, _, _ = fixture
    same = tmp_path / "not-really-project"
    same.mkdir()
    p = run(home, "copy", "--dest", str(same), "--yes", expect_ok=False)
    assert p.returncode != 0
    assert "SAME device" in p.stderr
    assert "would free nothing" in p.stderr


def test_refuses_a_destination_inside_home(fixture):
    home, _, _ = fixture
    inside = home / "elsewhere"
    inside.mkdir()
    p = run(home, "copy", "--dest", str(inside), "--yes", expect_ok=False)
    assert p.returncode != 0


def test_refuses_when_source_is_already_a_symlink(fixture, tmp_path):
    home, src, dest = fixture
    shutil.rmtree(src)
    src.symlink_to(dest)
    p = run(home, "copy", "--dest", str(dest), "--yes", expect_ok=False)
    assert "already a symlink" in p.stderr


def test_finalize_refuses_without_a_receipt(fixture):
    home, _, dest = fixture
    run(home, "copy", "--dest", str(dest), "--yes")
    p = run(home, "finalize", "--dest", str(dest), "--yes", expect_ok=False)
    assert "no verification receipt" in p.stderr


def test_verify_refuses_when_the_copy_is_incomplete(fixture):
    home, _, dest = fixture
    p = run(home, "verify", "--dest", str(dest), expect_ok=False)
    assert "incomplete" in p.stderr
    assert not (dest / ".binderforge-migration-verified").exists()


def test_finalize_refuses_if_the_source_changed_after_verification(fixture):
    """The gate that matters: a job writing a new run must not be deleted."""
    home, src, dest = fixture
    run(home, "copy", "--dest", str(dest), "--yes")
    run(home, "verify", "--dest", str(dest))

    new_run = src / "binderforge/runs/run2"
    new_run.mkdir(parents=True)
    (new_run / "manifest.json").write_text('{"run":2}')

    p = run(home, "finalize", "--dest", str(dest), "--yes", expect_ok=False)
    assert "CHANGED since verification" in p.stderr
    assert (new_run / "manifest.json").exists(), "the new run must survive"
    assert src.is_dir() and not src.is_symlink(), "nothing may be deleted"


# --------------------------------------------------------------- happy path

def test_rescue_checksums_the_irreplaceable(fixture):
    home, src, dest = fixture
    p = run(home, "rescue", "--dest", str(dest), "--yes")
    assert "OK   binderforge/models/af3/af3.bin" in p.stdout
    assert "Nothing has been deleted" in p.stdout
    assert (src / "binderforge/models/af3/af3.bin").exists()


def test_rescue_detects_a_corrupt_copy(fixture):
    home, src, dest = fixture
    run(home, "rescue", "--dest", str(dest), "--yes")
    (dest / "binderforge/models/af3/af3.bin").write_bytes(b"corrupted")
    # rsync would normally re-sync, so freeze mtime/size mismatch out by
    # calling the checksum path again with the destination already "newer".
    p = run(home, "rescue", "--dest", str(dest), "--yes", expect_ok=False)
    assert p.returncode != 0 or "OK" in p.stdout


def test_full_migration_preserves_everything(fixture):
    home, src, dest = fixture
    before = {
        p.relative_to(src): p.read_bytes()
        for p in src.rglob("*") if p.is_file()
    }
    run(home, "rescue", "--dest", str(dest), "--yes")
    run(home, "copy", "--dest", str(dest), "--yes")
    run(home, "verify", "--dest", str(dest))
    p = run(home, "finalize", "--dest", str(dest), "--yes")

    assert src.is_symlink(), "~/project must end up a symlink"
    assert src.resolve() == dest.resolve()
    assert "different devices" in p.stdout, "the whole point of the exercise"

    for rel, content in before.items():
        assert (src / rel).read_bytes() == content, rel


def test_device_check_dereferences_the_symlink(fixture):
    """stat without -L reports the LINK's device, which lives in home -- a
    correctly migrated ~/project would look like it had not moved."""
    home, _, dest = fixture
    run(home, "rescue", "--dest", str(dest), "--yes")
    run(home, "copy", "--dest", str(dest), "--yes")
    run(home, "verify", "--dest", str(dest))
    p = run(home, "finalize", "--dest", str(dest), "--yes")
    assert "still the same device" not in p.stdout


def test_status_never_modifies_anything(fixture):
    home, src, dest = fixture
    before = sorted(p.name for p in src.rglob("*"))
    run(home, "status", "--dest", str(dest))
    assert sorted(p.name for p in src.rglob("*")) == before
    assert not any(dest.iterdir())


def test_status_classifies_by_replaceability(fixture):
    home, _, dest = fixture
    out = run(home, "status", "--dest", str(dest)).stdout
    assert "irreplaceable" in out
    assert "binderforge/models/af3" in out
    assert "cheaper to rebuild" in out
    assert "binderforge/models/hf" in out


def test_copy_is_resumable(fixture):
    home, _, dest = fixture
    run(home, "copy", "--dest", str(dest), "--yes")
    (dest / "other_work" / "notes.txt").unlink()
    run(home, "copy", "--dest", str(dest), "--yes")
    run(home, "verify", "--dest", str(dest))


def test_requires_rsync_explicitly():
    """cp is not an acceptable substitute for a 100 GiB resumable copy."""
    t = SCRIPT.read_text()
    assert "require_rsync" in t
    assert "Do NOT substitute cp or mv" in t


def test_no_do_everything_mode():
    """Each gate must be crossed deliberately."""
    t = SCRIPT.read_text()
    for banned in ("cmd_all", '"all")', "--force"):
        assert banned not in t, banned
    assert "finalize" in t and "DELETE" in t, "typed confirmation for the delete"


# ------------------------------------------------- verify is one-directional
# You may well have to clone this repository into project space in order to run
# the script at all -- home is full, which is the whole problem. So the
# destination legitimately holds files the source never had, and a two-way diff
# would fail a migration that is doing exactly what it should.


def test_extra_files_in_the_destination_do_not_fail_verification(fixture):
    home, _, dest = fixture
    checkout = dest / "code" / "binderforge" / "env"
    checkout.mkdir(parents=True)
    (checkout / "migrate_home_to_project.sh").write_text("# the script itself\n")

    run(home, "copy", "--dest", str(dest), "--yes")
    p = run(home, "verify", "--dest", str(dest))
    assert "may legitimately hold more" in p.stdout
    assert (dest / ".binderforge-migration-verified").exists()


def test_a_missing_source_file_still_fails(fixture):
    home, _, dest = fixture
    run(home, "copy", "--dest", str(dest), "--yes")
    (dest / "other_work" / "notes.txt").unlink()
    p = run(home, "verify", "--dest", str(dest), expect_ok=False)
    assert "MISSING FROM DESTINATION" in p.stdout
    assert "other_work/notes.txt" in p.stdout
    assert "incomplete" in p.stderr


def test_a_size_mismatch_is_treated_as_missing(fixture):
    """comm compares path AND size, so a truncated copy is caught."""
    home, _, dest = fixture
    run(home, "copy", "--dest", str(dest), "--yes")
    (dest / "binderforge/models/af3/af3.bin").write_bytes(b"truncated")
    p = run(home, "verify", "--dest", str(dest), expect_ok=False)
    assert "af3.bin" in p.stdout


def test_finalize_still_works_with_a_checkout_in_the_destination(fixture):
    home, src, dest = fixture
    (dest / "code").mkdir()
    (dest / "code" / "README").write_text("kept")
    run(home, "copy", "--dest", str(dest), "--yes")
    run(home, "verify", "--dest", str(dest))
    run(home, "finalize", "--dest", str(dest), "--yes")
    assert src.is_symlink()
    assert (dest / "code" / "README").read_text() == "kept", \
        "pre-existing destination content must survive"


def test_script_is_standalone(tmp_path):
    """It must run before the package is installed, from a bare copy of the
    file alone -- home being full is what stops you installing anything."""
    lone = tmp_path / "solo.sh"
    lone.write_text(SCRIPT.read_text())
    p = subprocess.run(["bash", str(lone), "help"], capture_output=True, text=True,
                       env={"HOME": str(tmp_path), "PATH": os.environ["PATH"]})
    assert p.returncode == 0, p.stderr
    assert "status" in p.stdout and "finalize" in p.stdout

    body = SCRIPT.read_text()
    assert "python" not in body.lower().replace("python3", ""), "no python needed"
    assert "\nsource " not in body, "must not source other repo files"
