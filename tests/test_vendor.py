"""The vendored engine is reproducible from its pinned upstream baseline.

vendor/patches/manifest.json is the one enumeration of what binderforge changed
in upstream's binder_design.py. These tests hold the repository to it: the
shipped file must equal baseline + patches byte for byte, the check must be able
to fail, and every other place that knows about the patch set must agree with
the manifest rather than carry its own count.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from _platform import BASH, requires_posix_shell, sh_path
from binderforge import preflight

pytestmark = pytest.mark.integration

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "vendor" / "patches" / "manifest.json"
TARGET = REPO / "src" / "binderforge" / "design" / "esmfold2.py"


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _copy_tree(tmp_path: Path) -> Path:
    """The minimum vendor.sh needs, so the tests can break it safely."""
    root = tmp_path / "repo"
    shutil.copytree(REPO / "vendor", root / "vendor")
    (root / "scripts").mkdir()
    shutil.copy2(REPO / "scripts" / "vendor.sh", root / "scripts" / "vendor.sh")
    (root / TARGET.relative_to(REPO)).parent.mkdir(parents=True)
    shutil.copy2(TARGET, root / TARGET.relative_to(REPO))
    return root


def _run(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([BASH, sh_path(root / "scripts" / "vendor.sh"), *args],
                          capture_output=True, text=True)


# ---------------------------------------------------------------- the check

@requires_posix_shell
def test_shipped_engine_is_baseline_plus_patches():
    out = _run(REPO, "--check")
    assert out.returncode == 0, out.stdout + out.stderr
    assert "byte for byte" in out.stdout


@requires_posix_shell
def test_check_fails_when_the_shipped_file_drifts(tmp_path):
    root = _copy_tree(tmp_path)
    target = root / TARGET.relative_to(REPO)
    target.write_bytes(target.read_bytes().replace(b"COMPILE = False", b"COMPILE = True", 1))
    out = _run(root, "--check")
    assert out.returncode == 1
    assert "differs from baseline" in out.stderr
    assert "manifest.json" in out.stderr, "must say where a deliberate change is recorded"


@requires_posix_shell
def test_check_names_a_patch_that_no_longer_applies(tmp_path):
    root = _copy_tree(tmp_path)
    broken = next(p["file"] for p in _manifest()["patches"] if p["marker"] == 3)
    baseline = root / _manifest()["baseline"]["path"]
    # Simulate an upstream update that rewrites the line patch 3 anchors on.
    baseline.write_bytes(baseline.read_bytes().replace(
        b"with seed_context(seed):", b"with seed_context(seed=seed):", 1))
    out = _run(root, "--check")
    assert out.returncode == 65, out.stdout + out.stderr          # EX_DATAERR
    assert broken in out.stderr


@requires_posix_shell
def test_apply_reproduces_the_shipped_file(tmp_path):
    root = _copy_tree(tmp_path)
    target = root / TARGET.relative_to(REPO)
    target.write_text("clobbered\n")
    out = _run(root, "--apply")
    assert out.returncode == 0, out.stderr
    assert target.read_bytes() == TARGET.read_bytes()


@requires_posix_shell
def test_usage_error_is_ex_usage(tmp_path):
    assert _run(_copy_tree(tmp_path)).returncode == 64


# ------------------------------------------------- the manifest is authoritative

def test_manifest_hashes_match_the_files_on_disk():
    m = _manifest()
    assert _sha256(REPO / m["baseline"]["path"]) == m["baseline"]["sha256"]
    assert _sha256(REPO / m["target"]["path"]) == m["target"]["sha256"]


def test_every_patch_file_is_listed_and_every_listed_file_exists():
    listed = [p["file"] for p in _manifest()["patches"]]
    on_disk = sorted(p.name for p in (REPO / "vendor" / "patches").glob("*.patch"))
    assert sorted(listed) == on_disk
    assert len(set(listed)) == len(listed)


def test_markers_in_the_manifest_are_the_markers_in_the_file():
    text = TARGET.read_text(encoding="utf-8")
    declared = sorted(p["marker"] for p in _manifest()["patches"] if p["marker"])
    present = sorted({int(n) for n in re.findall(r"BINDERFORGE PATCH (\d+):", text)})
    assert declared == present


def test_preflight_mirror_agrees_with_the_manifest():
    declared = tuple(p["marker"] for p in _manifest()["patches"] if p["marker"])
    assert declared == preflight.VENDOR_PATCH_MARKERS, (
        "update VENDOR_PATCH_MARKERS in preflight.py to match the manifest")
    assert preflight.vendor_patch_markers() == declared


def test_upstream_is_pinned_to_a_full_commit():
    up = _manifest()["upstream"]
    assert len(up["commit"]) == 40 and all(c in "0123456789abcdef" for c in up["commit"])
    assert up["repository"].startswith("https://github.com/")
    assert (REPO / "vendor" / "esmfold2" / "LICENSE.md").is_file(), \
        "MIT requires the notice to travel with the copy"
