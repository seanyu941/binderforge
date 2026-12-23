"""The container images are pinned, and the AF3 parameters are not in them.

Two different kinds of claim are tested here.

The first is ordinary drift: containers/images.lock.json is the authoritative
record of what the images are built from, and a Dockerfile that disagrees with
it is a lie about what a run was produced with. `scripts/containers.sh --check`
is the thing that catches it, so most of these tests mutate one line of one
Dockerfile and assert the check fails *with the message for that mutation* --
a check that fails for the wrong reason is only accidentally right.

The second is a licence boundary. AlphaFold 3's parameters are used under
non-commercial terms that say "You must not publish or share AlphaFold 3
model parameters". Pushing an image publishes everything in it, so a COPY of
the parameters into any image is a violation rather than a bug. That is tested
separately, and on every Dockerfile, not only the fold one.

Nothing here builds an image: a build needs a GPU, hundreds of gigabytes and
hours. These are static properties of the definitions, which is exactly what CI
can check and what a reviewer cannot reliably check by eye.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from _platform import BASH, HAS_POSIX_SHELL, requires_posix_paths, requires_posix_shell, sh_path

pytestmark = [pytest.mark.unit, requires_posix_shell]

REPO = Path(__file__).resolve().parent.parent
LOCK_PATH = REPO / "containers" / "images.lock.json"

# What the check needs to run: itself, the definitions it checks, and the
# vendor manifest it cross-references. Copying only these proves the check has
# no hidden dependency on the rest of the tree.
NEEDED = (
    "scripts/containers.sh",
    "scripts/resolve_digest.py",
    "containers/images.lock.json",
    "containers/core.Dockerfile",
    "containers/design.Dockerfile",
    "containers/fold.Dockerfile",
    "vendor/patches/manifest.json",
)


@pytest.fixture
def lock() -> dict:
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def sandbox(tmp_path: Path) -> Path:
    """A copy of just the files the check reads, at the same relative paths.

    scripts/containers.sh resolves everything from its own location, so a copy
    is checkable in place. Mutating the real tree would be a test that edits
    the repository it is testing.
    """
    for rel in NEEDED:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dst)
    return tmp_path


def run_check(root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [BASH, str(root / "scripts" / "containers.sh"), "--check"],
        capture_output=True, text=True, timeout=120,
    )


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, (
        f"anchor {old!r} appears {text.count(old)} times in {path.name}"
    )
    path.write_text(text.replace(old, new), encoding="utf-8", newline="\n")


# --------------------------------------------------------------- passing ---

def test_the_checked_in_definitions_pass_the_check():
    done = run_check(REPO)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "OK" in done.stdout


def test_the_check_never_invokes_a_container_runtime(sandbox: Path, tmp_path: Path):
    """--check must work on a login node and in CI, where there is no docker.

    Proved positively rather than by removing docker from PATH: a `docker` and a
    `podman` that fail and leave a marker are put first on PATH. If the check
    ever grows a `docker inspect`, the marker appears and this fails -- whereas
    trimming PATH would also have removed Python on Windows, which is what this
    test's first version did by mistake.
    """
    poison = tmp_path / "poison"
    poison.mkdir()
    marker = tmp_path / "runtime-was-called"
    for name in ("docker", "podman"):
        stub = poison / name
        stub.write_text(f'#!/bin/sh\necho "{name} $*" >> "{sh_path(marker)}"\nexit 99\n',
                        encoding="utf-8")
        stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{poison}{os.pathsep}{os.environ['PATH']}"}
    done = subprocess.run(
        [BASH, str(sandbox / "scripts" / "containers.sh"), "--check"],
        capture_output=True, text=True, timeout=120, env=env,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert not marker.exists(), f"--check called a runtime: {marker.read_text()}"


@requires_posix_paths
def test_a_missing_python_is_reported_not_silent(sandbox: Path, tmp_path: Path):
    """Regression: under set -e, `PY=$(command -v python3 || command -v python)`
    with neither present ended the script on the spot -- exit 1, empty stderr --
    and the "no python" message below it never ran. Found by the first version
    of the test above.

    POSIX-only because building a PATH with the shell's tools but no Python
    means linking coreutils, and on Windows those need their MSYS DLLs too.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("dirname",):
        src = shutil.which(tool)
        assert src, f"{tool} not found"
        # Linked, not copied: copy2 carries file flags, and macOS refuses to set
        # the SIP "restricted" flag its own /usr/bin tools have.
        (bin_dir / tool).symlink_to(src)
    bash = BASH if HAS_POSIX_SHELL else None
    assert bash
    done = subprocess.run(
        [bash, str(sandbox / "scripts" / "containers.sh"), "--check"],
        capture_output=True, text=True, timeout=120,
        env={"PATH": str(bin_dir), "HOME": str(tmp_path)},
    )
    assert done.returncode != 0
    assert "no python3 or python on PATH" in done.stderr, (
        f"exited {done.returncode} with stderr {done.stderr!r}"
    )


# ------------------------------------------------------------- pinning ----

def test_every_base_is_pinned_by_digest_or_built_from_a_commit(lock: dict):
    for name, image in lock["images"].items():
        base = image["base"]
        if base["digest"] is None:
            assert base["built_from"]["commit"], f"{name}: no digest and no source commit"
            assert len(base["built_from"]["commit"]) == 40, (
                f"{name}: pin the full 40-character commit, not an abbreviation"
            )
        else:
            assert base["digest"].startswith("sha256:")
            assert len(base["digest"]) == 71, f"{name}: {base['digest']} is not a sha256 digest"


def test_no_dockerfile_uses_a_floating_tag():
    """`latest` in a FROM is the defect this whole mechanism exists to prevent.

    env/design_apptainer.def fetched Miniforge's releases/latest/download/, so
    two builds a week apart were different environments. Checked here as text
    as well as through the script, because this is the one failure a reader
    should be able to confirm without running anything.
    """
    for dockerfile in sorted((REPO / "containers").glob("*.Dockerfile")):
        for n, line in enumerate(dockerfile.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if stripped.upper().startswith("FROM "):
                ref = stripped.split(None, 1)[1]
                assert "@sha256:" in ref or "${" in ref, (
                    f"{dockerfile.name}:{n} unpinned base: {ref}"
                )
            assert "releases/latest/download" not in stripped, (
                f"{dockerfile.name}:{n} fetches 'latest': {stripped}"
            )


def test_an_unpinned_base_fails_the_check(sandbox: Path, lock: dict):
    digest = lock["images"]["core"]["base"]["digest"]
    edit(sandbox / "containers" / "core.Dockerfile", f"@{digest}", "")
    done = run_check(sandbox)
    assert done.returncode != 0
    assert "UNPINNED" in done.stdout


def test_a_digest_that_disagrees_with_the_lock_fails_the_check(sandbox: Path, lock: dict):
    digest = lock["images"]["core"]["base"]["digest"]
    edit(sandbox / "containers" / "core.Dockerfile", digest, "sha256:" + "0" * 64)
    done = run_check(sandbox)
    assert done.returncode != 0
    assert "DIGEST DRIFT" in done.stdout


def test_a_version_bumped_only_in_the_dockerfile_fails_the_check(sandbox: Path):
    edit(sandbox / "containers" / "design.Dockerfile",
         "ARG HMMER_VERSION=3.4", "ARG HMMER_VERSION=3.5")
    done = run_check(sandbox)
    assert done.returncode != 0
    assert "PIN DRIFT" in done.stdout


def test_a_pin_dropped_from_the_dockerfile_fails_the_check(sandbox: Path):
    path = sandbox / "containers" / "design.Dockerfile"
    text = path.read_text(encoding="utf-8")
    path.write_text(
        "\n".join(
            ln for ln in text.splitlines()
            if not ln.startswith("ARG FLASH_ATTN_VERSION=")
        ) + "\n",
        encoding="utf-8", newline="\n",
    )
    done = run_check(sandbox)
    assert done.returncode != 0
    assert "PIN NOT IN FILE" in done.stdout


# ------------------------------------------------- the vendored engine ----

def test_torch_is_not_pinned_separately_from_esm(lock: dict):
    """esm pins torch, xformers and triton. Pinning torch here as well, and
    installing esm afterwards, leaves flash-attn built for one torch sitting
    on another -- which fails inside a GPU job, not at build time. The shell
    recipe learned that; an earlier version of the Dockerfile had not."""
    text = (REPO / "containers" / "design.Dockerfile").read_text(encoding="utf-8")
    assert "ARG TORCH_VERSION" not in text
    assert "torch_is_derived" in lock["images"]["design"]
    esm_at = text.index('pip install "esm@git+')
    for later in ("flash_attn-", "transformer-engine"):
        assert text.index(later) > esm_at, f"{later} is installed before esm decides torch"


def test_the_design_image_installs_the_commit_the_engine_was_vendored_from(lock: dict):
    """One environment, not two.

    The design image pip-installs esm, and src/binderforge/design/esmfold2.py is
    vendored out of that same repository. If the image installs a different
    commit from the one the patches were derived against, the engine runs
    against a library it was never diffed against -- and nothing else in the
    repo compares the two numbers.
    """
    manifest_path = REPO / "vendor" / "patches" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert lock["images"]["design"]["pins"]["ESM_COMMIT"] == manifest["upstream"]["commit"]


def test_a_divergent_esm_commit_fails_the_check(sandbox: Path, lock: dict):
    edit(sandbox / "containers" / "images.lock.json",
         lock["images"]["design"]["pins"]["ESM_COMMIT"], "d" * 40)
    done = run_check(sandbox)
    assert done.returncode != 0
    assert "ESM COMMIT MISMATCH" in done.stdout


# ------------------------------------------------- the licence boundary ---

def test_no_image_bakes_the_af3_parameters():
    """DeepMind's terms: "You must not publish or share AlphaFold 3 model
    parameters". An image layer is published the moment the image is pushed, so
    this is a licence boundary and not a preference. Read as text, over every
    Dockerfile rather than only the fold one, because the wrong place to add
    them is exactly the place nobody is looking.
    """
    forbidden = ("af3.bin", "af3_model", "model_parameters")
    for dockerfile in sorted((REPO / "containers").glob("*.Dockerfile")):
        for n, line in enumerate(dockerfile.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or not stripped:
                continue
            verb = stripped.split(None, 1)[0].upper()
            if verb in {"COPY", "ADD", "RUN"}:
                for token in forbidden:
                    assert token not in stripped.lower(), (
                        f"{dockerfile.name}:{n} looks like it bakes AF3 parameters: {stripped}"
                    )


def test_baked_parameters_fail_the_check(sandbox: Path):
    path = sandbox / "containers" / "fold.Dockerfile"
    path.write_text(
        path.read_text(encoding="utf-8") + "\nCOPY models/af3.bin /models/af3/af3.bin\n",
        encoding="utf-8", newline="\n",
    )
    done = run_check(sandbox)
    assert done.returncode != 0
    assert "BAKED PARAMETERS" in done.stdout


def test_downloading_the_parameters_at_build_time_fails_the_check(sandbox: Path):
    path = sandbox / "containers" / "fold.Dockerfile"
    path.write_text(
        path.read_text(encoding="utf-8")
        + "\nRUN wget https://example.invalid/af3.bin -O /models/af3/af3.bin\n",
        encoding="utf-8", newline="\n",
    )
    done = run_check(sandbox)
    assert done.returncode != 0
    assert "PARAMETER DOWNLOAD" in done.stdout


def test_the_fold_image_declares_the_parameters_are_mounted_not_included():
    text = (REPO / "containers" / "fold.Dockerfile").read_text(encoding="utf-8")
    assert "/models/af3" in text, "no mount point for the parameters"
    assert "VOLUME" in text, "the mount points are not declared"
    assert "not-included" in text, "the image carries no label saying the parameters are absent"


def test_the_lock_records_both_af3_licences(lock: dict):
    """A reviewer should not have to take the split on trust."""
    lic = lock["images"]["fold"]["licensing"]
    assert lic["source"]["redistributable"] is True
    assert lic["source"]["licence"] == "Apache-2.0"
    assert lic["model_parameters"]["redistributable"] is False
    for side in ("source", "model_parameters"):
        assert lic[side]["verified_at"].startswith("https://github.com/google-deepmind/alphafold3")


# ------------------------------------------------------------ bookkeeping --

def test_the_lock_and_the_directory_name_the_same_dockerfiles(lock: dict):
    on_disk = {p.name for p in (REPO / "containers").glob("*.Dockerfile")}
    in_lock = {Path(i["dockerfile"]).name for i in lock["images"].values()}
    assert on_disk == in_lock, f"on disk {on_disk}, in the lock {in_lock}"


def test_every_image_says_whether_it_is_published_and_built_in_ci(lock: dict):
    """Both flags gate real behaviour, so neither may be left unstated.

    `push` refuses an image whose published flag is false, and an image marked
    built_in_ci must actually be built by .github/workflows/containers.yml.
    """
    workflow = (REPO / ".github" / "workflows" / "containers.yml").read_text(encoding="utf-8")
    for name, image in lock["images"].items():
        assert isinstance(image["published"], bool), name
        assert isinstance(image["built_in_ci"], bool), name
        if image["built_in_ci"]:
            assert name in workflow, (
                f"{name} claims built_in_ci but the workflow never names it"
            )
        else:
            assert image["not_in_ci_because"], f"{name} is not built in CI and does not say why"


def test_the_dockerfiles_have_distinct_basenames():
    """The repo bans two files sharing a basename, and three files called
    `Dockerfile` would be the worst case of it: `-f containers/design/Dockerfile`
    pasted with the wrong directory builds the wrong image and says nothing.
    """
    names = [p.name for p in (REPO / "containers").rglob("*") if p.is_file()]
    assert len(names) == len(set(names)), f"duplicate basenames under containers/: {names}"
    assert not list((REPO / "containers").rglob("Dockerfile"))


# ------------------------------------------------- preflight in an image --

@pytest.mark.parametrize("image", ["core", "design"])
def test_our_images_identify_themselves(image):
    text = (REPO / "containers" / f"{image}.Dockerfile").read_text(encoding="utf-8")
    assert f"ENV BINDERFORGE_IMAGE={image}" in text


def test_a_read_only_prefix_is_refused_outside_our_images(monkeypatch):
    """On a cluster, an unwritable sys.prefix is a shared module environment."""
    from binderforge import preflight

    monkeypatch.delenv("BINDERFORGE_IMAGE", raising=False)
    monkeypatch.setattr(preflight.os, "access", lambda *a, **k: False)
    assert any("not writable" in p.what for p in preflight.check_python_env())


def test_a_read_only_prefix_is_accepted_inside_our_images(monkeypatch):
    """Regression: the core image runs as uid 1001 over a root-owned
    /usr/local, so every `binderforge run` in it was refused. Found by the
    kind acceptance test, on its second run."""
    from binderforge import preflight

    monkeypatch.setenv("BINDERFORGE_IMAGE", "core")
    monkeypatch.setattr(preflight.os, "access", lambda *a, **k: False)
    assert not any("not writable" in p.what for p in preflight.check_python_env())


# ---------------------------------------- stage images, for Kubernetes ----
# On Kubernetes a stage script runs INSIDE its image, so the image needs the
# job layer and a core interpreter. Neither GPU image is built in CI, so these
# are the properties a build would rely on, asserted as text.

@pytest.mark.parametrize("image", ["core", "design", "fold"])
def test_every_stage_image_carries_the_job_layer(image):
    text = (REPO / "containers" / f"{image}.Dockerfile").read_text(encoding="utf-8")
    assert "COPY jobs ./jobs" in text


def test_the_fold_image_puts_binderforge_in_its_own_environment():
    """`python3` there is AF3's, from a uv-locked tree; binderforge's
    dependencies must not be installed into it."""
    text = (REPO / "containers" / "fold.Dockerfile").read_text(encoding="utf-8")
    assert "uv venv /opt/binderforge-venv" in text
    assert "--python /opt/binderforge-venv/bin/python" in text
    # And the build itself checks AF3's python3 was left alone.
    assert "sys.prefix.startswith('/alphafold3_venv')" in text


def test_the_fold_image_offers_the_interpreter_the_contract_records():
    """BINDERFORGE_PYTHON is the submitter's sys.executable, and a Kubernetes
    run is submitted from the core image, whose python is /usr/local/bin."""
    core = (REPO / "containers" / "core.Dockerfile").read_text(encoding="utf-8")
    fold = (REPO / "containers" / "fold.Dockerfile").read_text(encoding="utf-8")
    from_line = next(ln for ln in core.splitlines() if ln.startswith("FROM "))
    assert from_line.startswith("FROM python:"), "its python lives in /usr/local/bin"
    assert "ln -s /opt/binderforge-venv/bin/python /usr/local/bin/python" in fold
