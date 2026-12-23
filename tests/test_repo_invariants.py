"""The repository's own invariants, checked as tests.

This replaces `verify_layout.sh`, which did the same job in shell and could
not run everywhere it was pointed at: it used `find -printf`, which is GNU
only, so it failed on macOS and on any BSD userland -- and it was the
documented step before `pip install`, so a developer on a Mac hit it first.
Here the same checks run on every platform, and they are tests, so a failure
names the invariant instead of printing a line and exiting 1.

**Two entry points, on purpose.** Under pytest this is an ordinary module.
Run directly -- `python tests/test_repo_invariants.py` -- it checks the same
things with nothing but the standard library, because the step it replaces
runs *before* `pip install -e .`, when pytest is not there yet. Keeping both
in one file is what stops the two from drifting apart.

What is checked, and why each one is worth a test:

* the files that must exist, because downloading a repository one file at a
  time silently skips some;
* no two files sharing a basename, because a module copied into the wrong
  package shadows the other and the error points at the importing file;
* the vendored engine: its attribution (the MIT licence requires it), its
  `COMPILE = False` default, no Modal import, and that it is exactly the
  pinned baseline plus the recorded patches;
* container definitions against their lock;
* every Python file parses, and every shell script parses;
* module-scope `import torch` only where it is allowed, which is what keeps
  the CLI importable on a login node with no GPU stack.
"""
from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

#: Files whose absence means an incomplete copy of the repository.
#: Add one when a new module lands; the list is the point -- downloading
#: a repository one file at a time silently skips some.
REQUIRED = [
    "pyproject.toml", "README.md", "LICENSE", "NOTICE", "CITATION.cff", "uv.lock",
    "config/schemas/manifest.schema.json", "config/schemas/target.schema.json",
    "config/weights.sha256", "config/sites/site-profile.schema.json",
    "containers/core.Dockerfile", "containers/design.Dockerfile",
    "containers/fold.Dockerfile", "containers/images.lock.json", "containers/README.md",
    "deploy/kubernetes/kustomization.yaml",
    "docs/installation.md", "docs/usage.md", "docs/configuration.md",
    "docs/architecture.md", "docs/design-engine.md", "docs/troubleshooting.md",
    "docs/hpc.md", "docs/modal.md", "docs/kubernetes.md", "docs/sites/yale-bouchet.md",
    "env/design_bouchet.sh", "env/design_apptainer.def",
    "env/migrate_home_to_project.sh",
    "jobs/_common.sh", "jobs/01_msa.sh", "jobs/02_apo_predict.sh",
    "jobs/03_design_array.sh", "jobs/03_design_modal.sh", "jobs/04_triage.sh",
    "jobs/05_prepare_screen.sh", "jobs/06_fold_array.sh", "jobs/07_score.sh",
    "jobs/providers/lmod.sh", "jobs/providers/path.sh", "jobs/providers/container.sh",
    "scripts/vendor.sh", "scripts/containers.sh", "scripts/resolve_digest.py",
    "scripts/kind-acceptance.sh",
    "src/binderforge/__init__.py", "src/binderforge/errors.py",
    "src/binderforge/ids.py", "src/binderforge/settings.py", "src/binderforge/runs.py",
    "src/binderforge/ledger.py", "src/binderforge/seqio.py",
    "src/binderforge/stages.py", "src/binderforge/pipeline.py",
    "src/binderforge/preflight.py", "src/binderforge/units.py",
    "src/binderforge/provenance.py", "src/binderforge/manifest.py",
    "src/binderforge/records.py", "src/binderforge/accounting.py",
    "src/binderforge/schedulers/__init__.py", "src/binderforge/schedulers/protocol.py",
    "src/binderforge/schedulers/slurm_sched.py",
    "src/binderforge/schedulers/local_sched.py",
    "src/binderforge/schedulers/k8s_sched.py",
    "src/binderforge/schedulers/k8s_controller.py",
    "src/binderforge/targets/__init__.py", "src/binderforge/targets/aliases.py",
    "src/binderforge/targets/rcsb_client.py", "src/binderforge/targets/resolver.py",
    "src/binderforge/design/__init__.py", "src/binderforge/design/scaffold.py",
    "src/binderforge/design/planner.py", "src/binderforge/design/triage.py",
    "src/binderforge/design/emit.py", "src/binderforge/design/worker.py",
    "src/binderforge/design/engine.py", "src/binderforge/design/esmfold2.py",
    "src/binderforge/design/triage_cli.py", "src/binderforge/design/modal_proxy.py",
    "src/binderforge/design/determinism.py",
    "src/binderforge/fold/__init__.py",
    "src/binderforge/fold/weights.py", "src/binderforge/fold/db_fingerprint.py",
    "src/binderforge/api/__init__.py", "src/binderforge/api/service.py",
]

#: Swept for shared basenames. Two files with one name is banned because a
#: module copied into the wrong package shadows the other silently.
BASENAME_DIRS = ("src", "jobs", "env", "docs", "containers", "scripts")
#: Structural, and neither can shadow anything: every package needs one, and
#: nothing imports a README.
BASENAME_EXEMPT = {"__init__.py", "README.md"}

VENDORED = "src/binderforge/design/esmfold2.py"
#: Module-scope `import torch` is permitted here and nowhere else. Imports
#: inside functions are unrestricted; the rule keeps the CLI importable on a
#: login node with no GPU stack.
TORCH_ALLOWED = {VENDORED}

_TORCH_IMPORT = re.compile(r"^(import torch|from torch)", re.M)


def _rel(p: Path) -> str:
    return p.relative_to(REPO).as_posix()


# --------------------------------------------------------------- checks ----
# Each returns a list of problems, so the standalone runner and the tests
# report the same things in the same words.

def missing_files() -> list[str]:
    return [f"missing: {name}" for name in REQUIRED if not (REPO / name).exists()]


def duplicate_basenames() -> list[str]:
    seen: dict[str, str] = {}
    dupes: list[str] = []
    for top in BASENAME_DIRS:
        for p in sorted((REPO / top).rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            if p.name in BASENAME_EXEMPT:
                continue
            if p.name in seen:
                dupes.append(f"duplicate basename {p.name}: {seen[p.name]} and {_rel(p)}")
            else:
                seen[p.name] = _rel(p)
    return dupes


def unparsable_python() -> list[str]:
    out = []
    for top in ("src", "tests"):
        for p in sorted((REPO / top).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            try:
                ast.parse(p.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError) as exc:
                out.append(f"syntax error: {_rel(p)}: {exc}")
    return out


def working_bash() -> str | None:
    """A bash that actually runs, or None.

    Not just `shutil.which("bash")`: on Windows that can find
    C:\\Windows\\System32\\bash.exe, the WSL launcher, which prints
    "...has no installed distributions" and exits 1 whatever you ask it. This
    probes before trusting it. tests/_platform.py has the same check, but it
    imports pytest, and this module must also run before anything is
    installed.
    """
    for name in ("bash", "sh"):
        path = shutil.which(name)
        if not path:
            continue
        try:
            probe = subprocess.run([path, "-c", "printf ok"], capture_output=True,
                                   text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            continue
        if probe.stdout.strip() == "ok":
            return path
    return None


def unparsable_shell() -> list[str]:
    """Shell scripts must parse. Skipped where there is no bash to ask."""
    bash = working_bash()
    if bash is None:
        return []
    out = []
    scripts = [*(REPO / "jobs").glob("*.sh"), *(REPO / "jobs" / "providers").glob("*.sh"),
               *(REPO / "env").glob("*.sh"), *(REPO / "scripts").glob("*.sh")]
    for p in sorted(scripts):
        done = subprocess.run([bash, "-n", str(p)], capture_output=True, text=True)
        if done.returncode != 0:
            out.append(f"shell syntax error: {_rel(p)}: {done.stderr.strip()[:200]}")
    return out


def vendored_engine() -> list[str]:
    out = []
    path = REPO / VENDORED
    if not path.is_file():
        return [f"missing: {VENDORED}"]
    text = path.read_text(encoding="utf-8")
    if "Chan Zuckerberg Biohub" not in text:
        out.append(f"{VENDORED}: missing attribution -- the MIT licence requires it")
    if not re.search(r"^COMPILE = False", text, re.M):
        out.append(f"{VENDORED}: COMPILE must default to False")
    if re.search(r"^(import|from) modal", text, re.M):
        out.append(f"{VENDORED}: still imports modal; the Modal section must be removed")
    return out


def torch_leaks() -> list[str]:
    out = []
    for p in sorted((REPO / "src" / "binderforge").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        if _TORCH_IMPORT.search(p.read_text(encoding="utf-8")) and _rel(p) not in TORCH_ALLOWED:
            out.append(f"module-scope torch import leaked into {_rel(p)}; only "
                       f"{', '.join(sorted(TORCH_ALLOWED))} may have one")
    return out


def _delegate(script: str, what: str, fix: str) -> list[str]:
    bash = working_bash()
    if bash is None:
        return []
    done = subprocess.run([bash, str(REPO / script), "--check"],
                          capture_output=True, text=True, cwd=REPO)
    if done.returncode != 0:
        detail = (done.stdout + done.stderr).strip().splitlines()
        return [f"{what} -- run `bash {script} --check` ({fix})",
                *(f"    {line}" for line in detail[:10])]
    return []


def vendor_matches_patches() -> list[str]:
    return _delegate("scripts/vendor.sh",
                     "the vendored engine is not baseline + patches",
                     "see docs/vendoring.md")


def containers_match_lock() -> list[str]:
    return _delegate("scripts/containers.sh",
                     "container definitions do not match containers/images.lock.json",
                     "see containers/README.md")


def schemas_are_current() -> list[str]:
    """The generated schemas must match the models they come from.

    Only when binderforge is importable: before `pip install -e .` it is not,
    and this is the one check that needs it.
    """
    try:
        from binderforge.manifest import json_schema as manifest_schema
        from binderforge.records import SCHEMAS, json_schema
        from binderforge.settings import site_profile_schema, splice_settings_table
    except ImportError:
        return []
    out = []
    want = {"config/schemas/manifest.schema.json": manifest_schema(),
            "config/sites/site-profile.schema.json": site_profile_schema()}
    want.update({f"config/schemas/{n}": json_schema(n) for n in SCHEMAS})
    for rel, schema in want.items():
        path = REPO / rel
        if not path.is_file():
            out.append(f"missing generated schema {rel}; run `make schema`")
            continue
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(schema)):
            out.append(f"{rel} is stale; run `make schema` and commit it")
    doc = (REPO / "docs/configuration.md").read_text(encoding="utf-8")
    try:
        if splice_settings_table(doc) != doc:
            out.append("docs/configuration.md's table is stale; run `make schema`")
    except ValueError as exc:
        out.append(f"docs/configuration.md: {exc}")
    return out


CHECKS = (
    ("required files", missing_files),
    ("no shared basenames", duplicate_basenames),
    ("python parses", unparsable_python),
    ("shell parses", unparsable_shell),
    ("the vendored engine", vendored_engine),
    ("torch stays out of the core", torch_leaks),
    ("vendored engine == baseline + patches", vendor_matches_patches),
    ("containers match their lock", containers_match_lock),
    ("generated schemas are current", schemas_are_current),
)


# ---------------------------------------------------------------- tests ----

try:
    import pytest
except ImportError:                                  # standalone, pre-install
    pytest = None                                    # type: ignore[assignment]
else:
    pytestmark = pytest.mark.unit

    @pytest.mark.parametrize("name,check", CHECKS, ids=[c[0] for c in CHECKS])
    def test_repository_invariant(name, check):
        problems = check()
        assert not problems, f"{name}:\n  " + "\n  ".join(problems)

    def test_the_standalone_runner_checks_the_same_things():
        """The pre-install entry point must not quietly check less. Both go
        through CHECKS, and this is what keeps that true."""
        assert len(CHECKS) >= 9
        assert {c[1] for c in CHECKS} == {
            missing_files, duplicate_basenames, unparsable_python, unparsable_shell,
            vendored_engine, torch_leaks, vendor_matches_patches,
            containers_match_lock, schemas_are_current,
        }

    def test_nothing_still_refers_to_the_shell_script_it_replaced():
        """`verify_layout.sh` is gone; a stale reference sends someone to a
        file that does not exist. CHANGELOG and the plan are history and keep
        their mentions; everything else must have moved on."""
        stale = []
        for p in sorted(REPO.rglob("*")):
            parts = set(p.parts)
            if not p.is_file() or ".git" in parts or "__pycache__" in parts:
                continue
            if p.name in ("CHANGELOG.md", "test_repo_invariants.py") or "plans" in parts \
                    or "audits" in parts or ".claude" in parts or "build" in parts:
                continue
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            if "verify_layout" in text:
                stale.append(_rel(p))
        assert not stale, "still name verify_layout.sh: " + ", ".join(stale)


# ----------------------------------------------------------- standalone ----

def main() -> int:
    """Run every check with the standard library only, for use before install."""
    failed = 0
    for name, check in CHECKS:
        problems = check()
        if problems:
            failed += 1
            print(f"FAIL  {name}")
            for p in problems:
                print(f"      {p}")
        else:
            print(f"ok    {name}")
    if failed:
        print(f"\n{failed} invariant(s) broken. Fix the above, then rerun.")
        return 1
    print("\nlayout OK -- safe to pip install -e .")
    return 0


if __name__ == "__main__":
    sys.exit(main())
