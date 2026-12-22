"""Providers: how a site makes software available inside a job.

jobs/_common.sh holds no `module` command; each jobs/providers/<name>.sh
defines bf_provider_activate_design and bf_provider_load_af3. These drive the
real scripts through bash, with a fake `module` that records what it is asked
to do. See jobs/providers/README.md for the contract.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from _platform import requires_posix_shell, sh_path

pytestmark = pytest.mark.integration

JOBS = Path(__file__).resolve().parents[1] / "jobs"
PROVIDERS = sorted((JOBS / "providers").glob("*.sh"))
EX_UNAVAILABLE, EX_CONFIG = 69, 78

#: A stand-in for Lmod's `module` shell function. Loading the AF3 module
#: exports DB_DIR, as Bouchet's does.
FAKE_MODULE = '''
module() {
    echo "MODULE $*" >> "$MODLOG"
    [[ "$1" == load && "$2" == AlphaFold/test ]] && export DB_DIR=/db/from/module
    return 0
}
'''


def _run(tmp_path: Path, body: str,
         contract: dict[str, str]) -> tuple[subprocess.CompletedProcess, list[str]]:
    run_dir = tmp_path / "run"
    (run_dir / "status").mkdir(parents=True, exist_ok=True)
    (run_dir / "test.env").write_text(
        "".join(f'{k}="{v}"\n' for k, v in contract.items()), encoding="utf-8")
    log = tmp_path / "module.log"
    log.write_text("", encoding="utf-8")
    script = tmp_path / "t.sh"
    script.write_text(
        f'source {sh_path(JOBS / "_common.sh")} "$1"\nbf_load test.env\n'
        f'export MODLOG={sh_path(log)}\n{FAKE_MODULE}\n{body}\n', encoding="utf-8")
    out = subprocess.run(["bash", str(script), str(run_dir)], capture_output=True, text=True)
    return out, log.read_text(encoding="utf-8").splitlines()


# ---------------------------------------------------------------- structure

def test_common_sh_runs_no_module_command():
    """The whole point: the site's module system is a provider's business."""
    for n, line in enumerate((JOBS / "_common.sh").read_text().splitlines(), 1):
        code = line.split("#", 1)[0]
        assert not re.search(r"(^|[;&|(]\s*)module\s", code.strip()), f"_common.sh:{n}: {line}"


@pytest.mark.parametrize("path", PROVIDERS, ids=lambda p: p.stem)
def test_every_provider_defines_both_hooks(path):
    text = path.read_text()
    for hook in ("bf_provider_activate_design", "bf_provider_load_af3"):
        assert re.search(rf"^{hook}\(\)\s*{{", text, re.M), f"{path.name} lacks {hook}"


@requires_posix_shell
@pytest.mark.parametrize("path", PROVIDERS, ids=lambda p: p.stem)
def test_every_provider_is_valid_bash(path):
    out = subprocess.run(["bash", "-n", sh_path(path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_af3_stages_never_call_run_alphafold_by_name():
    for name in ("01_msa.sbatch", "02_apo_predict.sbatch", "06_fold_array.sbatch"):
        body = (JOBS / name).read_text()
        assert "bf_run_af3" in body and "run_alphafold.py" not in body, name


# --------------------------------------------------------------------- lmod

@requires_posix_shell
@pytest.mark.parametrize("mode,tool", [("conda", "miniconda"), ("apptainer", "Apptainer")])
def test_lmod_purges_before_loading_the_design_tool(tmp_path, mode, tool):
    """A login-node module following the job is the commonest wrong-Python cause."""
    out, calls = _run(tmp_path, "bf_use_provider\nbf_provider_activate_design",
                      {"BF_PROVIDER": "lmod", "DESIGN_ENV_MODE": mode})
    assert out.returncode == 0, out.stderr
    assert calls == ["MODULE purge", f"MODULE load {tool}"]


@requires_posix_shell
def test_lmod_loads_af3_and_takes_the_databases_from_the_module(tmp_path):
    out, calls = _run(tmp_path, 'bf_load_af3\necho "DB=$AF3_DB_DIR"',
                      {"BF_PROVIDER": "lmod", "AF3_MODULE": "AlphaFold/test",
                       "AF3_DB_DIR": ""})
    assert out.returncode == 0, out.stderr
    assert calls == ["MODULE load AlphaFold/test"]
    assert "DB=/db/from/module" in out.stdout


@requires_posix_shell
def test_lmod_without_a_module_name_is_a_config_error(tmp_path):
    out, calls = _run(tmp_path, "bf_load_af3",
                      {"BF_PROVIDER": "lmod", "AF3_MODULE": "", "AF3_DB_DIR": "/db"})
    assert out.returncode == EX_CONFIG
    assert "BINDERFORGE_FOLD_AF3_MODULE" in out.stderr and not calls


@requires_posix_shell
def test_a_contract_from_before_providers_still_uses_modules(tmp_path):
    """Run directories made before this change have no BF_PROVIDER."""
    out, calls = _run(tmp_path, "bf_load_af3",
                      {"AF3_MODULE": "AlphaFold/test", "AF3_DB_DIR": ""})
    assert out.returncode == 0, out.stderr
    assert calls == ["MODULE load AlphaFold/test"]


# --------------------------------------------------------------------- path

@requires_posix_shell
def test_path_provider_touches_no_module_system(tmp_path):
    out, calls = _run(tmp_path, 'bf_load_af3\necho "DB=$AF3_DB_DIR"\n'
                                "bf_use_provider\nbf_provider_activate_design",
                      {"BF_PROVIDER": "path", "AF3_MODULE": "AlphaFold/test",
                       "AF3_DB_DIR": "/staged/db", "DESIGN_ENV_MODE": "conda"})
    assert out.returncode == 0, out.stderr
    assert calls == [], "the path provider must never call module"
    assert "DB=/staged/db" in out.stdout


@requires_posix_shell
def test_path_provider_needs_the_databases_named(tmp_path):
    out, _ = _run(tmp_path, "bf_load_af3", {"BF_PROVIDER": "path", "AF3_DB_DIR": ""})
    assert out.returncode == EX_CONFIG
    assert "BINDERFORGE_PATHS_AF3_DB_DIR" in out.stderr


# ----------------------------------------------------------- choosing / running

@requires_posix_shell
def test_an_unknown_provider_lists_the_real_ones(tmp_path):
    out, _ = _run(tmp_path, "bf_load_af3", {"BF_PROVIDER": "atlantis", "AF3_DB_DIR": "/db"})
    assert out.returncode == EX_CONFIG
    assert "atlantis" in out.stderr and "lmod" in out.stderr and "path" in out.stderr


@requires_posix_shell
@pytest.mark.parametrize("exec_line,expect", [
    ("", "RUN_ALPHAFOLD --json_path=x.json"),
    ("af3wrap --gpu", "AF3WRAP --gpu --json_path=x.json"),
])
def test_bf_run_af3_runs_the_configured_command(tmp_path, exec_line, expect):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, tag in (("run_alphafold.py", "RUN_ALPHAFOLD"), ("af3wrap", "AF3WRAP")):
        f = bin_dir / name
        f.write_text(f'#!/usr/bin/env bash\necho "{tag} $*"\n', encoding="utf-8")
        f.chmod(0o755)
    out, _ = _run(tmp_path, f'export PATH="{sh_path(bin_dir)}:$PATH"\n'
                            "bf_run_af3 --json_path=x.json",
                  {"AF3_EXEC": exec_line})
    assert out.returncode == 0, out.stderr
    assert expect in out.stdout


def test_preflight_reports_an_unknown_provider_before_anything_is_queued(monkeypatch):
    from binderforge import preflight
    from binderforge.settings import Settings

    assert preflight.check_provider(Settings.load(), JOBS) == []
    bad = Settings.load().with_overrides(cluster={"provider": "atlantis"})
    (problem,) = preflight.check_provider(bad, JOBS)
    assert "atlantis" in problem.what and "lmod" in problem.fix and problem.fatal
