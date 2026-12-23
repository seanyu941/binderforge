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

from _platform import BASH, requires_posix_shell, sh_path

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
    out = subprocess.run([BASH, str(script), str(run_dir)], capture_output=True, text=True)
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
    out = subprocess.run([BASH, "-n", sh_path(path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_af3_stages_never_call_run_alphafold_by_name():
    for name in ("01_msa.sh", "02_apo_predict.sh", "06_fold_array.sh"):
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


# ---------------------------------------------------------------- container

def _fake_apptainer(tmp_path: Path) -> Path:
    """An `apptainer` that prints its arguments instead of running a container.

    Enough to prove the provider builds the right command line, which is the
    only thing it is responsible for. Whether Apptainer then does the right
    thing with that line is Apptainer's business, and is not testable without a
    compute node.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    f = bin_dir / "apptainer"
    f.write_text('#!/usr/bin/env bash\necho "APPTAINER $*"\n', encoding="utf-8")
    f.chmod(0o755)
    return bin_dir


def _with_sif(tmp_path: Path, name: str = "fold.sif") -> Path:
    sif = tmp_path / name
    sif.write_text("not really a squashfs image", encoding="utf-8")
    return sif


@pytest.fixture
def spaceless_tmp(tmp_path: Path) -> Path:
    """tmp_path, or a skip if it cannot be used as an AF3_EXEC argument.

    pytest puts tmp_path under the user's temp directory, which on Windows
    includes the account name -- so for an account called "Jane Doe" every
    path below it has a space, and the container provider rightly refuses it.
    The tests using this are about something else, and should say why they
    did not run rather than fail on the one limitation they are not testing.
    That limitation has its own test.
    """
    if any(c.isspace() for c in str(tmp_path)):
        pytest.skip(f"tmp_path has whitespace ({tmp_path}); AF3_EXEC cannot carry it")
    return tmp_path


@requires_posix_shell
def test_container_requires_the_design_environment_to_be_an_image(tmp_path):
    """provider=container with env_mode=conda is a configuration mistake.

    The provider does not quietly rewrite the mode: the two disagreeing is
    worth a loud failure here, before the queue wait, rather than a conda
    error on a GPU node.
    """
    out, _ = _run(tmp_path, "bf_use_provider\nbf_provider_activate_design",
                  {"BF_PROVIDER": "container", "DESIGN_ENV_MODE": "conda"})
    assert out.returncode == EX_CONFIG
    assert "BINDERFORGE_DESIGN_ENV_MODE=apptainer" in out.stderr


@requires_posix_shell
def test_container_accepts_an_apptainer_design_environment(tmp_path):
    bin_dir = _fake_apptainer(tmp_path)
    out, _ = _run(tmp_path, f'export PATH="{sh_path(bin_dir)}:$PATH"\n'
                            "bf_use_provider\nbf_provider_activate_design\necho ACTIVATED",
                  {"BF_PROVIDER": "container", "DESIGN_ENV_MODE": "apptainer"})
    assert out.returncode == 0, out.stderr
    assert "ACTIVATED" in out.stdout


@requires_posix_shell
def test_container_builds_the_af3_command_from_the_image_and_the_binds(spaceless_tmp):
    tmp_path = spaceless_tmp
    """Every directory is bound to ITSELF, and that is the whole point.

    jobs/06_fold_array.sh passes --model_dir and --db_dir as host paths. A bind
    that renamed them would leave AF3 looking for its databases at a path that
    does not exist inside the container -- after the queue wait, on a GPU.
    """
    sif = _with_sif(tmp_path)
    db, models = tmp_path / "db", tmp_path / "models"
    db.mkdir(), models.mkdir()
    out, _ = _run(tmp_path, 'bf_load_af3\necho "EXEC=$AF3_EXEC"',
                  {"BF_PROVIDER": "container", "AF3_EXEC": "",
                   "FOLD_SIF": sh_path(sif), "AF3_DB_DIR": sh_path(db),
                   "AF3_MODEL_DIR": sh_path(models)})
    assert out.returncode == 0, out.stderr
    line = next(ln for ln in out.stdout.splitlines() if ln.startswith("EXEC="))
    assert f"--bind {sh_path(db)}:{sh_path(db)}:ro" in line, line
    assert f"--bind {sh_path(models)}:{sh_path(models)}:ro" in line, line
    assert "--nv" in line and "--cleanenv" in line, line
    assert line.endswith("run_alphafold.py"), line


@requires_posix_shell
def test_container_leaves_an_explicit_af3_exec_alone(tmp_path):
    """A site that has already worked out its invocation keeps it.

    This is also what lets tests/test_fold_pilot.py point AF3_EXEC at the stub
    while the rest of the contract says container.
    """
    sif = _with_sif(tmp_path)
    out, _ = _run(tmp_path, 'bf_load_af3\necho "EXEC=$AF3_EXEC"',
                  {"BF_PROVIDER": "container", "AF3_EXEC": "my-af3-wrapper",
                   "FOLD_SIF": sh_path(sif), "AF3_DB_DIR": "/db"})
    assert out.returncode == 0, out.stderr
    assert "EXEC=my-af3-wrapper" in out.stdout


@requires_posix_shell
def test_container_without_a_fold_image_is_a_config_error(tmp_path):
    out, _ = _run(tmp_path, "bf_load_af3",
                  {"BF_PROVIDER": "container", "AF3_EXEC": "", "FOLD_SIF": "",
                   "AF3_DB_DIR": "/db"})
    assert out.returncode == EX_CONFIG
    assert "BINDERFORGE_FOLD_SIF_PATH" in out.stderr


@requires_posix_shell
def test_container_with_a_missing_fold_image_is_unavailable_not_misconfigured(tmp_path):
    """A named image that is not there is a different failure from none named.

    EX_UNAVAILABLE rather than EX_CONFIG: the configuration is right and the
    file is missing, which is what the exit code is for.
    """
    out, _ = _run(tmp_path, "bf_load_af3",
                  {"BF_PROVIDER": "container", "AF3_EXEC": "",
                   "FOLD_SIF": sh_path(tmp_path / "absent.sif"), "AF3_DB_DIR": "/db"})
    assert out.returncode == EX_UNAVAILABLE
    assert "not found" in out.stderr


@requires_posix_shell
def test_container_refuses_a_path_with_a_space_in_it(tmp_path):
    """bf_run_af3 splits AF3_EXEC on whitespace and cannot carry quoting.

    So a space in the image path would silently become two arguments. Caught
    here, with the reason, rather than surfacing as an apptainer usage error.
    """
    sif = _with_sif(tmp_path, "fold image.sif")
    out, _ = _run(tmp_path, "bf_load_af3",
                  {"BF_PROVIDER": "container", "AF3_EXEC": "",
                   "FOLD_SIF": sh_path(sif), "AF3_DB_DIR": "/db",
                   "AF3_MODEL_DIR": "/models"})
    assert out.returncode == EX_CONFIG
    assert "contains a space" in out.stderr


@requires_posix_shell
def test_the_command_the_container_provider_builds_is_one_bf_run_af3_can_run(spaceless_tmp):
    tmp_path = spaceless_tmp
    """End to end through the real helper, not just a string comparison.

    bf_run_af3 does the whitespace splitting, so building a line the provider
    thinks is right and bf_run_af3 mangles is a real failure mode. This runs
    both halves against a fake apptainer.
    """
    bin_dir = _fake_apptainer(tmp_path)
    sif = _with_sif(tmp_path)
    db, models = tmp_path / "db", tmp_path / "models"
    db.mkdir(), models.mkdir()
    out, _ = _run(tmp_path, f'export PATH="{sh_path(bin_dir)}:$PATH"\n'
                            "bf_load_af3\nbf_run_af3 --json_path=x.json",
                  {"BF_PROVIDER": "container", "AF3_EXEC": "",
                   "FOLD_SIF": sh_path(sif), "AF3_DB_DIR": sh_path(db),
                   "AF3_MODEL_DIR": sh_path(models)})
    assert out.returncode == 0, out.stderr
    assert "APPTAINER exec --nv --cleanenv" in out.stdout
    assert "run_alphafold.py --json_path=x.json" in out.stdout


# -------------------------------------------- container, caught by doctor

def _container_settings(**overrides):
    """Settings for the container provider, independent of the real home.

    The AF3 directories default to paths under $HOME, and the whitespace check
    reads them -- so without pinning them here, these tests would fail on any
    machine whose home directory has a space in it, for a reason unrelated to
    what each test is about.
    """
    from binderforge.settings import Settings
    base = {"cluster": {"provider": "container"},
            "design": {"env_mode": "apptainer"},
            "paths": {"af3_model_dir": "/data/af3/models",
                      "af3_db_dir": "/data/af3/db"}}
    for section, values in overrides.items():
        base.setdefault(section, {}).update(values)
    return Settings.load().with_overrides(**base)


def test_doctor_catches_a_container_provider_with_a_conda_design_env():
    from binderforge import preflight
    s = _container_settings(design={"env_mode": "conda"},
                            fold={"af3_exec": "something"})
    (problem,) = preflight.check_provider(s, JOBS)
    assert "env_mode" in problem.what and "apptainer" in problem.fix


def test_doctor_catches_a_container_provider_with_no_fold_image():
    from binderforge import preflight
    (problem,) = preflight.check_provider(_container_settings(), JOBS)
    assert "no fold image" in problem.what
    assert "BINDERFORGE_FOLD_SIF_PATH" in problem.fix


def test_doctor_catches_a_fold_image_that_is_not_there(spaceless_tmp):
    tmp_path = spaceless_tmp
    from binderforge import preflight
    s = _container_settings(fold={"sif_path": str(tmp_path / "absent.sif")})
    (problem,) = preflight.check_provider(s, JOBS)
    assert "not found" in problem.what


def test_doctor_accepts_a_working_container_configuration(spaceless_tmp):
    tmp_path = spaceless_tmp
    from binderforge import preflight
    sif = _with_sif(tmp_path)
    s = _container_settings(fold={"sif_path": str(sif)},
                            paths={"af3_model_dir": str(tmp_path / "m"),
                                   "af3_db_dir": str(tmp_path / "d")})
    assert preflight.check_provider(s, JOBS) == []


def test_doctor_lets_an_explicit_af3_exec_stand_in_for_the_fold_image():
    """The same precedence as the provider: an explicit command wins."""
    from binderforge import preflight
    s = _container_settings(fold={"af3_exec": "my-af3-wrapper"})
    assert preflight.check_provider(s, JOBS) == []


def test_doctor_catches_a_path_with_whitespace(tmp_path):
    from binderforge import preflight
    sif = _with_sif(tmp_path, "fold image.sif")
    s = _container_settings(fold={"sif_path": str(sif)},
                            paths={"af3_model_dir": str(tmp_path / "m"),
                                   "af3_db_dir": str(tmp_path / "d")})
    (problem,) = preflight.check_provider(s, JOBS)
    assert "whitespace" in problem.what
