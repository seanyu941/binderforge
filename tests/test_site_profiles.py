"""Site profiles: the one place a cluster's specifics live.

Precedence, lowest to highest: settings.py defaults -> site profile ->
BINDERFORGE_* env -> CLI. The acceptance check for Phase 4 is the last test:
under the generic profile, `binderforge doctor` names no site.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from _platform import set_fake_home
from _site_tokens import SITE_TOKEN_RE
from binderforge.settings import SITES_DIR, Settings, default_site, env_var_table

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("BINDERFORGE_"):
            monkeypatch.delenv(k, raising=False)


def _profile(tmp_path: Path, body: str) -> Path:
    p = tmp_path / "site.toml"
    p.write_text(body, encoding="utf-8")
    return p


# ------------------------------------------------------------------ the code

def test_code_defaults_name_no_site():
    """Every default in settings.py is site-neutral; profiles add the rest."""
    s = Settings()
    for section in dataclasses.fields(s):
        for f in dataclasses.fields(getattr(s, section.name)):
            value = str(getattr(getattr(s, section.name), f.name))
            assert not SITE_TOKEN_RE.search(value), f"{section.name}.{f.name} = {value!r}"


def test_neutral_partitions_are_omitted_from_sbatch():
    """Empty means "the cluster's default", which only works if no flag is sent."""
    directives = Settings().fold.msa.sbatch_directives()
    assert not any(d.startswith("--partition") for d in directives)


# --------------------------------------------------------------- the profiles

@pytest.mark.parametrize("path", sorted(SITES_DIR.glob("*.toml")), ids=lambda p: p.stem)
def test_every_built_in_profile_loads(path):
    s = Settings.load(site=path.stem)
    assert s.site.name == path.stem
    assert Path(s.site.profile) == path


def test_the_default_site_comes_from_config_and_is_bouchet_shaped():
    assert default_site() == "bouchet"
    s = Settings.load()
    assert s.site.name == "bouchet"
    assert s.design.partition == "gpu_h200" and s.design.gpus == "h200:1"
    assert s.fold.msa.partition == "day"


def test_a_profile_can_be_a_path(tmp_path):
    p = _profile(tmp_path, '[site]\nname = "mine"\n[design]\npartition = "a100"\n')
    s = Settings.load(site=str(p))
    assert s.site.name == "mine" and s.design.partition == "a100"


def test_precedence_default_profile_env_cli(tmp_path, monkeypatch):
    p = _profile(tmp_path, '[design]\npartition = "from-profile"\ncpus = 3\n')
    s = Settings.load(site=str(p))
    assert s.design.partition == "from-profile" and s.design.cpus == 3
    assert s.design.mem == Settings().design.mem, "untouched fields keep the default"

    monkeypatch.setenv("BINDERFORGE_DESIGN_PARTITION", "from-env")
    s = Settings.load(site=str(p))
    assert s.design.partition == "from-env", "env beats the profile"
    assert s.design.cpus == 3, "and leaves the profile's other fields alone"

    s = s.with_overrides(design={"partition": "from-cli"})
    assert s.design.partition == "from-cli", "CLI beats env"


def test_profile_strings_parse_like_env_vars(tmp_path):
    p = _profile(tmp_path, '[design]\nuse_scaling_critics = "no"\nsteps = "12"\n')
    s = Settings.load(site=str(p))
    assert s.design.use_scaling_critics is False and s.design.steps == 12


@pytest.mark.parametrize("body,needle", [
    ('[design]\npartiton = "x"\n', "no field 'partiton'"),
    ('[desing]\npartition = "x"\n', "unknown table"),
    ('[design]\ncpus = "many"\n', "cpus"),
    ('[design]\ncpus = 1.5\n', "[design].cpus: Input should be a valid integer"),
    ('[design]\nsteps = true\n', "is a boolean, not a int"),
    ('[site]\nlogin = "x"\n', "[site] has no field"),
], ids=["typo-key", "typo-table", "bad-string", "wrong-type", "bool-as-int", "site-key"])
def test_mistakes_in_a_profile_are_loud(tmp_path, body, needle):
    with pytest.raises(ValueError, match=None) as e:
        Settings.load(site=str(_profile(tmp_path, body)))
    assert needle in str(e.value)


def test_an_empty_value_unsets_an_optional_field(monkeypatch):
    """It used to become "" -- or, for a path, Path("."): the current directory."""
    monkeypatch.setenv("BINDERFORGE_DESIGN_SIF_PATH", "")
    monkeypatch.setenv("BINDERFORGE_CLUSTER_ACCOUNT", "")
    s = Settings.load()
    assert s.design.sif_path is None
    assert s.cluster.account is None


def test_an_env_error_names_the_variable(monkeypatch):
    monkeypatch.setenv("BINDERFORGE_DESIGN_CPUS", "eight")
    with pytest.raises(ValueError, match=r"BINDERFORGE_DESIGN_CPUS.*'eight'"):
        Settings.load()


def test_an_unknown_site_lists_the_real_ones():
    with pytest.raises(ValueError) as e:
        Settings.load(site="atlantis")
    assert "bouchet" in str(e.value) and "generic-slurm" in str(e.value)


def test_the_manifest_records_which_profile_ran(tmp_path):
    d = Settings.load(site="generic-slurm").describe()
    assert d["site.name"] == "generic-slurm"
    assert d["site.profile"].endswith("generic-slurm.toml")
    assert not any(k.startswith("site.") and k not in ("site.name", "site.profile")
                   for k in d), "advice wording is not provenance"


def test_site_wording_is_not_an_env_var():
    """BINDERFORGE_SITE picks the profile; its fields are not separately set."""
    assert not any(row[2].startswith("site.") for row in env_var_table())


# ------------------------------------------------- what reaches the user

def test_scheduler_setting_reaches_every_cli_command(monkeypatch):
    """`run` used to pass "auto" and ignore BINDERFORGE_CLUSTER_SCHEDULER."""
    from binderforge.cli.app import service

    monkeypatch.setenv("BINDERFORGE_CLUSTER_SCHEDULER", "local")
    assert service().scheduler_name == "local"
    assert service("slurm").scheduler_name == "slurm", "--scheduler still wins"


def test_estimate_note_carries_only_the_sites_own_cost():
    from types import SimpleNamespace

    from binderforge.design import planner

    plan = SimpleNamespace(n_tasks=2, n_designs=12)  # all estimate() reads
    generic = planner.estimate(plan)["note"]
    assert not SITE_TOKEN_RE.search(generic) and "--minutes-per-task" in generic
    bouchet = planner.estimate(plan, cost_note=Settings.load().site.cost_note)["note"]
    assert "free" in bouchet and "--minutes-per-task" in bouchet


@pytest.mark.parametrize("site,expect_site_words", [
    ("generic-slurm", False),   # the acceptance check
    ("bouchet", True),          # the control: wording does reach doctor's output
])
def test_doctor_names_a_site_only_when_that_site_is_chosen(
        tmp_path, monkeypatch, site, expect_site_words):
    from typer.testing import CliRunner

    from binderforge.cli.app import app

    # Isolate from the machine running the test: its home, its PATH and its
    # real project storage would otherwise leak site paths into the output.
    set_fake_home(monkeypatch, tmp_path / "home")
    (tmp_path / "home").mkdir()
    monkeypatch.setattr("shutil.which", lambda _name: None)
    env = {"BINDERFORGE_SITE": site,
           "BINDERFORGE_CLUSTER_SCHEDULER": "slurm",
           "BINDERFORGE_PATHS_ROOT": str(tmp_path / "root")}
    for args in (["doctor"], ["doctor", "--json"]):
        out = CliRunner().invoke(app, args, env=env).output
        hits = sorted({m.group(0) for m in SITE_TOKEN_RE.finditer(out)})
        if expect_site_words:
            assert hits, f"{site}: its own wording never reached `{' '.join(args)}`"
        else:
            assert not hits, f"{site} `{' '.join(args)}` names a site: {hits}\n{out}"


def test_the_checked_in_profile_schema_is_current():
    import json

    from binderforge.settings import site_profile_schema

    path = SITES_DIR / "site-profile.schema.json"
    assert json.loads(path.read_text(encoding="utf-8")) == site_profile_schema(), \
        "stale: run `make schema` and commit config/sites/site-profile.schema.json"


def test_the_schema_covers_exactly_what_the_loader_accepts():
    from binderforge.settings import site_profile_schema

    props = site_profile_schema()["properties"]
    keys = {f"{t}.{k}" for t, tbl in props.items() if t != "site"
            for k in tbl["properties"]}
    assert keys == {row[2] for row in env_var_table()}


@pytest.mark.parametrize("path", sorted(SITES_DIR.glob("*.toml")), ids=lambda p: p.stem)
def test_every_built_in_profile_points_at_the_schema(path):
    assert path.read_text(encoding="utf-8").startswith("#:schema ./site-profile.schema.json\n")


def test_the_schema_is_the_same_on_every_machine(tmp_path, monkeypatch):
    """It once embedded the generating machine's expanded home directory."""
    from binderforge.settings import site_profile_schema

    set_fake_home(monkeypatch, tmp_path / "alice")
    a = site_profile_schema()
    set_fake_home(monkeypatch, tmp_path / "bob")
    b = site_profile_schema()
    assert a == b
    assert "alice" not in str(a) and str(tmp_path) not in str(a)
