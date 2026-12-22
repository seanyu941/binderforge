import os
from pathlib import Path

import pytest

from binderforge.settings import (
    Cluster,
    DesignStage,
    Paths,
    Settings,
    SlurmResources,
    env_var_table,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("BINDERFORGE_"):
            monkeypatch.delenv(k, raising=False)


def test_defaults_are_bouchet_shaped():
    s = Settings.load()
    assert s.design.partition == "gpu_h200"
    assert s.design.gpus == "h200:1"
    assert s.fold.msa_partition == "day"
    assert s.triage.screen_top == 128
    # compilation must default OFF -- see docs/vendoring.md, the autocast bug
    assert s.design.compile_model is False


def test_no_default_path_lands_in_scratch():
    """Bouchet purges scratch on a timer; nothing durable may default there."""
    s = Settings.load()
    for p in (s.paths.root, s.paths.runs_dir, s.paths.cache_dir, s.paths.hf_home,
              s.paths.af3_model_dir):
        assert "scratch" not in str(p).lower(), p
        assert "palmer" not in str(p).lower(), (
            f"palmer_scratch is a Grace/McCleary path, not Bouchet: {p}")


def test_env_override_string_and_int(monkeypatch):
    monkeypatch.setenv("BINDERFORGE_DESIGN_PARTITION", "gpu_devel")
    monkeypatch.setenv("BINDERFORGE_DESIGN_CPUS", "4")
    d = DesignStage.from_env()
    assert d.partition == "gpu_devel" and d.cpus == 4


@pytest.mark.parametrize("raw,expected", [
    ("1", True), ("true", True), ("YES", True), ("on", True),
    ("0", False), ("false", False), ("no", False), ("Off", False),
])
def test_env_override_bool(monkeypatch, raw, expected):
    monkeypatch.setenv("BINDERFORGE_DESIGN_USE_SCALING_CRITICS", raw)
    assert DesignStage.from_env().use_scaling_critics is expected


def test_bad_bool_names_the_variable(monkeypatch):
    monkeypatch.setenv("BINDERFORGE_DESIGN_USE_SCALING_CRITICS", "maybe")
    with pytest.raises(ValueError, match="BINDERFORGE_DESIGN_USE_SCALING_CRITICS"):
        DesignStage.from_env()


def test_path_env_expands(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", "$HOME/somewhere")
    assert Paths.from_env().root == tmp_path / "somewhere"


def test_explicit_override_beats_env(monkeypatch):
    monkeypatch.setenv("BINDERFORGE_CLUSTER_ACCOUNT", "pi_env")
    assert Cluster.from_env(account="pi_explicit").account == "pi_explicit"
    assert Cluster.from_env(account=None).account == "pi_env"


def test_with_overrides_is_field_wise():
    s = Settings.load()
    s2 = s.with_overrides(design={"partition": "gpu_devel", "cpus": None})
    assert s2.design.partition == "gpu_devel"
    assert s2.design.cpus == s.design.cpus, "None must not clobber a default"
    assert s.design.partition == "gpu_h200", "original must be untouched"


def test_sbatch_directives():
    r = SlurmResources(partition="gpu_h200", time="02:00:00", cpus=8, mem="48G", gpus="h200:1")
    d = r.sbatch_directives()
    assert "--partition=gpu_h200" in d and "--gpus=h200:1" in d
    assert not any("constraint" in x for x in d), "empty constraint must be omitted"


def test_no_gpu_line_when_unset():
    assert not any("--gpus" in x for x in SlurmResources().sbatch_directives())


def test_describe_is_json_safe():
    import json
    json.dumps(Settings.load().describe())


def test_env_var_table_covers_every_field():
    rows = env_var_table()
    names = {r[0] for r in rows}
    assert "BINDERFORGE_DESIGN_PARTITION" in names
    assert "BINDERFORGE_TRIAGE_SCREEN_TOP" in names
    assert "BINDERFORGE_FOLD_MAX_CANDIDATES" in names
    assert len(names) == len(rows), "duplicate env var names"


# ------------------------------------------------- root is the single source
# Failure mode: a user exported BINDERFORGE_PATHS_ROOT to project space and
# `doctor` reported
#     run root:    /nfs/roberts/project/.../binderforge/runs
#     AF3 weights: /home/user/project/binderforge/models/af3/af3.bin
# because hf_home and af3_model_dir were independent defaults that each
# hardcoded $HOME/project/binderforge. Half-moved state is how a home quota
# fills back up.


def test_setting_root_moves_the_model_paths(monkeypatch):
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", "/nfs/project/me/binderforge")
    p = Paths.from_env()
    assert p.root == Path("/nfs/project/me/binderforge")
    assert p.hf_home == Path("/nfs/project/me/binderforge/models/hf")
    assert p.af3_model_dir == Path("/nfs/project/me/binderforge/models/af3")


def test_explicit_override_still_wins(monkeypatch):
    """A shared lab copy of the weights is a legitimate reason to differ."""
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", "/nfs/project/me/binderforge")
    monkeypatch.setenv("BINDERFORGE_PATHS_HF_HOME", "/shared/lab/hf")
    p = Paths.from_env()
    assert p.hf_home == Path("/shared/lab/hf")
    assert p.af3_model_dir == Path("/nfs/project/me/binderforge/models/af3")


def test_with_overrides_root_also_rebases(monkeypatch):
    s = Settings.load().with_overrides(paths={"root": Path("/elsewhere/bf")})
    assert s.paths.hf_home == Path("/elsewhere/bf/models/hf")
    assert s.paths.af3_model_dir == Path("/elsewhere/bf/models/af3")


def test_with_overrides_can_still_set_a_path_explicitly():
    s = Settings.load().with_overrides(
        paths={"root": Path("/a/bf"), "hf_home": Path("/b/hf")})
    assert s.paths.root == Path("/a/bf")
    assert s.paths.hf_home == Path("/b/hf")
    assert s.paths.af3_model_dir == Path("/a/bf/models/af3")


def test_derived_paths_expand_env_vars(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", "$HOME/somewhere")
    p = Paths.from_env()
    assert p.hf_home == tmp_path / "somewhere" / "models" / "hf"


def test_runs_and_cache_follow_root_too(monkeypatch):
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", "/nfs/project/me/bf")
    p = Paths.from_env()
    assert p.runs_dir == Path("/nfs/project/me/bf/runs")
    assert p.cache_dir == Path("/nfs/project/me/bf/cache")
    assert p.index_path == Path("/nfs/project/me/bf/index.sqlite")


def test_no_path_hardcodes_the_default_root_twice():
    """Each independent default was a chance for them to drift apart."""
    import inspect

    import binderforge.settings as mod

    # The Bouchet default moved to config/sites/bouchet.toml; the neutral one
    # here must still appear exactly once.
    src = inspect.getsource(mod.Paths)
    assert src.count('"$HOME/binderforge"') == 1, \
        "root is the only place the default location should appear"
