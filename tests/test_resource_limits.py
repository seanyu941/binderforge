"""Diagnosing failures a job script cannot report about itself.

 the design loop completed all 150 steps, then the log
simply stopped mid-line while loading critics. No traceback, and the stage
stayed marked "running" -- because SIGKILL cannot be trapped, so the EXIT trap
never fired.

Root cause was a settings bug of mine: `DesignStage.mem` is HOST RAM, and I
had cut it to 48G on the strength of a 22 GiB *VRAM* measurement. Upstream's
own config asks for 80G, with a note that the scaling critics drive it.
"""
from __future__ import annotations

import subprocess

import pytest

from _platform import (
    BASH,
    make_sparse,
    requires_posix_paths,
    requires_posix_shell,
    set_fake_home,
    sh_path,
)
from binderforge.schedulers.slurm_sched import SlurmScheduler
from binderforge.settings import Settings
from binderforge.units import parse_size

pytestmark = pytest.mark.integration

# ------------------------------------------------------------ the settings bug

def test_design_host_memory_is_not_sized_from_vram():
    """VRAM was 22 GiB at batch_size=1; host RAM is a different quantity."""
    s = Settings.load()
    gib = int(s.design.mem.rstrip("Gg"))
    assert gib >= 80, (
        "host RAM must cover all critics resident at once; upstream asks for 80G"
    )


def test_modal_memory_matches_upstream():
    assert Settings.load().modal.memory_mb >= 80 * 1024


def test_docstring_warns_about_the_confusion():
    import binderforge.settings as mod

    doc = mod.DesignStage.__doc__ or ""
    assert "HOST RAM" in doc
    assert "VRAM" in doc
    assert "batch_size=6" in doc, "VRAM scales with batch size; record it"


def test_scaling_critics_is_documented_as_the_lever():
    doc = Settings.load().design.__doc__ or ""
    assert "use_scaling_critics" in doc


# --------------------------------------------------------------- sacct detail

def _sched(rows: list[str]):
    class R:
        def __call__(self, cmd, **kw):
            return subprocess.CompletedProcess(cmd, 0, "\n".join(rows), "")

    return SlurmScheduler(runner=R())


def test_details_reports_out_of_memory_with_numbers():
    s = _sched([
        "23147860|OUT_OF_MEMORY|||00:04:12|0:125",
        "23147860.batch|OUT_OF_MEMORY|51203204K|96G|00:04:12|0:125",
        "23147860.extern|COMPLETED|1024K|96G|00:04:12|0:0",
    ])
    got = s.details(["23147860"])["23147860"]
    assert got["state"] == "OUT_OF_MEMORY"
    assert got["max_rss"] == "51203204K"
    assert got["req_mem"] == "96G"
    assert got["elapsed"] == "00:04:12"


def test_details_takes_the_largest_max_rss():
    """.batch and .extern both report; the parent row often reports nothing."""
    s = _sched([
        "99||||00:01:00|0:0",
        "99.extern|COMPLETED|1024K|8G|00:01:00|0:0",
        "99.batch|COMPLETED|7000000K|8G|00:01:00|0:0",
    ])
    assert s.details(["99"])["99"]["max_rss"] == "7000000K"


def test_details_survives_a_failing_sacct():
    class R:
        def __call__(self, cmd, **kw):
            return subprocess.CompletedProcess(cmd, 1, "", "sacct: error")

    assert SlurmScheduler(runner=R()).details(["1"]) == {}


def test_details_empty_for_no_jobs():
    assert _sched([]).details([]) == {}


@pytest.mark.parametrize("text,expected", [
    # Slurm's suffixes are BINARY. These expectations were 1e3-based until
    # 2026-12-26 -- written to match what the parser did rather than what
    # sacct means, so they could never have caught the error.
    ("51203204K", 51203204 * 1024),
    ("3.5G", 3.5 * 1024**3),
    ("96G", 96 * 1024**3),
    # ReqMem carries a per-node / per-cpu tag on most Slurm versions. This
    # used to make the whole string unparseable, so every real ReqMem came
    # back as 0.0 and said nothing about it.
    ("80Gn", 80 * 1024**3),
    ("96Gc", 96 * 1024**3),
    ("4000Mn", 4000 * 1024**2),
    ("1024", 1024.0),
    ("", 0.0),
    ("weird", 0.0),
])
def test_size_parsing(text, expected):
    assert parse_size(text) == pytest.approx(expected)


def test_the_two_slurm_size_parsers_agree():
    """accounting and the CLI must not disagree about what 96G means.

    They did: accounting read binary, units read decimal, and the gap was
    6.9% on a G value. accounting now delegates, so this pins that they stay
    one parser rather than two that happen to match today.
    """
    from binderforge.accounting import _bytes

    for text in ("96G", "80Gn", "51203204K", "4000Mn", "3.5G"):
        assert _bytes(text) == int(parse_size(text)), text


def test_a_sacct_field_with_no_measurement_reads_as_absent():
    """sacct writes an empty field, or 0, for a step that recorded nothing.

    accounting distinguishes that from a number -- None, not 0 -- because
    every consumer of max_rss_bytes filters on None and a bogus zero would
    drag a stage's reported peak down.
    """
    from binderforge.accounting import _bytes

    assert _bytes("") is None
    assert _bytes(None) is None
    assert _bytes("0") is None
    assert _bytes("weird") is None
    assert _bytes("27224K") == 27224 * 1024


# ------------------------------------------------------------ exit-code advice

def test_common_exit_codes_are_explained():
    from pathlib import Path

    common = (Path(__file__).resolve().parent.parent / "jobs" / "_common.sh").read_text()
    assert "bf_explain_exit" in common
    seg = common[common.index("bf_explain_exit()"):]
    assert "137)" in seg and "MEMORY" in seg, "137 is the OOM/scancel signal"
    assert "143)" in seg and "time limit" in seg
    assert "sacct" in seg, "point at the command that has the numbers"


def _render_status(payload: dict) -> str:
    """Run the real status command against a canned payload and capture it.

    Asserting on rendered output rather than on source text: the earlier
    version of these tests searched cmd_status.py for phrases, and broke when
    a message was wrapped across two source lines while the output was
    unchanged.
    """
    import contextlib
    import io
    from unittest import mock

    from binderforge.cli import cmd_status

    buf = io.StringIO()
    with mock.patch.object(cmd_status.Service, "run_status", return_value=payload), \
            contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
        cmd_status.status("x", json_out=False)
    return buf.getvalue()


def _killed_payload(state: str, max_rss: str, exit_code: str = "1:0") -> dict:
    return {
        "run_id": "r_20260822_214629_ccc66a2b", "run_dir": "/nfs/x/runs/r",
        "target": {"label": "1mkc"}, "scaffold": "vhh:cdr=default",
        "stages": ["msa", "design"], "states": {"msa": "ok", "design": "running"},
        "jobs": {"bforge-msa-x": "1", "bforge-design-x": "2"},
        "scheduler_states": {"2": state},
        "scheduler_detail": {"2": {"state": state, "max_rss": max_rss,
                                   "req_mem": "96G", "elapsed": "00:00:12",
                                   "exit_code": exit_code}},
        "skipped": {}, "failures": {},
    }


def test_out_of_memory_reports_the_numbers():
    out = _render_status(_killed_payload("OUT_OF_MEMORY", "95000000K"))
    assert "memory: used 95000000K of 96G" in out
    assert "BINDERFORGE_DESIGN_MEM" in out


def test_plain_failure_does_not_blame_memory():
    """2.8 MB against a 96G request is not a memory problem."""
    out = _render_status(_killed_payload("FAILED", "2920K", exit_code="69:0"))
    assert "memory: used" not in out, "quoting MaxRSS here points at the wrong cause"
    assert "BINDERFORGE_DESIGN_MEM" not in out
    assert "died before loading models" in out
    assert "not a resource one" in out
    assert "exit 69:0" in out


def test_plain_failure_points_at_the_stage_log():
    out = _render_status(_killed_payload("FAILED", "2920K"))
    assert "/nfs/x/runs/r/logs/" in out and "design" in out
    assert "--failed" in out


def test_large_rss_failure_does_not_claim_it_never_loaded():
    out = _render_status(_killed_payload("FAILED", "80000000K"))
    assert "died before loading models" not in out


def test_timeout_reports_elapsed_not_memory():
    out = _render_status(_killed_payload("TIMEOUT", "5000K"))
    assert "ran for 00:00:12" in out
    assert "BINDERFORGE_DESIGN_TIME" in out
    assert "memory: used" not in out


def test_service_exposes_scheduler_detail():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "api" / "service.py").read_text()
    assert "scheduler_detail" in src


# ------------------------------------------------------------- exit codes
# `ExitCode 78:0` from sacct was ambiguous enough to mislead a diagnosis: it
# meant six different things, from "conda env missing" to "the worker raised".
# sysexits.h conventions now separate them.

COMMON = __import__("pathlib").Path(__file__).resolve().parent.parent / "jobs" / "_common.sh"


def test_exit_codes_are_distinct_and_named():
    t = COMMON.read_text()
    for name, code in [("BF_EX_USAGE", "64"), ("BF_EX_DATAERR", "65"),
                       ("BF_EX_UNAVAILABLE", "69"), ("BF_EX_SOFTWARE", "70"),
                       ("BF_EX_CONFIG", "78")]:
        assert f"readonly {name}={code}" in t, name


def test_no_bare_exit_78_remains_in_common():
    """Every non-obvious failure used to collapse onto 78."""
    import re

    t = COMMON.read_text()
    body = t[t.index("bf_log()"):]
    bare = re.findall(r"exit 78\b", body)
    assert not bare, f"{len(bare)} bare `exit 78` left; use a named code"


def test_worker_failure_is_software_not_config():
    """bf_fail means the stage's program failed, which is EX_SOFTWARE."""
    t = COMMON.read_text()
    seg = t[t.index("bf_fail()"):t.index("bf_logfile()")]
    assert 'exit "$BF_EX_SOFTWARE"' in seg
    assert "$2 is" in seg, "guard against reading the message as a code"


@requires_posix_shell
def test_bf_fail_does_not_treat_the_message_as_an_exit_code(tmp_path):
    """bf_fail <stage> <message...> -- $2 is a word, not a code."""
    import subprocess

    from binderforge import runs

    rd = runs.allocate(tmp_path, "t")
    s = tmp_path / "t.sh"
    s.write_text(
        f'source {sh_path(COMMON)} "$1"\n'
        'bf_fail design "77 things went wrong"\n')
    out = subprocess.run([BASH, str(s), str(rd.path)],
                         capture_output=True, text=True)
    assert out.returncode == 70, "a message starting with a number must not set the code"
    assert "77 things went wrong" in rd.failure_reason("design")


def test_cli_hints_match_the_shell_codes():
    from binderforge.cli.cmd_status import _EXIT_HINTS

    t = COMMON.read_text()
    for code in ("64", "65", "69", "70", "78", "137", "143"):
        assert code in _EXIT_HINTS, f"CLI cannot explain exit {code}"
        assert f"{code})" in t, f"shell cannot explain exit {code}"


def test_status_explains_the_exit_code_of_a_failed_stage():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "cli" / "cmd_status.py").read_text()
    assert "_EXIT_HINTS" in src
    assert '.get("exit_code"' in src
    assert "_EXIT_HINTS.get(" in src


# ------------------------------------------------------------- home quota
# "fatal: could not create work tree dir: Disk quota exceeded" on a git clone,
# caused by this workload filling a quota-limited home with pip's CUDA wheel
# cache and conda environments. The symptom points nowhere near the cause.

from pathlib import Path as _Path


def _fake_home(tmp_path, monkeypatch):
    # set_fake_home, not setenv("HOME"): on Windows `expanduser` -- and so
    # `Path.home()`, which is what check_home_storage calls -- reads
    # USERPROFILE and then HOMEDRIVE+HOMEPATH, and ignores HOME entirely. A
    # test that sets only HOME measures the developer's real home directory.
    set_fake_home(monkeypatch, tmp_path)
    monkeypatch.delenv("PIP_CACHE_DIR", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    return tmp_path


def _sparse(path: _Path, size: int):
    # The name is a POSIX assumption: truncate() is free on ext4 and xfs, but
    # CPython's goes through _chsize_s on Windows, which zero-fills, so these
    # five tests physically wrote ~17 GB and cost over half the suite's wall
    # time. make_sparse asks NTFS for a sparse file instead. Not marked slow:
    # that would hide the coverage from Linux, where it was never slow.
    make_sparse(path, size)


def test_large_pip_cache_in_home_is_flagged(tmp_path, monkeypatch):
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    _sparse(home / ".cache" / "pip" / "big.whl", 3_000_000_000)
    problems = preflight.check_home_storage()
    assert any("wheel cache" in p.what for p in problems)
    fix = next((p.fix for p in problems if "wheel cache" in p.what), None)
    assert fix is not None, f"no wheel-cache problem among {problems}"
    assert "pip cache purge" in fix and "PIP_CACHE_DIR" in fix


def test_small_pip_cache_is_ignored(tmp_path, monkeypatch):
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    _sparse(home / ".cache" / "pip" / "small.whl", 1_000_000)
    assert not any("wheel cache" in p.what for p in preflight.check_home_storage())


def test_pip_cache_outside_home_is_ignored(tmp_path, monkeypatch):
    from binderforge import preflight

    _fake_home(tmp_path, monkeypatch)
    elsewhere = tmp_path.parent / "scratch-cache"
    _sparse(elsewhere / "big.whl", 3_000_000_000)
    monkeypatch.setenv("PIP_CACHE_DIR", str(elsewhere))
    assert not any("wheel cache" in p.what for p in preflight.check_home_storage())
    elsewhere.joinpath("big.whl").unlink()


def test_large_hf_cache_in_home_is_flagged(tmp_path, monkeypatch):
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    _sparse(home / ".cache" / "huggingface" / "model.safetensors", 5_000_000_000)
    problems = preflight.check_home_storage()
    assert any("HuggingFace" in p.what for p in problems)


def test_usage_counts_files_not_just_bytes(tmp_path):
    """The file-count quota is the one people forget: a conda env is ~150k
    files against a typical 500k home limit, at modest byte size."""
    from binderforge.preflight import _dir_usage

    d = tmp_path / "many"
    d.mkdir()
    for i in range(500):
        (d / f"f{i}").write_bytes(b"x" * 10)
    gb, files, capped = _dir_usage(d)
    assert files == 500 and not capped
    assert gb < 0.001, "tiny in bytes, but 500 files"


def test_usage_is_capped_so_it_cannot_hang(tmp_path):
    from binderforge.preflight import _dir_usage

    d = tmp_path / "big"
    d.mkdir()
    for i in range(50):
        (d / f"f{i}").write_bytes(b"x")
    _gb, files, capped = _dir_usage(d, cap_files=10)
    assert capped and files > 10


def test_usage_does_not_follow_symlinks_out_of_home(tmp_path, symlinks):
    """A ~/.conda/envs symlinked into project costs home nothing."""
    from binderforge.preflight import _dir_usage

    real = tmp_path / "project_envs"
    real.mkdir()
    (real / "big").write_bytes(b"x" * 100_000)
    home_like = tmp_path / "home"
    home_like.mkdir()
    (home_like / "envs").symlink_to(real)
    _gb, files, _ = _dir_usage(home_like)
    assert files == 0, "the symlink itself must not be counted as its target"


def test_working_in_home_is_mentioned(tmp_path, monkeypatch):
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    monkeypatch.chdir(home)
    problems = preflight.check_home_storage()
    p = next((x for x in problems if "working inside your home" in x.what), None)
    assert p is not None, f"no 'working inside your home' problem among {problems}"
    assert not p.fatal
    assert "cd ~/project && git clone" in p.fix


def test_working_outside_home_is_not_mentioned(tmp_path, monkeypatch):
    from binderforge import preflight

    _fake_home(tmp_path, monkeypatch)
    other = tmp_path.parent / "elsewhere"
    other.mkdir(exist_ok=True)
    monkeypatch.chdir(other)
    assert not any("working inside your home" in p.what
                   for p in preflight.check_home_storage())


@requires_posix_paths
def test_conda_env_report_includes_a_file_count(tmp_path, monkeypatch):
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    envs = home / ".conda" / "envs" / "e" / "lib"
    envs.mkdir(parents=True)
    for i in range(50):
        (envs / f"f{i}.so").write_bytes(b"x")
    found = preflight.check_home_storage()
    what = next((p.what for p in found if ".conda/envs" in p.what), None)
    assert what is not None, f"no .conda/envs problem among {found}"
    import re
    m = re.search(r"([\d,]+)\+? files", what)
    assert m, what
    # 50 files plus the two directories that hold them.
    assert int(m.group(1).replace(",", "")) >= 50


@requires_posix_paths
def test_real_conda_envs_dir_is_flagged(tmp_path, monkeypatch):
    """On Bouchet the miniconda module symlinks this into project space."""
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    (home / ".conda" / "envs").mkdir(parents=True)
    from binderforge.settings import Settings

    bouchet = Settings.load(site="bouchet").site
    problems = preflight.check_home_storage(site=bouchet)
    p = next((x for x in problems if ".conda/envs" in x.what), None)
    assert p is not None, f"no .conda/envs problem among {problems}"
    assert not p.fatal, "a warning: the env may still work, it is just in the wrong place"
    assert "symlink" in p.what
    assert "module load miniconda" in p.fix, "the Bouchet profile names the module"

    # Without a site the advice is still right, and names no site's module.
    generic = next(x for x in preflight.check_home_storage() if ".conda/envs" in x.what)
    assert "symlink" in generic.fix and "miniconda" not in generic.fix


def test_symlinked_conda_envs_is_fine(tmp_path, monkeypatch, symlinks):
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    target = tmp_path.parent / "project-envs"
    target.mkdir(exist_ok=True)
    (home / ".conda").mkdir(parents=True)
    (home / ".conda" / "envs").symlink_to(target)
    assert not any(".conda/envs" in p.what for p in preflight.check_home_storage())


def test_clean_home_produces_nothing(tmp_path, monkeypatch):
    from binderforge import preflight

    _fake_home(tmp_path, monkeypatch)
    assert preflight.check_home_storage() == []


def test_home_storage_is_part_of_doctor():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "preflight.py").read_text()
    assert "check_home_storage(" in src[src.index("def run("):]


def test_setup_keeps_pip_cache_out_of_home():
    from pathlib import Path

    t = (Path(__file__).resolve().parent.parent / "env"
         / "design_bouchet.sh").read_text()
    assert "PIP_CACHE_DIR" in t
    assert 'TMPDIR:-/tmp' in t
    # and it must be set before anything pip-installs
    assert t.index("PIP_CACHE_DIR") < t.index("pip install"), \
        "the cache location must be chosen before the first download"


def test_setup_warns_about_unsymlinked_conda_envs():
    from pathlib import Path

    t = (Path(__file__).resolve().parent.parent / "env"
         / "design_bouchet.sh").read_text()
    assert 'HOME/.conda/envs" && ! -L' in t


# --------------------------------------------------- code vs data separation
# The default data root is $HOME/project/binderforge and the repo is also
# called binderforge, so "clone it into project space" puts one on top of the
# other. .gitignore lists runs/, models/ and cache/, and `git clean -fdx`
# deletes ignored files -- so that collision can destroy the AF3 weights and
# every run at once.


def test_checkout_inside_data_root_is_fatal(tmp_path):
    from binderforge import preflight
    from binderforge.settings import Settings

    root = tmp_path / "project" / "binderforge"
    (root / "jobs").mkdir(parents=True)
    s = Settings.load().with_overrides(paths={"root": root})
    problems = preflight.check_layout(s, root / "jobs")
    assert problems and problems[0].fatal
    assert "overlap" in problems[0].what
    assert "git clean -fdx" in problems[0].fix


def test_data_root_inside_checkout_is_also_caught(tmp_path):
    from binderforge import preflight
    from binderforge.settings import Settings

    repo = tmp_path / "code" / "binderforge"
    (repo / "jobs").mkdir(parents=True)
    inner = repo / "runs_root"
    inner.mkdir()
    s = Settings.load().with_overrides(paths={"root": inner})
    assert preflight.check_layout(s, repo / "jobs")


def test_separated_layout_is_clean(tmp_path):
    from binderforge import preflight
    from binderforge.settings import Settings

    data = tmp_path / "project" / "binderforge"
    data.mkdir(parents=True)
    repo = tmp_path / "project" / "code" / "binderforge"
    (repo / "jobs").mkdir(parents=True)
    s = Settings.load().with_overrides(paths={"root": data})
    assert preflight.check_layout(s, repo / "jobs") == []


def test_layout_check_is_wired_into_doctor():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "preflight.py").read_text()
    assert "check_layout(s, jobs_dir)" in src[src.index("def run("):]


def test_gitignore_would_make_a_collision_destructive():
    """The premise of the check: these are ignored, so `git clean -fdx` eats them."""
    from pathlib import Path

    gi = (Path(__file__).resolve().parent.parent / ".gitignore").read_text()
    for entry in ("runs/", "models/", "cache/"):
        assert entry in gi, entry


# ------------------------------------------------- run root on the wrong fileset
# The portal showed home at 131.28/125 GiB (105%) while `du` attributed 101 GiB
# to ~/project. Those reconcile only if ~/project is a real directory inside
# home rather than the symlink the cluster expects -- meaning every run, every
# checkpoint and the AF3 weights were charged against the smallest quota on the
# machine. BINDERFORGE_PATHS_ROOT defaults to $HOME/project/binderforge and had
# been trusting that symlink silently.


def test_root_on_the_home_fileset_is_fatal(tmp_path, monkeypatch):
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project" / "binderforge"
    (root / "runs").mkdir(parents=True)
    s = Settings.load().with_overrides(paths={"root": root})
    problems = preflight.check_root_fileset(s)
    assert problems and problems[0].fatal
    assert "SAME fileset" in problems[0].what
    assert "readlink -f ~/project" in problems[0].fix


def test_root_on_another_fileset_is_clean(tmp_path, monkeypatch):
    from pathlib import Path as P

    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    s = Settings.load().with_overrides(paths={"root": P("/proc")})
    assert preflight.check_root_fileset(s) == []


def test_symlinked_root_is_resolved_before_comparing(tmp_path, symlinks):
    """A symlink pointing off-fileset must not be flagged just for its name."""
    from binderforge.preflight import _same_fileset

    home = tmp_path / "home"
    home.mkdir()
    link = home / "project"
    link.symlink_to("/proc")
    assert not _same_fileset(link, home), "st_dev must be read through the symlink"


def test_missing_root_is_not_flagged(tmp_path, monkeypatch):
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    s = Settings.load().with_overrides(paths={"root": tmp_path / "nope"})
    assert preflight.check_root_fileset(s) == []


def test_all_three_storage_paths_are_checked(tmp_path, monkeypatch):
    """root, hf_home and af3_model_dir all default under $HOME/project, so all
    three inherit the same assumption about that symlink."""
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    base = tmp_path / "project" / "binderforge"
    for sub in ("runs", "models/hf", "models/af3"):
        (base / sub).mkdir(parents=True)
    s = Settings.load().with_overrides(paths={
        "root": base, "hf_home": base / "models" / "hf",
        "af3_model_dir": base / "models" / "af3"})
    what = " ".join(p.what for p in preflight.check_root_fileset(s))
    for label in ("run root", "HuggingFace cache", "AF3 weights"):
        assert label in what, label


def test_fix_shows_the_device_number_test(tmp_path, monkeypatch):
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project" / "binderforge"
    root.mkdir(parents=True)
    fix = preflight.check_root_fileset(
        Settings.load().with_overrides(paths={"root": root}))[0].fix
    assert "stat -c" in fix, "device numbers are the reliable test"
    assert "SYMLINK" in fix


def test_each_path_is_named_in_its_own_fix(tmp_path, monkeypatch):
    """One generic sentence used to say "the run root belongs on project
    storage" under all three findings, and offered the bare run-root example
    as the value for every variable -- which told you to point the AF3 weights
    at the run root."""
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    base = tmp_path / "project" / "binderforge"
    for sub in ("runs", "models/hf", "models/af3"):
        (base / sub).mkdir(parents=True)
    s = Settings.load().with_overrides(paths={
        "root": base, "hf_home": base / "models" / "hf",
        "af3_model_dir": base / "models" / "af3"})
    by_var = {}
    for problem in preflight.check_root_fileset(s):
        var = problem.fix.rsplit("export ", 1)[1].split("=")[0]
        by_var[var] = problem
    assert set(by_var) == {"BINDERFORGE_PATHS_ROOT", "BINDERFORGE_PATHS_HF_HOME",
                           "BINDERFORGE_PATHS_AF3_MODEL_DIR"}
    for var, label, suffix in (
        ("BINDERFORGE_PATHS_ROOT", "run root", ""),
        ("BINDERFORGE_PATHS_HF_HOME", "HuggingFace cache", "/models/hf"),
        ("BINDERFORGE_PATHS_AF3_MODEL_DIR", "AF3 weights", "/models/af3"),
    ):
        fix = by_var[var].fix
        assert f"the {label} belongs on project storage" in fix, label
        value = fix.rsplit("=", 1)[1]
        assert value.endswith(suffix) and value != "", (var, value)
        if suffix:
            assert value.count(suffix) == 1, f"{var} must not be the bare root"


def test_overlap_fix_does_not_contradict_the_fileset_blocker(tmp_path, monkeypatch):
    """When the data root is itself on home, telling the user to keep it there
    contradicts the blocker that just said it has to move."""
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "binderforge"
    (root / "jobs").mkdir(parents=True)
    s = Settings.load().with_overrides(paths={"root": root})
    fix = preflight.check_layout(s, root / "jobs")[0].fix
    assert "export BINDERFORGE_PATHS_ROOT=" not in fix
    assert "project storage" in fix


def test_overlap_fix_keeps_an_off_home_root(tmp_path, monkeypatch):
    """The usual case: only the code has to move, so the fix names the root."""
    from pathlib import Path as P

    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    monkeypatch.setattr(preflight, "_same_fileset",
                        lambda a, b: False)
    root = tmp_path / "data" / "binderforge"
    (root / "jobs").mkdir(parents=True)
    s = Settings.load().with_overrides(paths={"root": root})
    fix = preflight.check_layout(s, root / "jobs")[0].fix
    assert f"export BINDERFORGE_PATHS_ROOT={P(root).resolve()}" in fix


def test_root_check_reports_how_much_is_already_there(tmp_path, monkeypatch):
    from binderforge import preflight
    from binderforge.settings import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "project" / "binderforge" / "runs"
    root.mkdir(parents=True)
    for i in range(20):
        (root / f"f{i}").write_bytes(b"x" * 100)
    s = Settings.load().with_overrides(paths={"root": root.parent})
    what = preflight.check_root_fileset(s)[0].what
    assert "files" in what


def test_root_fileset_check_is_wired_into_doctor():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "preflight.py").read_text()
    assert "check_root_fileset(s)" in src[src.index("def check_paths("):]


def test_hf_fix_names_the_real_destination(tmp_path, monkeypatch):
    """'$PROJECT' is not a real variable; a fix you must translate is skipped."""
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    _sparse(home / ".cache" / "huggingface" / "m.safetensors", 3_000_000_000)
    dest = _Path("/nfs/roberts/project/grp/me/binderforge/models/hf")
    found = preflight.check_home_storage(dest)
    fix = next((p.fix for p in found if "HuggingFace" in p.what), None)
    assert fix is not None, f"no HuggingFace problem among {found}"
    assert "$PROJECT" not in fix
    assert str(dest) in fix
    assert "rm -rf" in fix, "deleting is a legitimate option; it re-downloads"


def test_hf_fix_degrades_without_a_destination(tmp_path, monkeypatch):
    from binderforge import preflight

    home = _fake_home(tmp_path, monkeypatch)
    _sparse(home / ".cache" / "huggingface" / "m.bin", 3_000_000_000)
    found = preflight.check_home_storage()
    fix = next((p.fix for p in found if "HuggingFace" in p.what), None)
    assert fix is not None, f"no HuggingFace problem among {found}"
    assert "your project space" in fix


def test_doctor_passes_the_configured_hf_path_through():
    from pathlib import Path as P

    src = (P(__file__).resolve().parent.parent / "src" / "binderforge"
           / "preflight.py").read_text()
    import re

    assert re.search(r"check_home_storage\(s\.paths\.hf_home\b", src)


# ------------------------------------------- FAILED is not OUT_OF_MEMORY
# Failure mode: status reported "was killed before it could report / memory:
# used 2920K of 96G requested" for a job whose state was FAILED. 2.8 MB is not
# a memory problem -- it means the process died before loading anything. The
# message pointed at the wrong cause.


def test_tiny_rss_is_recognised():
    from binderforge.cli.cmd_status import _rss_is_tiny

    assert _rss_is_tiny("2920K"), "2.8 MB means it never loaded a model"
    assert _rss_is_tiny("40M")
    assert not _rss_is_tiny("51203204K")
    assert not _rss_is_tiny("96G")
    assert not _rss_is_tiny("")


def test_status_points_at_the_stage_log_for_a_plain_failure():
    from pathlib import Path as P

    src = (P(__file__).resolve().parent.parent / "src" / "binderforge"
           / "cli" / "cmd_status.py").read_text()
    seg = src[src.index("ended without reporting"):]
    assert "logs/*{stage}*.err" in seg or "*{stage}*.err" in seg
    assert "--failed" in seg


def test_run_dir_is_exposed_for_the_log_hint():
    from pathlib import Path as P

    src = (P(__file__).resolve().parent.parent / "src" / "binderforge"
           / "api" / "service.py").read_text()
    assert '"run_dir": str(rd.path)' in src


# ------------------------------------------------- CPUs per GPU on a partition
# Measured on Bouchet 2026-12-23: gpu_h200 allows 6 CPUs per GPU, enforced by a
# submit plugin. settings.py defaults the design stage to 8, so the first real
# pilot died at `sbatch`, after the run directory, manifest and contracts had
# all been written. The limit is in the site profile and checked before the
# first submit, because stages are queued together with dependencies: a
# rejection partway through leaves earlier jobs waiting on a stage that will
# never exist.


def test_bouchet_design_request_is_legal_for_gpu_h200(monkeypatch):
    from binderforge.settings import Settings

    monkeypatch.setenv("BINDERFORGE_SITE", "bouchet")
    s = Settings.load()
    limit = s.cluster.cpu_per_gpu_limits()[s.design.partition]
    assert s.design.cpus <= limit, (
        f"gpu_h200 allows {limit} CPUs per GPU; sbatch rejects more")


def test_limits_parse_from_the_partition_colon_limit_form():
    from binderforge.settings import Cluster

    assert Cluster().cpu_per_gpu_limits() == {}
    assert Cluster(max_cpus_per_gpu="gpu_h200:6").cpu_per_gpu_limits() == {
        "gpu_h200": 6}
    assert Cluster(max_cpus_per_gpu="gpu_h200:6, gpu:8").cpu_per_gpu_limits() == {
        "gpu_h200": 6, "gpu": 8}


def test_a_malformed_limit_is_rejected_not_ignored():
    import pytest

    from binderforge.settings import Cluster

    for bad in ("gpu_h200", "gpu_h200:six", ":6"):
        with pytest.raises(ValueError, match="partition:limit"):
            Cluster(max_cpus_per_gpu=bad).cpu_per_gpu_limits()


def _spec(name, directives):
    from pathlib import Path as P

    from binderforge.schedulers import JobSpec

    return JobSpec(name=name, script=P("x.sh"), args=[], directives=directives)


def test_an_over_limit_request_is_refused_before_submitting():
    import pytest

    from binderforge.errors import UserError
    from binderforge.pipeline import _check_cpus_per_gpu
    from binderforge.stages import Stage

    specs = {Stage.DESIGN: _spec("d", [
        "--partition=gpu_h200", "--cpus-per-task=8", "--gpus=h200:1"])}
    with pytest.raises(UserError) as e:
        _check_cpus_per_gpu(specs, {"gpu_h200": 6})
    msg = str(e.value)
    assert "design" in msg and "8 CPUs for 1 GPU" in msg
    assert "allows 6 per GPU" in msg
    assert "BINDERFORGE_DESIGN_CPUS" in msg, "say how to fix it"


def test_more_gpus_raises_the_allowance():
    """The cap is per GPU, so two GPUs permit twice the CPUs."""
    from binderforge.pipeline import _check_cpus_per_gpu
    from binderforge.stages import Stage

    specs = {Stage.DESIGN: _spec("d", [
        "--partition=gpu_h200", "--cpus-per-task=12", "--gpus=h200:2"])}
    assert _check_cpus_per_gpu(specs, {"gpu_h200": 6}) is None


def test_unnamed_partitions_and_cpu_only_stages_are_left_alone():
    from binderforge.pipeline import _check_cpus_per_gpu
    from binderforge.stages import Stage

    specs = {
        # `gpu` has no recorded limit
        Stage.FOLD: _spec("f", [
            "--partition=gpu", "--cpus-per-task=8", "--gpus=1"]),
        # no GPU at all: the cap cannot apply
        Stage.SCORE: _spec("s", [
            "--partition=gpu_h200", "--cpus-per-task=8"]),
    }
    assert _check_cpus_per_gpu(specs, {"gpu_h200": 6}) is None
    assert _check_cpus_per_gpu(specs, {}) is None


def test_every_offending_stage_is_named_at_once():
    """Reporting one at a time would mean one failed submit per stage."""
    import pytest

    from binderforge.errors import UserError
    from binderforge.pipeline import _check_cpus_per_gpu
    from binderforge.stages import Stage

    specs = {
        Stage.DESIGN: _spec("d", [
            "--partition=gpu_h200", "--cpus-per-task=8", "--gpus=h200:1"]),
        Stage.FOLD: _spec("f", [
            "--partition=gpu_h200", "--cpus-per-task=8", "--gpus=1"]),
    }
    with pytest.raises(UserError) as e:
        _check_cpus_per_gpu(specs, {"gpu_h200": 6})
    assert "design" in str(e.value) and "fold" in str(e.value)


def test_the_guard_runs_before_the_first_sbatch():
    from pathlib import Path as P

    src = (P(__file__).resolve().parent.parent / "src" / "binderforge"
           / "pipeline.py").read_text()
    assert src.index("_check_cpus_per_gpu(specs") < src.index("scheduler.submit("), \
        "a rejection after the first submit strands jobs on a missing dependency"
