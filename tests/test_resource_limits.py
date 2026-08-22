"""Diagnosing failures a job script cannot report about itself.

From a real pilot run: the design loop completed all 150 steps, then the log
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

from binderforge.schedulers.slurm_sched import SlurmScheduler, _rss_bytes
from binderforge.settings import Settings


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
    ("51203204K", 51203204e3),
    ("3.5G", 3.5e9),
    ("1024", 1024.0),
    ("", 0.0),
    ("weird", 0.0),
])
def test_rss_parsing(text, expected):
    assert _rss_bytes(text) == pytest.approx(expected)


# ------------------------------------------------------------ exit-code advice

def test_common_exit_codes_are_explained():
    from pathlib import Path

    common = (Path(__file__).resolve().parent.parent / "jobs" / "_common.sh").read_text()
    assert "bf_explain_exit" in common
    seg = common[common.index("bf_explain_exit()"):]
    assert "137)" in seg and "MEMORY" in seg, "137 is the OOM/scancel signal"
    assert "143)" in seg and "time limit" in seg
    assert "sacct" in seg, "point at the command that has the numbers"


def test_status_reports_a_stage_killed_while_running():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "cli" / "cmd_status.py").read_text()
    assert "killed before it could report" in src
    assert "OUT_OF_MEMORY" in src
    assert "USE_SCALING_CRITICS=0" in src, "offer the lever, not just the diagnosis"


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


def test_bf_fail_does_not_treat_the_message_as_an_exit_code(tmp_path):
    """bf_fail <stage> <message...> -- $2 is a word, not a code."""
    import subprocess

    from binderforge import runs

    rd = runs.allocate(tmp_path, "t")
    s = tmp_path / "t.sh"
    s.write_text(
        f'source {COMMON} "$1"\nbf_fail design "77 things went wrong"\n')
    out = subprocess.run(["bash", str(s), str(rd.path)],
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
