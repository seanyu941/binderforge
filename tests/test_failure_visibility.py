"""A failure must explain itself where the user is already looking.

Regression tests for a real complaint: a design job died with a clear message,
but `status` showed only "FAIL" and the message was buried in a per-task log
the user had to go find.

Also covers the gap that let it get that far: preflight checked that the design
*environment* existed but never that the design *code* did.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from _platform import BASH, requires_posix_paths, requires_posix_shell, sh_path
from binderforge import preflight, runs

pytestmark = pytest.mark.integration

JOBS = Path(__file__).resolve().parent.parent / "jobs"
ENGINE_SRC = (Path(__file__).resolve().parent.parent
              / "src" / "binderforge" / "design" / "esmfold2.py")


# ------------------------------------------------------- engine preflight

def test_engine_present_is_clean():
    assert preflight.check_design_engine() == []


def test_missing_engine_is_caught_before_submitting(monkeypatch, tmp_path):
    """A file stat on the login node, instead of N array tasks dying."""
    fake_design = tmp_path / "design"
    fake_design.mkdir()
    monkeypatch.setattr(preflight, "__file__", str(tmp_path / "preflight.py"))
    problems = preflight.check_design_engine()
    assert problems and problems[0].fatal
    assert "design engine source is missing" in problems[0].what
    assert "docs/porting.md" in problems[0].fix


def test_truncated_engine_is_caught(monkeypatch, tmp_path):
    d = tmp_path / "design"
    d.mkdir()
    (d / "esmfold2.py").write_text("# lfs pointer\n")
    monkeypatch.setattr(preflight, "__file__", str(tmp_path / "preflight.py"))
    problems = preflight.check_design_engine()
    assert any("too small" in p.what for p in problems)


def test_engine_without_the_expected_class_is_caught(monkeypatch, tmp_path):
    d = tmp_path / "design"
    d.mkdir()
    (d / "esmfold2.py").write_text("# BINDERFORGE PATCH 1 2 3 4\n" + "x = 1\n" * 5000)
    monkeypatch.setattr(preflight, "__file__", str(tmp_path / "preflight.py"))
    problems = preflight.check_design_engine()
    assert any("does not define ESMFold2Design" in p.what for p in problems)


def test_missing_autocast_patch_is_fatal(monkeypatch, tmp_path):
    """Patch 3 is the one without which every task dies identically."""
    d = tmp_path / "design"
    d.mkdir()
    body = ("class ESMFold2Design:\n    pass\n"
            "# BINDERFORGE PATCH 1\n# BINDERFORGE PATCH 2\n# BINDERFORGE PATCH 4\n")
    (d / "esmfold2.py").write_text(body + "# pad\n" * 5000)
    monkeypatch.setattr(preflight, "__file__", str(tmp_path / "preflight.py"))
    problems = preflight.check_design_engine()
    patch = [p for p in problems if "missing patch" in p.what]
    assert patch and patch[0].fatal
    assert "confidence_head" in patch[0].fix


def test_missing_cosmetic_patch_is_not_fatal(monkeypatch, tmp_path):
    d = tmp_path / "design"
    d.mkdir()
    body = ("class ESMFold2Design:\n    pass\n"
            "# BINDERFORGE PATCH 2\n# BINDERFORGE PATCH 3\n# BINDERFORGE PATCH 4\n")
    (d / "esmfold2.py").write_text(body + "# pad\n" * 5000)
    monkeypatch.setattr(preflight, "__file__", str(tmp_path / "preflight.py"))
    patch = [p for p in preflight.check_design_engine() if "missing patch" in p.what]
    assert patch and not patch[0].fatal


def test_engine_is_checked_on_the_modal_backend_too(tmp_path):
    """Modal runs the same code; only the environment check is Slurm-specific."""
    from binderforge.settings import Settings
    from binderforge.stages import build_plan

    s = Settings.load().with_overrides(design={"backend": "modal"})
    plan = build_plan(validate=False)
    # Should not raise, and should exercise the engine check path.
    problems = preflight.run(s, plan)
    assert isinstance(problems, list)


# --------------------------------------------------- failure visibility

def test_marker_records_a_reason(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    rd.mark("design", runs.FAILED, "worker died on task 3. log: /path/to.err")
    assert rd.stage_state("design") == "failed"
    reason = rd.failure_reason("design")
    assert "worker died on task 3" in reason
    assert "/path/to.err" in reason


def test_marker_without_a_reason_is_still_valid(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    rd.mark("design", runs.FAILED)
    assert rd.stage_state("design") == "failed"
    assert rd.failure_reason("design") == ""


def test_success_clears_a_previous_reason(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    rd.mark("design", runs.FAILED, "transient node failure")
    rd.mark("design", runs.OK)
    assert rd.failure_reason("design") == ""
    assert rd.stage_state("design") == "ok"


@requires_posix_shell
def test_bash_mark_and_python_read_agree(tmp_path):
    """The job script writes it; the CLI reads it. They must match."""
    rd = runs.allocate(tmp_path, "x")
    script = tmp_path / "t.sh"
    script.write_text(
        f'source {sh_path(JOBS / "_common.sh")} "$1"\n'
        'bf_mark design failed "exit 78 on node42 (task 3). log: /x/y.err"\n'
    )
    out = subprocess.run([BASH, str(script), str(rd.path)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert rd.stage_state("design") == "failed"
    assert "node42" in rd.failure_reason("design")
    assert "/x/y.err" in rd.failure_reason("design")


@requires_posix_shell
def test_bf_fail_records_prints_and_exits(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    script = tmp_path / "t.sh"
    script.write_text(
        f'source {sh_path(JOBS / "_common.sh")} "$1"\n'
        'bf_trap design\n'
        'bf_fail design "design engine missing; see docs/porting.md"\n'
    )
    out = subprocess.run([BASH, str(script), str(rd.path)],
                         capture_output=True, text=True)
    # 70 = EX_SOFTWARE: the stage's own program failed. Distinct from 69
    # (environment unavailable) and 78 (misconfigured), so `sacct ExitCode`
    # alone tells you which.
    assert out.returncode == 70
    assert "design engine missing" in out.stderr
    assert "design engine missing" in rd.failure_reason("design"), \
        "the reason must survive into the marker, not only the log"


@requires_posix_shell
def test_trap_records_something_even_on_an_unexpected_crash(tmp_path):
    """A stage that dies without calling bf_fail still says exit code and host."""
    rd = runs.allocate(tmp_path, "x")
    script = tmp_path / "t.sh"
    script.write_text(
        f'source {sh_path(JOBS / "_common.sh")} "$1"\n'
        'bf_trap design\nbf_mark design running\n'
        'false\n'
    )
    out = subprocess.run([BASH, str(script), str(rd.path)],
                         capture_output=True, text=True)
    assert out.returncode == 1
    reason = rd.failure_reason("design")
    assert "exit 1" in reason
    assert rd.stage_state("design") == "failed"


@requires_posix_shell
def test_explicit_reason_is_not_overwritten_by_the_trap(tmp_path):
    rd = runs.allocate(tmp_path, "x")
    script = tmp_path / "t.sh"
    script.write_text(
        f'source {sh_path(JOBS / "_common.sh")} "$1"\n'
        'bf_trap design\n'
        'bf_fail design "the specific thing that went wrong"\n'
    )
    subprocess.run([BASH, str(script), str(rd.path)], capture_output=True, text=True)
    reason = rd.failure_reason("design")
    assert "the specific thing" in reason
    assert "exit 78" not in reason, "the generic trap message must not clobber it"


def test_service_surfaces_failures(tmp_path, monkeypatch):
    from binderforge.api import Service
    from binderforge.settings import Settings

    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path))
    s = Settings.load()
    rd = runs.allocate(s.paths.runs_dir, "x")
    runs.write_json_atomic(rd.manifest_path, {"run_id": rd.run_id, "stages": ["design"]})
    rd.mark("design", runs.FAILED, "worker died. log: /x/y.err")

    out = Service(settings=s).run_status(rd.run_id)
    assert out["failures"]["design"].startswith("worker died")


# --------------------------------------------- design environment build order
# The setup script had a real ordering bug: it pinned torch, built flash-attn
# against it, then installed `esm` LAST -- and esm upgraded torch out from
# under everything, leaving flash-attn for torch 2.8/cu12 on torch 2.11/cu13.

SETUP = Path(__file__).resolve().parent.parent / "env" / "design_bouchet.sh"


def test_esm_is_installed_before_anything_built_against_torch():
    """esm owns the torch constraint, so it must go first."""
    t = SETUP.read_text()
    esm = t.index('pip install abnumber biopython "esm@git')
    flash = t.index("FLASH_ATTN_VERSION=")
    te = t.index("transformer-engine[core-cu12")
    assert esm < flash, "flash-attn must be resolved after esm picks torch"
    assert esm < te, "transformer-engine must be resolved after esm picks torch"


def test_no_hardcoded_torch_pin():
    t = SETUP.read_text()
    assert "pip install torch==" not in t, \
        "pinning torch fights esm's own constraint and loses"


def test_flash_attn_version_is_derived_not_assumed():
    t = SETUP.read_text()
    assert "cu12torch${TORCH_MM}" in t, "the wheel tag must come from the live torch"
    assert "cxx11abi${TORCH_ABI}" in t


def test_cuda_major_mismatch_is_guarded():
    """A cu12 wheel on a cu13 torch installs cleanly and dies in a GPU job."""
    t = SETUP.read_text()
    assert t.count('== cu13*') >= 2, "both flash-attn and TE need the guard"


def test_optional_extras_do_not_abort_the_build():
    t = SETUP.read_text()
    seg = t[t.index("==> flash-attn"):t.index("==> installing binderforge")]
    assert "continuing" in seg, "a missing optional wheel must warn, not abort"


def test_verification_distinguishes_editable_from_borrowed():
    """An editable install legitimately resolves outside the env prefix."""
    t = SETUP.read_text()
    assert "editable_targets" in t
    assert "editable install from" in t


def test_verification_reports_the_real_import_error():
    """'NOT INSTALLED' for an installed-but-broken package misdirects."""
    t = SETUP.read_text()
    assert "INSTALLED BUT FAILS TO IMPORT" in t
    assert "find_spec" in t, "presence and importability are different questions"


def test_verification_checks_abi_agreement():
    t = SETUP.read_text()
    for name in ("flash_attn", "transformer_engine", "xformers"):
        assert name in t, f"{name} should be import-checked against the built torch"


def test_setup_records_resolved_versions():
    assert "pip freeze" in SETUP.read_text(), \
        "a working build should be diffable against a broken one"


def test_engine_reports_backend_and_torch_version():
    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "design" / "engine.py").read_text()
    assert "torch={torch.__version__}" in src
    assert "TRITON_KERNELS_AVAILABLE" in src
    assert "flash_attn" in src


# ------------------------------------------------ ABI and libstdc++ hazards
# Two failures from a real Bouchet build that both look fine at install time:
#
#   ImportError: /lib64/libstdc++.so.6: version `GLIBCXX_3.4.31' not found
#     (required by .../site-packages/pyarrow/lib...so)
#   WARNING[XFORMERS]: xFormers can't load C++/CUDA extensions. xFormers was
#     built for: PyTorch 2.10.0+cu128 (you have 2.11.0+cu130)


def test_setup_puts_conda_libstdcxx_first():
    """pyarrow imports alone but fails after torch loads the system libstdc++."""
    t = SETUP.read_text()
    assert "01-libstdcxx-first.sh" in t
    assert 'LD_LIBRARY_PATH="$CONDA_PREFIX/lib' in t
    hook = t.index("01-libstdcxx-first.sh")
    assert t.index("activate.d", hook - 400) < hook, "must be an activate.d hook"


def test_libstdcxx_hook_applies_to_jobs_not_just_the_build():
    """SLURM job scripts activate the env; the fix has to travel with it."""
    t = SETUP.read_text()
    seg = t[t.index("01-libstdcxx-first.sh"):]
    assert "etc/conda/activate.d" in t[:t.index("01-libstdcxx-first.sh") + 200]
    assert "export LD_LIBRARY_PATH" in seg


def test_verification_flags_degraded_compiled_kernels():
    """'imports OK' is wrong for a package whose CUDA extensions silently died."""
    t = SETUP.read_text()
    assert "compiled kernels are DISABLED" in t
    assert "redirect_stderr" in t, "the warning only appears on stderr"
    assert "was built for" in t


def test_worker_checks_pyarrow_before_loading_models():
    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "design" / "worker.py").read_text()
    assert "_check_output_writable" in src
    check = src.index("_check_output_writable()")
    load = src.index("_load_engine(env)")
    assert check < load, "must run before minutes of model loading"


def test_pyarrow_failure_message_names_the_libstdcxx_fix():
    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "design" / "worker.py").read_text()
    seg = src[src.index("def _check_output_writable"):]
    assert "GLIBCXX" in seg
    assert "LD_LIBRARY_PATH" in seg
    assert "torch" in seg, "explain why it only fails after torch is imported"


def test_check_output_writable_passes_when_pyarrow_works():
    from binderforge.design.worker import _check_output_writable

    _check_output_writable()


def test_check_output_writable_explains_a_glibcxx_failure(monkeypatch):
    import builtins

    from binderforge.design import worker

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "pyarrow":
            raise ImportError(
                "/lib64/libstdc++.so.6: version `GLIBCXX_3.4.31' not found "
                "(required by .../pyarrow/lib.cpython-312-x86_64-linux-gnu.so)")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(SystemExit) as e:
        worker._check_output_writable()
    msg = str(e.value)
    assert "LD_LIBRARY_PATH" in msg
    assert "CONDA_PREFIX" in msg
    assert "torch" in msg


def test_check_output_writable_explains_a_plain_missing_pyarrow(monkeypatch):
    import builtins

    from binderforge.design import worker

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "pyarrow":
            raise ImportError("No module named 'pyarrow'")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(SystemExit) as e:
        worker._check_output_writable()
    assert "conda install -c conda-forge pyarrow" in str(e.value)
    assert "never pip" in str(e.value)


# ---------------------------------------------------- doctor actionability
#  doctor correctly blocked, but the user had to assemble
# four fixes by hand and the message did not say WHICH module was at fault.


def test_module_name_recovered_from_easybuild_path():
    from binderforge.preflight import _module_name

    got = _module_name(Path(
        "/apps/software/2024a/software/AlphaFold/"
        "3.0.1-20251125-foss-2024a-CUDA-12.8.0/lib/python3.12/site-packages"))
    assert got == "AlphaFold/3.0.1-20251125-foss-2024a-CUDA-12.8.0", \
        "the tree has two 'software' components; the first match is wrong"
    assert _module_name(Path("/home/me/.local/lib/python3.12/site-packages")) is None


@requires_posix_paths
def test_contamination_names_the_modules(monkeypatch):
    from binderforge import preflight

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([
        "/apps/software/2024a/software/AlphaFold/3.0.1-x/lib/python3.12/site-packages",
        "/apps/software/2024a/software/SciPy-bundle/2024.05/lib/python3.12/site-packages",
    ]))
    problems = preflight.check_module_contamination()
    what = problems[0].what
    assert "AlphaFold/3.0.1-x" in what and "SciPy-bundle" in what
    assert "2 read-only" in what


@requires_posix_paths
def test_alphafold_gets_a_specific_explanation(monkeypatch):
    """Loading AF3 to find $DB_DIR is reasonable; that it breaks an unrelated
    conda env is not obvious."""
    from binderforge import preflight

    monkeypatch.setenv("PYTHONPATH",
                       "/apps/software/2024a/software/AlphaFold/3.0.1-x/"
                       "lib/python3.12/site-packages")
    fix = preflight.check_module_contamination()[0].fix
    assert "do not need the AlphaFold module loaded here" in fix
    assert "job scripts load it themselves" in fix


@requires_posix_paths
def test_fix_line_uses_the_real_env_name(monkeypatch):
    from binderforge import preflight

    monkeypatch.setenv("CONDA_DEFAULT_ENV", "myenv")
    monkeypatch.setenv("PYTHONPATH",
                       "/apps/software/2024a/software/X/1.0/lib/python3.12/site-packages")
    assert "conda activate myenv" in preflight.check_module_contamination()[0].fix


def test_secure_weights_tightens_and_is_idempotent(tmp_path, posix_modebits):
    from binderforge.fold import weights

    d = tmp_path / "af3"
    d.mkdir()
    f = d / "af3.bin"
    f.write_bytes(b"x" * (weights.MIN_PLAUSIBLE_BYTES + 1))
    f.chmod(0o644)
    d.chmod(0o755)

    changed = weights.secure(d)
    assert len(changed) == 2
    assert f.stat().st_mode & 0o777 == 0o400
    assert d.stat().st_mode & 0o777 == 0o700
    assert weights.secure(d) == [], "must be a no-op the second time"


def test_secure_weights_handles_a_missing_directory(tmp_path):
    from binderforge.fold import weights

    assert weights.secure(tmp_path / "nope") == []


def test_doctor_prints_a_pasteable_block():
    src = (Path(__file__).resolve().parent.parent / "src" / "binderforge"
           / "cli" / "cmd_doctor.py").read_text()
    assert "_next_steps" in src
    assert "run this, then re-check" in src
    assert "module purge" in src
    assert "--fix" in src
