import json
import subprocess

import pytest

from _platform import requires_posix_shell, sh_path
from binderforge import pipeline, runs
from binderforge.design import scaffold
from binderforge.errors import NotReadyError, UserError
from binderforge.preflight import Problem
from binderforge.schedulers.protocol import JobSpec, State, SubmittedJob
from binderforge.settings import Settings
from binderforge.stages import Stage
from binderforge.targets.resolver import Target

pytestmark = pytest.mark.integration

TARGET = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)


class RecordingScheduler:
    name = "recording"

    def __init__(self):
        self.specs: list[JobSpec] = []
        self._n = 0

    def submit(self, spec):
        self._n += 1
        self.specs.append(spec)
        n = (spec.array[1] - spec.array[0] + 1) if spec.array else 1
        return SubmittedJob(job_id=str(1000 + self._n), name=spec.name, n_tasks=n)

    def states(self, ids):
        return {i: State.PENDING for i in ids}

    def task_states(self, job_id):
        return {}

    def cancel(self, job_id):
        pass

    def preflight(self):
        return []


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "forge"))
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    for name in ["01_msa.sbatch", "02_apo_predict.sbatch", "03_design_array.sbatch",
                 "03_design_modal.sbatch", "04_triage.sbatch", "05_prepare_screen.sbatch",
                 "06_fold_array.sbatch", "07_score.sbatch"]:
        (jobs / name).write_text("#!/bin/bash\ntrue\n")
        (jobs / name).chmod(0o755)
    return Settings.load(), jobs


def base_request(**kw):
    kw.setdefault("scaffold", scaffold.parse("90aa minibinder"))
    kw.setdefault("n_designs", 60)
    return pipeline.RunRequest(target=TARGET, **kw)


# ------------------------------------------------------------------ submit

def test_submit_creates_run_and_queues_every_stage(env):
    s, jobs = env
    sched = RecordingScheduler()
    r = pipeline.submit(base_request(), s, sched, jobs_dir=jobs)

    assert r.run_dir.is_dir()
    assert r.run_id.startswith("1mkc_")
    queued = [sp.name.split("-")[1] for sp in sched.specs]
    assert queued == ["msa", "design", "triage", "prepare", "fold", "score"]
    assert len(r.jobs) == 6


def test_target_json_is_written_and_readable(env):
    s, jobs = env
    r = pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs)
    t = Target.read(r.run_dir / "target.json")
    assert t.sequence == TARGET.sequence and t.pdb_id == "1mkc"


@requires_posix_shell
def test_all_three_contracts_are_valid_bash(env, tmp_path):
    s, jobs = env
    r = pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs)
    for name in ("run.env", "design.env", "screen.env"):
        p = r.run_dir / name
        assert p.exists(), name
        out = subprocess.run(["bash", "-c", f"set -euo pipefail; source {sh_path(p)}"],
                             capture_output=True, text=True)
        assert out.returncode == 0, f"{name}: {out.stderr}"


def test_design_env_carries_the_settings_the_worker_needs(env):
    s, jobs = env
    r = pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs)
    values = runs.read_env_file(r.run_dir / "design.env")
    assert values["DESIGN_PLAN_JSON"].endswith("plan.json")
    assert values["HF_HOME"]
    assert values["DESIGN_COMPILE"] == "0", "compilation must default off"
    assert values["SCREEN_TOP"]


def test_contracts_record_how_jobs_get_their_software(env):
    """BF_PROVIDER picks jobs/providers/<name>.sh; AF3_EXEC is bf_run_af3's command."""
    s, jobs = env
    s = s.with_overrides(cluster={"provider": "path"},
                         fold={"af3_exec": "af3wrap --gpu"})
    r = pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs)
    for name in ("run.env", "design.env", "screen.env"):
        assert runs.read_env_file(r.run_dir / name)["BF_PROVIDER"] == "path", name
    for name in ("run.env", "screen.env"):
        assert runs.read_env_file(r.run_dir / name)["AF3_EXEC"] == "af3wrap --gpu", name


def test_array_sizes_match_the_plan(env):
    s, jobs = env
    sched = RecordingScheduler()
    r = pipeline.submit(base_request(n_designs=60, batch_size=6, screen_top=10),
                        s, sched, jobs_dir=jobs)
    by_stage = {sp.name.split("-")[1]: sp for sp in sched.specs}
    assert by_stage["design"].array == (0, 9, s.design.max_concurrent)
    assert by_stage["fold"].array == (0, 9, s.fold.fold.max_concurrent)
    assert r.design_plan.n_designs == 60


def test_dependencies_are_wired_correctly(env):
    s, jobs = env
    sched = RecordingScheduler()
    pipeline.submit(base_request(), s, sched, jobs_dir=jobs)
    by_stage = {sp.name.split("-")[1]: sp for sp in sched.specs}
    {n: str(1000 + i + 1) for i, n in enumerate(
        ["msa", "design", "triage", "prepare", "fold", "score"])}

    score_deps = by_stage["score"].depends_on
    assert score_deps[0].kind.value == "afterany", \
        "dead fold tasks must not block scoring"
    triage_deps = by_stage["triage"].depends_on
    assert triage_deps[0].kind.value == "afterany"


def test_fold_array_is_sized_by_screen_top_not_n(env):
    s, jobs = env
    sched = RecordingScheduler()
    pipeline.submit(base_request(n_designs=600, batch_size=6, screen_top=24),
                    s, sched, jobs_dir=jobs)
    by_stage = {sp.name.split("-")[1]: sp for sp in sched.specs}
    assert by_stage["design"].array[1] == 99
    assert by_stage["fold"].array[1] == 23, "the funnel must narrow before AF3"


# ------------------------------------------------------------------ guards

def test_screen_top_above_n_warns(env):
    s, jobs = env
    r = pipeline.submit(base_request(n_designs=10, screen_top=50), s,
                        RecordingScheduler(), jobs_dir=jobs)
    assert any("removes the point of the triage" in w for w in r.warnings)
    assert r.n_candidates_expected == 10


def test_too_many_candidates_refused(env):
    s, jobs = env
    s = s.with_overrides(fold={"max_candidates": 5})
    with pytest.raises(UserError, match="dominates the cost"):
        pipeline.submit(base_request(n_designs=100, screen_top=50), s,
                        RecordingScheduler(), jobs_dir=jobs)


def test_force_overrides_candidate_cap(env):
    s, jobs = env
    s = s.with_overrides(fold={"max_candidates": 5})
    r = pipeline.submit(base_request(n_designs=100, screen_top=50, force=True), s,
                        RecordingScheduler(), jobs_dir=jobs)
    assert r.n_candidates_expected == 50


def test_fatal_preflight_blocks_submission(env):
    s, jobs = env
    problems = [Problem("weights missing", "get them", fatal=True)]
    with pytest.raises(NotReadyError) as e:
        pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs,
                        problems=problems)
    assert "weights missing" in e.value.problems[0]


def test_nonfatal_preflight_does_not_block(env):
    s, jobs = env
    problems = [Problem("scratch warning", "move it", fatal=False)]
    r = pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs,
                        problems=problems)
    assert r.run_id


def test_scaffold_required_without_candidates(env):
    s, jobs = env
    req = pipeline.RunRequest(target=TARGET, scaffold=None, n_designs=10)
    with pytest.raises(UserError, match="scaffold is required"):
        pipeline.submit(req, s, RecordingScheduler(), jobs_dir=jobs)


def test_target_warnings_are_surfaced(env):
    s, jobs = env
    frag = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKT" * 15,
                  source="RCSB", pdb_id="1mkc", entity_id=1,
                  uniprot="P21741", residue_range=(84, 126))
    pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs)
    r2 = pipeline.submit(pipeline.RunRequest(
        target=frag, scaffold=scaffold.parse("nanobody"), n_designs=10),
        s, RecordingScheduler(), jobs_dir=jobs)
    assert any("FRAGMENT" in w for w in r2.warnings)


# ------------------------------------------------------------------- modes

def test_byo_candidates_skips_design(env, tmp_path):
    s, jobs = env
    cdir = tmp_path / "cands"
    cdir.mkdir()
    (cdir / "a.fasta").write_text(">b1\nMKTVRQ\n>b2\nAAACCC\n")
    sched = RecordingScheduler()
    r = pipeline.submit(pipeline.RunRequest(target=TARGET, candidates_dir=cdir),
                        s, sched, jobs_dir=jobs)
    queued = [sp.name.split("-")[1] for sp in sched.specs]
    assert "design" not in queued and "triage" not in queued
    assert r.n_candidates_expected == 2
    assert (r.run_dir / "screen" / "candidates.json").exists()
    by_stage = {sp.name.split("-")[1]: sp for sp in sched.specs}
    assert by_stage["fold"].array == (0, 1, s.fold.fold.max_concurrent)


def test_stop_after_triage_skips_af3(env):
    s, jobs = env
    sched = RecordingScheduler()
    pipeline.submit(base_request(stop_after=Stage.TRIAGE), s, sched, jobs_dir=jobs)
    queued = [sp.name.split("-")[1] for sp in sched.specs]
    assert queued == ["msa", "design", "triage"]


def test_no_validate_skips_af3_and_the_msa(env):
    """ESMFold2 uses no alignment, so a design-only run should not queue one."""
    s, jobs = env
    sched = RecordingScheduler()
    pipeline.submit(base_request(validate=False), s, sched, jobs_dir=jobs)
    assert [sp.name.split("-")[1] for sp in sched.specs] == ["design", "triage"]


def test_design_is_not_blocked_behind_the_msa(env):
    """Design must have no dependencies so it starts while the MSA runs."""
    s, jobs = env
    sched = RecordingScheduler()
    pipeline.submit(base_request(), s, sched, jobs_dir=jobs)
    design = next((sp for sp in sched.specs if "-design-" in sp.name), None)
    assert design is not None, [sp.name for sp in sched.specs]
    assert design.depends_on == []
    prepare = next((sp for sp in sched.specs if "-prepare-" in sp.name), None)
    assert prepare is not None, [sp.name for sp in sched.specs]
    assert len(prepare.depends_on) == 2, "the halves rejoin at prepare"


def test_modal_backend_uses_proxy_job_not_an_array(env):
    s, jobs = env
    s = s.with_overrides(design={"backend": "modal"})
    sched = RecordingScheduler()
    pipeline.submit(base_request(n_designs=60), s, sched, jobs_dir=jobs)
    design = next((sp for sp in sched.specs if "-design-" in sp.name), None)
    assert design is not None, [sp.name for sp in sched.specs]
    assert design.array is None, "the Modal proxy is one job, not an array"
    assert design.script.name == "03_design_modal.sbatch"
    # and the graph is otherwise unchanged
    assert any("-triage-" in sp.name for sp in sched.specs)


def test_dry_run_submits_nothing_but_renders_scripts(env):
    s, jobs = env
    sched = RecordingScheduler()
    r = pipeline.submit(base_request(dry_run=True), s, sched, jobs_dir=jobs)
    assert sched.specs == []
    assert r.jobs == []
    assert len(r.scripts) == 6
    for _name, text in r.scripts.items():
        assert text.startswith("#!/bin/bash")
        assert "#SBATCH" in text


def test_manifest_records_everything(env):
    s, jobs = env
    r = pipeline.submit(base_request(notes="pilot"), s, RecordingScheduler(), jobs_dir=jobs)
    m = json.loads((r.run_dir / "manifest.json").read_text())
    assert m["scaffold"] == "minibinder:len=90"
    assert m["target"]["pdb_id"] == "1mkc"
    assert m["notes"] == "pilot"
    assert "settings" in m and m["settings"]["design.partition"] == "gpu_h200"
    assert m["jobs"]


def test_result_is_json_serialisable(env):
    s, jobs = env
    r = pipeline.submit(base_request(), s, RecordingScheduler(), jobs_dir=jobs)
    json.dumps(r.to_dict())


def test_job_names_are_unique_and_short(env):
    s, jobs = env
    sched = RecordingScheduler()
    pipeline.submit(base_request(), s, sched, jobs_dir=jobs)
    names = [sp.name for sp in sched.specs]
    assert len(set(names)) == len(names)
    assert all(len(n) < 40 for n in names), "squeue truncates long job names"
