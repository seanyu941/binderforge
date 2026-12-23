"""The Kubernetes backend, without a cluster.

Two halves. The manifest functions are pure, so most of this checks the Job a
JobSpec becomes: Slurm's request translated faithfully, arrays as Indexed Jobs
with Slurm's failure semantics, dependencies as a suspended Job plus an
annotation. The rest drives the scheduler and the controller against an
in-memory API that stores Jobs and applies merge patches -- enough to queue a
whole pipeline through the real `pipeline.submit`, finish its Jobs by hand,
and watch the controller release and cancel them as Slurm would.

What none of this can show is that a real API server accepts these manifests
and a real kubelet runs them. That is .github/workflows/kubernetes.yml, on kind.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from binderforge.schedulers.k8s_controller import Action, decide, run_once
from binderforge.schedulers.k8s_sched import (
    ANNOTATION_CANCELLED,
    JobTemplate,
    KubeAPI,
    KubernetesError,
    KubernetesScheduler,
    build_job,
    job_name,
    job_state,
    parse_gpus,
    parse_index_set,
    parse_mem,
    parse_time,
    resources_from_directives,
    task_states,
    wrapper,
)
from binderforge.schedulers.protocol import (
    Dependency,
    DependencyType,
    JobSpec,
    State,
)

pytestmark = pytest.mark.unit

TEMPLATE = JobTemplate(namespace="bf", image="core:1", design_image="design:1",
                       fold_image="fold:1", pvc="data", mount_path="/data")


def spec(name="bforge-fold-1a2b3c4d", script="06_fold_array.sh", *, array=None,
         deps=(), directives=("--time=04:00:00", "--cpus-per-task=8", "--mem=80G",
                              "--gpus=1"), log_dir=Path("/data/runs/r/logs")):
    return JobSpec(name=name, script=Path("/anywhere/jobs") / script,
                   args=["/data/runs/r"], directives=list(directives), array=array,
                   depends_on=list(deps), log_dir=log_dir)


# ------------------------------------------------------- translation ------

@pytest.mark.parametrize("value,seconds", [
    ("30", 30 * 60),                   # M
    ("30:15", 30 * 60 + 15),           # M:S
    ("04:00:00", 4 * 3600),            # H:M:S
    ("1-00:00:00", 86400),             # D-H:M:S, the MSA stage's default
    ("2-12", 2 * 86400 + 12 * 3600),   # D-H
    ("1-01:30", 86400 + 5400),         # D-H:M
])
def test_slurm_time_limits_translate_to_seconds(value, seconds):
    assert parse_time(value) == seconds


@pytest.mark.parametrize("bad", ["", "0", "1:2:3:4", "soon"])
def test_a_time_limit_that_is_not_one_is_an_error_not_no_limit(bad):
    with pytest.raises(ValueError):
        parse_time(bad)


@pytest.mark.parametrize("value,quantity", [
    ("96G", "96Gi"), ("16G", "16Gi"), ("512M", "512Mi"), ("2T", "2Ti"),
    ("4096", "4096Mi"),               # a bare number is megabytes to Slurm
])
def test_memory_keeps_slurms_binary_units(value, quantity):
    """"96G" to Slurm is 96 GiB. As a Kubernetes "96G" it would be 10^9-based,
    about 7% less than the stage was sized for -- and the design stage's
    docstring records a run lost to exactly this kind of shortfall."""
    assert parse_mem(value) == quantity


@pytest.mark.parametrize("value,n", [("1", 1), ("h200:1", 1), ("a100:2", 2)])
def test_gpu_requests_keep_the_count_and_drop_the_type(value, n):
    assert parse_gpus(value) == n


def test_directives_with_no_kubernetes_meaning_are_reported_not_lost():
    r = resources_from_directives(["--partition=day", "--constraint=h200",
                                   "--cpus-per-task=4", "--mem=16G"])
    assert (r.cpus, r.memory, r.gpus) == (4, "16Gi", 0)
    assert r.ignored == ("--partition=day", "--constraint=h200")


# ----------------------------------------------------------- manifests ----

def test_a_job_without_dependencies_starts_at_once():
    job = build_job(spec(), template=TEMPLATE)
    assert job["spec"]["suspend"] is False
    assert job["spec"]["backoffLimit"] == 0, "Slurm does not retry; neither do we"


def test_a_job_with_dependencies_is_created_suspended_and_says_on_what():
    dep = Dependency("bforge-prepare-1a2b3c4d", DependencyType.AFTER_OK)
    job = build_job(spec(deps=[dep]), template=TEMPLATE)
    assert job["spec"]["suspend"] is True, "it would start before its inputs exist"
    recorded = json.loads(job["metadata"]["annotations"]["binderforge.io/depends-on"])
    assert recorded == [{"job": "bforge-prepare-1a2b3c4d", "kind": "afterok"}]


def test_an_array_is_an_indexed_job_with_slurms_failure_semantics():
    job = build_job(spec(array=(0, 9, 4)), template=TEMPLATE)["spec"]
    assert job["completionMode"] == "Indexed"
    assert (job["completions"], job["parallelism"]) == (10, 4)
    # One failed task must not stop its siblings, and nothing is retried.
    assert job["backoffLimitPerIndex"] == 0
    assert "backoffLimit" not in job


def test_an_array_with_no_concurrency_cap_runs_every_task_at_once():
    assert build_job(spec(array=(0, 5, 0)), template=TEMPLATE)["spec"]["parallelism"] == 6


def test_resources_are_requested_and_memory_is_also_limited():
    c = build_job(spec(), template=TEMPLATE)["spec"]["template"]["spec"]["containers"][0]
    assert c["resources"]["requests"] == {"cpu": "8", "memory": "80Gi"}
    assert c["resources"]["limits"] == {"memory": "80Gi", "nvidia.com/gpu": "1"}


def test_a_cpu_stage_asks_for_no_gpu():
    c = build_job(spec(script="07_score.sh", directives=["--mem=16G"]),
                  template=TEMPLATE)["spec"]["template"]["spec"]["containers"][0]
    assert "nvidia.com/gpu" not in c["resources"]["limits"]


def test_the_time_limit_is_per_pod_like_slurms_per_task_limit():
    """On the Job, the deadline would also count time an index waits for a
    parallelism slot, so a 10-task array capped at 4 would be killed early."""
    job = build_job(spec(array=(0, 9, 4)), template=TEMPLATE)
    assert job["spec"]["template"]["spec"]["activeDeadlineSeconds"] == 4 * 3600
    assert "activeDeadlineSeconds" not in job["spec"]


def test_every_stage_mounts_the_shared_volume_and_cannot_reach_the_api():
    pod = build_job(spec(), template=TEMPLATE)["spec"]["template"]["spec"]
    assert pod["volumes"] == [{"name": "data", "persistentVolumeClaim": {"claimName": "data"}}]
    assert pod["containers"][0]["volumeMounts"] == [{"name": "data", "mountPath": "/data"}]
    assert pod["automountServiceAccountToken"] is False
    assert pod["restartPolicy"] == "Never"


@pytest.mark.parametrize("script,image", [
    ("01_msa.sh", "fold:1"), ("02_apo_predict.sh", "fold:1"),
    ("06_fold_array.sh", "fold:1"), ("03_design_array.sh", "design:1"),
    ("03_design_modal.sh", "core:1"),     # the work happens on Modal
    ("04_triage.sh", "core:1"), ("05_prepare_screen.sh", "core:1"),
    ("07_score.sh", "core:1"),
])
def test_each_stage_runs_in_the_image_that_has_its_tool(script, image):
    c = build_job(spec(script=script), template=TEMPLATE)
    assert c["spec"]["template"]["spec"]["containers"][0]["image"] == image


def test_stage_images_fall_back_to_the_core_image():
    plain = JobTemplate(namespace="bf", image="core:1")
    for script in ("01_msa.sh", "03_design_array.sh", "07_score.sh"):
        assert plain.image_for(Path(script)) == "core:1"


def test_the_stage_script_is_found_in_the_image_by_basename():
    """The submitter's checkout path means nothing inside the image. The
    no-shared-basenames rule is what makes a basename enough."""
    w = wrapper(spec(script="07_score.sh"), template=TEMPLATE, cpus=1)
    assert "bash /opt/binderforge/jobs/07_score.sh /data/runs/r" in w
    assert "/anywhere/" not in w


def test_the_wrapper_exports_the_task_variables_every_backend_exports():
    w = wrapper(spec(array=(0, 9, 4)), template=TEMPLATE, cpus=8)
    for line in ("export BF_SCHEDULER=kubernetes",
                 "export BF_JOB_ID=bforge-fold-1a2b3c4d",
                 "export BF_CPUS=8",
                 'export BF_TASK_ID="$(( JOB_COMPLETION_INDEX + 0 ))"',
                 "export BF_TASK_COUNT=10"):
        assert line in w


def test_an_array_that_does_not_start_at_zero_keeps_its_own_indices():
    """JOB_COMPLETION_INDEX always counts from 0; a JobSpec array need not."""
    w = wrapper(spec(array=(3, 7, 0)), template=TEMPLATE, cpus=1)
    assert 'BF_TASK_ID="$(( JOB_COMPLETION_INDEX + 3 ))"' in w
    assert "BF_TASK_COUNT=5" in w


def test_logs_go_to_the_run_directory_and_the_exit_code_survives(tmp_path):
    """Run the wrapper for real, with a stand-in stage script that fails.

    The exit code is the one thing that must not be lost on the way out: it
    is what makes the pod, and so the Job, Failed.
    """
    import subprocess

    from _platform import BASH, HAS_POSIX_SHELL
    if not HAS_POSIX_SHELL:
        pytest.skip("needs a POSIX shell")
    bash = BASH
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "07_score.sh").write_text('echo "out $1"; echo "err $1" >&2; exit 3\n',
                                      encoding="utf-8")
    from _platform import sh_path
    logs = tmp_path / "logs"
    tpl = JobTemplate(namespace="bf", image="core:1", jobs_dir=sh_path(jobs))
    s = JobSpec(name="bforge-score-1a2b3c4d", script=Path("07_score.sh"),
                args=["RUN"], log_dir=Path(sh_path(logs)))
    done = subprocess.run([bash, "-c", wrapper(s, template=tpl, cpus=1)],
                          capture_output=True, text=True)
    assert done.returncode == 3
    out = (logs / "bforge-score-1a2b3c4d_bforge-score-1a2b3c4d.out").read_text()
    err = (logs / "bforge-score-1a2b3c4d_bforge-score-1a2b3c4d.err").read_text()
    assert out.strip() == "out RUN"
    assert "err RUN" in err
    assert "err RUN" in done.stderr, "kubectl logs should still show why"


def test_a_log_directory_that_needs_quoting_still_works(tmp_path):
    """Regression: the log prefix was shlex-quoted and then pasted inside
    double quotes, so for any path that needed quoting the quotes became part
    of the filename. Ordinary /data/runs/... paths need none, which hid it."""
    import subprocess

    from _platform import BASH, HAS_POSIX_SHELL
    if not HAS_POSIX_SHELL:
        pytest.skip("needs a POSIX shell")
    bash = BASH
    from _platform import sh_path
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "07_score.sh").write_text("echo ok\n", encoding="utf-8")
    logs = tmp_path / "log dir with spaces"
    tpl = JobTemplate(namespace="bf", image="core:1", jobs_dir=sh_path(jobs))
    s = JobSpec(name="bforge-score-1a2b3c4d", script=Path("07_score.sh"),
                log_dir=Path(sh_path(logs)))
    done = subprocess.run([bash, "-c", wrapper(s, template=tpl, cpus=1)],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    out = logs / "bforge-score-1a2b3c4d_bforge-score-1a2b3c4d.out"
    assert out.read_text().strip() == "ok"


@pytest.mark.parametrize("bad", ["bforge_fold", "Bforge-fold", "-x", "x" * 64])
def test_a_name_kubernetes_would_reject_is_refused_before_anything_is_created(bad):
    with pytest.raises(ValueError, match="cannot be a Kubernetes Job name"):
        job_name(bad)


def test_pipeline_stage_names_are_valid_job_names():
    from binderforge import ids
    from binderforge.stages import Stage

    run_id = ids.new_run_id("PD-L1 (human)")
    for stage in Stage:
        job_name(f"bforge-{stage.value}-{ids.run_suffix(run_id)}")


# --------------------------------------------------------------- states ---

def _job(name, *, suspend=False, conditions=(), active=0, cancelled=False,
         deps=(), indexed=None, completed="", failed=""):
    ann = {}
    if cancelled:
        ann[ANNOTATION_CANCELLED] = "true"
    if deps:
        ann["binderforge.io/depends-on"] = json.dumps(
            [{"job": j, "kind": k} for j, k in deps])
    spec_ = {"suspend": suspend}
    if indexed is not None:
        first, n = indexed
        ann["binderforge.io/array-first"] = str(first)
        spec_.update(completionMode="Indexed", completions=n)
    return {
        "metadata": {"name": name, "annotations": ann},
        "spec": spec_,
        "status": {"conditions": [{"type": c, "status": "True"} for c in conditions],
                   "active": active, "completedIndexes": completed,
                   "failedIndexes": failed},
    }


@pytest.mark.parametrize("job,state", [
    (_job("a", conditions=["Complete"]), State.SUCCESS),
    (_job("a", conditions=["Failed"]), State.FAILED),
    (_job("a", suspend=True), State.PENDING),
    (_job("a", active=2), State.RUNNING),
    (_job("a"), State.PENDING),
    (_job("a", suspend=True, cancelled=True), State.CANCELLED),
    # Newer API servers set these while pods are still terminating. Treating
    # them as terminal would release a dependent before the last writes.
    (_job("a", conditions=["SuccessCriteriaMet"], active=1), State.RUNNING),
    (_job("a", conditions=["FailureTarget"], active=1), State.RUNNING),
])
def test_job_states_normalise_as_every_backend_does(job, state):
    assert job_state(job) is state


def test_index_sets_parse_kubernetes_compressed_form():
    assert parse_index_set("0-2,5,7-8") == {0, 1, 2, 5, 7, 8}
    assert parse_index_set("") == set()
    assert parse_index_set(None) == set()


def test_task_states_report_each_index_under_its_own_number():
    job = _job("a", conditions=["Failed"], indexed=(3, 4), completed="0,2", failed="1")
    assert task_states(job) == {3: State.SUCCESS, 4: State.FAILED,
                                5: State.SUCCESS, 6: State.FAILED}


# ----------------------------------------------------------- controller ---

def test_afterok_waits_releases_and_cancels():
    up_ok = _job("up", conditions=["Complete"])
    up_running = _job("up", active=1)
    up_failed = _job("up", conditions=["Failed"])
    down = _job("down", suspend=True, deps=[("up", "afterok")])
    assert decide([up_running, down])[0].verb == "wait"
    assert decide([up_ok, down]) == [Action("release", "down", "dependencies met")]
    (cancel,) = decide([up_failed, down])
    assert cancel.verb == "cancel" and "up FAILED" in cancel.reason


def test_afterany_runs_score_after_a_failed_fold():
    """The preserve-list's afterany: two dead array tasks must not hide 126
    good results."""
    fold = _job("fold", conditions=["Failed"])
    score = _job("score", suspend=True, deps=[("fold", "afterany")])
    assert decide([fold, score])[0].verb == "release"


def test_afterany_still_waits_for_a_running_dependency():
    fold = _job("fold", active=3)
    score = _job("score", suspend=True, deps=[("fold", "afterany")])
    assert decide([fold, score])[0].verb == "wait"


def test_every_dependency_must_be_met_not_just_one():
    a = _job("a", conditions=["Complete"])
    b = _job("b", active=1)
    down = _job("down", suspend=True, deps=[("a", "afterok"), ("b", "afterok")])
    assert decide([a, b, down])[0].verb == "wait"


def test_a_cancelled_job_is_never_released():
    up = _job("up", conditions=["Complete"])
    down = _job("down", suspend=True, cancelled=True, deps=[("up", "afterok")])
    assert decide([up, down]) == []


def test_a_missing_dependency_is_waited_on_not_cancelled():
    """A cancel cannot be undone; a wait costs one more pass."""
    down = _job("down", suspend=True, deps=[("gone", "afterok")])
    (a,) = decide([down])
    assert a.verb == "wait" and "not found" in a.reason


def test_a_cancel_cascades_one_level_per_pass():
    up = _job("up", conditions=["Failed"])
    mid = _job("mid", suspend=True, deps=[("up", "afterok")])
    low = _job("low", suspend=True, deps=[("mid", "afterok")])
    assert [(a.verb, a.job) for a in decide([up, mid, low])] == [
        ("cancel", "mid"), ("wait", "low")]
    mid_cancelled = _job("mid", suspend=True, cancelled=True, deps=[("up", "afterok")])
    assert [(a.verb, a.job) for a in decide([up, mid_cancelled, low])] == [("cancel", "low")]


# -------------------------------------------------- an in-memory cluster ---

class FakeCluster:
    """Jobs in a dict, merge patches applied, nothing else.

    It does not run pods. A test finishes a Job by calling `finish`, which is
    what lets it walk the dependency graph one step at a time.
    """

    def __init__(self):
        self.jobs: dict[str, dict] = {}
        self.calls: list[tuple[str, str]] = []

    def __call__(self, method, path, body, content_type):
        self.calls.append((method, path))
        base = "/apis/batch/v1/namespaces/bf/jobs"
        if path == "/version":
            return {"gitVersion": "v1.37.0"}
        if method == "POST" and path == base:
            name = body["metadata"]["name"]
            if name in self.jobs:
                raise KubernetesError(f"POST {path}: HTTP 409: {name} already exists")
            self.jobs[name] = json.loads(json.dumps(body)) | {"status": {}}
            return self.jobs[name]
        if method == "GET" and path.startswith(base + "?"):
            return {"items": list(self.jobs.values())}
        name = path.rsplit("/", 1)[-1]
        if name not in self.jobs:
            raise KubernetesError(f"{method} {path}: HTTP 404: not found")
        if method == "GET":
            return self.jobs[name]
        if method == "PATCH":
            assert content_type == "application/merge-patch+json"
            _merge(self.jobs[name], body)
            return self.jobs[name]
        raise AssertionError(f"unexpected {method} {path}")

    def finish(self, name, ok=True):
        st = self.jobs[name].setdefault("status", {})
        st["conditions"] = [{"type": "Complete" if ok else "Failed", "status": "True"}]

    def suspended(self):
        return {n for n, j in self.jobs.items() if j["spec"].get("suspend")}


def _merge(target, patch):
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(target.get(k), dict):
            _merge(target[k], v)
        else:
            target[k] = v


@pytest.fixture
def cluster():
    return FakeCluster()


@pytest.fixture
def scheduler(cluster):
    return KubernetesScheduler(api=KubeAPI(namespace="bf", transport=cluster),
                               template=TEMPLATE)


def test_submit_creates_the_manifest_build_job_describes(cluster, scheduler):
    s = spec(array=(0, 3, 2))
    job = scheduler.submit(s)
    assert job.job_id == "bforge-fold-1a2b3c4d" and job.n_tasks == 4
    assert cluster.jobs[job.job_id]["spec"] == build_job(s, template=TEMPLATE)["spec"]


def test_submitting_without_an_image_fails_before_creating_anything(cluster):
    sched = KubernetesScheduler(api=KubeAPI(namespace="bf", transport=cluster),
                                template=JobTemplate(namespace="bf", image=""))
    with pytest.raises(KubernetesError, match="BINDERFORGE_KUBERNETES_IMAGE"):
        sched.submit(spec())
    assert not cluster.jobs


def test_cancel_marks_and_suspends_and_keeps_the_record(cluster, scheduler):
    job = scheduler.submit(spec())
    scheduler.cancel(job.job_id)
    assert scheduler.states([job.job_id]) == {job.job_id: State.CANCELLED}
    assert job.job_id in cluster.jobs, "cancel must not delete the record"


def test_cancelling_a_finished_job_changes_nothing(cluster, scheduler):
    job = scheduler.submit(spec())
    cluster.finish(job.job_id)
    scheduler.cancel(job.job_id)
    assert scheduler.states([job.job_id])[job.job_id] is State.SUCCESS


def test_an_unknown_job_reads_as_unknown_not_an_exception(scheduler):
    assert scheduler.states(["nope"]) == {"nope": State.UNKNOWN}


def test_preflight_requires_the_run_directory_on_the_shared_volume(cluster):
    sched = KubernetesScheduler(api=KubeAPI(namespace="bf", transport=cluster,
                                            api_url="http://127.0.0.1:8001"),
                                template=TEMPLATE, root=Path("/home/me/binderforge"))
    (problem,) = sched.preflight()
    assert "not on the shared volume" in problem
    ok = KubernetesScheduler(api=KubeAPI(namespace="bf", transport=cluster,
                                         api_url="http://127.0.0.1:8001"),
                             template=TEMPLATE, root=Path("/data/binderforge"))
    assert ok.preflight() == []


def test_a_whole_pipeline_is_queued_at_once_and_released_in_order(
        cluster, scheduler, tmp_path, monkeypatch):
    """The real pipeline.submit, against the in-memory cluster.

    Everything is created in one pass -- the property the backend exists to
    preserve -- and the controller then walks it: prepare after msa, fold
    after prepare, score after fold even though fold FAILED (afterany).
    """
    from binderforge import pipeline
    from binderforge.settings import Settings
    from binderforge.targets.resolver import Target

    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path))
    settings = Settings.load("generic-slurm")
    cands = tmp_path / "cands"
    cands.mkdir()
    (cands / "a.fasta").write_text(">a\nMKTAYIAKQR\n>b\nMKTAYIAKQK\n", encoding="utf-8")
    target = Target(id="fasta:t", label="t", sequence="MAAAKKKLLLEEE" * 8,
                    source="test")
    req = pipeline.RunRequest(target=target, candidates_dir=cands)
    jobs_dir = Path(__file__).resolve().parents[1] / "jobs"
    result = pipeline.submit(req, settings, scheduler, jobs_dir=jobs_dir)

    names = [j.job_id for j in result.jobs]
    stages = [n.split("-")[1] for n in names]
    assert stages == ["msa", "prepare", "fold", "score"]
    assert set(names) == set(cluster.jobs), "every stage is queued in one pass"
    assert cluster.suspended() == set(names[1:]), "only msa may start at once"

    msa, prepare, fold, score = names
    assert run_once(scheduler.api, log=lambda _: None)[0].verb == "wait"
    cluster.finish(msa)
    run_once(scheduler.api, log=lambda _: None)
    assert cluster.suspended() == {fold, score}
    cluster.finish(prepare)
    run_once(scheduler.api, log=lambda _: None)
    assert cluster.suspended() == {score}
    cluster.finish(fold, ok=False)
    run_once(scheduler.api, log=lambda _: None)
    assert cluster.suspended() == set(), "afterany: score runs after a failed fold"


def test_doctor_treats_every_kubernetes_problem_as_fatal(cluster):
    """A run directory off the shared volume guarantees failure, so it must
    stop `run`, not print a warning and queue the pipeline anyway."""
    from binderforge.preflight import check_scheduler
    from binderforge.settings import Settings

    sched = KubernetesScheduler(api=KubeAPI(namespace="bf", transport=cluster,
                                            api_url="http://127.0.0.1:8001"),
                                template=TEMPLATE, root=Path("/home/me/binderforge"))
    (problem,) = check_scheduler(Settings.load(), sched)
    assert problem.fatal


# ------------------------------------------------- AF3 volumes, and doctor --

AF3_TEMPLATE = JobTemplate(namespace="bf", image="core:1", fold_image="fold:1",
                           af3_db=("af3-databases", "/af3/db"),
                           af3_model=("af3-params", "/af3/models"))


@pytest.mark.parametrize("script", ["01_msa.sh", "02_apo_predict.sh", "06_fold_array.sh"])
def test_af3_stages_mount_the_databases_and_parameters_read_only(script):
    pod = build_job(spec(script=script), template=AF3_TEMPLATE)["spec"]["template"]["spec"]
    mounts = {m["name"]: m for m in pod["containers"][0]["volumeMounts"]}
    assert mounts["af3-db"] == {"name": "af3-db", "mountPath": "/af3/db", "readOnly": True}
    assert mounts["af3-model"]["mountPath"] == "/af3/models"
    assert mounts["af3-model"]["readOnly"] is True
    claims = {v["name"]: v["persistentVolumeClaim"] for v in pod["volumes"]}
    assert claims["af3-db"] == {"claimName": "af3-databases", "readOnly": True}
    assert claims["af3-model"] == {"claimName": "af3-params", "readOnly": True}


@pytest.mark.parametrize("script", ["03_design_array.sh", "05_prepare_screen.sh",
                                    "07_score.sh"])
def test_no_other_stage_sees_the_af3_parameters(script):
    """Their terms forbid sharing them. A stage that does not run AF3
    has no reason to be able to read them."""
    pod = build_job(spec(script=script), template=AF3_TEMPLATE)["spec"]["template"]["spec"]
    assert [v["name"] for v in pod["volumes"]] == ["data"]


def test_without_af3_claims_only_the_shared_volume_is_mounted():
    pod = build_job(spec(), template=TEMPLATE)["spec"]["template"]["spec"]
    assert [v["name"] for v in pod["volumes"]] == ["data"]


def _k8s_problems(with_design: bool, **sections):
    from binderforge.preflight import check_kubernetes
    from binderforge.settings import Settings
    from binderforge.stages import build_plan

    s = Settings.load().with_overrides(**sections)
    return check_kubernetes(s, build_plan(design=with_design))


def test_doctor_refuses_conda_for_a_design_stage_in_a_pod():
    (p,) = _k8s_problems(True, design={"env_mode": "conda"},
                         cluster={"provider": "path"})
    assert "env_mode" in p.what and "none" in p.fix


def test_doctor_does_not_care_about_the_design_env_when_design_does_not_run():
    """The kind acceptance run is from your own candidates: no design stage."""
    assert _k8s_problems(False, design={"env_mode": "conda"},
                         cluster={"provider": "path"}) == []


def test_doctor_refuses_module_loading_in_a_pod():
    (p,) = _k8s_problems(False, cluster={"provider": "lmod"})
    assert "provider" in p.what and "path" in p.fix


def test_doctor_accepts_a_working_kubernetes_configuration():
    assert _k8s_problems(True, design={"env_mode": "none"},
                         cluster={"provider": "path"}) == []


# ---------------------------------------------------------- preemption ----

def test_an_evicted_pod_is_replaced_not_counted_as_a_failure():
    """Kubernetes' --requeue: a disruption is not the task's fault."""
    for s in (spec(), spec(array=(0, 3, 2))):
        policy = build_job(s, template=TEMPLATE)["spec"]["podFailurePolicy"]
        assert policy == {"rules": [{"action": "Ignore",
                                     "onPodConditions": [{"type": "DisruptionTarget"}]}]}


def test_the_wrapper_runs_the_stage_in_its_own_process_group_when_it_can():
    w = wrapper(spec(script="07_score.sh"), template=TEMPLATE, cpus=1)
    assert 'BF_SETSID="$(command -v setsid || true)"' in w
    assert "${BF_SETSID} bash /opt/binderforge/jobs/07_score.sh" in w
    assert "kill -TERM -- -\"$child\"" in w


@pytest.mark.skipif(__import__("shutil").which("setsid") is None,
                    reason="needs setsid (util-linux), as every binderforge image has")
def test_a_stop_signal_reaches_the_program_the_stage_is_running(tmp_path):
    """The eviction path, for real. The stage runs a FOREGROUND program, as
    every stage does; bash defers its own trap until that program exits, so
    unless the signal reaches the program too, the stage runs on until
    SIGKILL and never records the interruption."""
    import subprocess
    import time

    from _platform import BASH, sh_path

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    (jobs / "07_score.sh").write_text(
        'trap \'echo STAGE_TRAP >> "$1/log"; exit 143\' TERM\n'
        ': > "$1/ready"\n'
        "sleep 30\n"
        'echo "ran to the end" >> "$1/log"\n', encoding="utf-8")
    tpl = JobTemplate(namespace="bf", image="core:1", jobs_dir=sh_path(jobs))
    s = JobSpec(name="bforge-score-1a2b3c4d", script=Path("07_score.sh"),
                args=[sh_path(tmp_path)])
    (tmp_path / "w.sh").write_text(wrapper(s, template=tpl, cpus=1), encoding="utf-8")
    driver = f'''
set -m
bash {sh_path(tmp_path / "w.sh")} & p=$!
for _ in $(seq 200); do [[ -e {sh_path(tmp_path)}/ready ]] && break; sleep 0.05; done
kill -TERM $p
wait $p
'''
    t0 = time.time()
    done = subprocess.run([BASH, "-c", driver], capture_output=True, text=True, timeout=60)
    assert time.time() - t0 < 15, "the signal waited for the program instead of stopping it"
    assert done.returncode == 143, done.stderr
    assert (tmp_path / "log").read_text().strip() == "STAGE_TRAP"
