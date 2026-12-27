"""Kubernetes scheduler: each stage is a Job, each array an Indexed Job.

Kubernetes has arrays -- an Indexed Job runs ``completions`` pods, each with
its own ``JOB_COMPLETION_INDEX`` -- but it has no ``afterok``. Nothing in the
Job API says "start this when that one has succeeded". The pipeline needs it:
everything is queued at once and then left alone.

So a Job with dependencies is created **suspended** (``spec.suspend: true``;
a suspended Job has no pods and holds no resources), with its dependencies
written into an annotation. A thin controller --
``binderforge.schedulers.k8s_controller``, one small Deployment per namespace
-- watches binderforge's Jobs and, when a suspended Job's dependencies are
met, un-suspends it; when an ``afterok`` dependency has failed, it marks the
Job cancelled instead, as the local scheduler does. That is the whole
controller. It holds no state: every decision is recomputed from the Jobs
themselves, so it can be restarted at any moment.

Why not the alternatives:

* An init container that waits for the dependency: the pod is scheduled
  while it waits, so a fold task waiting hours for design would hold a GPU.
* Argo Workflows or similar: a workflow engine to install and operate, for
  two dependency kinds and a straight-line graph.
* The submitting process waits and submits each stage in turn: breaks
  "queue it and log off", and the submitter is a pod that can be evicted.

Failure semantics follow Slurm's arrays. ``backoffLimitPerIndex: 0`` lets one
array task fail without stopping the others; the Job then ends ``Failed``
once every index has finished, so ``afterok`` is refused and ``afterany``
(fold -> score) still proceeds. Nothing is retried, as under Slurm.

The API is spoken over plain HTTPS with the standard library: five calls
(create, get, list, patch, and a version probe) do not justify a dependency,
and the core environment has to install on a login node.

Every function that decides what a Job looks like is pure and takes no
client, so the manifests are tested without a cluster; see
tests/test_k8s_sched.py. The cluster itself is tested in CI, on kind.
"""

from __future__ import annotations

import contextlib
import json
import re
import shlex
import ssl
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from binderforge.schedulers.protocol import (
    Dependency,
    DependencyType,
    JobSpec,
    State,
    SubmittedJob,
)

#: Every Job binderforge creates carries this label; the controller lists by it.
MANAGED_BY = {"app.kubernetes.io/managed-by": "binderforge"}

ANNOTATION_DEPENDS = "binderforge.io/depends-on"
ANNOTATION_CANCELLED = "binderforge.io/cancelled"
ANNOTATION_ARRAY_FIRST = "binderforge.io/array-first"
#: The original task indices, comma-separated, when they are not a
#: contiguous range -- a resumed array. Absent for a dense array, where
#: array-first plus the completion index is enough.
ANNOTATION_ARRAY_INDICES = "binderforge.io/array-indices"
ANNOTATION_NAME = "binderforge.io/name"
LABEL_STAGE = "binderforge.io/stage"

SA_DIR = Path("/var/run/secrets/kubernetes.io/serviceaccount")
IN_CLUSTER_URL = "https://kubernetes.default.svc"

#: RFC 1123 label: what a Job name must be (the pods' job-name label inherits
#: it, which is what caps it at 63 rather than 253).
_DNS_LABEL = re.compile(r"[a-z0-9]([-a-z0-9]*[a-z0-9])?")

#: Which stages need which image. Stages 1, 2 and 6 run AlphaFold 3; stage 3
#: runs the design engine (and 03_design_modal.sh only needs the core image,
#: since the work happens on Modal). Everything else is core.
_FOLD_SCRIPTS = frozenset({"01_msa.sh", "02_apo_predict.sh", "06_fold_array.sh"})
_DESIGN_SCRIPTS = frozenset({"03_design_array.sh"})


class KubernetesError(RuntimeError):
    """The API refused or could not be reached. The message says which."""


# --------------------------------------------------- directive translation --

def parse_time(value: str) -> int:
    """A Slurm time limit, in seconds.

    Slurm accepts "M", "M:S", "H:M:S", "D-H", "D-H:M" and "D-H:M:S"; the
    defaults in settings.py use "H:M:S" and "D-H:M:S". Anything else is an
    error here rather than a pod with no limit.
    """
    v = value.strip()
    days = 0
    if "-" in v:
        d, v = v.split("-", 1)
        days = int(d)
        parts = [int(p) for p in v.split(":")]
        parts += [0] * (3 - len(parts))          # D-H, D-H:M
        h, m, s = parts
    else:
        parts = [int(p) for p in v.split(":")]
        if len(parts) == 1:
            h, m, s = 0, parts[0], 0             # M
        elif len(parts) == 2:
            h, m, s = 0, parts[0], parts[1]      # M:S
        elif len(parts) == 3:
            h, m, s = parts                      # H:M:S
        else:
            raise ValueError(f"not a Slurm time limit: {value!r}")
    seconds = ((days * 24 + h) * 60 + m) * 60 + s
    if seconds <= 0:
        raise ValueError(f"time limit must be positive: {value!r}")
    return seconds


def parse_mem(value: str) -> str:
    """A Slurm memory request, as a Kubernetes quantity.

    Slurm's suffixes are powers of 1024 and a bare number means megabytes,
    so "96G" is 96Gi -- not 96G, which Kubernetes reads as 96*10^9 bytes and
    which would be about 7% smaller than the request the stage was sized for.
    """
    m = re.fullmatch(r"(\d+)([KMGT]?)B?", value.strip(), re.I)
    if not m:
        raise ValueError(f"not a Slurm memory size: {value!r}")
    n, unit = m.group(1), (m.group(2) or "M").upper()
    return f"{n}{unit}i"


def parse_gpus(value: str) -> int:
    """'1' -> 1, 'h200:1' -> 1, 'a100:2' -> 2.

    The type is dropped: choosing a GPU model is node selection, which a
    cluster expresses with labels and taints of its own. A site that needs it
    says so in its own Job template, not through this translation.
    """
    count = value.strip().rsplit(":", 1)[-1]
    if not count.isdigit() or int(count) < 1:
        raise ValueError(f"not a GPU count: {value!r}")
    return int(count)


@dataclass(frozen=True)
class PodResources:
    cpus: int = 1
    memory: str = "1Gi"
    gpus: int = 0
    deadline_s: int | None = None
    #: Directives with no Kubernetes meaning (--partition, --constraint).
    #: Reported, not silently dropped, so dry runs can show them.
    ignored: tuple[str, ...] = ()


def resources_from_directives(directives: list[str]) -> PodResources:
    """Translate the sbatch directives a JobSpec carries.

    JobSpec speaks sbatch because Slurm came first; rather than widen the
    protocol, the one backend that needs something else translates. This is
    the only place that knows both vocabularies.
    """
    cpus, memory, gpus, deadline = 1, "1Gi", 0, None
    ignored: list[str] = []
    for d in directives:
        key, _, value = d.partition("=")
        if key == "--cpus-per-task":
            cpus = int(value)
        elif key == "--mem":
            memory = parse_mem(value)
        elif key == "--gpus":
            gpus = parse_gpus(value)
        elif key == "--time":
            deadline = parse_time(value)
        else:
            ignored.append(d)
    return PodResources(cpus=cpus, memory=memory, gpus=gpus,
                        deadline_s=deadline, ignored=tuple(ignored))


# ----------------------------------------------------------- the manifest --

@dataclass(frozen=True)
class JobTemplate:
    """The cluster-specific half of a manifest: where things are."""
    namespace: str
    image: str
    design_image: str = ""
    fold_image: str = ""
    image_pull_policy: str = "IfNotPresent"
    pvc: str = "binderforge-data"
    mount_path: str = "/data"
    jobs_dir: str = "/opt/binderforge/jobs"
    #: (claim, mount path) for AF3's databases and parameters; empty claim:
    #: not mounted separately, expected on the shared volume.
    af3_db: tuple[str, str] = ("", "")
    af3_model: tuple[str, str] = ("", "")

    def image_for(self, script: Path) -> str:
        name = Path(script).name
        if name in _FOLD_SCRIPTS:
            return self.fold_image or self.image
        if name in _DESIGN_SCRIPTS:
            return self.design_image or self.image
        return self.image


def job_name(spec_name: str) -> str:
    """The Job's name: the JobSpec's name, which is already a DNS label.

    pipeline.py names stages ``bforge-<stage>-<run suffix>``, which is lower
    case, short and hyphenated. Checked rather than assumed: an invalid name
    is rejected by the API only after the earlier stages were created.
    """
    if len(spec_name) <= 63 and _DNS_LABEL.fullmatch(spec_name):
        return spec_name
    raise ValueError(
        f"{spec_name!r} cannot be a Kubernetes Job name (lower-case letters, "
        "digits and '-', at most 63 characters)."
    )


def stage_label(script: Path) -> str:
    """'06_fold_array.sh' -> 'fold-array': a label value, for kubectl -l."""
    stem = Path(script).stem
    stem = re.sub(r"^\d+_", "", stem)
    return re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")[:63]


#: How the wrapper waits for its stage. The stage runs in the background, in
#: its own process group (setsid), and a stop signal is forwarded to that
#: whole group -- the stage's bash AND the program it is running. (Slurm does
#: NOT do this for a batch script's foreground program -- measured, see hpc.md;
#: there, bf_step runs the program as its own step instead.) Running the stage
#: in the foreground instead would be wrong in
#: a way that only shows on eviction: bash defers a trap until its foreground
#: child exits, so the stage would run on until the SIGKILL that follows
#: terminationGracePeriodSeconds, and its own TERM trap (which records the
#: interruption) would never fire. A trapped signal interrupts `wait`, so it waits again for the
#: stage's own exit code.
_FORWARD_AND_WAIT = (
    "child=$!",
    "trap 'kill -TERM -- -\"$child\" 2>/dev/null"
    " || kill -TERM \"$child\" 2>/dev/null' TERM INT",
    "rc=0",
    'wait "$child" || rc=$?',
    'while kill -0 "$child" 2>/dev/null; do rc=0; wait "$child" || rc=$?; done',
)


def wrapper(spec: JobSpec, *, template: JobTemplate, cpus: int) -> str:
    """The shell each pod runs: the Kubernetes counterpart of build_script.

    It sets the BF_* names every backend exports (documented in
    jobs/_common.sh), then runs the stage script through bash, exactly as the
    Slurm wrapper does.

    Logs go to files under the run's log directory, as under Slurm, because
    `status` names them and they outlive the pod. Not through `tee`: a
    process substitution can still be flushing when PID 1 exits, and the
    lines lost are the last ones -- the ones that say why it failed. The
    tail of stderr is echoed afterwards so `kubectl logs` still shows it.
    """
    script = str(PurePosixPath(template.jobs_dir) / Path(spec.script).name)
    exports = [
        "export BF_SCHEDULER=kubernetes",
        f"export BF_JOB_ID={shlex.quote(job_name(spec.name))}",
        f"export BF_CPUS={cpus}",
    ]
    if spec.is_array:
        indices = spec.task_indices()
        # An Indexed Job always runs completions 0..N-1. A JobSpec's indices
        # may start elsewhere (a dense array offset) or skip (a resumed array),
        # and a task derives its work from its index by reading the ledger --
        # so re-queueing index 7 as task 0 would fold the wrong candidate.
        # Hence a lookup from completion index to the ORIGINAL task index.
        if indices == list(range(indices[0], indices[-1] + 1)):
            # Contiguous: arithmetic, as before. Cheaper to read in a manifest.
            exports.append(
                f'export BF_TASK_ID="$(( JOB_COMPLETION_INDEX + {indices[0]} ))"')
        else:
            table = " ".join(str(i) for i in indices)
            exports += [
                f"_bf_indices=({table})",
                'export BF_TASK_ID="${_bf_indices[$JOB_COMPLETION_INDEX]}"',
            ]
        exports.append(f"export BF_TASK_COUNT={len(indices)}")
    # ${BF_SETSID} is setsid where the image has it (every binderforge image
    # does: util-linux), and empty where it does not -- the forwarding trap
    # then signals the stage's bash alone, which is the fallback it already has.
    cmd = " ".join(["${BF_SETSID}", "bash", shlex.quote(script),
                    *(shlex.quote(a) for a in spec.args)])
    lines = ["set -uo pipefail", *exports,
             'BF_SETSID="$(command -v setsid || true)"']
    if spec.log_dir:
        # The pod is Linux whatever built the manifest, hence as_posix().
        # The quoted prefix goes into a variable and is expanded from there:
        # pasting shlex.quote's output inside double quotes makes its single
        # quotes literal characters of the filename.
        log_dir = Path(spec.log_dir).as_posix()
        task = "_${BF_TASK_ID}" if spec.is_array else ""
        lines += [
            f"mkdir -p {shlex.quote(log_dir)}",
            f"BF_LOG_PREFIX={shlex.quote(f'{log_dir}/{spec.name}_')}",
            f'BF_LOG_BASE="${{BF_LOG_PREFIX}}${{BF_JOB_ID}}{task}"',
            'export BF_LOG_FILE="${BF_LOG_BASE}.err"',
            'echo "[binderforge] pod=$(hostname) job=${BF_JOB_ID} '
            'task=${BF_TASK_ID:-none} started=$(date -Iseconds)" >> "${BF_LOG_FILE}"',
            f'{cmd} >> "${{BF_LOG_BASE}}.out" 2>> "${{BF_LOG_FILE}}" &',
            *_FORWARD_AND_WAIT,
            'echo "[binderforge] exit ${rc}; last lines of ${BF_LOG_FILE}:" >&2',
            'tail -n 50 "${BF_LOG_FILE}" >&2 || true',
            'exit "${rc}"',
        ]
    else:
        lines += [f"{cmd} &", *_FORWARD_AND_WAIT, 'exit "${rc}"']
    return "\n".join(lines) + "\n"


def build_job(spec: JobSpec, *, template: JobTemplate) -> dict[str, Any]:
    """The Job manifest for one JobSpec. Pure; no client, no cluster."""
    name = job_name(spec.name)
    res = resources_from_directives(spec.directives)

    container: dict[str, Any] = {
        "name": "stage",
        "image": template.image_for(spec.script),
        "imagePullPolicy": template.image_pull_policy,
        "command": ["bash", "-c", wrapper(spec, template=template, cpus=res.cpus)],
        "resources": {
            "requests": {"cpu": str(res.cpus), "memory": res.memory},
            # Memory is limited as well as requested: over-committing it
            # turns a stage's OOM into a neighbour's eviction.
            "limits": {"memory": res.memory},
        },
        "volumeMounts": [{"name": "data", "mountPath": template.mount_path}],
    }
    extra_volumes: list[dict[str, Any]] = []
    if res.gpus:
        # GPUs are an extended resource: requested by limit alone.
        container["resources"]["limits"]["nvidia.com/gpu"] = str(res.gpus)

    # AF3's databases and parameters, read-only, for the stages that run AF3
    # and no others. Mounted at the very paths the contract passes as
    # --db_dir and --model_dir, so those flags are true inside the pod.
    if Path(spec.script).name in _FOLD_SCRIPTS:
        for vol, (claim, path) in (("af3-db", template.af3_db),
                                   ("af3-model", template.af3_model)):
            if claim:
                container["volumeMounts"].append(
                    {"name": vol, "mountPath": path, "readOnly": True})
                extra_volumes.append(
                    {"name": vol, "persistentVolumeClaim": {"claimName": claim,
                                                            "readOnly": True}})

    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        # Stage pods never talk to the API; only the controller does.
        "automountServiceAccountToken": False,
        "containers": [container],
        "volumes": [{"name": "data",
                     "persistentVolumeClaim": {"claimName": template.pvc}},
                    *extra_volumes],
    }
    if res.deadline_s:
        # On the POD, not the Job: Slurm's --time is per task, and a Job-level
        # deadline would also count the time an index spends waiting for a
        # parallelism slot.
        pod_spec["activeDeadlineSeconds"] = res.deadline_s

    annotations = {ANNOTATION_NAME: spec.name}
    if spec.depends_on:
        annotations[ANNOTATION_DEPENDS] = json.dumps(
            [{"job": d.job_id, "kind": d.kind.value} for d in spec.depends_on]
        )
    labels = {**MANAGED_BY, LABEL_STAGE: stage_label(spec.script)}

    job_spec: dict[str, Any] = {
        # Created suspended when anything must happen first: no pods, no
        # resources held, until the controller releases it.
        "suspend": bool(spec.depends_on),
        "template": {"metadata": {"labels": labels}, "spec": pod_spec},
    }
    if spec.is_array:
        if spec.array and spec.array[1] < spec.array[0]:
            raise ValueError(
                f"{spec.name}: empty array range {spec.array[0]}-{spec.array[1]}")
        task_ids = spec.task_indices()
        n = len(task_ids)
        conc = spec.concurrency
        annotations[ANNOTATION_ARRAY_FIRST] = str(task_ids[0])
        if task_ids != list(range(task_ids[0], task_ids[-1] + 1)):
            # Sparse. The completion index is no longer an offset from the
            # first, so the whole mapping is recorded -- task_states() has to
            # reverse it, and a Job is the only place it can read it from.
            annotations[ANNOTATION_ARRAY_INDICES] = ",".join(
                str(i) for i in task_ids)
        job_spec.update({
            "completionMode": "Indexed",
            "completions": n,
            "parallelism": min(conc, n) if conc and conc > 0 else n,
            # One failed task must not stop the others -- Slurm's semantics.
            # The Job still ends Failed once every index is done, so afterok
            # downstream is refused and afterany proceeds.
            "backoffLimitPerIndex": 0,
        })
    else:
        job_spec["backoffLimit"] = 0

    # Kubernetes' --requeue. A pod evicted or preempted by the cluster -- a
    # node drain, a higher-priority pod, a spot node reclaimed -- carries the
    # DisruptionTarget condition. Ignoring those failures means the Job makes
    # a replacement pod for that index instead of counting it against the
    # zero retries above: the task was stopped, not wrong. Its own failures
    # still count. (Requires restartPolicy Never, which it has.)
    job_spec["podFailurePolicy"] = {"rules": [
        {"action": "Ignore", "onPodConditions": [{"type": "DisruptionTarget"}]},
    ]}

    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": template.namespace,
                     "labels": labels, "annotations": annotations},
        "spec": job_spec,
    }


# --------------------------------------------------------- reading state ---

def parse_index_set(value: str | None) -> set[int]:
    """Kubernetes' compressed index list: '0-2,5,7-8' -> {0,1,2,5,7,8}."""
    out: set[int] = set()
    for raw in (value or "").split(","):
        part = raw.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return out


def _condition(job: dict[str, Any], kind: str) -> bool:
    return any(c.get("type") == kind and c.get("status") == "True"
               for c in job.get("status", {}).get("conditions") or [])


def job_state(job: dict[str, Any]) -> State:
    """One Job's state, normalised as every backend normalises it.

    Only ``Complete`` and ``Failed`` are terminal. Newer clusters add
    ``SuccessCriteriaMet`` and ``FailureTarget`` while pods are still
    terminating; until the final condition appears the Job is still running,
    and releasing a dependent early could race its last writes.
    """
    meta = job.get("metadata", {})
    if (meta.get("annotations") or {}).get(ANNOTATION_CANCELLED) == "true":
        return State.CANCELLED
    if _condition(job, "Complete"):
        return State.SUCCESS
    if _condition(job, "Failed"):
        return State.FAILED
    if job.get("spec", {}).get("suspend"):
        return State.PENDING
    if (job.get("status", {}).get("active") or 0) > 0:
        return State.RUNNING
    return State.PENDING


def task_states(job: dict[str, Any]) -> dict[int, State]:
    """Per-task states, keyed by the JobSpec's own indices (not from 0)."""
    whole = job_state(job)
    spec = job.get("spec", {})
    if spec.get("completionMode") != "Indexed":
        return {0: whole}
    ann = job.get("metadata", {}).get("annotations") or {}
    n = int(spec.get("completions") or 0)
    # A sparse array records its mapping; a dense one is an offset. Falling
    # back keeps Jobs created before the annotation existed readable.
    sparse = [int(x) for x in (ann.get(ANNOTATION_ARRAY_INDICES) or "").split(",")
              if x.strip()]
    first = int(ann.get(ANNOTATION_ARRAY_FIRST, 0))
    task_id = (lambda i: sparse[i]) if len(sparse) == n else (lambda i: i + first)
    status = job.get("status", {})
    done = parse_index_set(status.get("completedIndexes"))
    failed = parse_index_set(status.get("failedIndexes"))
    out: dict[int, State] = {}
    for i in range(n):
        if i in done:
            st = State.SUCCESS
        elif i in failed:
            st = State.FAILED
        elif whole.is_terminal:
            # Finished without this index running: cancelled, or the Job
            # failed outright (a deadline, a deleted pod).
            st = State.CANCELLED if whole is State.CANCELLED else State.FAILED
        elif whole is State.RUNNING:
            st = State.RUNNING
        else:
            st = State.PENDING
        out[task_id(i)] = st
    return out


def dependencies(job: dict[str, Any]) -> list[Dependency]:
    raw = (job.get("metadata", {}).get("annotations") or {}).get(ANNOTATION_DEPENDS)
    if not raw:
        return []
    return [Dependency(d["job"], DependencyType(d["kind"])) for d in json.loads(raw)]


# ----------------------------------------------------------------- client --

Transport = Callable[[str, str, dict[str, Any] | None, str], dict[str, Any]]


class KubeAPI:
    """Just enough of the Kubernetes API, over HTTPS, with the stdlib.

    In-cluster by default: the service account's token and CA, as every
    Kubernetes client does. ``api_url`` points it elsewhere -- `kubectl proxy`
    serves plain HTTP on localhost with your own credentials -- and a
    ``transport`` replaces the network entirely, which is how it is tested.
    """

    def __init__(self, *, api_url: str = "", namespace: str = "",
                 transport: Transport | None = None, timeout: float = 30):
        self.base = (api_url or IN_CLUSTER_URL).rstrip("/")
        self.namespace = namespace or _in_cluster_namespace() or "default"
        self.timeout = timeout
        self._transport = transport or self._https

    # The token is read on every call: bound service-account tokens rotate
    # (about hourly), and a long-lived controller must not cache a dead one.
    def _https(self, method: str, path: str, body: dict[str, Any] | None,
               content_type: str) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        ctx = None
        if self.base.startswith("https://"):
            token = SA_DIR / "token"
            if token.is_file():
                headers["Authorization"] = f"Bearer {token.read_text().strip()}"
            ca = SA_DIR / "ca.crt"
            ctx = ssl.create_default_context(cafile=str(ca) if ca.is_file() else None)
        data = None
        if body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = content_type
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout,
                                        context=ctx) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            with contextlib.suppress(ValueError, AttributeError):
                detail = json.loads(detail).get("message", detail)
            raise KubernetesError(f"{method} {path}: HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise KubernetesError(f"{method} {path}: {exc.reason}") from exc

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None,
              content_type: str = "application/json") -> dict[str, Any]:
        return self._transport(method, path, body, content_type)

    def _jobs(self) -> str:
        return f"/apis/batch/v1/namespaces/{self.namespace}/jobs"

    def create_job(self, manifest: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", self._jobs(), manifest)

    def get_job(self, name: str) -> dict[str, Any]:
        return self._call("GET", f"{self._jobs()}/{name}")

    def list_jobs(self, selector: dict[str, str] = MANAGED_BY) -> list[dict[str, Any]]:
        q = ",".join(f"{k}={v}" for k, v in selector.items())
        return self._call("GET", f"{self._jobs()}?labelSelector={q}").get("items", [])

    def patch_job(self, name: str, patch: dict[str, Any]) -> dict[str, Any]:
        return self._call("PATCH", f"{self._jobs()}/{name}", patch,
                          "application/merge-patch+json")

    def version(self) -> dict[str, Any]:
        return self._call("GET", "/version")


def _in_cluster_namespace() -> str:
    f = SA_DIR / "namespace"
    return f.read_text().strip() if f.is_file() else ""


def release(api: KubeAPI, name: str) -> None:
    api.patch_job(name, {"spec": {"suspend": False}})


def mark_cancelled(api: KubeAPI, name: str) -> None:
    """Cancel without deleting: the Job stays, so `status` and the
    controller can still see that it was cancelled and why its dependents
    were. Suspending a running Job deletes its pods."""
    api.patch_job(name, {"metadata": {"annotations": {ANNOTATION_CANCELLED: "true"}},
                         "spec": {"suspend": True}})


# -------------------------------------------------------------- scheduler --

class KubernetesScheduler:
    name = "kubernetes"
    #: Every problem preflight() reports -- no image, a run directory off the
    #: shared volume, no API -- means the run cannot work, so none is a mere
    #: warning. See preflight.check_scheduler.
    preflight_is_fatal = True

    def __init__(self, *, template: JobTemplate | None = None,
                 api: KubeAPI | None = None, root: Path | None = None,
                 api_url: str = "", namespace: str = "", image: str = "",
                 design_image: str = "", fold_image: str = "",
                 image_pull_policy: str = "IfNotPresent", pvc: str = "binderforge-data",
                 mount_path: str = "/data", jobs_dir: str = "/opt/binderforge/jobs",
                 af3_db: tuple[str, str] = ("", ""),
                 af3_model: tuple[str, str] = ("", "")):
        self.api = api or KubeAPI(api_url=api_url, namespace=namespace)
        self.template = template or JobTemplate(
            namespace=self.api.namespace, image=image, design_image=design_image,
            fold_image=fold_image, image_pull_policy=image_pull_policy, pvc=pvc,
            mount_path=mount_path, jobs_dir=jobs_dir, af3_db=af3_db, af3_model=af3_model,
        )
        self.root = root

    def submit(self, spec: JobSpec) -> SubmittedJob:
        if not self.template.image:
            raise KubernetesError(
                "no image to run stages in. Set BINDERFORGE_KUBERNETES_IMAGE "
                "(containers/README.md).")
        manifest = build_job(spec, template=self.template)
        self.api.create_job(manifest)
        n = spec.n_tasks
        return SubmittedJob(job_id=manifest["metadata"]["name"], name=spec.name, n_tasks=n)

    def states(self, job_ids: list[str]) -> dict[str, State]:
        out = {}
        for j in job_ids:
            try:
                out[j] = job_state(self.api.get_job(j))
            except KubernetesError:
                out[j] = State.UNKNOWN
        return out

    def task_states(self, job_id: str) -> dict[int, State]:
        try:
            return task_states(self.api.get_job(job_id))
        except KubernetesError:
            return {}

    def cancel(self, job_id: str) -> None:
        if job_state(self.api.get_job(job_id)).is_terminal:
            return
        mark_cancelled(self.api, job_id)

    def preflight(self) -> list[str]:
        out: list[str] = []
        if not self.template.image:
            out.append("BINDERFORGE_KUBERNETES_IMAGE is not set: no image to run "
                       "stages in (containers/README.md).")
        if self.root is not None:
            mount = PurePosixPath(self.template.mount_path)
            root = PurePosixPath(Path(self.root).as_posix())
            if root != mount and mount not in root.parents:
                out.append(
                    f"paths.root {root} is not on the shared volume mounted at "
                    f"{mount}. Every stage reads the run directory, so it has to "
                    f"be there: set BINDERFORGE_PATHS_ROOT under {mount}.")
        if self.api.base == IN_CLUSTER_URL and not (SA_DIR / "token").is_file():
            out.append(
                "not running inside a Kubernetes pod, and no API URL given. Submit "
                "from a pod that mounts the shared volume (docs/kubernetes.md), or "
                "set BINDERFORGE_KUBERNETES_API_URL for `kubectl proxy`.")
            return out
        try:
            self.api.version()
        except KubernetesError as exc:
            out.append(f"the Kubernetes API is not reachable: {exc}")
        return out


__all__ = [
    "JobTemplate", "KubeAPI", "KubernetesError", "KubernetesScheduler",
    "build_job", "job_state", "parse_gpus", "parse_mem",
    "parse_time", "resources_from_directives", "task_states", "wrapper",
]
