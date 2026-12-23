#!/bin/bash
# Phase 5b's acceptance test: a run completes on a real Kubernetes cluster.
#
#   bash scripts/kind-acceptance.sh <image>
#
# Needs kubectl pointed at a cluster that can run <image> -- in CI a kind
# cluster with the image loaded into it (.github/workflows/kubernetes.yml).
# Locally:  kind create cluster && docker build -f containers/core.Dockerfile
#           -t binderforge-core:kind . && (add the stub; see the workflow)
#           && kind load docker-image binderforge-core:kind
#           && bash scripts/kind-acceptance.sh binderforge-core:kind
#
# It does what a user does, from where a user would do it: installs
# deploy/kubernetes, then submits `binderforge run` from a pod that mounts the
# shared volume -- the pod is the login node -- and walks away. Everything
# after that is the scheduler and the controller. Then a second pod reads the
# run back off the volume and checks it.
#
# The run is the fold half, from your own candidates: msa -> prepare -> fold
# (an Indexed Job of two) -> score, with AlphaFold 3 replaced by
# tests/stubs/af3. Design is not exercised: it needs a GPU and the design
# image, which kind has neither of. That is stated, not hidden: the stages
# that run are the real stage scripts, unmodified.
# -E: without it the ERR trap below does not fire inside functions.
set -Eeuo pipefail

IMAGE="${1:?usage: kind-acceptance.sh <image already loaded into the cluster>}"
NS="${BF_ACCEPTANCE_NAMESPACE:-binderforge-ci}"
TIMEOUT_S="${BF_ACCEPTANCE_TIMEOUT_S:-900}"
cd "$(dirname "$0")/.."

log() { echo "[acceptance] $*" >&2; }

diagnose() {
    # Everything needed to see why, without re-running anything.
    log "FAILED -- cluster state follows"
    kubectl -n "$NS" get jobs,pods,pvc -o wide || true
    kubectl -n "$NS" describe jobs || true
    log "controller log:"
    kubectl -n "$NS" logs deploy/binderforge-controller --tail=200 || true
    for p in $(kubectl -n "$NS" get pods -o name 2>/dev/null); do
        log "--- $p"
        kubectl -n "$NS" logs "$p" --all-containers --tail=100 || true
    done
}
trap diagnose ERR

# Wait for a Job to finish. Fails if it Failed, or if it is still going at the
# deadline -- `kubectl wait` alone cannot wait for "Complete or Failed".
wait_job() {
    local name="$1" limit="$2" start=$SECONDS cond
    while (( SECONDS - start < limit )); do
        cond=$(kubectl -n "$NS" get job "$name" \
            -o jsonpath='{range .status.conditions[?(@.status=="True")]}{.type} {end}')
        case " $cond " in
            *" Complete "*) log "$name complete"; return 0 ;;
            *" Failed "*)   log "$name FAILED"; kubectl -n "$NS" logs "job/$name" || true
                            return 1 ;;
        esac
        sleep 3
    done
    log "$name still not finished after ${limit}s"
    return 1
}

# ------------------------------------------------------------- install -----
log "namespace $NS, image $IMAGE"
kubectl create namespace "$NS" --dry-run=client -o yaml | kubectl apply -f -

# The shipped kustomization, overlaid for kind: the locally loaded image
# (never pulled), and a small ReadWriteOnce volume -- kind is one node, and
# that access mode's limit is per node, not per pod.
overlay=$(mktemp -d)
trap 'rm -rf "$overlay"' EXIT
cp -r deploy/kubernetes "$overlay/base"
cat > "$overlay/kustomization.yaml" <<EOF
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
namespace: $NS
resources: [base]
# The image is set by a JSON patch on the container, not kustomize's images
# transformer: the base pins a digest, and retargeting that with newTag can
# keep the digest (name:tag@sha256:...), which a never-pulled local image
# would never match.
patches:
  - target: {kind: PersistentVolumeClaim, name: binderforge-data}
    patch: |-
      - {op: replace, path: /spec/accessModes, value: [ReadWriteOnce]}
      - {op: replace, path: /spec/resources/requests/storage, value: 1Gi}
  - target: {kind: Deployment, name: binderforge-controller}
    patch: |-
      - {op: replace, path: /spec/template/spec/containers/0/image, value: "$IMAGE"}
      - {op: add, path: /spec/template/spec/containers/0/imagePullPolicy, value: Never}
      - {op: replace, path: /spec/template/spec/containers/0/env/0/value, value: "2"}
EOF
kubectl apply -k "$overlay"
kubectl -n "$NS" rollout status deploy/binderforge-controller --timeout=120s

# --------------------------------------------------------------- submit ----
# A pod that runs <script> in the core image, with the shared volume, as the
# binderforge service account, and with every setting a run needs -- set the
# way a site profile would set it. The resource overrides exist because a CI
# runner is not a GPU node: the fold stage asks for a GPU and 80G by default,
# and on kind such a pod would wait forever for a node that does not exist.
#
# The manifest is built in Python and emitted as JSON (which is YAML, and which
# kubectl accepts). The first version pasted YAML together in the shell; it
# broke on indentation, and its comments' backticks were executed as command
# substitutions. Neither can happen to a json.dumps.
pod_job() {
    local name="$1" script="$2"
    JOB_NAME="$name" JOB_SCRIPT="$script" JOB_IMAGE="$IMAGE" python3 - <<'MANIFEST' \
        | kubectl -n "$NS" apply -f -
import json, os

image = os.environ["JOB_IMAGE"]
env = {
    "BINDERFORGE_SITE": "generic-slurm",
    "BINDERFORGE_PATHS_ROOT": "/data/binderforge",
    "BINDERFORGE_PATHS_AF3_DB_DIR": "/data/af3/db",
    "BINDERFORGE_PATHS_AF3_MODEL_DIR": "/data/af3/models",
    "BINDERFORGE_CLUSTER_PROVIDER": "path",
    # Without this, `binderforge status` would auto-detect the LOCAL scheduler
    # in the checking pod and never ask the API anything.
    "BINDERFORGE_CLUSTER_SCHEDULER": "kubernetes",
    # --stub_sleep_s keeps each fold task running long enough to be evicted
    # mid-inference, which is the point of the eviction step below.
    "BINDERFORGE_FOLD_AF3_EXEC": ("python /opt/binderforge/tests/stubs/af3/run_alphafold.py"
                                  " --stub_sleep_s=20"),
    "BINDERFORGE_KUBERNETES_IMAGE": image,
    "BINDERFORGE_KUBERNETES_IMAGE_PULL_POLICY": "Never",
    "BINDERFORGE_FOLD_FOLD_GPUS": "",
}
for stage in ("MSA", "PREPARE", "FOLD", "SCORE"):
    env[f"BINDERFORGE_FOLD_{stage}_CPUS"] = "1"
    env[f"BINDERFORGE_FOLD_{stage}_MEM"] = "512M"

print(json.dumps({
    "apiVersion": "batch/v1",
    "kind": "Job",
    "metadata": {"name": os.environ["JOB_NAME"]},
    "spec": {
        "backoffLimit": 0,
        "template": {"spec": {
            "serviceAccountName": "binderforge",
            "restartPolicy": "Never",
            "containers": [{
                "name": "main",
                "image": image,
                "imagePullPolicy": "Never",
                "command": ["bash", "-c", os.environ["JOB_SCRIPT"]],
                "env": [{"name": k, "value": v} for k, v in env.items()],
                "volumeMounts": [{"name": "data", "mountPath": "/data"}],
            }],
            "volumes": [{"name": "data",
                         "persistentVolumeClaim": {"claimName": "binderforge-data"}}],
        }},
    },
}))
MANIFEST
}

# A target and two candidates, written onto the volume; an empty af3.bin,
# which is all preflight checks for and all the stub needs.
pod_job submit "$(cat <<'SH'
set -euo pipefail
mkdir -p /data/af3/db /data/af3/models /data/in/cands
: > /data/af3/models/af3.bin
printf '>target\nMKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAACRESVPALL\n' > /data/in/target.fasta
printf '>cand_a\nMSEEKLKEAIEKAKKLLEEGDEEALKKALELIKEAAEKGDPELVKLVLEALKKAG\n>cand_b\nMSEEKLKEAIEKAKKLLEEGDEEALKKALELIKEAAEKGDPELVKLVLEALKKLG\n' > /data/in/cands/cands.fasta
binderforge run /data/in/target.fasta --candidates /data/in/cands \
    --scheduler kubernetes --yes
SH
)"
wait_job submit 300

# ----------------------------------------------------------------- evict ---
# Preemption, for real. Evict one running fold task through the Eviction API
# -- what a node drain, a spot reclaim or the scheduler's preemption does --
# while it is mid-inference. Kubernetes marks the pod DisruptionTarget; the
# Job's podFailurePolicy ignores that failure and makes a replacement; the
# wrapper forwards SIGTERM to the stage, whose trap records an interruption
# rather than a sticky failure. The run must still finish with every stage ok.
log "waiting for a fold task to be running, to evict it"
start=$SECONDS
victim=""
while (( SECONDS - start < 300 )); do
    victim=$(kubectl -n "$NS" get pods -l binderforge.io/stage=fold-array \
        --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}' \
        2>/dev/null || true)
    [[ -n "$victim" ]] && break
    sleep 1
done
[[ -n "$victim" ]] || { log "no fold task was ever running"; false; }
sleep 5   # into the stub's sleep: _data.json written, no inference output yet
log "evicting $victim"
printf '{"apiVersion": "policy/v1", "kind": "Eviction", "metadata": {"name": "%s", "namespace": "%s"}}' \
    "$victim" "$NS" | kubectl create --raw "/api/v1/namespaces/$NS/pods/$victim/eviction" -f -

# ------------------------------------------------------------------ wait ---
# The submitter has exited; the pipeline is now the cluster's. Wait until
# every Job binderforge created is terminal (or cancelled).
log "waiting for the pipeline"
start=$SECONDS
while :; do
    pending=$(kubectl -n "$NS" get jobs -l app.kubernetes.io/managed-by=binderforge -o json \
        | python3 -c '
import json, sys
left = []
for j in json.load(sys.stdin)["items"]:
    ann = j["metadata"].get("annotations") or {}
    done = ann.get("binderforge.io/cancelled") == "true" or any(
        c["type"] in ("Complete", "Failed") and c["status"] == "True"
        for c in j.get("status", {}).get("conditions") or [])
    if not done:
        left.append(j["metadata"]["name"])
print(" ".join(left))')
    [[ -z "$pending" ]] && break
    if (( SECONDS - start > TIMEOUT_S )); then
        log "still running after ${TIMEOUT_S}s: $pending"; false
    fi
    sleep 5
done
kubectl -n "$NS" get jobs -L binderforge.io/stage

# ----------------------------------------------------------------- check ---
# Read the run back off the volume, from inside the cluster, and check what
# a user would check. `binderforge status` also exercises the scheduler's
# state queries against the real API.
pod_job check "$(cat <<'SH'
set -euo pipefail
python - <<'PY'
import json, subprocess
import pandas as pd
from binderforge import runs
from binderforge.settings import Settings

(rd,) = runs.list_runs(Settings.load().paths.runs_dir)
print("run", rd.run_id)
states = rd.all_states()
print("stages", states)
assert states == {"msa": "ok", "prepare": "ok", "fold": "ok", "score": "ok"}, states

# The evicted fold task was recorded as an interruption, not a failure, and
# the output of its replacement -- in the timestamped sibling directory AF3
# uses when the first one is not empty -- was still found and scored.
#
# No apostrophes in comments inside this $(cat <<SH ...) block: bash 3.2,
# which macOS ships, scans for the closing paren of a command substitution
# without honouring quotes, so one apostrophe here makes the WHOLE FILE fail
# to parse -- reported only as "unexpected EOF" at the last line. bash 5
# parses it happily, so this is invisible until CI runs on macOS.
interrupted = rd.interruptions("fold")
print("interruptions", interrupted)
assert any("SIGTERM" in line for line in interrupted), interrupted

scores = pd.read_csv(rd.results_dir / "scores.csv")
print(scores.to_string())
assert len(scores) == 2, "both candidates folded and scored, the evicted one included"
assert scores.interface_iptm.between(0, 1).all()
assert scores.interface_iptm.is_monotonic_decreasing, "ranked"

status = subprocess.run(["binderforge", "status", rd.run_id, "--json"],
                        capture_output=True, text=True, check=True)
print(status.stdout)
report = json.loads(status.stdout)
assert report["states"]["fold"] == "ok", report["states"]
assert "fold" in report.get("interruptions", {}), "status shows the interruption"
print("ACCEPTANCE OK")
PY
SH
)"
wait_job check 300
kubectl -n "$NS" logs job/check

# The eviction happened, and the index was redone by a replacement. Eviction
# DELETES the pod once it has terminated, so the victim itself cannot be
# inspected afterwards (the first version of this check assumed it would
# linger, Failed, with its DisruptionTarget condition -- it does not). What is
# observable: the victim is gone, and its index was completed by a different
# pod. That the stage saw the SIGTERM is already asserted above, from the
# interruption it recorded.
if kubectl -n "$NS" get pod "$victim" >/dev/null 2>&1; then
    log "the evicted pod $victim still exists"; false
fi
index=$(sed -E 's/^.*-([0-9]+)-[a-z0-9]+$/\1/' <<< "$victim")
redone=$(kubectl -n "$NS" get pods -l "binderforge.io/stage=fold-array,batch.kubernetes.io/job-completion-index=$index" \
    --field-selector=status.phase=Succeeded -o jsonpath='{.items[*].metadata.name}')
log "fold index $index: evicted $victim, completed by ${redone:-nothing}"
[[ -n "$redone" && "$redone" != *"$victim"* ]] \
    || { log "index $index was not completed by a replacement pod"; false; }

# The controller, and nothing else, must have released the three Jobs that
# were created suspended (prepare, fold, score), and cancelled none. Without
# this the pass would only imply it: a suspended Job never runs otherwise,
# but an assertion is better than an inference.
ctl=$(kubectl -n "$NS" logs deploy/binderforge-controller)
echo "$ctl"
releases=$(grep -c '^\[controller\] release ' <<< "$ctl" || true)
cancels=$(grep -c '^\[controller\] cancel ' <<< "$ctl" || true)
if [[ "$releases" != 3 || "$cancels" != 0 ]]; then
    log "expected 3 releases and 0 cancels from the controller, saw $releases and $cancels"
    false
fi
log "PASSED"
