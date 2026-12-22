# Running on Kubernetes

`--scheduler kubernetes` runs each stage as a Kubernetes Job and each array as
an Indexed Job, queued all at once, exactly as on Slurm. A small controller
releases each Job when its dependencies are met.

**What is tested, and how.** A run of the fold half (MSA, prepare, a
two-task fold array, score) completes on a real cluster in CI, on
[kind](https://kind.sigs.k8s.io/), through the stage scripts unmodified, with
AlphaFold 3 replaced by its stub — see
[scripts/kind-acceptance.sh](../scripts/kind-acceptance.sh). **Design does not
run there**: it needs a GPU and the design image, and kind has neither.

**The GPU images: ready, but not yet run.** On Kubernetes a stage script runs
inside its image, with no host to fall back on, so each image carries the job
layer and a core interpreter at `/usr/local/bin/python`, the path the run's
contract records. In `fold` that is a separate virtualenv: `python3` there is
AlphaFold 3's own, uv-locked environment and is left alone, which the build
itself checks. **Neither GPU image has been built or run on a cluster yet**:
building them needs a GPU node, and CI checks their definitions only. Expect
the first real run to find something.

## How dependencies work

Kubernetes Jobs cannot wait for each other. So:

1. A Job with dependencies is **created suspended** — no pods, no resources
   held — with its dependencies in the `binderforge.io/depends-on`
   annotation.
2. The controller (`deploy/kubernetes/binderforge-controller.yaml`) lists
   binderforge's Jobs every few seconds and applies Slurm's rules:
   - `afterok`: release when every such dependency **succeeded**; if one
     failed or was cancelled, mark this Job cancelled (which cascades).
   - `afterany`: release once the dependency has **finished**, however it
     ended. This is fold → score: two dead fold tasks must not hide the rest.
3. It keeps no state. Kill it at any moment and it reaches the same decisions.

An array task that fails does not stop its siblings
(`backoffLimitPerIndex: 0`), and nothing is retried — both as on Slurm. The
Job ends `Failed` once every index has finished, which is what refuses
`afterok` and lets `afterany` through.

Why not an init container that waits, or a workflow engine? A waiting pod is
already scheduled, so a fold task waiting hours for design would hold a GPU;
and Argo is a system to install and operate for two dependency kinds.

## Eviction and preemption

A pod evicted or preempted by the cluster -- a node drain, a higher-priority
pod, a spot node reclaimed -- is not counted as the task failing. Every Job
carries a `podFailurePolicy` that ignores failures with the `DisruptionTarget`
condition, so Kubernetes makes a replacement pod for that index. The pod
wrapper forwards SIGTERM to the whole stage, program included, so the stage
records an interruption rather than a sticky failure before it stops; see
[hpc.md](hpc.md#preemption-and-requeue) for what that means for `status`.

The CI acceptance test does this for real: it evicts a running fold task
through the Eviction API and requires the run to finish with every stage ok,
the replacement's output scored, and the interruption on record.

## Resources

Stage resources come from the same settings as on Slurm, translated:

| Slurm | Kubernetes |
|---|---|
| `--cpus-per-task=8` | `requests.cpu: 8` |
| `--mem=96G` | `requests.memory` and `limits.memory`: `96Gi` — Slurm's `G` is 1024³ |
| `--gpus=h200:1` | `limits.nvidia.com/gpu: 1` — the type is dropped; choose GPU models with your cluster's node labels |
| `--time=04:00:00` | the **pod's** `activeDeadlineSeconds`, so it is per task, as in Slurm |
| `--partition`, `--constraint` | ignored |

## Setting it up

1. **A shared volume.** Every stage reads and writes the run directory, so
   it must be on a volume every pod mounts, at the same path.
   `deploy/kubernetes/binderforge-data.yaml` is an example claim:
   `ReadWriteMany`, which needs a storage class that supports it (NFS, CephFS,
   EFS, Filestore, Azure Files). On a single node, `ReadWriteOnce` is enough.
2. **The controller and its permissions.** Pin the image by digest in
   `deploy/kubernetes/kustomization.yaml`, then
   `kubectl apply -k deploy/kubernetes -n <namespace>`. The Role allows
   create, get, list, watch and patch on Jobs in that namespace, and nothing
   else — not even delete: a cancelled Job is kept so `status` can say so.
3. **Submit from inside the cluster**, from a pod that runs as the
   `binderforge` service account and mounts the volume. That pod is the login
   node: `binderforge run` writes the run directory before it queues
   anything, so it must write it where the stages will look.

The settings, as environment variables or a `[kubernetes]` table in a site
profile:

| setting | meaning |
|---|---|
| `BINDERFORGE_KUBERNETES_IMAGE` | the image every stage runs in. Required |
| `BINDERFORGE_KUBERNETES_DESIGN_IMAGE` | stage 3's image, if different |
| `BINDERFORGE_KUBERNETES_FOLD_IMAGE` | stages 1, 2 and 6's image (AF3), if different |
| `BINDERFORGE_KUBERNETES_PVC` | the shared claim; default `binderforge-data` |
| `BINDERFORGE_KUBERNETES_MOUNT_PATH` | where it is mounted; default `/data`. `BINDERFORGE_PATHS_ROOT` must be inside it |
| `BINDERFORGE_KUBERNETES_AF3_DB_PVC` | a claim holding AF3's databases, mounted read-only at `BINDERFORGE_PATHS_AF3_DB_DIR` in stages 1, 2 and 6 only. Empty: on the shared volume |
| `BINDERFORGE_KUBERNETES_AF3_MODEL_PVC` | the same for AF3's parameters, at `BINDERFORGE_PATHS_AF3_MODEL_DIR` |
| `BINDERFORGE_KUBERNETES_NAMESPACE` | default: the submitting pod's own |
| `BINDERFORGE_KUBERNETES_API_URL` | default: in-cluster. `http://127.0.0.1:8001` for `kubectl proxy` |

Two settings differ from a cluster run, because the image is the
environment: `BINDERFORGE_DESIGN_ENV_MODE=none` (no conda to activate) and
`BINDERFORGE_CLUSTER_PROVIDER=path` (no modules to load). `doctor` refuses
either one set otherwise, and the design one only when design runs.

Also set `BINDERFORGE_CLUSTER_SCHEDULER=kubernetes` in that pod, so that
`binderforge status` and `cancel` use it too. `auto` never picks Kubernetes:
running inside a pod is not evidence that you want Jobs created in its
namespace.

`binderforge doctor` refuses a run whose root is off the shared volume, or
that has no image, or no reachable API, before anything is queued.

## AlphaFold 3 parameters

As everywhere: never in an image. Put them on a claim of their own, set
`BINDERFORGE_KUBERNETES_AF3_MODEL_PVC` and `BINDERFORGE_PATHS_AF3_MODEL_DIR`,
and they are mounted read-only into the stages that run AlphaFold 3 and no
others: a stage that does not run AF3 has no reason to be able to read
parameters whose terms forbid sharing them. See
[containers/README.md](../containers/README.md).
