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

**What does not work yet.** Every stage must run in an image that holds the
job layer and binderforge's core environment, because on Kubernetes there is
no host to fall back on. The `core` image does. The `design` and `fold` images
in `containers/` do not yet: they were built for Apptainer, where the job
script runs on the host. So today a real GPU run on Kubernetes needs stage
images you build yourself; making `design` and `fold` Kubernetes-ready is the
next step in the plan.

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
| `BINDERFORGE_KUBERNETES_NAMESPACE` | default: the submitting pod's own |
| `BINDERFORGE_KUBERNETES_API_URL` | default: in-cluster. `http://127.0.0.1:8001` for `kubectl proxy` |

Also set `BINDERFORGE_CLUSTER_SCHEDULER=kubernetes` in that pod, so that
`binderforge status` and `cancel` use it too. `auto` never picks Kubernetes:
running inside a pod is not evidence that you want Jobs created in its
namespace.

`binderforge doctor` refuses a run whose root is off the shared volume, or
that has no image, or no reachable API, before anything is queued.

## AlphaFold 3 parameters

As everywhere: never in an image. Mount them from a volume and point
`BINDERFORGE_PATHS_AF3_MODEL_DIR` at the mount. See
[containers/README.md](../containers/README.md).
