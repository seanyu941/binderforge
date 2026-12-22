# Container images

Three images, because binderforge needs three environments that cannot coexist.
The design stack is torch 2.8 on CUDA 12.8 with a compiled flash-attn; AlphaFold
3 is JAX with its own CUDA expectations and a uv-locked dependency tree; and the
core environment has to install on a RHEL 8 login node with no GPU at all.
Putting any two in one image means resolving a dependency conflict that has no
solution. This is the same split as `env/`, `pyproject.toml` and the three
contracts — see [docs/architecture.md](../docs/architecture.md).

| image | what it is for | GPU | built in CI | published |
|---|---|---|---|---|
| [`core.Dockerfile`](core.Dockerfile) | decides and queues work: binderforge and its core dependencies | no | yes | yes |
| [`design.Dockerfile`](design.Dockerfile) | ESMFold2/ESMC generation: torch, flash-attn, transformer-engine, esm | yes | no | no |
| [`fold.Dockerfile`](fold.Dockerfile) | AlphaFold 3 | yes | no | no |

[`images.lock.json`](images.lock.json) is the authoritative record of what each
one is built from, in the same way `vendor/patches/manifest.json` is for the
vendored engine. `scripts/containers.sh --check` fails if a Dockerfile and the
lock disagree, and it runs on every pull request.

## Why the files are named this way

`core.Dockerfile`, not `core/Dockerfile`. This repository bans two files sharing
a basename, because copying a file into the wrong directory then shadows the
other silently. Three files called `Dockerfile` would be the worst case of it:
`-f containers/design/Dockerfile` pasted with the wrong directory builds the
wrong image and tells you nothing. Flat names make `-f containers/design.Dockerfile`
say what it builds.

Build from the **repository root**, never from this directory — the build
context has to contain `src/`, `jobs/` and `pyproject.toml`.

## Pinning

Every base is pinned by digest, not by tag:

```dockerfile
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2
```

A tag is mutable. `python:3.12-slim-bookworm` names a different image every time
Debian rebuilds it, so two builds a month apart are two different environments
and a design run cannot be attributed to the code that produced it. Only a
digest names one image.

This is a fix for a real defect, not a precaution. `env/design_apptainer.def`,
which `design.Dockerfile` replaces, had three unpinned inputs: `apt-get update`,
the *latest* Miniforge installer, and `esm@main`. None of its builds were
reproducible, and nothing said so.

To bump a base:

```bash
bash scripts/containers.sh --digests      # ask the registry what the tag means now
```

It prints the new digest and the `FROM` line to paste. It edits nothing: taking
a new base is a decision, and the commit message has to say why. Paste it into
both the Dockerfile and `images.lock.json`, or `--check` fails.

### The design image and the vendored engine are pinned together

`design.Dockerfile` installs `esm` at `ESM_COMMIT`, and
`src/binderforge/design/esmfold2.py` is vendored out of that same repository.
`--check` fails if those two commits disagree, because an image that installs a
different commit from the one the patches were derived against runs the engine
against a library it was never diffed against. See
[docs/vendoring.md](../docs/vendoring.md).

## AlphaFold 3: the parameters are never in an image

| | licence | in the image? |
|---|---|---|
| AF3 source | Apache 2.0 | yes — it is redistributable, so `fold` may be published |
| AF3 model parameters | [separate terms](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md) | **never** — bind-mounted at run time |
| AF3 output | [separate terms](https://github.com/google-deepmind/alphafold3/blob/main/OUTPUT_TERMS_OF_USE.md) | n/a |

DeepMind's terms are explicit: *"You must not publish or share AlphaFold 3 model
parameters."* They are released only to a named requester, for non-commercial
use by non-commercial organizations. **Pushing an image publishes everything in
it**, so baking the parameters into a layer is a licence violation rather than a
bad habit — including into a private image, which can be pulled by anyone the
registry later grants access to.

`scripts/containers.sh --check` therefore looks for the act in *every*
Dockerfile — a `COPY`, `ADD` or download that names a parameter bundle — and
`tests/test_containers.py` asserts the same thing independently. Both run on
every pull request. The wrong place to add them is exactly the place nobody is
looking.

Get the parameters by [requesting
access](https://github.com/google-deepmind/alphafold3), put them somewhere
outside the repository, and point `BINDERFORGE_PATHS_AF3_MODEL_DIR` at them.

### The fold image is a thin layer, on purpose

It does not reimplement AlphaFold 3's build. DeepMind maintains that build —
HMMER 3.4 from source with three patches, a uv-locked dependency tree, the
chemical component database, the XLA flags that work around a compilation
blow-up — and a copy of it here would drift from the version it claims to be.
So the base is AF3's own image, built from a pinned commit of AF3's own
repository, and `fold.Dockerfile` adds only what binderforge needs: a
`run_alphafold.py` on `PATH`, the mount points, and the labels.

DeepMind publishes no image to any registry, so this base cannot be pinned by
registry digest the way `core` and `design` are. It is pinned by **source
commit** instead, which is the stronger pin: the digest of an image someone else
built still requires trusting their build, whereas the commit plus AF3's own
`uv.lock` reproduces it. `images.lock.json` records this and says why.

## Building

```bash
bash scripts/containers.sh --check              # no runtime needed; runs in CI
bash scripts/containers.sh build core
bash scripts/containers.sh build design         # GPU node; hours; tens of GB
bash scripts/containers.sh build fold           # clones AF3 at the pinned commit first
```

Only `core` is built in CI. `design` compiles flash-attn against CUDA and `fold`
builds HMMER from source and JAX against CUDA; both need far more disk and time
than a GitHub-hosted runner has, and neither can be smoke-tested without a GPU.
`images.lock.json` records that as `built_in_ci: false` with a reason, and
`tests/test_containers.py` checks that an image claiming otherwise is actually
in the workflow.

What CI *does* check for all three is the static half: every base pinned, every
version in step with the lock, and no parameters in any layer.

### On a cluster

Apptainer, not Docker: compute nodes do not grant the daemon access Docker
needs, and Apptainer runs the container as the invoking user, so a bind-mounted
run directory comes out owned by the right person.

```bash
# On a compute node -- Apptainer is often absent from login nodes.
apptainer pull binderforge-fold.sif docker://ghcr.io/<owner>/binderforge-fold@sha256:<digest>
```

Pull **by digest**, not by tag, for the same reason the `FROM` lines are pinned.

Then point binderforge at the images:

```bash
export BINDERFORGE_CLUSTER_PROVIDER=container
export BINDERFORGE_DESIGN_ENV_MODE=apptainer
export BINDERFORGE_DESIGN_SIF_PATH=$PWD/binderforge-design.sif
export BINDERFORGE_FOLD_SIF_PATH=$PWD/binderforge-fold.sif
```

The `container` provider builds AF3's `apptainer exec` line from
`BINDERFORGE_FOLD_SIF_PATH` and the directories the run's contract already
carries. Writing that line by hand is possible —
`BINDERFORGE_FOLD_AF3_EXEC` has always accepted one, and an explicit value
still wins — but the binds are easy to get wrong in a way that only shows up
after the queue wait. See [jobs/providers/README.md](../jobs/providers/README.md).

Each bind maps a host path **to itself**, because `jobs/06_fold_array.sh` passes
`--model_dir` and `--db_dir` as host paths. A bind that renamed them would leave
AF3 looking for its databases at a path that does not exist in the container.

## Kubernetes

Phase 5b. The images are the same ones; the kubelet runs them directly, so none
of the Apptainer wiring applies, and the `VOLUME` declarations in
`fold.Dockerfile` are what the volumes attach to. `core.Dockerfile` sets a
non-root `USER` for that reason — Apptainer ignores it and runs as the invoking
user.
