# binderforge DESIGN image: ESMFold2/ESMC generation. Needs a GPU.
#
# This replaces env/design_apptainer.def, which built the same stack but could
# not be reproduced: it ran `apt-get update`, fetched the *latest* Miniforge
# installer, and installed `esm@main`. Two builds a week apart were different
# environments, and a design run could not be attributed to what produced it.
#
# What is pinned here is the ONE input that determines the rest: the esm
# commit. esm pins torch, xformers and triton, so torch is *derived*, read
# back after esm is installed, and flash-attn is matched to it or skipped --
# the same order and the same reasoning as env/design_bouchet.sh, which is
# the recipe this mirrors. Pinning torch independently and installing esm
# afterwards is what produces a broken image.
#
# NOT BUILT IN CI, and not published. The build compiles flash-attn against
# CUDA and needs far more disk and time than a GitHub-hosted runner has. Build
# it on a GPU node; see containers/README.md.
#
# Build from the REPOSITORY ROOT:
#     docker build -f containers/design.Dockerfile -t binderforge-design .
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu24.04@sha256:81d4dd36435f4ccf0aafb111c6b09182084f0a3ff044ffa5b74bbeb7c5a5fd33

LABEL org.opencontainers.image.title="binderforge-design" \
      org.opencontainers.image.description="binderforge design environment: torch, flash-attn, esm" \
      org.opencontainers.image.source="https://github.com/seanyu941/binderforge" \
      org.opencontainers.image.licenses="MIT"

SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

# Says "this is binderforge's design image" to binderforge itself: preflight
# then accepts a read-only Python prefix, which in a shared cluster module
# would mean an environment the user cannot install into, and here means an
# image that is correct as built. Also a record of what ran.
ENV BINDERFORGE_IMAGE=design
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Versions that the layers below read. Changing one here changes exactly one
# thing, and `docker build --build-arg` can test a bump without editing the
# file. These are mirrored in containers/images.lock.json, which
# scripts/containers.sh --check compares against.
ARG PYTHON_VERSION=3.12
ARG HMMER_VERSION=3.4
ARG ANARCI_VERSION=2020.04.03
ARG FLASH_ATTN_VERSION=2.8.3
# The one real input. `esm` is the CONSTRAINT OWNER: it pins torch, xformers
# and triton and pulls cuequivariance. Pinning torch separately here and
# installing esm afterwards would let esm upgrade torch out from under
# everything built against it -- leaving flash-attn compiled for one torch
# sitting on another, which fails inside a GPU job rather than at build time.
# env/design_bouchet.sh learned that the hard way; this file follows it, and
# an earlier version of this file did not.
#
# The commit is the one the engine was vendored from
# (vendor/patches/manifest.json), so the library and the vendored copy of its
# design script are the same vintage. scripts/containers.sh --check enforces
# that the two agree.
ARG ESM_COMMIT=0e49787c701f63416d39b0007a2ee4269e740620

# Version-locked apt packages are not practical on a rolling Ubuntu archive --
# the exact versions disappear from the mirror within weeks, which breaks the
# build rather than pinning it. The compilers only build wheels whose own
# versions ARE pinned, so the reproducibility that matters is downstream.
RUN apt-get update \
 && apt-get install --yes --no-install-recommends \
      ca-certificates git wget build-essential cmake ninja-build \
 && rm -rf /var/lib/apt/lists/*

# Miniforge, pinned. An earlier recipe fetched releases/latest/download/, so
# the Python and conda in the image depended on the build date.
ARG MINIFORGE_VERSION=26.11.0-0
ARG MINIFORGE_SHA256=40056e9f80834988db372dd68fe3c62d1dde98ea1d83d47c68e3850e64d188d7
RUN wget -qO /tmp/miniforge.sh \
      "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
 && echo "${MINIFORGE_SHA256}  /tmp/miniforge.sh" | sha256sum --check - \
 && bash /tmp/miniforge.sh -b -p /opt/conda \
 && rm /tmp/miniforge.sh
ENV PATH=/opt/conda/bin:$PATH

# anarci and hmmer come from conda-forge/bioconda: neither has a usable wheel.
# pyarrow comes from conda-forge ONLY and is never pip-installed over -- the
# PyPI wheel has no RPATH into the environment and falls back to the system
# libstdc++, which on RHEL 8 is below GLIBCXX_3.4.31.
RUN conda install --yes --channel conda-forge --channel bioconda \
      "python=${PYTHON_VERSION}" "anarci=${ANARCI_VERSION}" "hmmer=${HMMER_VERSION}" \
      cmake ninja pyarrow \
 && conda clean --all --yes

# esm FIRST, because it decides torch. Everything after is built against what
# it chose, read back rather than assumed.
RUN pip install abnumber biopython pandas typer "pydantic>=2.7" \
 && pip install "esm@git+https://github.com/Biohub/esm.git@${ESM_COMMIT}" \
 && python -c "import torch; print('esm chose torch', torch.__version__, 'cuda', torch.version.cuda)"

# flash-attn and transformer-engine, matched to that torch -- or deliberately
# skipped. The published flash-attn wheels are cu12; on a cu13 torch they
# install cleanly and then crash inside a GPU job, so a mismatch is worse than
# an absence, and esm's cuequivariance kernels cover this path. Installed from
# the prebuilt wheel rather than letting setup.py fetch it, because setup.py
# os.rename()s the download into pip's cache and the two can be different
# filesystems, where rename(2) cannot cross devices.
ENV MAX_JOBS=8 \
    NVTE_FRAMEWORK=pytorch
RUN set -eu; \
    MM="$(python -c 'import torch;print(".".join(torch.__version__.split("+")[0].split(".")[:2]))')"; \
    ABI="$(python -c 'import torch;print("TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE")')"; \
    PYTAG="$(python -c 'import sys;print("cp%d%d" % sys.version_info[:2])')"; \
    CU="$(python -c 'import torch;print(torch.version.cuda or "none")')"; \
    echo "torch ${MM}, cuda ${CU}, abi ${ABI}, ${PYTAG}"; \
    case "${CU}" in \
      13*|none) \
        echo "SKIPPING flash-attn and transformer-engine: torch is built against CUDA ${CU}, and the published wheels are cu12. A mismatch installs cleanly and crashes inside a GPU job; cuequivariance covers this path." ;; \
      *) \
        SITE="$(python -c 'import site;print(site.getsitepackages()[0])')"; \
        export CPATH="${SITE}/nvidia/cudnn/include:${SITE}/nvidia/nccl/include:${SITE}/nvidia/nvtx/include"; \
        export LIBRARY_PATH="${SITE}/nvidia/cudnn/lib:${SITE}/nvidia/nccl/lib:${SITE}/nvidia/nvtx/lib"; \
        pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+cu12torch${MM}cxx11abi${ABI}-${PYTAG}-${PYTAG}-linux_x86_64.whl"; \
        pip install --no-build-isolation "transformer-engine[core-cu12,pytorch]" ;; \
    esac

# binderforge itself, so `python -m binderforge.design.worker` resolves without
# PYTHONPATH. --no-deps: every dependency is already here, and letting pip
# resolve them again risks pulling a different torch over the one just built.
#
# Editable, with config/ beside it, for the reason given in core.Dockerfile: a
# plain install puts settings.py in site-packages, where it finds no site
# profiles and default_site() silently returns None. (Under Apptainer the job
# layer sets PYTHONPATH to the bind-mounted checkout, which hides this; the
# image should not depend on that.)
WORKDIR /opt/binderforge
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY config ./config
# The job layer, for Kubernetes: there the stage script runs in this image.
# (Under Apptainer it runs on the host and only `python` runs in here.)
COPY jobs ./jobs
RUN pip install --no-deps -e . \
 && python -c "from binderforge.settings import load_site_profile as f; p, _ = f('generic-slurm'); assert p, 'no site profiles found'; print('profiles ok:', p)"

# Settings the design engine needs at run time, and the reasons they are set
# are in docs/vendoring.md: deterministic cuBLAS workspaces, the flash-attn
# version check that xformers gets wrong, and inductor's shape padding (which
# interacts with the autocast bug the vendored engine patches around).
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 \
    TORCHINDUCTOR_SHAPE_PADDING=0 \
    TOKENIZERS_PARALLELISM=false

# ESMFold2/ESMC weights are NOT baked: they are several GB, and every array
# task should share one host-side download through HF_HOME rather than each
# image carrying a copy. Bind-mount it; see containers/README.md.
ENV HF_HOME=/models/hf
VOLUME ["/models/hf"]

# The commit this image was built from, for the manifest's provenance block:
# there is no .git in here. Late in the file on purpose -- it changes with
# every commit, and every layer after it is rebuilt when it does. Empty when
# built by hand without --build-arg; provenance then records "unknown".
ARG BINDERFORGE_GIT_COMMIT=""
ENV BINDERFORGE_GIT_COMMIT=${BINDERFORGE_GIT_COMMIT}

# No USER: Apptainer runs as the invoking user regardless, and a fixed uid here
# would only mislead. The Kubernetes backend (Phase 5b) sets a security context.
CMD ["python", "-m", "binderforge.design.worker", "--help"]
