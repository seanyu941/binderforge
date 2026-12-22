# binderforge DESIGN image: ESMFold2/ESMC generation. Needs a GPU.
#
# This replaces env/design_apptainer.def, which built the same stack but could
# not be reproduced: it ran `apt-get update`, fetched the *latest* Miniforge
# installer, and installed `esm@main`. Three unpinned inputs mean two builds a
# week apart are different environments, and a design run cannot be attributed
# to the code that produced it. Every version here is pinned, and the ones that
# are not expressible in this file (the esm commit) are in
# containers/images.lock.json.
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
ARG TORCH_VERSION=2.8.0
ARG TRITON_VERSION=3.4.0
ARG CUDA_WHEEL_INDEX=cu128
ARG FLASH_ATTN_VERSION=2.8.3
ARG TRANSFORMER_ENGINE_VERSION=2.13.0
ARG XFORMERS_VERSION=0.0.32.post1
ARG HMMER_VERSION=3.4
ARG ANARCI_VERSION=2020.04.03
# The vendored engine is taken from this commit of Biohub/esm; the same commit
# that vendor/esmfold2/binder_design.py was extracted from. Pinning it here and
# in vendor/patches/manifest.json to the same value is what makes the image and
# the vendored file one environment rather than two.
ARG ESM_COMMIT=917af90b624535eed1e072d343c717e3ec11fef4

# Version-locked apt packages are not practical on a rolling Ubuntu archive --
# the exact versions disappear from the mirror within weeks, which breaks the
# build rather than pinning it. The compilers only build flash-attn, whose own
# version IS pinned, so the reproducibility that matters is downstream of them.
RUN apt-get update \
 && apt-get install --yes --no-install-recommends \
      ca-certificates git wget build-essential cmake ninja-build \
 && rm -rf /var/lib/apt/lists/*

# Miniforge, pinned. The old recipe fetched .../releases/latest/download/, so
# the Python and conda in the image depended on the build date.
ARG MINIFORGE_VERSION=26.11.0-0
ARG MINIFORGE_SHA256=40056e9f80834988db372dd68fe3c62d1dde98ea1d83d47c68e3850e64d188d7
RUN wget -qO /tmp/miniforge.sh \
      "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-${MINIFORGE_VERSION}-Linux-x86_64.sh" \
 && echo "${MINIFORGE_SHA256}  /tmp/miniforge.sh" | sha256sum --check - \
 && bash /tmp/miniforge.sh -b -p /opt/conda \
 && rm /tmp/miniforge.sh
ENV PATH=/opt/conda/bin:$PATH

# anarci and hmmer come from conda-forge/bioconda because neither has a usable
# wheel; everything else comes from pip.
RUN conda install --yes --channel conda-forge --channel bioconda \
      "python=${PYTHON_VERSION}" "anarci=${ANARCI_VERSION}" "hmmer=${HMMER_VERSION}" \
      cmake ninja pyarrow \
 && conda clean --all --yes

RUN pip install "torch==${TORCH_VERSION}" "triton==${TRITON_VERSION}" \
      --index-url "https://download.pytorch.org/whl/${CUDA_WHEEL_INDEX}"

# Install the PREBUILT flash-attn wheel rather than letting setup.py fetch and
# os.rename() it: pip's cache and the build directory are different filesystems
# on many clusters and rename(2) cannot cross devices. The wheel's name encodes
# the torch minor, the C++11 ABI flag and the Python tag, so they are read back
# out of the interpreter that was just installed rather than assumed.
RUN read -r TORCH_MM ABI PYTAG < <(python - <<'PYEOF'
import sys, torch
print('.'.join(torch.__version__.split('+')[0].split('.')[:2]),
      'TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE',
      f"cp{sys.version_info.major}{sys.version_info.minor}")
PYEOF
) \
 && pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+cu12torch${TORCH_MM}cxx11abi${ABI}-${PYTAG}-${PYTAG}-linux_x86_64.whl"

ENV MAX_JOBS=8 \
    NVTE_FRAMEWORK=pytorch
RUN SITE="$(python -c 'import site; print(site.getsitepackages()[0])')" \
 && export CPATH="$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include:$SITE/nvidia/nvtx/include" \
 && export LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/nccl/lib:$SITE/nvidia/nvtx/lib" \
 && pip install --no-build-isolation \
      "transformer-engine[core-cu12,pytorch]==${TRANSFORMER_ENGINE_VERSION}" \
      "xformers==${XFORMERS_VERSION}"

# pydantic: binderforge.settings imports it at module level, and binderforge
# is installed below with --no-deps, so nothing else would bring it in. The
# design worker itself does not need it -- but the profile check at the end of
# this file does, and so does any stage pod on Kubernetes that reads settings.
# The first version of this file did not install it. Whether some transitive
# dependency happened to is unknown -- this image is not built in CI -- and a
# direct dependency should not rest on that.
RUN pip install abnumber biopython pandas typer "pydantic>=2.7" \
 && pip install "esm@git+https://github.com/Biohub/esm.git@${ESM_COMMIT}"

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
