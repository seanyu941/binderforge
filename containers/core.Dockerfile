# binderforge CORE image: what decides and queues work.
#
# This is the only one of the three images that is built in CI, published to
# GHCR and used by `binderforge doctor` smoke tests, because it is the only one
# that needs neither a GPU nor a licensed asset. It holds binderforge and its
# core dependencies -- pandas, biopython, typer, pydantic, pyarrow -- and
# nothing else. The heavy design stack and AlphaFold 3 cannot share an
# environment with it or with each other; see containers/README.md.
#
# Build from the REPOSITORY ROOT, not from this directory:
#     docker build -f containers/core.Dockerfile -t binderforge-core .
#
# The base is pinned by digest, not by tag. `python:3.12-slim-bookworm` moves
# whenever Debian rebuilds; a digest is the only reference that means one
# specific image. scripts/containers.sh --check keeps this in step with
# containers/images.lock.json.
FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

# OCI annotations. `source` is what lets a registry link a published image back
# to the commit that produced it; the build workflow fills `revision` in.
LABEL org.opencontainers.image.title="binderforge-core" \
      org.opencontainers.image.description="binderforge core environment: decides and queues work" \
      org.opencontainers.image.source="https://github.com/seanyu941/binderforge" \
      org.opencontainers.image.licenses="MIT"

# PYTHONDONTWRITEBYTECODE: the image is read-only at run time, and .pyc files
# written into a bind mount would be owned by whatever uid the container ran as.
# Says "this is binderforge's core image" to binderforge itself: preflight
# then accepts a read-only Python prefix, which in a shared cluster module
# would mean an environment the user cannot install into, and here means an
# image that is correct as built. Also a record of what ran.
ENV BINDERFORGE_IMAGE=core
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/binderforge

COPY pyproject.toml uv.lock README.md LICENSE NOTICE ./
COPY src ./src
# The site profiles. settings.py finds them relative to its own file
# (CONFIG_DIR = <settings.py>/../../../config), which holds only in a checkout.
COPY config ./config

# EDITABLE, deliberately. A plain `pip install .` puts settings.py in
# site-packages, where that relative path points at /usr/local/lib/python3.12
# and finds no profiles: an explicit BINDERFORGE_SITE then raises, and with none
# set default_site() quietly returns None, so the image would run with NO site
# profile and say nothing. CI's first build of this image did exactly that. An
# editable install keeps settings.py in this checkout, which is also how the
# repository documents installing it. (Shipping config/ as package data is the
# general fix, for any non-editable install; see the plan's Phase 10.)
#
# parquet is an extra rather than a hard dependency because of a glibc problem
# on RHEL 8 login nodes (see pyproject.toml). Inside this image that problem
# cannot arise -- the base is Debian and the wheel links against its libstdc++
# -- so the image installs it and the ledgers get their fast path.
#
# The last line fails the BUILD if the profiles cannot be found, rather than
# leaving it to a run.
#
# The dependencies come from uv.lock, hash-checked: `uv export` writes the
# locked resolution as a requirements file with hashes, and pip installs
# exactly that and nothing it would resolve on its own (--no-deps,
# --require-hashes). Before this, the image installed whatever versions PyPI
# offered on the day it was built. binderforge itself is then installed
# editable on top, with no dependencies of its own to resolve.
ARG UV_VERSION=0.14.0
RUN python -m pip install --upgrade pip \
 && python -m pip install "uv==${UV_VERSION}" \
 && uv export --frozen --extra parquet --no-emit-project --format requirements-txt \
      > /tmp/locked-requirements.txt \
 && python -m pip install --no-deps --require-hashes -r /tmp/locked-requirements.txt \
 && python -m pip install --no-deps -e . \
 && python -m pip uninstall -y uv \
 && rm /tmp/locked-requirements.txt \
 && python -c "import binderforge, pandas, pyarrow, Bio, typer, pydantic; print(binderforge.__name__, 'ok')" \
 && python -c "from binderforge.settings import load_site_profile as f; p, _ = f('generic-slurm'); assert p, 'no site profiles found'; print('profiles ok:', p)"

# The job layer and the stage scripts are not installed by pip: jobs/_common.sh
# derives BF_REPO from its own location, so the checkout must be present as a
# tree. Copying it here means `bash /opt/binderforge/jobs/04_triage.sh` works
# inside the image with no environment variable pointing at it. COPY preserves
# the mode bits git recorded, so the stage scripts keep their execute bit.
COPY jobs ./jobs
COPY verify_layout.sh ./

# A non-root uid matters for Kubernetes (Phase 5b), where the kubelet honours
# USER. Apptainer ignores it and runs as the invoking user, which is why the
# Slurm path does not depend on this.
# The commit this image was built from, for the manifest's provenance block:
# there is no .git in here. Late in the file on purpose -- it changes with
# every commit, and every layer after it is rebuilt when it does. Empty when
# built by hand without --build-arg; provenance then records "unknown".
ARG BINDERFORGE_GIT_COMMIT=""
ENV BINDERFORGE_GIT_COMMIT=${BINDERFORGE_GIT_COMMIT}

RUN useradd --uid 1001 --create-home --shell /usr/sbin/nologin binderforge
USER 1001

ENTRYPOINT ["binderforge"]
CMD ["--help"]
