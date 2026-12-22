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
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /opt/binderforge

# Dependency metadata first, so editing source does not invalidate the layer
# that resolved and downloaded the dependencies.
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src

# parquet is an extra rather than a hard dependency because of a glibc problem
# on RHEL 8 login nodes (see pyproject.toml). Inside this image that problem
# cannot arise -- the base is Debian and the wheel links against its libstdc++
# -- so the image installs it and the ledgers get their fast path.
RUN python -m pip install --upgrade pip \
 && python -m pip install '.[parquet]' \
 && python -c "import binderforge, pandas, pyarrow, Bio, typer, pydantic; print(binderforge.__name__, 'ok')"

# The job layer and the stage scripts are not installed by pip: jobs/_common.sh
# derives BF_REPO from its own location, so the checkout must be present as a
# tree. Copying it here means `bash /opt/binderforge/jobs/04_triage.sh` works
# inside the image with no environment variable pointing at it. COPY preserves
# the mode bits git recorded, so the stage scripts keep their execute bit.
COPY jobs ./jobs
COPY config ./config
COPY verify_layout.sh ./

# A non-root uid matters for Kubernetes (Phase 5b), where the kubelet honours
# USER. Apptainer ignores it and runs as the invoking user, which is why the
# Slurm path does not depend on this.
RUN useradd --uid 1001 --create-home --shell /usr/sbin/nologin binderforge
USER 1001

ENTRYPOINT ["binderforge"]
CMD ["--help"]
