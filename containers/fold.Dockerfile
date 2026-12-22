# binderforge FOLD image: AlphaFold 3. Needs a GPU.
#
# THE MODEL PARAMETERS ARE NOT IN THIS IMAGE AND MUST NEVER BE ADDED.
# DeepMind's terms are explicit: "You must not publish or share AlphaFold 3
# model parameters", and they are released only to a named requester. Baking
# them into an image -- even a private one -- is publishing them the moment the
# image is pushed anywhere. They are bind-mounted at run time, and
# scripts/containers.sh --check fails if any COPY, ADD or download in this file
# looks like it is fetching them.
#
#   AF3 SOURCE     Apache License 2.0  -- redistributable, so this image may be
#                                         published.
#   AF3 PARAMETERS separate terms      -- non-commercial, named requester,
#                                         must not be shared. Bind-mounted.
#   AF3 OUTPUT     separate terms      -- see the AF3 repository.
#
# This image is a THIN LAYER over AlphaFold 3's own Dockerfile rather than a
# reimplementation of it. DeepMind maintains that build -- HMMER 3.4 from
# source with three patches, a uv-locked dependency tree, the chemical
# component database, the XLA flags that work around a compilation blow-up --
# and a copy of it here would drift from the version it claims to be. So the
# base is AF3's image built from a pinned commit of its own repository, and this
# file adds only what binderforge needs: the bind-mount contract, the labels,
# and a default command that is `run_alphafold.py` on PATH.
#
# DeepMind publishes no image to any registry, so this base cannot be pinned by
# registry digest the way core and design are. It is pinned by SOURCE COMMIT,
# recorded in containers/images.lock.json, which is the stronger pin: the digest
# of an image someone else built still requires trusting their build, whereas
# the commit plus AF3's own uv.lock reproduces it.
#
# scripts/containers.sh build fold clones AF3 at the pinned commit, builds its
# image under this tag, then builds this file on top:
#     bash scripts/containers.sh build fold
ARG AF3_BASE=binderforge-alphafold3-base:pinned
FROM ${AF3_BASE}

LABEL org.opencontainers.image.title="binderforge-fold" \
      org.opencontainers.image.description="binderforge fold environment: AlphaFold 3, parameters NOT included" \
      org.opencontainers.image.source="https://github.com/seanyu941/binderforge" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.binderforge.model-parameters="not-included; bind-mount at /models/af3"

ENV BINDERFORGE_IMAGE=fold

# ---- binderforge, for Kubernetes ------------------------------------------
# Under Apptainer the stage script runs on the HOST and only AF3 runs in here.
# On Kubernetes the stage script runs in this image, with no host to fall back
# on, so the image needs what the script needs: the job layer, and
# binderforge's core environment for bf_core_python (stages 1 and 6 call it).
#
# In its OWN virtualenv. `python3` on PATH is AF3's, from a uv-locked tree,
# and installing pandas, pyarrow and pydantic into it could move a version AF3
# was locked against. uv is already in the base (AF3 installs it).
#
# Exposed at /usr/local/bin/python because that is the interpreter the run's
# contract records: the core image's, which is the image a Kubernetes run is
# submitted from (BINDERFORGE_PYTHON is the submitter's sys.executable). Ubuntu
# keeps its own Python in /usr/bin, so nothing is shadowed.
WORKDIR /opt/binderforge
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY src ./src
COPY config ./config
COPY jobs ./jobs
RUN uv venv /opt/binderforge-venv --python /usr/bin/python3.12 \
 && uv pip install --python /opt/binderforge-venv/bin/python -e '.[parquet]' \
 && ln -s /opt/binderforge-venv/bin/python /usr/local/bin/python \
 && /usr/local/bin/python -c "from binderforge.settings import load_site_profile as f; p, _ = f('generic-slurm'); assert p, 'no site profiles found'; print('profiles ok:', p)" \
 && python3 -c "import sys; assert sys.prefix.startswith('/alphafold3_venv'), sys.prefix; print('AF3 python3 untouched:', sys.prefix)"
WORKDIR /app/alphafold

# jobs/06_fold_array.sh calls bf_run_af3, which runs AF3_EXEC or, failing that,
# `run_alphafold.py` by name. AF3's own image sets no such entry on PATH -- its
# CMD is `uv run python3 run_alphafold.py` from /app/alphafold -- so without
# this the stage script would have to know how AF3's image is laid out. A
# two-line wrapper keeps that knowledge here, in the image that owns it.
RUN printf '%s\n' \
      '#!/bin/bash' \
      '# Installed by binderforge: see containers/fold.Dockerfile.' \
      'exec python3 /app/alphafold/run_alphafold.py "$@"' \
      > /usr/local/bin/run_alphafold.py \
 && chmod 0755 /usr/local/bin/run_alphafold.py

# Two empty directories, as mount points for the things that must stay outside
# the image: the licensed parameters (--model_dir) and the sequence databases
# (--db_dir, ~650 GB and centrally staged at most sites). Naming them here is
# the declaration that this image cannot work without them, and it is what the
# Kubernetes backend (Phase 5b) attaches volumes to.
#
# These fixed paths are for Kubernetes, where binderforge controls the layout.
# Under Apptainer they are NOT used: jobs/06_fold_array.sh passes --model_dir
# and --db_dir as HOST paths, so the provider binds each host path to itself
# inside the container. Setting BINDERFORGE_PATHS_* here would be fiction --
# binderforge does not run inside this image; only AF3 does.
RUN mkdir -p /models/af3 /databases
VOLUME ["/models/af3", "/databases"]

# The commit this image was built from, for the manifest's provenance block:
# there is no .git in here. Late in the file on purpose -- it changes with
# every commit, and every layer after it is rebuilt when it does. Empty when
# built by hand without --build-arg; provenance then records "unknown".
ARG BINDERFORGE_GIT_COMMIT=""
ENV BINDERFORGE_GIT_COMMIT=${BINDERFORGE_GIT_COMMIT}

CMD ["run_alphafold.py", "--help"]
