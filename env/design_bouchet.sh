#!/bin/bash
# Build the binderforge DESIGN environment on Yale Bouchet.
#
# This is the torch/flash-attn environment used ONLY by stage 3. The core
# binderforge package (login node) and AF3 (a cluster module) live elsewhere
# and must not share this env: AF3's JAX and this CUDA 12.8 stack conflict.
#
# RUN THIS IN AN INTERACTIVE JOB, NOT ON THE LOGIN NODE. YCRC policy forbids
# compilation on login nodes, and flash-attn/transformer-engine compile from
# source. Get a node first:
#
#     salloc --partition gpu_devel --gpus h200:1 --cpus-per-gpu 8 --time 2:00:00
#
# Then: bash env/design_bouchet.sh
set -euo pipefail

ENV_NAME="${1:-binderforge-design}"
PROJECT="${PROJECT:-$HOME/project/binderforge}"

echo "==> building conda env '$ENV_NAME'"

# Start from a clean module environment. Loading an EasyBuild Python module
# sets PYTHONPATH, and `conda activate` does not clear it -- so a site-wide
# read-only site-packages stays on sys.path inside the env. pip then resolves
# dependencies from /apps and dies trying to uninstall one of them:
#   Requirement already satisfied: pandas ... /apps/software/2024a/...
#   ERROR: [Errno 13] Permission denied: '/apps/.../rich-13.7.1.dist-info/'
module purge 2>/dev/null || true
unset PYTHONPATH
module load miniconda

# `conda activate` inside a non-interactive `bash script.sh` often fails with
# "shell not properly configured". This makes it work either way.
eval "$(conda shell.bash hook)"

# Guard against the most common failure: running pip while still in the
# module's base env, whose site-packages lives under /apps and is read-only.
# The symptom is a full dependency resolve followed by:
#   ERROR: Could not install packages due to an OSError:
#   [Errno 13] Permission denied: '/apps/.../site-packages/certifi-stubs'
if [[ "${CONDA_DEFAULT_ENV:-base}" == "base" || "${CONDA_PREFIX:-}" == /apps/* ]]; then
    echo "    (currently in '${CONDA_DEFAULT_ENV:-base}' -- this script will create and switch to '$ENV_NAME')"
fi

# Never let ~/.local shadow the env we are about to build.
export PYTHONNOUSERSITE=1

# conda-forge's cuda-nvcc ships etc/conda/activate.d/~cuda-nvcc_activate.sh,
# which appends to NVCC_PREPEND_FLAGS/NVCC_APPEND_FLAGS without defaulting them.
# Under `set -u` that is fatal, and it fires at the END of the cuda `conda
# install` (installing into the active env triggers a reactivation):
#   ~cuda-nvcc_activate.sh: line 43: NVCC_PREPEND_FLAGS: unbound variable
# Seeding them gives the hook something to append to.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"

# Belt and braces: activate.d hooks in general are not written with `set -u` in
# mind, so run anything that triggers activation with nounset off. `local -`
# scopes the option change to the function.
conda_u() {
    local -
    set +u
    conda "$@"
}

# Bouchet's CUDA module is 12.1.1; the design stack wants 12.8, so we pull the
# toolchain into the env rather than module-loading it.
# Re-runnable: skip creation if the env is already there. If a previous run died
# midway, `conda env remove -n binderforge-design` may refuse with "Not a conda
# environment" -- in that case delete the directory outright:
#   rm -rf "$HOME/.conda/envs/$ENV_NAME"
ENV_PREFIX="$(conda env list | awk -v n="$ENV_NAME" '$1==n {print $NF}')"
if [[ -n "$ENV_PREFIX" ]]; then
    echo "    '$ENV_NAME' already exists at $ENV_PREFIX -- reusing it"
else
    conda_u create -y -n "$ENV_NAME" python=3.12
fi

conda_u activate "$ENV_NAME"

# Make the fix stick for interactive shells and SLURM job scripts too, not just
# this build. activate.d files are sourced in sort order and the cuda-nvcc one
# starts with '~' (0x7E), so it sorts last and this runs first.
mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
cat > "$CONDA_PREFIX/etc/conda/activate.d/00-nvcc-defaults.sh" <<'HOOK'
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
HOOK

if [[ "$(python -c 'import sys; print(sys.prefix)')" == /apps/* ]]; then
    echo "ERROR: still in the shared module env after activate. Aborting before pip." >&2
    exit 1
fi

conda_u install -y -c conda-forge -c bioconda \
    "anarci>=2020.04.03" "hmmer=3.4" \
    "cuda-version=12.8" "cuda-libraries-dev=12.8" "cuda-nvcc=12.8" \
    cmake ninja

pip install torch==2.8.0 triton==3.4.0 \
    --index-url https://download.pytorch.org/whl/cu128

SITE=$(python -c "import site; print(site.getsitepackages()[0])")
export CPATH="$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include:$SITE/nvidia/nvtx/include"
export LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/nccl/lib:$SITE/nvidia/nvtx/lib"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-8}"
export NVTE_FRAMEWORK=pytorch

# flash-attn's setup.py checks for a matching prebuilt wheel upstream and, if it
# finds one, downloads it into the build dir and os.rename()s it into pip's wheel
# cache. On Bouchet the build dir (TMPDIR, node-local disk) and ~/.cache/pip (NFS
# home) are different filesystems, and rename(2) cannot cross devices:
#   error: [Errno 18] Invalid cross-device link:
#     'flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl'
#     -> '/home/sjy8/.cache/pip/wheels/.../flash_attn-2.8.3-cp312-cp312-linux_x86_64.whl'
# Install that same wheel directly and skip setup.py. (The other fix is to point
# TMPDIR at home so both live on one filesystem, but that drags every source
# build onto NFS.) The tag is derived the way setup.py derives it, so bumping
# torch or python does not silently leave a stale URL behind.
FLASH_ATTN_VERSION=2.8.3
read -r TORCH_MM TORCH_ABI PY_TAG < <(python - <<'PY'
import sys, torch
print('.'.join(torch.__version__.split('+')[0].split('.')[:2]),
      'TRUE' if torch._C._GLIBCXX_USE_CXX11_ABI else 'FALSE',
      f"cp{sys.version_info.major}{sys.version_info.minor}")
PY
)
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+cu12torch${TORCH_MM}cxx11abi${TORCH_ABI}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl"

pip install --no-build-isolation \
    "transformer-engine[core-cu12,pytorch]==2.13.0" \
    xformers==0.0.32.post1

# NOTE: pyarrow comes from conda-forge ONLY -- never pip-install it on top.
# The PyPI wheel has no RPATH into the env and falls back to the system
# /lib64/libstdc++.so.6, which on RHEL 8 is below GLIBCXX_3.4.31:
#   ImportError: version `GLIBCXX_3.4.31' not found (required by pyarrow/lib...so)
conda_u install -y -c conda-forge pyarrow

pip install abnumber biopython "esm@git+https://github.com/Biohub/esm.git@main"

echo "==> installing binderforge (core) into the design env"
cd "$(dirname "$0")/.."
pip install -e .

echo "==> preparing storage under $PROJECT"
mkdir -p "$PROJECT/runs" "$PROJECT/cache" "$PROJECT/models/hf" "$PROJECT/models/af3"

echo "==> verifying"
python -c "
import torch
print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu', torch.cuda.get_device_name(0))
"
python -c "import binderforge; print('binderforge', binderforge.__version__)"
python -c "import pyarrow; print('pyarrow', pyarrow.__version__, pyarrow.__file__)"

# Confirm nothing was borrowed from a read-only module tree. Packages that
# resolve outside $CONDA_PREFIX look installed but vanish on `module purge`.
python - <<'CHECK'
import sys
from pathlib import Path
prefix = Path(sys.prefix)
bad = []
for name in ("torch", "pandas", "pyarrow", "Bio", "binderforge"):
    try:
        mod = __import__(name)
    except ImportError:
        bad.append(f"{name}: NOT INSTALLED")
        continue
    loc = Path(getattr(mod, "__file__", "") or "")
    if loc and prefix not in loc.parents:
        bad.append(f"{name}: {loc.parent}  (outside {prefix})")
if bad:
    print("\nWARNING -- these do not live in the environment:")
    for b in bad:
        print("   ", b)
    print("Rerun with a clean module environment: module purge && unset PYTHONPATH")
    sys.exit(1)
print("all imports resolve inside", prefix)
CHECK

cat <<MSG

Done. Next:
  binderforge doctor
  binderforge run 1mkc --pilot --dry-run

Before your first real run, drop your ESMFold2 code in as
src/binderforge/design/engine.py -- see docs/porting.md. It is the only
module allowed to import torch, and the four fixes listed in that document
(especially the autocast wrapper) are required.

Note: HF_HOME points at $PROJECT/models/hf so weights download once and are
shared by every array task. Keep results in project space, not scratch --
scratch is purged on a timer.
MSG
