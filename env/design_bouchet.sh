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

# Keep pip's wheel cache OUT of home. This build pulls several GB of CUDA
# wheels (torch ~890MB, cublas ~423MB, cudnn ~366MB, cufft ~214MB, and more),
# and pip caches every one. On a cluster where home has a modest quota -- and
# counts files as well as bytes -- two builds are enough to hit
# "Disk quota exceeded" on the next git clone.
#
# Pointing it at node-local scratch also fixes flash-attn's cross-device
# rename: its setup.py os.rename()s a downloaded wheel into this cache, which
# fails with EXDEV when the build dir and the cache are different filesystems.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-${TMPDIR:-/tmp}/pip-cache-$USER}"
mkdir -p "$PIP_CACHE_DIR"
echo "==> pip cache: $PIP_CACHE_DIR (kept out of \$HOME)"

# On Bouchet the miniconda module symlinks ~/.conda/envs and ~/.conda/pkgs into
# project and scratch, because conda environments are large and contain
# hundreds of thousands of files. If those are real directories instead, this
# build will fill your home quota.
if [[ -d "$HOME/.conda/envs" && ! -L "$HOME/.conda/envs" ]]; then
    cat >&2 <<'WARN'
WARNING: ~/.conda/envs is a real directory, not a symlink.

On Bouchet the miniconda module points it at your project space precisely
because environments are huge. A real directory there means this build lands
in your home quota (~25 GB, and a very large number of files).

  ls -l ~/.conda            # confirm
  getquota                  # see how much room is left

To fix, move it aside and let the module recreate the symlink:
  mv ~/.conda/envs ~/project/conda_envs_moved
  module purge && module load miniconda && ls -l ~/.conda

Continuing in 10 seconds; Ctrl-C to stop.
WARN
    sleep 10
fi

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

# Make conda's libstdc++ win over the system one.
#
# Without this, pyarrow fails to import -- but ONLY when torch is imported
# first, which makes the cause non-obvious:
#   ImportError: /lib64/libstdc++.so.6: version `GLIBCXX_3.4.31' not found
#     (required by .../site-packages/pyarrow/lib.cpython-312-...so)
#
# The env has conda-forge's libstdcxx 16.x, which is new enough. But importing
# torch pulls the SYSTEM /lib64/libstdc++.so.6 into the process first, and once
# a library with that soname is loaded the dynamic linker reuses it for every
# later dlopen. RHEL 8's copy predates GLIBCXX_3.4.31, so pyarrow's extension
# then fails against it. `import pyarrow` on its own works fine, which is why
# the standalone check passed and the combined one did not.
#
# Scoped to this environment on purpose: forcing conda's libstdc++ onto
# everything else on the cluster would break unrelated software.
cat > "$CONDA_PREFIX/etc/conda/activate.d/01-libstdcxx-first.sh" <<'HOOK'
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
HOOK
# Apply it to the shell we are in now, too.
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ "$(python -c 'import sys; print(sys.prefix)')" == /apps/* ]]; then
    echo "ERROR: still in the shared module env after activate. Aborting before pip." >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Dependency ordering matters, and this is the ordering that took a broken
# environment to fix.
#
# `esm` is the constraint owner: it pins torch, xformers and triton, and pulls
# cuequivariance. Installing a pinned torch FIRST and esm LAST means esm simply
# upgrades torch out from under everything built against it -- leaving, for
# example, flash-attn compiled for torch 2.8/cu12 sitting on torch 2.11/cu13,
# which fails at import rather than at install time.
#
# So: conda tools -> esm (decides torch) -> anything built against torch.
#
# Nothing below pins a torch version, because esm does. What IS pinned is esm
# itself: `@main` made every rebuild a different environment, which is how a
# cluster ended up with torch 2.11/cu13 while the repository described 2.8/cu12
# -- both were "correct", three months apart. The commit is the one the design
# engine was vendored from (vendor/patches/manifest.json), so the library and
# the vendored copy of its design script are the same vintage.
#
# To move it: change ESM_COMMIT here AND the upstream commit in the vendor
# manifest together, re-derive the patch series, and say why in the commit.
# ---------------------------------------------------------------------------
ESM_COMMIT="${ESM_COMMIT:-0e49787c701f63416d39b0007a2ee4269e740620}"

echo "==> conda tooling (no CUDA toolkit: the pip wheels bring their own runtime)"
conda_u install -y -c conda-forge -c bioconda \
    "anarci>=2020.04.03" "hmmer=3.4" cmake ninja

# NOTE: pyarrow comes from conda-forge ONLY -- never pip-install it on top.
# The PyPI wheel has no RPATH into the env and falls back to the system
# /lib64/libstdc++.so.6, which on RHEL 8 is below GLIBCXX_3.4.31:
#   ImportError: version `GLIBCXX_3.4.31' not found (required by pyarrow/lib...so)
conda_u install -y -c conda-forge pyarrow

echo "==> esm @ ${ESM_COMMIT:0:12} (this decides the torch version for everything below)"
pip install abnumber biopython "esm@git+https://github.com/Biohub/esm.git@${ESM_COMMIT}"

# Read back what esm actually chose.
read -r TORCH_VER TORCH_MM TORCH_CUDA TORCH_ABI PY_TAG < <(python - <<'PYTAG'
import sys, torch
v = torch.__version__
base = v.split("+")[0]
cuda = (v.split("+")[1] if "+" in v else "") or "none"
print(v, ".".join(base.split(".")[:2]), cuda,
      "TRUE" if torch._C._GLIBCXX_USE_CXX11_ABI else "FALSE",
      f"cp{sys.version_info.major}{sys.version_info.minor}")
PYTAG
)
echo "    torch=${TORCH_VER}  (cuda ${TORCH_CUDA}, abi ${TORCH_ABI}, ${PY_TAG})"

SITE=$(python -c "import site; print(site.getsitepackages()[0])")
export CPATH="$SITE/nvidia/cudnn/include:$SITE/nvidia/nccl/include:$SITE/nvidia/nvtx/include"
export LIBRARY_PATH="$SITE/nvidia/cudnn/lib:$SITE/nvidia/nccl/lib:$SITE/nvidia/nvtx/lib"
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-8}"
export NVTE_FRAMEWORK=pytorch

# --- flash-attn, matched to whatever torch esm installed --------------------
#
# Installed from the prebuilt wheel rather than letting setup.py fetch it:
# setup.py downloads the wheel and os.rename()s it into pip's cache, and on
# Bouchet the build dir (node-local TMPDIR) and ~/.cache/pip (NFS home) are
# different filesystems, where rename(2) cannot cross devices:
#   error: [Errno 18] Invalid cross-device link
#
# Best effort, deliberately NOT fatal. esm now ships cuequivariance kernels, so
# this path may not need flash-attn at all -- and a MISMATCHED flash-attn is
# worse than none, because it installs cleanly and then crashes inside a GPU job.
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.8.3}"
FA_URL="https://github.com/Dao-AILab/flash-attention/releases/download/v${FLASH_ATTN_VERSION}/flash_attn-${FLASH_ATTN_VERSION}+cu12torch${TORCH_MM}cxx11abi${TORCH_ABI}-${PY_TAG}-${PY_TAG}-linux_x86_64.whl"

echo "==> flash-attn for torch ${TORCH_MM}"
if [[ "$TORCH_CUDA" == cu13* ]]; then
    echo "    SKIPPED: torch is built against CUDA 13 (${TORCH_CUDA}); the published"
    echo "    flash-attn wheels are cu12. Installing one gives an ABI mismatch that"
    echo "    only surfaces inside a GPU job. cuequivariance covers this path."
elif curl -sfIL "$FA_URL" >/dev/null 2>&1; then
    pip install "$FA_URL" || echo "    WARNING: flash-attn install failed; continuing"
else
    echo "    SKIPPED: no prebuilt wheel at"
    echo "      $FA_URL"
    echo "    See https://github.com/Dao-AILab/flash-attention/releases for a build"
    echo "    matching torch ${TORCH_MM} / ${PY_TAG} / abi ${TORCH_ABI}."
fi

# --- transformer-engine, same reasoning -------------------------------------
echo "==> transformer-engine"
if [[ "$TORCH_CUDA" == cu13* ]]; then
    echo "    SKIPPED: transformer-engine[core-cu12] does not match ${TORCH_CUDA}."
    echo "    Set TE_SPEC to a cu13 build if you need it."
else
    pip install --no-build-isolation \
        "${TE_SPEC:-transformer-engine[core-cu12,pytorch]==2.13.0}" \
        || echo "    WARNING: transformer-engine install failed; continuing"
fi

echo "==> installing binderforge (core) into the design env"
cd "$(dirname "$0")/.."
pip install -e .

echo "==> preparing storage under $PROJECT"
mkdir -p "$PROJECT/runs" "$PROJECT/cache" "$PROJECT/models/hf" "$PROJECT/models/af3"

echo "==> verifying"
python - <<'CHECK'
import importlib.util
import sys
from pathlib import Path

prefix = Path(sys.prefix)
problems = []
notes = []


def editable_targets() -> set:
    """Directories an editable install legitimately points at.

    An editable install resolves to the source tree by design, so flagging it
    as "outside the environment" is a false positive -- the check below has to
    know the difference between borrowed and editable.
    """
    out = set()
    for entry in sys.path:
        p = Path(entry)
        if p.is_dir() and p != prefix:
            out.add(p.resolve())
    for pth in prefix.glob("lib/python*/site-packages/__editable__*"):
        try:
            for line in pth.read_text().splitlines():
                if line.startswith("/"):
                    out.add(Path(line.strip()).resolve())
        except OSError:
            pass
    return out


EDITABLE = editable_targets()

for name in ("torch", "pandas", "pyarrow", "Bio", "binderforge"):
    spec = None
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        pass
    if spec is None:
        problems.append(f"{name}: NOT INSTALLED")
        continue
    try:
        mod = __import__(name)
    except Exception as e:
        # Report the ACTUAL error. "NOT INSTALLED" for a package that is
        # installed but fails to import sends you looking in the wrong place;
        # a torch/pyarrow ABI clash reads nothing like a missing package.
        problems.append(f"{name}: INSTALLED BUT FAILS TO IMPORT -- "
                        f"{type(e).__name__}: {e}")
        continue
    loc = Path(getattr(mod, "__file__", "") or "")
    if not loc:
        continue
    if prefix in loc.parents:
        continue
    if any(t in loc.parents or t == loc.parent.parent for t in EDITABLE):
        notes.append(f"{name}: editable install from {loc.parent}")
        continue
    problems.append(f"{name}: {loc.parent}  (outside {prefix})")

try:
    import torch
    print(f"torch {torch.__version__}  cuda={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print("gpu", torch.cuda.get_device_name(0))
except Exception as e:
    problems.append(f"torch unusable: {type(e).__name__}: {e}")

# ABI agreement: a package built against a different torch installs cleanly and
# then dies inside a GPU job, which is the most expensive place to find out.
#
# "imports OK" is not enough. xformers imports successfully with its CUDA
# extensions disabled and only warns on stderr:
#   WARNING[XFORMERS]: xFormers can't load C++/CUDA extensions. xFormers was
#   built for: PyTorch 2.10.0+cu128 ... (you have 2.11.0+cu130)
# That is a silent slow path, not a working install, so capture the warning.
import contextlib
import io

for name in ("flash_attn", "transformer_engine", "xformers"):
    if importlib.util.find_spec(name) is None:
        print(f"{name}: not installed")
        continue
    buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(buf):
            __import__(name)
            if name == "xformers":
                __import__("xformers.ops")
    except Exception as e:
        problems.append(
            f"{name}: installed but fails to import against this torch -- "
            f"{type(e).__name__}: {str(e)[:160]}")
        continue
    warned = buf.getvalue()
    if "can't load" in warned or "was built for" in warned:
        first = next((l for l in warned.splitlines() if l.strip()), "")
        if name == "xformers":
            # Not a slow path: ESMC calls memory_efficient_attention
            # unconditionally, and a kernel-less xformers raises
            # NotImplementedError there. binderforge substitutes torch SDPA at
            # model-load time, so this is a notice rather than a blocker.
            notes.append(
                "xformers has no usable CUDA kernels on this torch "
                f"({first[:90]}). No published wheel fits (0.0.35 is the "
                "newest and targets torch 2.10+cu128, while esm needs >=2.11), "
                "so binderforge routes attention through torch SDPA instead. "
                "See src/binderforge/design/attention.py.")
        else:
            problems.append(
                f"{name}: imports but its compiled kernels are DISABLED -- built "
                f"against a different torch. {first[:140]}")
    else:
        print(f"{name}: imports OK")

for n in notes:
    print("  note:", n)

if problems:
    print("\nPROBLEMS:")
    for p in problems:
        print("   ", p)
    print("\nIf something is 'outside' the environment, rerun with a clean module")
    print("environment: module purge && unset PYTHONPATH")
    sys.exit(1)
print("\nenvironment OK:", prefix)
CHECK

# Record exactly what was resolved, so a future breakage can be diffed against
# a build that worked.
pip freeze > "$PROJECT/design-env-freeze.txt" 2>/dev/null || true
echo "resolved versions written to $PROJECT/design-env-freeze.txt"

cat <<MSG

Done. Next:
  binderforge doctor
  binderforge run 1mkc --pilot --dry-run

The design engine ships with binderforge as
src/binderforge/design/esmfold2.py -- nothing needs copying in. It is the
only file permitted a module-scope torch import. If you replace it with your
own optimisation loop, see docs/porting.md for the interface and the patches
it must keep (especially the autocast wrapper).

Note: HF_HOME points at $PROJECT/models/hf so weights download once and are
shared by every array task. Keep results in project space, not scratch --
scratch is purged on a timer.
MSG
