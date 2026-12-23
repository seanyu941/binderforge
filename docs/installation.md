# Installation

binderforge needs two Python environments and two sets of model weights. They
are separate because they cannot coexist: AlphaFold 3 runs on JAX from a site
module, while the design stage needs PyTorch built against a specific CUDA
release.

| | contents | used by |
|---|---|---|
| **core** | pandas, typer, biopython, pyarrow | the CLI and every stage except design |
| **design** | torch, esm, cuequivariance | `design/esmfold2.py` only |
| *(AlphaFold 3)* | a site module, not a conda environment | loaded inside job scripts |

Module-scope `import torch` is permitted only in `src/binderforge/design/esmfold2.py`; imports inside functions are unrestricted.
`tests/test_repo_invariants.py` enforces that.

## 1. Core environment

```bash
conda create -y -n binderforge python=3.12
conda activate binderforge
conda install -y -c conda-forge pyarrow
git clone https://github.com/seanyu941/binderforge
cd binderforge
python tests/test_repo_invariants.py && pip install -e .
```

Install pyarrow from conda-forge rather than pip. The PyPI wheel links against
the system `libstdc++`, which on RHEL 8 predates `GLIBCXX_3.4.31` and fails to
import. It is deliberately not a hard dependency for that reason; on platforms
where the wheel is fine, `pip install -e '.[parquet]'` pulls it.

## 2. Design environment

```bash
salloc --partition gpu_devel --gpus 1 --cpus-per-gpu 8 --time 2:00:00
bash env/design_bouchet.sh
```

Run this inside an interactive job. The build compiles native extensions,
which most sites forbid on login nodes, and it takes roughly 35 minutes.

The script pins no PyTorch version. `esm` is the constraint owner — it pins
torch, xformers and triton — so the script installs `esm` first and resolves
everything built against torch afterwards. flash-attn and transformer-engine
are best-effort: if the published wheels do not match the CUDA major version
torch was built with, the script reports that and skips them rather than
installing a mismatch that fails inside a GPU job.

The same environment is available as a container image,
`containers/design.Dockerfile`, which is pinned and reproducible where the
script above is not; see [containers/README.md](../containers/README.md).
`env/design_apptainer.def` also builds one, but it fetches unpinned inputs and
is superseded.

## 3. AlphaFold 3 model parameters

Not distributed with binderforge, and not redistributable. Google DeepMind
publishes a download link in the AlphaFold 3 README, under the [weights terms of
use](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md):
<https://github.com/google-deepmind/alphafold3#obtaining-model-parameters>.
Downloading them accepts those terms -- read them first: use is non-commercial,
and the parameters must not be published or shared. There are two variants,
standard and SynthID-watermarked; binderforge records which file a run used by
its digest, and `config/weights.sha256` lets a site list the ones it has checked.

```bash
mkdir -p "$BINDERFORGE_PATHS_ROOT/models/af3"
mv af3.bin "$BINDERFORGE_PATHS_ROOT/models/af3/"     # zstd -d first if compressed
binderforge doctor --fix                             # tightens file permissions
```

The terms forbid sharing the parameters, and a group- or world-readable file
on a shared filesystem shares them. `doctor --fix` sets mode 400 on the file and 700 on
its directory.

The genetic databases are roughly 630 GB and are usually staged centrally.
binderforge asks the module system for `$DB_DIR` rather than requiring a copy;
set `BINDERFORGE_PATHS_AF3_DB_DIR` only if that detection fails.

## 4. Storage

One variable determines where everything is written — runs, the MSA cache, the
Hugging Face cache and the AF3 weights all derive from it:

```bash
export BINDERFORGE_PATHS_ROOT=/path/to/project/space/binderforge
```

On a shared cluster this should point at project space, not at a home
directory. See [hpc.md](hpc.md).

## 5. Verify

```bash
binderforge doctor
```

`doctor` is graded: a design-only run is not blocked for lacking AlphaFold 3
parameters it will never load. It reports what is missing, and prints the
commands to fix it.

Then run the pilot, which exercises all seven stages in one queue cycle:

```bash
binderforge run 1mkc --pilot
```
