# Running on Yale Bouchet

Verified against YCRC documentation, August 2026. Re-check before assuming any
number here is still current.

## Hardware

| Partition | GPUs | Notes |
|---|---|---|
| `gpu_h200` | 80x H200, 8/node, 141 GB | Hopper (sm_90); the design default |
| `gpu` | RTX 5000 Ada and newer Blackwell cards, 4–8/node | AF3 default |
| `gpu_devel` | shared | short test jobs; interactive allowed |
| `day` / `week` | CPU | `day` is the default partition |
| `mpi` | CPU, whole nodes only | small jobs may be cancelled without warning |

H200 is the same architecture as the H100 the ESMFold2 stack targets, so
flash-attn and transformer-engine builds carry over. Its 141 GB makes the
memory pressure that motivated `reuse_esmc` largely moot — measured peak is
22 GiB.

AF3 needs compute capability ≥ 8.0. Set `BINDERFORGE_FOLD_FOLD_CONSTRAINT` if
your site mixes older cards into `gpu`.

## Policy that shapes the design

**Submission is rate-limited** (roughly 190/hour). Every fan-out stage is one
job array, so a full 7-stage run costs about 6 submissions regardless of how
many designs it covers. `binderforge` refuses to loop-submit.

**Do not run computation on login nodes.** `binderforge run` only resolves,
plans, and queues — that is fine. Building the design environment is not:
flash-attn compiles from source, so use `salloc` first.

**Avoid workflows that create thousands of files.** This is why design output
is one parquet and one tarball *per array task*, and candidates are chunked
100 per FASTA. A 500-design run writing per-design files would produce ~1000.

**Standard-tier partitions incur no charges.** `day`, `week`, `gpu`, `mpi`,
scavenge and private nodes are free. The cost of a run is queue time and
fairshare, not money. Priority Tier is opt-in and charged.

**Scratch is purged on a timer** (30 days as of the 2026 storage notice).
Nothing durable defaults there — a test asserts no default path contains
"scratch".

**The filesystem is Roberts** (`/nfs/roberts/`), an all-flash VAST system.
There is no `palmer_scratch` on Bouchet; that was Grace and McCleary.

**Your Slurm account is a `pi_<netid>` group.** The primary group is your own
NetID. Run `slurm_checkup.sh` to see what you may submit to, then:

```bash
export BINDERFORGE_CLUSTER_ACCOUNT=pi_netid
```

**Apptainer is not on login nodes.** Build images from a compute node.

**Conda environments do not transfer between clusters** by copying. Rebuild,
or use `conda-pack`.

## Suggested settings

```bash
export BINDERFORGE_PATHS_ROOT="$HOME/project/binderforge"
export BINDERFORGE_CLUSTER_ACCOUNT=pi_netid
export BINDERFORGE_CLUSTER_MAIL_USER=you@yale.edu
export BINDERFORGE_DESIGN_PARTITION=gpu_h200
export BINDERFORGE_DESIGN_GPUS=h200:1
export BINDERFORGE_DESIGN_MAX_CONCURRENT=8
export BINDERFORGE_FOLD_FOLD_MAX_CONCURRENT=10
export PYTHONNOUSERSITE=1
```

Put these in `~/.bashrc`. `binderforge settings` shows what is actually in
effect.

## The design environment follows upstream, and upstream moves

`env/design_bouchet.sh` deliberately pins **no torch version**. `esm` is the
constraint owner -- it pins torch, xformers and triton, and pulls
cuequivariance -- so the script installs esm first and resolves everything
built against torch afterwards, from the version esm actually chose.

The earlier ordering pinned torch, built flash-attn against it, then installed
esm last. esm upgraded torch out from under everything, leaving flash-attn for
torch 2.8/cu12 on torch 2.11/cu13: an ABI mismatch that installs cleanly and
crashes inside a GPU job.

flash-attn and transformer-engine are now **best effort**. If torch is built
against CUDA 13 and only cu12 wheels are published, the script says so and
skips them rather than installing a mismatch. A missing optional kernel is
recoverable; a mismatched one costs you a queue wait to discover.

The script ends by writing `pip freeze` to
`$PROJECT/design-env-freeze.txt`, so a future breakage can be diffed against a
build that worked.

## Always start from a clean module environment

This is the single most useful habit on Bouchet, and three separate failures
in this project traced back to skipping it:

```bash
module purge
module load miniconda
conda activate binderforge
unset PYTHONPATH
```

EasyBuild Python modules (`SciPy-bundle`, `Python-bundle-PyPI`) set
`PYTHONPATH`, and `conda activate` does not clear it. The module's read-only
site-packages then stay on `sys.path` *inside* your environment. Two things go
wrong:

**Installs fail.** pip resolves a dependency to `/apps/...`, decides it needs
to replace it, and cannot:

```
Requirement already satisfied: pandas ... /apps/software/2024a/software/SciPy-bundle/...
ERROR: Could not install packages due to an OSError: [Errno 13]
Permission denied: '/apps/.../rich-13.7.1.dist-info/'
```

Do **not** reach for `--user` here. `~/.local` is visible to every Python of
the same minor version, including every future conda env, and shadowing is far
harder to debug than a clean failure.

**Packages appear installed but are borrowed.** They vanish the moment you
`module purge`, or when a job runs somewhere the module is not loaded.

Check with:

```bash
python -c "import pandas, rich; print(pandas.__file__, rich.__file__, sep='\n')"
```

Both should be under `~/.conda/envs/<env>/`. `binderforge doctor` reports it
too, and `env/design_bouchet.sh` verifies every dependency lands inside
`$CONDA_PREFIX` before it declares success.

Job scripts *replace* `PYTHONPATH` rather than extending it, so a contaminated
login-node environment cannot follow a job to a compute node.

Worth adding to `~/.bashrc`:

```bash
export PYTHONNOUSERSITE=1
```

## If a job dies with "No module named 'binderforge'"

```
/apps/software/2024a/.../Python/3.12.3-GCCcore-13.3.0/bin/python:
    Error while finding module specification for 'binderforge.design.worker'
    (ModuleNotFoundError: No module named 'binderforge')
```

Read the interpreter path: that is an **EasyBuild module Python**, not your
conda environment. Slurm exports the submitting environment by default
(`--export=ALL`), so every module loaded on your login node follows the job to
the compute node and can win on `PATH`.

binderforge no longer resolves `python` from `PATH` — the submitting
interpreter is recorded as `BINDERFORGE_PYTHON` in each contract, the design
stage uses `$CONDA_PREFIX/bin/python` after activation, and
`bf_activate_design_env` runs `module purge` first. If you are on an older
copy, either update or:

```bash
module purge          # before submitting
```

The job now verifies `import binderforge` before doing any work and fails with
the interpreter path, the `PYTHONPATH`, and the two likely causes.

## If a job dies with "Permission denied"

```
/var/spool/slurmd/jobNNNNN/slurm_script: line 16:
    /home/you/binderforge/jobs/03_design_array.sbatch: Permission denied
```

The executable bit was lost in transfer. Job scripts are invoked through
`bash` so this should not occur, but if you are on an older copy:

```bash
./verify_layout.sh                 # restores it
chmod +x jobs/*.sbatch env/*.sh    # or do it directly
```

`binderforge doctor` also reports it before you queue anything.

## First run

```bash
binderforge doctor
binderforge target 1mkc                  # check you got the domain you meant
binderforge run 1mkc --pilot --dry-run   # inspect the generated sbatch scripts
binderforge run 1mkc --pilot             # 8 designs, 4 folded, all 7 stages
binderforge status <run_id>
```

The pilot is the gate. It exercises every stage in one queue cycle before you
commit a full run's GPU hours.
