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
# One variable moves runs, caches and model weights together.
# Prefer the absolute path over $HOME/project: it does not depend on a symlink.
export BINDERFORGE_PATHS_ROOT=/nfs/roberts/project/<grp>/<netid>/binderforge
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
constraint owner -- it requires torch and triton -- so the script installs esm
first and resolves everything built against torch afterwards, from the version
esm actually chose. (esm 3.4 also pinned xformers and pulled cuequivariance;
3.5.1 requires neither.)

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

## pyarrow, torch, and libstdc++

If a design job dies with:

```
ImportError: /lib64/libstdc++.so.6: version `GLIBCXX_3.4.31' not found
  (required by .../site-packages/pyarrow/lib.cpython-312-...so)
```

the confusing part is that `python -c "import pyarrow"` works fine. It only
fails *after* torch has been imported.

Importing torch pulls the **system** `/lib64/libstdc++.so.6` into the process,
and once a library with that soname is loaded the dynamic linker reuses it for
every later `dlopen`. RHEL 8's copy predates `GLIBCXX_3.4.31`, so pyarrow's
extension then fails against it — even though the environment has a new enough
conda-forge `libstdcxx` sitting right there.

`env/design_bouchet.sh` installs an activate.d hook that fixes it:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Scoped to the environment on purpose — forcing conda's libstdc++ onto
everything else on the cluster would break unrelated software. The design
worker checks this before loading any model, so you find out in seconds rather
than after 150 optimisation steps.

## xformers and the torch it was built for

`esm` requires `xformers>=0.0.35`, but the published 0.0.35 wheel is built for
PyTorch 2.10+cu128 while `esm` also requires torch >=2.11 (which resolves to
cu130). xformers then imports "successfully" with its CUDA kernels disabled:

```
WARNING[XFORMERS]: xFormers can't load C++/CUDA extensions. xFormers was built for:
    PyTorch 2.10.0+cu128 with CUDA 1208 (you have 2.11.0+cu130)
```

**This is fatal, not slow.** ESMC calls `xops.memory_efficient_attention`
unconditionally — unlike its LayerNorm and RoPE paths, which do fall back to
pure PyTorch and merely print a notice. A kernel-less xformers therefore
raises in the middle of the design loop, after model loading has already
completed:

```
NotImplementedError: No operator found for `memory_efficient_attention_forward`
     query : shape=(24, 92, 40, 64) (torch.bfloat16)
`cutlassF-pt` is not supported because: xFormers wasn't build with CUDA support
```

There is no version of xformers that fixes this. 0.0.35 is the newest release
on PyPI and ships a single wheel built for PyTorch 2.10+cu128, while `esm`
requires torch >=2.11. The two constraints cannot both be satisfied.

So binderforge substitutes `torch.nn.functional.scaled_dot_product_attention`,
which is built into torch, needs no compiled extension, and dispatches to a
fused kernel on an H200 anyway. The substitution happens at model-load time and
only when xformers' CUDA operators are *proven* unusable by an actual probe, so
a correctly built xformers is never touched. You will see:

```
[engine] xformers has no usable CUDA operators on this torch; routing
         attention through torch SDPA instead.
[engine]   patched xformers.ops.memory_efficient_attention
```

The shim is tested numerically against a longhand reference implementation,
including the exact tensor shape from the traceback above — a silently wrong
attention would be far worse than a crash. See
`src/binderforge/design/attention.py` and
`tests/test_attention_fallback.py`.

## Do not load the AlphaFold module on the login node

It is a reasonable thing to have done — `module load AlphaFold/...` is how you
find `$DB_DIR` in the first place. But it puts ~32 `/apps` directories on
`PYTHONPATH`, which then shadow your conda environment, and `binderforge
doctor` will block:

```
[BLOCKER] PYTHONPATH points into 32 read-only software directories from
          module(s): AlphaFold/3.0.1-..., SciPy-bundle/..., Python-bundle-PyPI/...
```

Look it up once, record it, and never load it interactively again:

```bash
module load AlphaFold/3.0.1 && echo $DB_DIR      # once
module purge
export BINDERFORGE_PATHS_AF3_DB_DIR=/apps/data/alphafold-3   # into ~/.bashrc
```

The job scripts `module load` AlphaFold themselves, inside the job, which is
where it belongs. The login node only needs the recorded path.

## Check that ~/project really is a symlink

`BINDERFORGE_PATHS_ROOT` defaults to `$HOME/project/binderforge`, which relies
on the cluster convention that `~/project` is a **symlink** into project space:

```
lrwxrwxrwx  project -> /nfs/roberts/project/<group>/<netid>
```

If it is a real directory instead, that path is *inside home* — and every run,
every downloaded checkpoint and the AF3 weights get charged against the
smallest quota on the machine. The symptom is confusing, because the OOD portal
shows home over 100% while `du` seems to attribute most of it to "project".

```bash
ls -ld ~/project
readlink -f ~/project
stat -c '%d %n' ~ ~/project     # identical device numbers = same quota pool
```

`binderforge doctor` compares device numbers (which resolve symlinks, so the
path's appearance does not matter) and treats a run root on the home fileset as
a blocker.

Either fix the symlink, or point binderforge straight at project space:

```bash
export BINDERFORGE_PATHS_ROOT=/nfs/roberts/project/<group>/<netid>/binderforge
```

### Migrating out of home when ~/project is a real directory

`env/migrate_home_to_project.sh` does this in gated steps. There is no
do-everything mode: the last step deletes ~100 GiB, and each command stops so
you can look.

**Where to put the script.** Home is full, which is the whole problem — so put
the checkout in project space and run it from there. The script is standalone
bash: no Python, no imports, nothing sourced from the rest of the repo. A
single copied file works if that is easier.

```bash
P=/nfs/roberts/project/<grp>/<netid>
mkdir -p "$P/code" && cd "$P/code"
git clone <repo> && cd binderforge
```

Cloning into the destination is fine: `verify` checks that every *source* file
arrived, and tolerates a destination that holds more.

```bash
bash env/migrate_home_to_project.sh status   --dest "$P"   # what, how big, which device
bash env/migrate_home_to_project.sh rescue   --dest "$P"   # AF3 weights + runs, checksummed
bash env/migrate_home_to_project.sh copy     --dest "$P"   # the rest, resumable
bash env/migrate_home_to_project.sh verify   --dest "$P"   # file-by-file, writes a receipt
bash env/migrate_home_to_project.sh finalize --dest "$P"   # delete, then symlink
```

What it refuses to do:

* copy to a destination on the same device as `$HOME` (that frees nothing)
* copy to anywhere inside `$HOME`
* `finalize` without a verification receipt
* `finalize` if the source changed since verification — a job writing a new
  run after you verified would otherwise be deleted silently
* substitute `cp` for `rsync` — a 100 GiB copy has to be resumable

`finalize` also asks you to type `DELETE`, and warns if you have jobs queued or
running.

**If the symlink is refused after the delete succeeds:**

```
ln: failed to create symbolic link '/home/you/project': Disk quota exceeded
```

This is quota lag, not data loss. The bytes are gone but GPFS/VAST has not
reconciled, so even a one-inode write is still refused. `finalize` retries with
backoff and then exits 75 (`EX_TEMPFAIL`). Your data is at the destination and
was verified file-by-file before anything was deleted. Finish it whenever:

```bash
bash env/migrate_home_to_project.sh link --dest "$P"     # safe to rerun
```

Or skip the symlink — nothing requires it:

```bash
export BINDERFORGE_PATHS_ROOT="$P/binderforge"
```

The manual equivalent, if you would rather drive it yourself. Order matters:
rescue what cannot be recreated, free enough bytes to get under quota, copy the
rest, then replace the directory with the symlink.

```bash
salloc --partition devel --cpus-per-task 4 --time 4:00:00   # not the login node
P=/nfs/roberts/project/<grp>/<netid>

# 1. irreplaceable first. rsync only writes to project, so this works while
#    still over quota.
rsync -aH --info=progress2 ~/project/binderforge/models/af3/ "$P/binderforge/models/af3/"
rsync -aH --info=progress2 ~/project/binderforge/runs/       "$P/binderforge/runs/"
md5sum ~/project/binderforge/models/af3/af3.bin "$P/binderforge/models/af3/af3.bin"

# 2. free bytes by deleting what is cheaper to rebuild than to copy
rm -rf ~/project/conda_envs_moved
touch ~/probe && rm ~/probe        # writable again?

# 3. the rest, then verify before deleting anything
rsync -aH --info=progress2 ~/project/ "$P/"
diff <(cd ~/project && find . | sort) <(cd "$P" && find . | sort)

# 4. delete BEFORE linking -- a symlink needs bytes you do not have yet
rm -rf ~/project
ln -s "$P" ~/project
stat -c '%d %n' ~ ~/project        # device numbers must now DIFFER
```

Use `rsync`, not `mv`: across filesets `mv` is a copy-then-delete, and an
interrupted one can leave you with neither copy whole. `rsync` is resumable and
verifiable.

**Do not migrate conda environments.** YCRC advise rebuilding them, and
`env/design_bouchet.sh` takes ~35 minutes and is guaranteed correct. The
HuggingFace cache and the MSA cache are likewise cheaper to regenerate than to
move — only `af3.bin` and `runs/` genuinely have to survive the trip.

## Keep the checkout and the data apart

```
~/project/code/binderforge/     the git checkout          (small, replaceable)
~/project/binderforge/          BINDERFORGE_PATHS_ROOT    (large, irreplaceable)
  runs/                           every run, ledger, log, result
  models/af3/af3.bin              the licensed AF3 weights
  models/hf/                      ESMC and critic checkpoints
  cache/msa/                      the content-addressed MSA cache
```

They are easy to conflate, because the default data root and the repository
have the same name. Do not clone one onto the other: `.gitignore` lists
`runs/`, `models/` and `cache/`, and **`git clean -fdx` deletes ignored
files** — a single clean would remove weights you had to request by name and
every run you have done.

`binderforge doctor` treats an overlap as a blocker.

If a checkout is already sitting on top of a data root, move the *code*, never
the data:

```bash
cd ~/project
mv binderforge/.git /tmp/bf-git-backup      # only if a checkout is really there
git clone <repo> ~/project/code/binderforge
export BINDERFORGE_PATHS_ROOT=~/project/binderforge
```

## Home quota: this workload will fill it

The first symptom is usually something unrelated:

```
fatal: could not create work tree dir 'binderforge': Disk quota exceeded
```

Home on YCRC clusters has a modest quota that counts **files as well as
bytes**, and this workload is unusually good at exhausting both.

```bash
getquota            # bytes AND file count, for home / project / scratch
ls -l ~/.conda      # envs and pkgs should be SYMLINKS, not directories
du -shx ~/.[!.]* ~/* 2>/dev/null | sort -h | tail -20
find ~ -xdev -type f | wc -l                 # against the 500,000 file limit
```

Two traps in reading this:

**`getquota` is a snapshot, not live.** It prints "oldest data as of
&lt;date&gt; 00:00". If you built an environment this morning, it is not in
there — you can be over quota while `getquota` shows plenty of room.

**`du -x` does not exclude a directory you named explicitly.** Each
command-line argument is its own starting point, so `du -shx ~/*` still reports
all of `~/project` even though project is a separate fileset with its own
quota. Sum the lines *excluding* `project` and `scratch` to get your real home
usage, or use `find ~ -xdev` — which does stop at the boundary — for the file
count.

**Watch the file count, not just the bytes.** A single conda environment is
~150,000 files against a 500,000 limit. You can hit the file quota at a third
of your byte quota.

### When the numbers say you are fine but writes still fail

If home totals well under both limits and `touch ~/probe` still reports
"Disk quota exceeded", the filesystem's accounting has not caught up with a
large deletion or move, or something is wrong server-side. Neither is
something you can fix from your account:

```bash
touch ~/probe && rm ~/probe     # does a one-inode write work at all?
getquota                        # may have refreshed since the last check
```

If a trivial write still fails, mail ycrc@yale.edu with the `getquota` output
and your `du`/`find` totals — YCRC ask to be contacted for exactly this.

Meanwhile you do not need home for anything here: put the checkout in
`~/project/code/`, point conda at your moved environments with
`conda config --prepend envs_dirs`, and keep `PIP_CACHE_DIR` in scratch.

Three things to keep out of home:

**pip's wheel cache.** One design-environment build downloads several GB of
CUDA wheels — torch ~890 MB, cuBLAS ~423 MB, cuDNN ~366 MB, cuFFT ~214 MB, and
a dozen more — and pip caches every one. They are never reused. Two builds is
enough to hit the quota.

```bash
pip cache purge
export PIP_CACHE_DIR="${TMPDIR:-/tmp}/pip-cache-$USER"    # into ~/.bashrc
```

`env/design_bouchet.sh` sets this itself, and it also fixes flash-attn's
cross-device rename as a side effect.

### When the symlink itself cannot be created

```
ln: failed to create symbolic link '/home/you/.conda/envs': Disk quota exceeded
```

A symlink costs one inode. If even that fails, home is still at its limit and
whatever you just moved was not the only thing filling it. Two options:

```bash
# find the rest
du -shx ~/.[!.]* ~/* 2>/dev/null | sort -h | tail -20
find ~ -xdev -type f | wc -l

# or skip the symlink entirely and point conda at the moved directory
# NOTE: verify the target is NOT on the home fileset first --
#   stat -c '%d %n' ~ <target>   must show different device numbers.
# Moving from ~/foo to ~/project/foo frees nothing if ~/project is a real
# directory inside home.
conda config --prepend envs_dirs /nfs/roberts/project/<grp>/<netid>/conda_envs
conda config --show envs_dirs
```

The `envs_dirs` route works regardless of whether the symlink exists, and
survives a home directory that is still tight.

**Conda environments.** On Bouchet the miniconda module symlinks
`~/.conda/envs` and `~/.conda/pkgs` into your project and scratch directories,
precisely because environments are tens of GB and hundreds of thousands of
files. If `ls -l ~/.conda` shows real directories, everything landed in home:

```bash
mv ~/.conda/envs ~/project/conda_envs_moved
module purge && module load miniconda && ls -l ~/.conda
conda clean -a -y
```

**Model weights.** `BINDERFORGE_PATHS_HF_HOME` defaults to project space, but
anything fetched before you set it is in `~/.cache/huggingface` — and ESMC is
a 6-billion-parameter model.

`binderforge doctor` warns about all three before they become a failed clone.

## Memory: host RAM is not VRAM

The design stage has two very different memory footprints, and confusing them
cost a run here.

**VRAM** is the design loop, and scales with batch size (H200, compilation off):

| batch_size | peak VRAM |
|---|---|
| 1 | ~22 GiB |
| 2 | ~23 GiB |
| 6 | ~36 GiB |

**Host RAM** is the critics, and does not depend on batch size at all.
Upstream's own config asks for 80 GB, with the note *"memory usage is quite
high... In an update coming soon, scaling critics will be loaded on demand to
avoid needing this large amount of RAM."* Until that lands, budget for every
critic being resident.

`BINDERFORGE_DESIGN_MEM` defaults to `96G` for this reason. If you need to fit
in less, the lever is fewer models, not less memory:

```bash
export BINDERFORGE_DESIGN_USE_SCALING_CRITICS=0
```

### How an out-of-memory kill looks

The log stops mid-line with no traceback, and the stage stays marked
`running` — SIGKILL cannot be trapped, so the job never gets to report itself.
`binderforge status` asks Slurm instead:

```
  design was killed before it could report:
    slurm state: OUT_OF_MEMORY
    memory: used 51203204K of 96G requested
    raise BINDERFORGE_DESIGN_MEM, or set
    BINDERFORGE_DESIGN_USE_SCALING_CRITICS=0 to load fewer models
```

By hand, the same information is:

```bash
sacct -j <jobid> --format=JobID,State,MaxRSS,ReqMem,Elapsed,ExitCode
```

### A stage that shows RUNNING while its tasks are dying

Every task of an array writes to the same status marker, so failure has to be
sticky or the newest task's "running" erases it. `binderforge status` now
reports failure in preference to progress. If you see a stage stuck at
`RUNNING` with a terminal Slurm state, that is the scheduler's view being
correct and the marker's being stale — trust the Slurm state.

### Reading ExitCode

`sacct`'s `ExitCode` is `<code>:<signal>`. binderforge follows `sysexits.h`, so
the code alone identifies the kind of failure without opening a log:

| code | meaning |
|---|---|
| 64 | bad arguments to the job script |
| 65 | a contract file was missing from the run directory |
| 69 | an environment could not be loaded (conda env, cluster module, interpreter) |
| 70 | the stage's own program failed — the traceback is in *this stage's* log |
| 78 | the run is configured inconsistently |
| 137 | killed (SIGKILL) — usually out of memory, or `scancel` |

A very small `MaxRSS` (a few MB) with state `FAILED` means the process died
*before loading any model* — an environment or argument problem, not a
resource one. Quoting the memory numbers there points at the wrong cause;
read the stage log instead.
| 143 | terminated (SIGTERM) — usually the time limit |

**70 means look in the log; 137 means look at `MaxRSS`.** Confusing the two
wastes a diagnosis: an earlier version collapsed everything non-obvious onto
78, and a Python traceback was indistinguishable from a missing conda
environment in the job table.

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
    /home/you/binderforge/jobs/03_design_array.sh: Permission denied
```

The executable bit was lost in transfer. Job scripts are invoked through
`bash` so this should not occur, but if you are on an older copy:

```bash
python tests/test_repo_invariants.py   # checks the layout
chmod +x jobs/[0-9][0-9]_*.sh env/*.sh    # or do it directly
```

`binderforge doctor` also reports it before you queue anything.

## First run

```bash
binderforge doctor --fix                 # tightens AF3 weight permissions
binderforge doctor
binderforge target 1mkc                  # check you got the domain you meant
binderforge run 1mkc --pilot --dry-run   # inspect the generated sbatch scripts
binderforge run 1mkc --pilot             # 8 designs, 4 folded, all 7 stages
binderforge status <run_id>
```

The pilot is the gate. It exercises every stage in one queue cycle before you
commit a full run's GPU hours.

## Measured AlphaFold 3 setup

Measured 2026-12-22 on a login node.

| | |
|---|---|
| module | `AlphaFold/3.0.1` **resolves** to `AlphaFold/3.0.1-20251125-foss-2024a-CUDA-12.8.0`, so the short name in the site profile is correct |
| databases | `DB_DIR=/apps/data/alphafold-3`, exported by the module |
| contents | eight FASTA/`.fa` files (~420 GB) plus `mmcif_files/` holding **195,859** entries |
| the module also sets | `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`, `XLA_PYTHON_CLIENT_PREALLOCATE=false`, `XLA_CLIENT_MEM_FRACTION=3.2` |
| CPUs per GPU | `gpu_h200` allows at most **6 CPUs per GPU**. A submit plugin enforces it, so no `scontrol show partition` field reports it -- `sbatch` rejecting the job is the only signal. It is not an arbitrary policy: an H200 node has `CPUTot=48` and `gpu:h200:8`, and 48/8 = 6, so the cap is your fair share of the node's CPUs. Recorded as `[cluster].max_cpus_per_gpu` and checked before the first submit. The `gpu` partition has no such cap at this size: the fold stage ran there with 8 CPUs and 1 GPU on 2026-12-23. |
| GPU partitions | `gpu_h200` (9 nodes, 8 H200 each), `gpu` (l40s/a5000/a40/rtx_5000_ada), `gpu_h100`, `gpu_b200`, `gpu_rtx6000`, `gpu_devel`, `scavenge_gpu` — every partition the profile names exists |
| storage | `~/project` is a symlink to project space on a **different fileset** (device 53 vs 57), so `doctor`'s device-number test is right here |
| conda | `module load miniconda` gives conda 26.9.4 on Python 3.14; `Miniforge3/24.11.3-0` gives Python 3.12 |

Counting `mmcif_files` takes about 4 seconds, which is why the MSA cache
fingerprint reads the top level rather than stat-ing every file.

## Measured run cost

From `results/resources.json` of `1mkc_20261225_233246_c51565b0` -- a
`--pilot --controls 2` run: 8 designs in 2 tasks, 4 selected, 2 controls,
6 folded. Every stage COMPLETED.

| stage | tasks | elapsed (max) | peak RSS | requested | used | CPU eff. |
|---|---|---|---|---|---|---|
| msa | 1 | 0 s *(cache hit)* | 27 MB | 80 GiB | 0.03% | -- |
| design | 2 | 6 m 27 s | **95.94 GiB** | 96 GiB | **99.94%** | 17% |
| triage | 1 | 6 s | 207 MiB | 16 GiB | 1.3% | 26% |
| prepare | 1 | 0 s | 29 MiB | 16 GiB | 0.2% | -- |
| fold | 6 | 1 m 24 s | 6.66 GiB | 80 GiB | 8.3% | 16% |
| score | 1 | *(incomplete)* | -- | 16 GiB | -- | -- |

Four things to read off it.

**`design.mem` was dangerously tight; it is now 192G.** Task 1 peaked 60 MiB
under a 96 GiB request -- it completed on luck. The two tasks of one job
differed by almost 2x (53.5 GiB and 95.94 GiB) and the *smaller* batch used
more, which matches the `DesignStage` docstring: host RAM is driven by the
resident critics, not by the design loop. Size this from the peak, not the
mean.

An H200 node carries **1996 GiB across 8 cards**, so the fair share is about
249 GiB per GPU and the old request was using 39% of it while running out.
192G is twice the observed peak and leaves 460 GiB spare with all eight GPUs
busy. `resources.json` now flags any stage above 90% of its request, so the
next near-miss reports itself.

**The MSA number is not a measurement.** `Submit`, `Start` and `End` are the
same second: the cache hit against an earlier 1mkc run. A cold target has not
been timed on this cluster, so `msa_time` stays at its conservative value.

**`fold` and the CPU stages are over-provisioned by roughly 10x on memory.**
That is not free -- a large memory request is as hard to schedule as a long
one, and `resources.json` now says so in words. Before tightening it, measure
a *larger* target: AF3's pair representation grows with the square of the
token count, and this complex (~180 aa target plus a 90 aa binder) is at the
small end. Left as it is deliberately: a fold job killed on a real target
costs more than the queue time.

**CPU efficiency is 16-17% on both GPU stages**, which is expected -- the GPU
is the bottleneck and the CPUs are feeding it -- but it means `cpus` is a
scheduling cost rather than a throughput gain, and `gpu_h200`'s 6-CPU cap
costs nothing.

### Run ids are UTC; sacct is local

The run above is `1mkc_20261225_233246_...` and its `sacct` rows say
`Submit 2026-12-25T18:32:51`. Both are right: `ids.new_run_id` stamps UTC,
and Slurm reports the cluster's local time (EST, UTC-5). Subtract five hours
-- four during daylight saving -- when matching a run id against `sacct`,
`squeue` or a log timestamp.

## Queue time: accounts and backfill

Measured 2026-12-25, from a pilot that sat `PENDING (Priority)` for two days.

**Pick the account deliberately.** `sshare -U -u $USER` lists every association
you hold, and on Bouchet they are not interchangeable:

| Account | NormShares | FairShare factor |
|---|---|---|
| `pi_ai32` | 0.100000 | 0.585 |
| `pi_mg269` | 0.006944 | 0.336 |
| `prio_mg269_exc_gpu` | 0.007092 | 0.026 |

A 14x difference in shares feeds straight into the multifactor priority, and
standard-tier partitions are free either way -- so the only cost of choosing
the stronger account is fairshare you were not going to spend. Set it once:

```bash
export BINDERFORGE_CLUSTER_ACCOUNT=pi_ai32
```

**Never request a partition's `MaxTime`.** `day` has `MaxTime=1-00:00:00`, and
`settings.py` asks for exactly `1-00:00:00` for the MSA stage by default. A job
requesting the cap can never be backfilled: backfill only fills a gap the job
is guaranteed to finish inside, and a full 24-hour window on an 11,552-CPU
partition does not open. The job waits on raw priority instead, which is how a
one-hour alignment ended up scheduled four days after submission.

`[fold] msa_time = "12:00:00"` in the profile fixes it. The same trap applies
to any stage pointed at `day` or `week`; `gpu` has `MaxTime=UNLIMITED` and is
unaffected.

```
scontrol show partition <name> | tr ' ' '\n' | grep MaxTime
```

**Reading a pending job.** `squeue`'s reason field is the first thing to look
at, and `scontrol show job <id>` gives `StartTime` and `SchedNodeList` once the
scheduler has planned it:

```bash
squeue -u "$USER" -o "%.10i %.22j %.9P %.8T %.11l %.6C %.8m %R | dep=%E"
squeue -u "$USER" --start
```

`Priority` means it is queued and will run. `Dependency` on the downstream
stages is correct and expected -- every stage is submitted at once with Slurm
dependencies, so only the head of the graph competes for a slot.

## Measured scheduler behaviour

Measured on 2026-12-22 with throwaway jobs (Slurm 25.11.9; about ten CPU
minutes on `day` and two GPU minutes on `gpu_devel`). These are the facts
binderforge's preemption and `srun` handling rest on; re-measure after a
Slurm upgrade.

| | result |
|---|---|
| `JobRequeue`, `PreemptMode`, `PreemptType`, `KillWait` | `0`, `CANCEL`, `preempt/partition_prio`, 30 s |
| an `srun` step inside a job: CPUs | inherits them (2 of 2), with or without `--cpus-per-task` |
| an `srun` step inside a job: GPU | sees the job's GPU (same UUID), no flags |
| time limit, batch script's foreground program | **not signalled**; the script's trap never ran |
| time limit, program run as `srun <program>` | SIGTERMed; the script's trap ran at +65 s |
| time limit, whole script under one `srun` | the step's bash was signalled, its program not; trap never ran |
| `scontrol requeue` with `--requeue --open-mode=append` | same job id, `SLURM_RESTART_COUNT` unset then 1, one appended log |

So jobs are not requeued here unless submitted with `--requeue`, a preempted
job is cancelled, and stages run their programs as `srun` steps
(`BINDERFORGE_CLUSTER_SRUN`, on by default) so a time limit reaches them.
