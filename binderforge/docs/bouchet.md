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
