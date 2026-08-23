# binderforge

Type a target. Get ranked de novo binders.

```bash
binderforge run 1mkc --scaffold "90aa minibinder" --n 500 --screen-top 128
binderforge status <run_id>
binderforge results <run_id>
```

That one command fetches the target from RCSB, builds its MSA, generates 500
binders on GPUs, scores them with cheap critics, folds the best 128 as
target–binder complexes with AlphaFold 3, and writes a ranked table with
sequences attached. Everything is queued at once with Slurm dependencies —
submit it and log off.

---

## The rule everything follows

> **A job script is a pure function of its arguments. It never discovers what
> to work on.**

Every `.sbatch` here takes exactly one argument — a run directory — and reads
`run.env` / `design.env` / `screen.env` inside it. No `$PWD` dependence, no
scanning for "the latest" anything, no protein name typed into a script.

The corollary is where the value is: **deciding and obeying happen at
different times, so they live in different programs.** Deciding happens now,
on the login node, when we know what was asked for. Obeying happens hours
later on a compute node, when "the most recent submission" is meaningless
because forty other people have submitted since.

Python decides. Bash obeys.

---

## The pipeline

```
1 msa       CPU, hours    fold env     content-addressed alignment cache
2 apo       GPU           fold env     target alone (optional, off by default)
3 design    GPU x N       design env   ESMFold2/ESMC generation
4 triage    CPU, seconds  core env     cheap critics -> top M
5 prepare   CPU, minutes  fold env     build M complex JSONs
6 fold      GPU x M       fold env     AlphaFold 3
7 score     CPU, seconds  fold env     rank hits
```

Two edges are worth their own explanation.

**Stage 3 depends on nothing, and runs while stage 1 is still going.**
ESMFold2/ESMC are language-model folders — they take a single sequence and use
no alignment at all. Design needs only `target.json`, which exists at submit
time, so it starts immediately and runs concurrently with the MSA rather than
behind it. On a target whose alignment takes four hours, that is four hours of
wall clock saved. The two halves rejoin at stage 5, which needs both.

**Stage 7 depends on stage 6 with `afterany`, not `afterok`.** At 128 array
tasks a couple will die to node problems. Two dead tasks must not hide 126
good results, so scoring runs regardless and the ledger reports what is
missing.

## The funnel is the product

`--n` generates. `--screen-top` validates. They are separate numbers on
purpose.

The ESMFold2 critics in stage 4 are cheap and *correlated with the generator
that produced the designs*. AlphaFold 3 in stage 6 is expensive and
*orthogonal* — and that orthogonality is the entire reason to spend on it.
Folding all 500 would be the single largest waste of GPU hours available to
you, so `--screen-top` defaults to 128, well below a typical `--n`.

---

## Two environments, and why

AlphaFold 3 (JAX, via a cluster module) and ESMFold2 (torch 2.8 + cu128 +
compiled flash-attn) **cannot share a conda environment**. So they don't:

| Environment | Contents | Who lives there |
|---|---|---|
| **core** | pandas, typer, biopython, pyarrow | everything except one file |
| **design** | torch, flash-attn, transformer-engine, esm | `design/worker.py` only |
| *(af3)* | not a conda env — a cluster module | loaded inside job scripts |

`verify_layout.sh` enforces this: it fails if any module other than
`design/worker.py` imports torch.

---

## Setup

### 1. Core package

**Clone the code somewhere separate from the data.** The default data root is
`$HOME/project/binderforge` and this repository is also called `binderforge`,
so cloning "into project space" lands the checkout on top of your runs. That is
dangerous, not just untidy: `.gitignore` lists `runs/`, `models/` and `cache/`,
and `git clean -fdx` deletes *ignored* files — one routine clean would take the
AF3 weights and every run with it.

```bash
git clone <repo> ~/project/code/binderforge     # code
# data stays at ~/project/binderforge           # runs, models, cache
```

`binderforge doctor` refuses to proceed if the two overlap.

```bash
module purge                          # see below — this line matters
module load miniconda
conda create -y -n binderforge python=3.12
conda activate binderforge            # NOT the module's base env
unset PYTHONPATH
export PYTHONNOUSERSITE=1
conda install -y -c conda-forge pyarrow    # conda, never pip — see below
git clone <this repo> && cd binderforge
./verify_layout.sh && pip install -e .
```

Three cluster-specific traps, all of which `binderforge doctor` detects:

*Skipping `module purge`* leaves an EasyBuild Python module's `PYTHONPATH` in
place. `conda activate` does not clear it, so a read-only `/apps`
site-packages stays on `sys.path` inside your env — pip resolves dependencies
there and then dies trying to replace one:
`Permission denied: '/apps/.../rich-13.7.1.dist-info/'`. Packages that do
install this way are borrowed, and vanish on the next `module purge`.


*Installing into the shared module environment* resolves every dependency and
then dies with `Permission denied: '/apps/.../site-packages/...'`. Do **not**
take pip's `--user` suggestion — `~/.local` is visible to every Python of the
same minor version, including future conda envs, and shadowing is far harder
to debug than a clean failure.

*pip-installing pyarrow* gives you a wheel with no RPATH into the env, which
falls back to the system `libstdc++` and fails with `GLIBCXX_3.4.31 not found`
on RHEL 8. Install it from conda-forge first and pip will see it satisfied.

### 2. Design environment

```bash
salloc --partition gpu_devel --gpus h200:1 --cpus-per-gpu 8 --time 2:00:00
bash env/design_bouchet.sh
```

Must be an interactive job: flash-attn and transformer-engine compile from
source, and YCRC forbids that on login nodes. Takes 30–40 minutes.

The design engine ships with binderforge — `design/esmfold2.py` is the
reference ESMFold2/ESMC implementation from Chan Zuckerberg Biohub, used under
MIT with four fixes applied (see [docs/porting.md](docs/porting.md) and
`NOTICE`). Nothing to copy in.

### 3. AF3 weights

Not in this repo and never will be — they are licensed to a named requester
and are not redistributable. Request them at
<https://github.com/google-deepmind/alphafold3> (a human approves it; allow
days).

```bash
mkdir -p ~/project/binderforge/models/af3
mv af3.bin ~/project/binderforge/models/af3/      # zstd -d first if compressed
chmod 400 ~/project/binderforge/models/af3/af3.bin
chmod 700 ~/project/binderforge/models/af3
```

Databases are ~630 GB and staged centrally; Bouchet exports `$DB_DIR` when you
`module load AlphaFold/...`, and binderforge asks the module system for it.
Only set `BINDERFORGE_PATHS_AF3_DB_DIR` if auto-detection fails.

### 4. Check

```bash
binderforge doctor          # --fix applies the safe local fixes (file modes)
```

It ends with a copy-pasteable block of the exact commands to run, rather than
several fixes to reassemble by hand.

Graded: a design-only run is not blocked for lacking AF3 weights it will never
load. A check that blocks work it needn't block is one people learn to bypass.

---

## Usage

### Targets

```
1mkc                          a PDB id
1mkc:2                        polymer entity 2
1mkc@A56,A121                 restrict design to an epitope
pd-l1                         a built-in alias (resolves to a PDB id)
myAg=MKTVRQERLK...            your own sequence
./antigen.fasta               your own sequence, from a file
```

Aliases resolve to PDB ids rather than to pasted sequences, so presets and
typed input travel one code path — which means the fragment warning fires for
presets too.

**Check before you spend.** A PDB entry is often a fragment: `1mkc` gives 43
residues, the C-terminal domain of midkine, not the whole protein.

```bash
binderforge target 1mkc
```

### Scaffolds

Plain language in, canonical form recorded.

```
--scaffold "90aa minibinder"        -> minibinder:len=90
--scaffold "60-120aa minibinder"    -> minibinder:len=60-120
--scaffold nanobody                 -> vhh:cdr=default
--scaffold "18-22aa nanobody"       -> vhh:cdr3=18-22
--scaffold scfv                     -> scfv:framework=trastuzumab
--scaffold "scfv from atezolizumab" -> scfv:framework=atezolizumab
--scaffold "15aa peptide"           -> peptide:len=15
```

A small controlled vocabulary, not free-text parsing. Free text is delightful
until "like trastuzumab but shorter" resolves two different ways on two
different days and a hit cannot be reproduced. The canonical form is echoed
back and written into `design.env` and `manifest.json`.

Escape hatches: `--scaffold "template=EVQLV###..."` or `--scaffold @file.txt`,
where `#` marks a designable position.

```bash
binderforge scaffold "90aa minibinder"    # see what you'd get
binderforge vocab                          # everything understood
```

### Running

```bash
binderforge run 1mkc --pilot                    # n=8, top=4, all 7 stages
binderforge run 1mkc --dry-run                  # build the run dir, submit nothing
binderforge run 1mkc --n 500 --screen-top 128
binderforge run 1mkc --scaffold nanobody --design-on modal
binderforge run 1mkc --stop-after triage        # skip AF3 this time
binderforge run 1mkc -c ./my_fastas             # bring your own binders
```

**`--pilot` is the important gate.** It exercises every stage in one queue
cycle before you commit a full run's GPU hours.

### Watching

```bash
binderforge runs                  # recent runs
binderforge status <run_id>       # includes WHY a stage failed
binderforge results <run_id>
binderforge cancel <run_id>
```

---

## A run directory

```
runs/1mkc_20260822_141203_a3f21b9c/
├── manifest.json         what was asked for, and every setting used
├── target.json           THE shared record; every stage after 1 reads this
├── run.env               contract for stages 1–2  ─┐ written once,
├── design.env            contract for stages 3–4   ├ never edited
├── screen.env            contract for stages 5–7  ─┘
├── design/
│   ├── plan.json         design ledger: task -> seed, scaffold, prompt
│   ├── tasks/            one parquet per ARRAY TASK
│   ├── structures/       one tarball per ARRAY TASK
│   └── candidates/       *.fasta — the seam the fold half consumes
├── screen/
│   ├── candidates.json   screen ledger: array index -> candidate id
│   ├── joblist.txt       line N is array task N
│   └── jobs/*.json
├── fold/
├── results/
│   ├── design_triage.csv cheap scores, all N
│   ├── scores.csv        AF3 scores, ranked, WITH sequences
│   ├── failures.csv      what produced nothing, and why
│   ├── top_hits.fasta    feeds the next design round
│   └── report.json
├── logs/
└── status/               msa.ok, fold.failed, score.running, …
```

Note the aggregation under `design/`: one parquet and one tarball **per array
task**, not per candidate. YCRC asks users to avoid workflows that create
thousands of files on the shared filesystem, and a 500-design run with
per-design outputs would do exactly that.

---

## Design notes

**Why one directory per run, not `latest.env`.** A single shared file is
mutable global state. Submit A, submit B a second later, and A's job — which
may not start for an hour — reads B's values and folds the wrong protein.
Nothing errors; you get a wrong answer with a right-looking filename.
Uniqueness is enforced twice: 8 hex characters of randomness, plus
`mkdir(exist_ok=False)` whose atomicity *is* the check, closing the
check-then-create race.

**Why there are two ledgers.** `design/plan.json` records what each array task
was asked to make; `screen/candidates.json` records which candidate each fold
task will handle. The join key is a candidate id minted once at generation and
carried into the FASTA header. Never re-derive the link by matching sequences
— two design tasks can legitimately converge on the same sequence, and a
sequence-match join would silently merge them.

A ledger also records what was *expected*, which is the only way to notice
that 2 of 128 tasks produced nothing. Walking an output directory can only
ever show you what succeeded.

**Why the run id is the AF3 job name.** AF3 derives its output directory from
the input JSON's `name` field. Making that the run id makes stage 1's output
path deterministic, so stages 2 and 5 can be *told* where to look instead of
globbing.

**Why the screen is planned and materialised separately.** Slurm needs an
array size at submit time, but the complex JSONs need the target's MSA, which
stage 1 hasn't produced yet. Those are two different facts: the candidate
*count* is known as soon as triage finishes; only the file *contents* are
blocked.

**Why the binder's MSA fields are empty strings, not absent.** Under
`--norun_data_pipeline` AF3 rejects any chain with no MSA fields. "Blank the
candidate's MSA" and "skip the data pipeline" must agree, or every task in the
array crashes identically.

**Why `interface_iptm` is the sort key.** Global ipTM is influenced by size
asymmetry, and a designed minibinder against a small target is exactly the
asymmetric case — it would flatter or punish designs for their length rather
than their binding. Also glance at `min_pae_interface`: it catches the failure
ipTM misses, a binder confidently placed but barely touching.

**Why no two files share a basename.** Copying a file into the wrong package
would silently shadow the other, and the resulting `AttributeError` points at
the importing file rather than the broken one. `verify_layout.sh` enforces it.

**Why the service layer is framework-free.** Everything the CLI does is a
method on `binderforge.api.Service`: arguments in, a plain dict out, no
printing. Importing it does not drag in typer or torch. A FastAPI app would be
a different formatter over the same core, not a refactor.

---

## Gotchas

**A PDB entry is often a fragment.** `binderforge target <id>` before you
submit. Designing 500 binders against the wrong domain wastes the whole run.

**Watch the MSA depth.** A short or unusual query comes back shallow, and
shallow MSAs make weak predictions. If scores are uniformly mediocre, that is
the first suspect.

**Failed array tasks are normal.** At 128 tasks a couple will die to node
issues. `status` prints the recorded reason and the exact log path for any
failed stage, so you should not have to go hunting; `failures.csv` names the
individual candidates that produced nothing.

**`No module named 'binderforge'` from a `/apps/...` interpreter** means a
login-node module followed the job and shadowed your environment. Slurm
exports the submitting environment by default. binderforge records the
submitting interpreter in each contract and `module purge`s before activating
the design env, so this should not happen — see
[docs/bouchet.md](docs/bouchet.md) if it does.

**`Permission denied` on a job script** means the executable bit was lost in
transfer — it does not survive downloading files one at a time. binderforge
invokes job scripts through `bash` so this should not happen, but if you are
running them by hand: `./verify_layout.sh` restores the bit, or
`chmod +x jobs/*.sbatch env/*.sh`.

**Modal can only run stage 3.** AF3's weights are licensed and its databases
are staged on the cluster; neither goes to a cloud GPU. `--design-on modal`
wraps Modal in a Slurm proxy job so the dependency graph is unchanged — see
[docs/modal.md](docs/modal.md), including the network check you must run
first.

**Bouchet specifics** live in [docs/bouchet.md](docs/bouchet.md): partitions,
rate limits, why nothing durable defaults to scratch.

---

## Configuration

Every setting is overridable by environment variable. `binderforge settings`
prints the whole table with current values marked.

```bash
export BINDERFORGE_CLUSTER_ACCOUNT=pi_netid
export BINDERFORGE_DESIGN_PARTITION=gpu_devel
export BINDERFORGE_TRIAGE_SCREEN_TOP=64
```

**`BINDERFORGE_PATHS_ROOT` is the single source of truth for storage.** The run
directory, the MSA cache, the HuggingFace cache and the AF3 weights all derive
from it, so moving your data is one variable:

```bash
export BINDERFORGE_PATHS_ROOT=/nfs/roberts/project/<grp>/<netid>/binderforge
```

Override `BINDERFORGE_PATHS_HF_HOME` or `BINDERFORGE_PATHS_AF3_MODEL_DIR` only
to put weights somewhere deliberately different — a shared lab copy, say.

## Licence

MIT. This repository vendors MIT-licensed code from Chan Zuckerberg Biohub in
`src/binderforge/design/esmfold2.py`, with the copyright notice preserved in
the file and in [NOTICE](NOTICE).

**Model weights are a separate question.** A permissive code licence says
nothing about them. AF3's parameters are licensed to you personally and are
not redistributable. The ESMFold2/ESMC checkpoints download from HuggingFace
at runtime — check each model card before using outputs commercially or
exposing this as a service.

## Tests

```bash
pip install -e '.[dev]' && pytest -q
```

243 tests, no cluster required. The end-to-end suite runs all seven stages
through the local scheduler with stubbed GPU work, checking that a candidate
id survives every hand-off from design parquet to FASTA to complex JSON to AF3
output path to `scores.csv`.
