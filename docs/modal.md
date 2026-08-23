# Running stage 3 on Modal

Modal can run **stage 3 only**. AF3's weights are licensed to a named
requester and non-redistributable, and its genetic databases are ~630 GB
staged on the cluster. Neither goes to a cloud GPU.

So `--design-on modal` means "generate the binders on Modal, fold them on
Bouchet". That is a reasonable hybrid when the GPU queue is long and you have
credits to burn, not a way to run the pipeline off-cluster.

## Check the network first

**Compute nodes may not have outbound internet.** If they do not, the proxy
cannot reach Modal at all.

```bash
srun --partition devel --time 5:00 \
    curl -sS -o /dev/null -w '%{http_code}\n' https://api.modal.com
```

Anything other than `200` means `--design-on modal` will not work from a job.
Treat it as unsupported until this passes.

## How it works: a proxy job, not a scheduler

Modal has no notion of `afterok`. Polling it from a login node would break
submit-and-log-off and violates YCRC policy on login-node processes.

So stage 3 becomes a **1-CPU Slurm job** that spawns Modal functions, polls
them, writes results into the run directory, and exits. The dependency graph
is unchanged — stage 4 still `afterok`s stage 3 — and Modal is an
implementation detail inside `jobs/03_design_modal.sbatch`.

The cost is a CPU allocation held for the design wall-clock. Cheap on `day`,
and worth it to keep one dependency model.

## Setup

```bash
pip install -e '.[modal]'
modal token new
modal deploy -m binderforge.design.modal_app   # your deployment, see below
export BINDERFORGE_DESIGN_BACKEND=modal
```

Verify the app is reachable before submitting a run:

```bash
python -m binderforge.design.modal_proxy --run-dir <any_run_dir> --check-only
```

## Environments are namespaces

An app deployed to `main` is invisible from `esmfold2`, and the error is a
`NotFoundError` naming the *class*, which sends you looking in the wrong
place. Check both:

```bash
modal app list
modal app list --env=<name>
```

Set the environment explicitly rather than relying on `MODAL_ENVIRONMENT`:

```bash
export BINDERFORGE_MODAL_ENVIRONMENT_NAME=esmfold2
```

Modal reads its config at import time, and a job script's shell may never have
run `conda activate` — so the variable may simply not be there. The proxy
passes `environment_name` to `Cls.from_name` for exactly this reason.

## Costs

Measured on the ESMFold2 stack: about 5 minutes and $0.35 per job at
`batch_size=1` with compilation off on an H100. A 500-design run at
`batch_size=6` is roughly 84 tasks — order $30, inside a Starter credit
balance. Apply for Modal academic credits with a .edu address before paying
out of pocket.

Set `BINDERFORGE_MODAL_MAX_CONTAINERS` before a large run. Uncapped fan-out
will happily start one container per task.

## Batch size differs from Slurm

On Slurm each array task is a fresh process that reloads several gigabytes of
weights, so you want fewer, fatter tasks. On Modal a warm container reuses the
loaded model across calls, so the pressure to batch is much lower. If you move
a workload between backends, re-tune `--batch-size`.
