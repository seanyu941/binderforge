<h1 align="center">
  <img src="docs/assets/readme-banner.png" width="100%"
       alt="binderforge: type a target, get ranked de novo binders">
</h1>

Design de novo protein binders against a target, triage them with cheap
structural critics, and validate the survivors with AlphaFold 3 — as a single
scheduled pipeline.

```bash
binderforge run 1mkc --scaffold "90aa minibinder" --n 500 --screen-top 128
```

That command resolves the target from RCSB, builds its MSA, generates 500
candidate binders on GPUs, scores them with ESMFold2 critics, folds the best
128 as target–binder complexes with AlphaFold 3, and writes a ranked table.
Every stage is queued at once with Slurm dependencies, so the pipeline runs
unattended.

binderforge does not implement structure prediction. It orchestrates two
existing models: the ESMFold2/ESMC binder design procedure from Chan
Zuckerberg Biohub, vendored here under MIT, and AlphaFold 3, invoked through a
cluster module.

## Installation

See [docs/installation.md](docs/installation.md). In brief:

```bash
conda create -y -n binderforge python=3.12 && conda activate binderforge
conda install -y -c conda-forge pyarrow
pip install -e .
```

The design stage needs a second environment containing PyTorch and the ESM
stack; `env/design_bouchet.sh` builds one. AlphaFold 3 model parameters must
be requested from Google DeepMind and are not distributed here.

Verify the installation before submitting work:

```bash
binderforge doctor
```

## Usage

```bash
binderforge target 1mkc                    # what will be designed against
binderforge scaffold "90aa minibinder"     # what will be designed
binderforge run 1mkc --pilot               # 8 designs, 4 folded, all stages
binderforge status <run_id>
binderforge results <run_id>
```

`--pilot` exercises every stage in one queue cycle. It is the recommended
first run on a new system.

### Controls

A confidence score means nothing on its own, so a run can fold two control arms
alongside the designs:

```bash
binderforge run 1mkc --n 500 --screen-top 128 \
  --controls 16 --known-binder 7x9y:2
```

`--controls n` is the **negative** arm: `n` scrambled designs, same length and
same amino-acid composition, differing only in residue order. A design arm that
does not beat it has not been shown to bind.

`--known-binder` is the **positive** arm: one sequence already known to bind
this target — a PDB entity, a FASTA file, `name=SEQUENCE`, or a bare sequence.
It answers the question the scrambles cannot: whether this run could have
recognised a binder at all. If it scores badly, nothing else in the run means
anything.

Each control is one more AF3 fold, which is the dominant cost of a run, so both
are off by default. See [negative controls](docs/usage.md#negative-controls)
and [positive control](docs/usage.md#positive-control).

Full command reference: [docs/usage.md](docs/usage.md).

## Documentation

| | |
|---|---|
| [installation.md](docs/installation.md) | environments, model parameters, verification |
| [usage.md](docs/usage.md) | commands, targets, scaffolds, run directories |
| [configuration.md](docs/configuration.md) | every setting and its environment variable |
| [architecture.md](docs/architecture.md) | how the stages fit together, and why |
| [decisions/](docs/decisions/) | architecture decision records |
| [results-schema.md](docs/results-schema.md) | every column a run writes, with units |
| [design-engine.md](docs/design-engine.md) | the vendored ESMFold2 code and its modifications |
| [troubleshooting.md](docs/troubleshooting.md) | diagnosing failed runs |
| [hpc.md](docs/hpc.md) | running on a shared cluster |
| [modal.md](docs/modal.md) | offloading the design stage to Modal |
| [sites/yale-bouchet.md](docs/sites/yale-bouchet.md) | site notes for Yale Bouchet |

## Licence

binderforge is released under the MIT Licence. See [LICENSE](LICENSE).

This repository vendors MIT-licensed code from Chan Zuckerberg Biohub and
invokes AlphaFold 3, whose source and model parameters carry their own terms.
Model weights are licensed separately from the code that loads them. Read
[NOTICE](NOTICE) before publishing results or using binderforge commercially.

## Citation

If binderforge contributes to published work, cite the underlying models.
[CITATION.cff](CITATION.cff) covers this software; [NOTICE](NOTICE) lists the
AlphaFold 3 and ESM references.
