"""Every knob, in one place, overridable by environment variable.

Named ``settings`` rather than ``config`` deliberately: both source projects
shipped a ``config.py``, and this repo enforces unique basenames so that a
file copied to the wrong directory fails loudly instead of shadowing.

Defaults target **Yale Bouchet**. Verified against YCRC docs, August 2026:

* Filesystem is *Roberts* (``/nfs/roberts/``), an all-flash VAST system.
  There is no ``palmer_scratch`` on Bouchet -- that was Grace/McCleary.
* Scratch is purged on a timer (30 days as of the 2026 storage notice), so
  nothing durable may live there. Results go to ``project``.
* Standard-tier partitions (``day``, ``week``, ``gpu``, ``mpi``) incur no
  charges. The cost of a run is queue time and fairshare, not money.
* Job submission is rate limited (~190/hour). Everything fan-out must be a
  job array, never a submit loop.
* YCRC asks users to avoid workflows producing thousands of files. Design
  output is therefore aggregated per array task, not per candidate.
* Your Slurm account on Bouchet is a ``pi_<netid>`` group; the primary group
  is your own NetID. ``slurm_checkup.sh`` lists what you may submit to.
* GPU partitions: ``gpu_h200`` (H200, 8/node, 141GB), ``gpu`` (RTX 5000 Ada
  and newer Blackwell cards, 4-8/node), ``gpu_devel`` (short test jobs).

Every field below can be overridden with ``BINDERFORGE_<SECTION>_<FIELD>``,
uppercase, e.g. ``BINDERFORGE_DESIGN_PARTITION=gpu_devel``. Booleans accept
1/0, true/false, yes/no.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

ENV_PREFIX = "BINDERFORGE"

# ---------------------------------------------------------------- helpers


def _env_name(section: str, fname: str) -> str:
    return f"{ENV_PREFIX}_{section.upper()}_{fname.upper()}"


def _coerce(raw: str, typ: Any) -> Any:
    if typ is bool:
        low = raw.strip().lower()
        if low in {"1", "true", "yes", "on"}:
            return True
        if low in {"0", "false", "no", "off"}:
            return False
        raise ValueError(f"cannot read {raw!r} as a boolean")
    if typ is int:
        return int(raw)
    if typ is float:
        return float(raw)
    if typ is Path:
        return Path(os.path.expandvars(os.path.expanduser(raw)))
    if typ in (tuple, tuple[str, ...]):
        return tuple(x for x in (p.strip() for p in raw.split(",")) if x)
    return raw


def _from_env(cls, section: str, **overrides):
    """Build a settings dataclass: defaults, then env vars, then explicit args."""
    values: dict[str, Any] = {}
    for f in fields(cls):
        raw = os.environ.get(_env_name(section, f.name))
        if raw is None:
            continue
        typ = f.type
        if isinstance(typ, str):  # from __future__ annotations
            typ = {
                "bool": bool, "int": int, "float": float, "str": str, "Path": Path,
                "str | None": str, "int | None": int, "Path | None": Path,
                "tuple[str, ...]": tuple,
            }.get(typ, str)
        try:
            values[f.name] = _coerce(raw, typ)
        except ValueError as e:
            raise ValueError(f"{_env_name(section, f.name)}: {e}") from e
    values.update({k: v for k, v in overrides.items() if v is not None})
    return cls(**values)


def _expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


# ---------------------------------------------------------------- sections


@dataclass(frozen=True)
class Paths:
    """Where state lives. Durable things go to project, never scratch."""

    root: Path = field(default_factory=lambda: _expand("$HOME/project/binderforge"))
    runs_dirname: str = "runs"
    cache_dirname: str = "cache"
    index_filename: str = "index.sqlite"

    # These DERIVE from root unless explicitly set. Earlier they were
    # independent defaults that each hardcoded $HOME/project/binderforge, so
    # moving the run root left the model weights behind -- which is exactly the
    # kind of half-moved state that fills a home quota. Root is the single
    # source of truth; override one of these only to put weights somewhere
    # else deliberately (a shared lab copy, say).
    #
    # ESMFold2/ESMC weights land in hf_home via HF_HOME so every array task
    # shares one download instead of each container fetching its own copy.
    hf_home: Path | None = None       # default: <root>/models/hf
    # AF3 weights are licensed, manual, and never in the repo.
    af3_model_dir: Path | None = None  # default: <root>/models/af3
    af3_db_dir: Path | None = None     # None => auto-detect from the module system

    def __post_init__(self):
        object.__setattr__(self, "root", _expand(self.root))
        if self.hf_home is None:
            object.__setattr__(self, "hf_home", self.root / "models" / "hf")
        else:
            object.__setattr__(self, "hf_home", _expand(self.hf_home))
        if self.af3_model_dir is None:
            object.__setattr__(self, "af3_model_dir", self.root / "models" / "af3")
        else:
            object.__setattr__(self, "af3_model_dir", _expand(self.af3_model_dir))

    @property
    def runs_dir(self) -> Path:
        return self.root / self.runs_dirname

    @property
    def cache_dir(self) -> Path:
        return self.root / self.cache_dirname

    @property
    def index_path(self) -> Path:
        return self.root / self.index_filename

    @classmethod
    def from_env(cls, **kw) -> "Paths":
        return _from_env(cls, "PATHS", **kw)


@dataclass(frozen=True)
class SlurmResources:
    """One stage's sbatch request."""

    partition: str = "day"
    time: str = "06:00:00"
    cpus: int = 1
    mem: str = "16G"
    gpus: str = ""  # e.g. "h200:1"; empty means no --gpus line
    constraint: str = ""
    max_concurrent: int = 10  # the %N in --array=0-N%M

    def sbatch_directives(self) -> list[str]:
        out = [
            f"--partition={self.partition}",
            f"--time={self.time}",
            f"--cpus-per-task={self.cpus}",
            f"--mem={self.mem}",
        ]
        if self.gpus:
            out.append(f"--gpus={self.gpus}")
        if self.constraint:
            out.append(f"--constraint={self.constraint}")
        return out


@dataclass(frozen=True)
class Cluster:
    """Scheduler-wide settings, not per-stage."""

    scheduler: str = "slurm"  # slurm | local
    account: str | None = None  # pi_<netid> on Bouchet; see slurm_checkup.sh
    mail_user: str | None = None
    mail_type: str = "END,FAIL"
    # YCRC rate-limits submissions (~190/hour). We only ever submit ~7 jobs per
    # run because fan-out is expressed as arrays, but a user scripting many
    # runs can still trip it, so the pipeline refuses to loop-submit.
    max_jobs_per_submit: int = 12

    @classmethod
    def from_env(cls, **kw) -> "Cluster":
        return _from_env(cls, "CLUSTER", **kw)


@dataclass(frozen=True)
class DesignStage:
    """Stage 3-4: ESMFold2/ESMC generation and cheap triage.

    **``mem`` is HOST RAM, not VRAM.** Getting these confused cost a run: an
    earlier version cut this to 48G on the strength of a 22 GiB *VRAM*
    measurement, and the job was killed while loading critics.

    VRAM, measured on an H200 with compilation off, scales with batch size:

        batch_size=1   ~22 GiB
        batch_size=2   ~23 GiB
        batch_size=6   ~36 GiB

    Host RAM is driven by the critics, not the design loop. Upstream's own
    Modal config asks for 80 GB with the note "memory usage is quite high...
    In an update coming soon, scaling critics will be loaded on demand to
    avoid needing this large amount of RAM." Until that lands, budget for all
    of them being resident at once.

    ``use_scaling_critics=False`` is the lever if you need to fit in less.
    """

    backend: str = "slurm"  # slurm | modal | local
    partition: str = "gpu_h200"
    gpus: str = "h200:1"
    time: str = "06:00:00"
    cpus: int = 8
    mem: str = "96G"  # HOST RAM. See the class docstring before lowering this.
    constraint: str = ""
    max_concurrent: int = 8
    # Designs generated per array task. Higher amortises model loading, which
    # is minutes per task and is the dominant overhead on Slurm (unlike Modal,
    # where a warm container reuses it).
    batch_size: int = 6
    conda_env: str = "binderforge-design"
    env_mode: str = "conda"  # conda | apptainer | none
    sif_path: Path | None = None
    use_scaling_critics: bool = True
    compile_model: bool = False  # see PATCHES.md; autocast bug lives here
    steps: int = 150
    learning_rate: float = 0.1

    @classmethod
    def from_env(cls, **kw) -> "DesignStage":
        return _from_env(cls, "DESIGN", **kw)

    def resources(self) -> SlurmResources:
        return SlurmResources(
            partition=self.partition, time=self.time, cpus=self.cpus, mem=self.mem,
            gpus=self.gpus, constraint=self.constraint, max_concurrent=self.max_concurrent,
        )


@dataclass(frozen=True)
class ModalBackend:
    """Only ever runs stage 3. AF3 cannot go to Modal: its weights are
    licensed to a named requester and its databases are ~630GB staged on the
    cluster."""

    app_name: str = "binderforge-design"
    cls_name: str = "DesignService"
    environment_name: str | None = None  # namespaces; do NOT rely on MODAL_ENVIRONMENT
    gpu: str = "H100"
    cpu: int = 8
    # Host RAM, matching upstream's own Modal request. The critics need it even
    # though the design loop itself fits in far less VRAM.
    memory_mb: int = 80 * 1024
    timeout_s: int = 3600
    max_containers: int | None = 8

    @classmethod
    def from_env(cls, **kw) -> "ModalBackend":
        return _from_env(cls, "MODAL", **kw)


@dataclass(frozen=True)
class FoldStage:
    """Stages 1,2,5,6,7: AF3 MSA, prediction, screening, scoring.

    AF3 needs compute capability >= 8.0. On Bouchet that is satisfied by the
    H200 and Blackwell cards; the ``constraint`` field is left empty by
    default and should be set if your site mixes older GPUs into ``gpu``.
    """

    af3_module: str = "AlphaFold/3.0.1"
    db_version: str = "af3-db-2024a"  # bump to invalidate the MSA cache

    msa_partition: str = "day"
    msa_time: str = "1-00:00:00"
    msa_cpus: int = 8
    msa_mem: str = "80G"

    predict_partition: str = "gpu"
    predict_time: str = "04:00:00"
    predict_cpus: int = 4
    predict_mem: str = "64G"
    predict_gpus: str = "1"
    predict_constraint: str = ""

    prepare_partition: str = "day"
    prepare_time: str = "00:30:00"
    prepare_cpus: int = 1
    prepare_mem: str = "16G"

    fold_partition: str = "gpu"
    fold_time: str = "04:00:00"
    fold_cpus: int = 8
    fold_mem: str = "80G"
    fold_gpus: str = "1"
    fold_constraint: str = ""
    fold_max_concurrent: int = 10
    # Refuse larger screens without an explicit override. Stage 6 dominates
    # the cost of the whole pipeline.
    max_candidates: int = 2000

    score_partition: str = "day"
    score_time: str = "00:30:00"
    score_cpus: int = 1
    score_mem: str = "16G"

    @classmethod
    def from_env(cls, **kw) -> "FoldStage":
        return _from_env(cls, "FOLD", **kw)

    def msa_resources(self) -> SlurmResources:
        return SlurmResources(self.msa_partition, self.msa_time, self.msa_cpus, self.msa_mem)

    def predict_resources(self) -> SlurmResources:
        return SlurmResources(
            self.predict_partition, self.predict_time, self.predict_cpus,
            self.predict_mem, self.predict_gpus, self.predict_constraint,
        )

    def prepare_resources(self) -> SlurmResources:
        return SlurmResources(
            self.prepare_partition, self.prepare_time, self.prepare_cpus, self.prepare_mem
        )

    def fold_resources(self) -> SlurmResources:
        return SlurmResources(
            self.fold_partition, self.fold_time, self.fold_cpus, self.fold_mem,
            self.fold_gpus, self.fold_constraint, self.fold_max_concurrent,
        )

    def score_resources(self) -> SlurmResources:
        return SlurmResources(
            self.score_partition, self.score_time, self.score_cpus, self.score_mem
        )


@dataclass(frozen=True)
class Triage:
    """Stage 4: which designs advance to the expensive AF3 stage."""

    screen_top: int = 128  # plate-friendly, and well below a typical --n
    max_isoelectric_point: float = 6.0  # minibinders only; antibodies exempt
    apply_pi_filter: bool = True
    iptm_weight: float = 0.5
    iptm_proxy_weight: float = 0.5
    scaling_checkpoint_marker: str = "Fast-base"

    @classmethod
    def from_env(cls, **kw) -> "Triage":
        return _from_env(cls, "TRIAGE", **kw)


@dataclass(frozen=True)
class Settings:
    """The whole configuration. Build with ``Settings.load()``."""

    paths: Paths = field(default_factory=Paths)
    cluster: Cluster = field(default_factory=Cluster)
    design: DesignStage = field(default_factory=DesignStage)
    modal: ModalBackend = field(default_factory=ModalBackend)
    fold: FoldStage = field(default_factory=FoldStage)
    triage: Triage = field(default_factory=Triage)

    @classmethod
    def load(cls) -> "Settings":
        return cls(
            paths=Paths.from_env(),
            cluster=Cluster.from_env(),
            design=DesignStage.from_env(),
            modal=ModalBackend.from_env(),
            fold=FoldStage.from_env(),
            triage=Triage.from_env(),
        )

    def with_overrides(self, **sections) -> "Settings":
        """Return a copy with named sections replaced field-wise.

        ``s.with_overrides(design={"partition": "gpu_devel"})``
        """
        patch = {}
        for name, changes in sections.items():
            if changes is None:
                continue
            current = getattr(self, name)
            clean = {k: v for k, v in changes.items() if v is not None}
            # Moving the root must move the derived paths with it. Without
            # this, replace() would carry forward the already-resolved
            # hf_home/af3_model_dir and silently leave the weights behind.
            if name == "paths" and "root" in clean:
                for derived in ("hf_home", "af3_model_dir"):
                    clean.setdefault(derived, None)
                clean = {k: v for k, v in clean.items()
                         if v is not None or k in ("hf_home", "af3_model_dir")}
            patch[name] = replace(current, **clean) if clean else current
        return replace(self, **patch)

    def describe(self) -> dict:
        """Flat dict for manifests, ``doctor``, and a future settings endpoint."""
        out: dict[str, Any] = {}
        for f in fields(self):
            section = getattr(self, f.name)
            for sf in fields(section):
                out[f"{f.name}.{sf.name}"] = _jsonable(getattr(section, sf.name))
        return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, tuple):
        return list(v)
    return v


def env_var_table() -> list[tuple[str, str, str]]:
    """(variable, default, section.field) for documentation and ``doctor``."""
    rows = []
    s = Settings()
    for f in fields(s):
        section = getattr(s, f.name)
        for sf in fields(section):
            rows.append(
                (
                    _env_name(f.name, sf.name),
                    str(_jsonable(getattr(section, sf.name))),
                    f"{f.name}.{sf.name}",
                )
            )
    return rows
