"""Every knob, in one place, overridable by environment variable.

Named ``settings`` rather than ``config`` deliberately: both source projects
shipped a ``config.py``, and this repo enforces unique basenames so that a
file copied to the wrong directory fails loudly instead of shadowing.

**The defaults in this file are site-neutral.** Anything true of one cluster
-- partition names, GPU types, where project storage lives, how to get an
account -- lives in a *site profile*, ``config/sites/<name>.toml``, chosen by
``BINDERFORGE_SITE`` (a profile name, or a path to a profile file). When it is
unset, ``config/default-site`` names the profile -- the one site binderforge is
deployed on today.

Precedence, lowest to highest:

    defaults here  ->  site profile  ->  BINDERFORGE_<SECTION>_<FIELD>  ->  CLI

Every field can be overridden with ``BINDERFORGE_<SECTION>_<FIELD>``,
uppercase, e.g. ``BINDERFORGE_DESIGN_PARTITION=gpu_devel``. Booleans accept
1/0, true/false, yes/no, on/off.
"""

from __future__ import annotations

import os
import tomllib
import typing
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

ENV_PREFIX = "BINDERFORGE"

# ---------------------------------------------------------------- helpers


def _env_name(section: str, fname: str) -> str:
    return f"{ENV_PREFIX}_{section.upper()}_{fname.upper()}"


def _base(t: Any) -> Any:
    """``X`` for ``X | None``; ``t`` otherwise."""
    args = [a for a in typing.get_args(t) if a is not type(None)]
    return args[0] if args else t


def _is_optional(t: Any) -> bool:
    return type(None) in typing.get_args(t)


_ADAPTERS: dict[type, TypeAdapter] = {}
_FLAT: dict[type, dict[str, tuple[str, str | None, Any]]] = {}


def _adapter(cls: type) -> TypeAdapter:
    if cls not in _ADAPTERS:
        _ADAPTERS[cls] = TypeAdapter(cls)
    return _ADAPTERS[cls]


def _flat(cls: type) -> dict[str, tuple[str, str | None, Any]]:
    """``{flat_name: (field, subfield or None, type)}`` for a settings section.

    A field holding a nested dataclass contributes one name per subfield,
    ``<field>_<subfield>``. That single rule is how ``FoldStage.msa.partition``
    keeps the env var, profile key and manifest key it had as a flat field --
    and why a new field cannot silently lack an env var.
    """
    if cls in _FLAT:
        return _FLAT[cls]
    out: dict[str, tuple[str, str | None, Any]] = {}
    for name, t in typing.get_type_hints(cls).items():
        if name not in {f.name for f in fields(cls)}:
            continue
        if isinstance(t, type) and hasattr(t, "__dataclass_fields__"):
            for sub, st in typing.get_type_hints(t).items():
                out[f"{name}_{sub}"] = (name, sub, st)
        else:
            out[name] = (name, None, t)
    _FLAT[cls] = out
    return out


def _flat_get(section: Any, flat_name: str) -> Any:
    name, sub, _ = _flat(type(section))[flat_name]
    value = getattr(section, name)
    return getattr(value, sub) if sub else value


def _from_env(cls, section: str, profile: dict[str, Any] | None = None, **overrides):
    """Build a settings section: defaults, site profile, env vars, explicit args.

    Parsing and type checking are pydantic's. Three rules are ours, because no
    validator can know them: an empty string means "unset" for an optional
    field (so ``BINDERFORGE_DESIGN_SIF_PATH=`` is None, not the current
    directory); paths expand ``~`` and ``$VARS``; and a TOML boolean is never
    accepted as a number, which pydantic's lax mode would allow.

    Every source is keyed by flat name (see ``_flat``). A nested value starts
    from *this section's* default for it, so setting ``msa_partition`` keeps
    the MSA job's own time limit rather than the generic one.
    """
    flat = _flat(cls)
    values: dict[str, Any] = {}
    origin: dict[str, str] = {}
    for key, value in (profile or {}).items():
        if key not in flat:
            raise ValueError(
                f"site profile [{section.lower()}] has no field {key!r}; "
                f"known: {', '.join(sorted(flat))}")
        values[key], origin[key] = value, f"site profile [{section.lower()}].{key}"
    for key in flat:
        raw = os.environ.get(_env_name(section, key))
        if raw is not None:
            values[key], origin[key] = raw, _env_name(section, key)
    for key, value in overrides.items():
        if value is not None:
            values[key], origin[key] = value, key
    for key, value in list(values.items()):
        t = flat[key][2]
        if isinstance(value, bool) and _base(t) is not bool:
            raise ValueError(f"{origin[key]}: {value!r} is a boolean, "
                             f"not a {getattr(_base(t), '__name__', _base(t))}")
        if isinstance(value, str):
            if value == "" and _is_optional(t):
                values[key] = None
            elif _base(t) is Path:
                values[key] = _expand(value)

    defaults = cls()
    data: dict[str, Any] = {}
    for key, value in values.items():
        name, sub, _ = flat[key]
        if sub is None:
            data[name] = value
        else:
            data.setdefault(name, dict(vars(getattr(defaults, name))))[sub] = value
    try:
        return _adapter(cls).validate_python(data)
    except ValidationError as e:
        def where(loc: tuple) -> str:
            key = "_".join(str(x) for x in loc)
            return origin.get(key, origin.get(str(loc[0]), key))
        raise ValueError("; ".join(
            f"{where(err['loc'])}: {err['msg']} (got {err['input']!r})"
            for err in e.errors())) from None


def _expand(p: str | Path) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(str(p))))


# ---------------------------------------------------------------- sections


#: The neutral run root, unexpanded. One definition, shared by the default and
#: by the profile schema -- which must not embed any one machine's home.
DEFAULT_ROOT = "$HOME/binderforge"


@dataclass(frozen=True)
class Paths:
    """Where state lives. Durable things go to project, never scratch."""
    root: Path = field(default_factory=lambda: _expand(DEFAULT_ROOT))
    runs_dirname: str = "runs"
    cache_dirname: str = "cache"
    index_filename: str = "index.sqlite"

    # These DERIVE from root unless explicitly set. Earlier they were
    # independent defaults that each hardcoded $HOME/project/binderforge, so
    # moving the run root left the model weights behind -- which is the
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
    def from_env(cls, profile: dict[str, Any] | None = None, **kw) -> Paths:
        return _from_env(cls, "PATHS", profile, **kw)


@dataclass(frozen=True)
class SlurmResources:
    """One stage's sbatch request."""
    partition: str = ""  # empty: no --partition line, the cluster default applies
    time: str = "06:00:00"
    cpus: int = 1
    mem: str = "16G"
    gpus: str = ""  # e.g. "h200:1"; empty means no --gpus line
    constraint: str = ""
    max_concurrent: int = 10  # the %N in --array=0-N%M

    def sbatch_directives(self) -> list[str]:
        out = [f"--partition={self.partition}"] if self.partition else []
        out += [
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
    # auto | slurm | local | kubernetes. auto picks slurm when sbatch is on
    # PATH, else local -- never kubernetes, which must be asked for: a pod is
    # not evidence that the user wants jobs created in its namespace. Every CLI
    # command resolves --scheduler, then this; it used to be bypassed by `run`.
    scheduler: str = "auto"
    # How jobs get their software: "path" (already on PATH, the neutral
    # default) or "lmod" (environment modules). One file per provider in
    # jobs/providers/; the run's contracts record the choice as BF_PROVIDER.
    provider: str = "path"
    account: str | None = None  # the site profile's [site].account_hint says how to find it
    mail_user: str | None = None
    mail_type: str = "END,FAIL"
    # YCRC rate-limits submissions (~190/hour). We only ever submit ~7 jobs per
    # run because fan-out is expressed as arrays, but a user scripting many
    # runs can still trip it, so the pipeline refuses to loop-submit.
    max_jobs_per_submit: int = 12
    # Whether a stopped stage may be requeued: True asks for --requeue, False
    # for --no-requeue, and unset leaves the cluster's JobRequeue default
    # (some sites set it to 0 and cancel preempted jobs rather than requeue
    # them; docs/sites/ records which). Requeueing is safe: a stopped task records an
    # interruption, not a sticky failure. See docs/hpc.md.
    requeue: bool | None = None
    # Under Slurm, run each stage's program as its own job step (srun), so a
    # time limit or cancel signals the program and the stage records why it
    # stopped. Measured; see bf_step in jobs/_common.sh.
    srun: bool = True
    # Some partitions cap CPUs per GPU through a submit plugin, which no
    # `scontrol show partition` field reports -- the only signal is sbatch
    # rejecting the job, so each site measures its own and records it in its
    # profile. A comma-separated list of `partition:limit`, matching the
    # `gpus = "<model>:<n>"` style used for stage resources. A partition not
    # named here is treated as unlimited.
    max_cpus_per_gpu: str = ""

    def cpu_per_gpu_limits(self) -> dict[str, int]:
        """Parse ``max_cpus_per_gpu`` into {partition: limit}."""
        limits: dict[str, int] = {}
        for raw_item in self.max_cpus_per_gpu.split(","):
            item = raw_item.strip()
            if not item:
                continue
            name, _, raw = item.partition(":")
            if not name or not raw.strip().isdigit():
                raise ValueError(
                    f"cluster.max_cpus_per_gpu: {item!r} is not of the form "
                    "`partition:limit`")
            limits[name.strip()] = int(raw)
        return limits

    @classmethod
    def from_env(cls, profile: dict[str, Any] | None = None, **kw) -> Cluster:
        return _from_env(cls, "CLUSTER", profile, **kw)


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

    **Measured 2026-12-25 on Bouchet (H200), and the reason this default
    moved from 96G to 128G.** One array task peaked at 95.94 GiB against a
    96 GiB request -- 60 MiB of headroom, which is a completed run by luck.
    Its sibling task in the same job, on the same node, peaked at 53.5 GiB:

        task 0   batch_size=6   53.50 GiB
        task 1   batch_size=2   95.94 GiB

    Note the direction. The *smaller* batch used nearly twice the memory, so
    whatever drives peak RSS here, it is not batch size -- consistent with the
    critics being the consumer. Two points do not explain it, so the margin is
    sized for the variance seen rather than for a model of it.

    128G is a starting point, not a measurement of your site. Run once, read
    ``results/resources.json``, and set ``[design] mem`` in your site profile
    from the peak: a stage above 90% of its request is flagged there. Bouchet
    uses 192G, which is still inside the per-GPU fair share of a node with
    1996 GiB and 8 cards.
    """
    backend: str = "slurm"  # slurm | modal | local
    partition: str = ""
    gpus: str = "1"
    time: str = "06:00:00"
    cpus: int = 8
    mem: str = "128G"  # HOST RAM. See the class docstring before lowering this.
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
    compile_model: bool = False  # see docs/vendoring.md; autocast bug lives here
    # Demand deterministic kernels and seed everything, so the same task twice
    # on one machine gives the same bytes. Off by default: deterministic
    # kernels are slower and cudnn.benchmark has to be disabled. It is strict
    # -- torch raises on an operation with no deterministic implementation.
    # See design/determinism.py.
    deterministic: bool = False
    steps: int = 150
    learning_rate: float = 0.1
    # A Python file exposing a `DesignEngine` with the same interface as
    # design/engine.py, loaded instead of the vendored ESMFold2 engine. Empty
    # means the real one. It exists so a stand-in engine is reached through the
    # contract, exactly as `fold.af3_exec` reaches a stand-in AF3 -- the stage
    # script, the worker and triage then run as shipped. `tests/stubs/design/
    # stub_engine.py` is the one in the repository; a site would use this to
    # plug in its own optimisation loop without editing the package.
    engine_path: Path | None = None

    @classmethod
    def from_env(cls, profile: dict[str, Any] | None = None, **kw) -> DesignStage:
        return _from_env(cls, "DESIGN", profile, **kw)

    def resources(self) -> SlurmResources:
        return SlurmResources(
            partition=self.partition, time=self.time, cpus=self.cpus, mem=self.mem,
            gpus=self.gpus, constraint=self.constraint, max_concurrent=self.max_concurrent,
        )


@dataclass(frozen=True)
class ModalBackend:
    """Only ever runs stage 3. AF3 cannot go to Modal: its parameters' terms
    forbid sharing them, which uploading them to a third party's service would
    do, and its databases are ~630GB staged on the cluster."""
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
    def from_env(cls, profile: dict[str, Any] | None = None, **kw) -> ModalBackend:
        return _from_env(cls, "MODAL", profile, **kw)


@dataclass(frozen=True)
class KubernetesBackend:
    """Where and how jobs run under ``--scheduler kubernetes``.

    Each stage becomes a Kubernetes Job -- an Indexed Job for an array -- in
    ``namespace``, created suspended when it has dependencies. The controller
    (``python -m binderforge.schedulers.k8s_controller``, deployed from
    ``deploy/kubernetes/binderforge.yaml``) releases each one when its
    dependencies are met. See docs/kubernetes.md.

    Submit from INSIDE the cluster, in a pod that mounts the same volume: the
    run directory is written before anything is queued, so it has to be on the
    volume every stage will mount, at the same path.
    """
    # Empty: the pod's own namespace when submitting in-cluster.
    namespace: str = ""
    # The image every stage runs in unless the two below say otherwise. It must
    # hold the job layer (jobs/) and binderforge's core environment, because a
    # stage script runs inside it with no host to fall back on. The core image
    # from containers/core.Dockerfile does; design and fold do not yet.
    image: str = ""
    design_image: str = ""   # empty: image
    fold_image: str = ""     # empty: image -- stages 1, 2 and 6, which run AF3
    image_pull_policy: str = "IfNotPresent"
    # The shared volume. ReadWriteMany on a multi-node cluster; on a single
    # node (kind) ReadWriteOnce works, since that limit is per node.
    pvc: str = "binderforge-data"
    # Where the volume is mounted in every pod. paths.root must be inside it.
    mount_path: str = "/data"
    # Where the image keeps jobs/. A stage script is found here by basename,
    # which the repository's no-shared-basenames rule makes unambiguous.
    jobs_dir: str = "/opt/binderforge/jobs"
    # AlphaFold 3's databases (~650 GB) and licensed parameters, as their own
    # claims -- usually read-only volumes staged once, not part of the run
    # volume. Mounted read-only into stages 1, 2 and 6 only, at
    # paths.af3_db_dir and paths.af3_model_dir, so the flags those stages pass
    # are true inside the pod. Empty: they are expected on the shared volume.
    af3_db_pvc: str = ""
    af3_model_pvc: str = ""
    # Empty: in-cluster (https://kubernetes.default.svc, service-account token).
    # Set it to use `kubectl proxy` from outside, e.g. http://127.0.0.1:8001.
    api_url: str = ""
    poll_seconds: int = 5    # how often the controller looks

    @classmethod
    def from_env(cls, profile: dict[str, Any] | None = None, **kw) -> KubernetesBackend:
        return _from_env(cls, "KUBERNETES", profile, **kw)


@dataclass(frozen=True)
class FoldStage:
    """Stages 1,2,5,6,7: AF3 MSA, prediction, screening, scoring.

    Each fold-side job is one ``SlurmResources``. Settings flatten them back to
    the names they have always had: ``msa.partition`` is
    ``BINDERFORGE_FOLD_MSA_PARTITION`` and ``[fold] msa_partition`` in a site
    profile, and ``fold.max_concurrent`` is ``BINDERFORGE_FOLD_FOLD_MAX_CONCURRENT``.

    AF3 needs compute capability >= 8.0. The ``constraint`` fields are empty
    by default; a site profile should set them if its GPU partitions mix in
    older cards.
    """
    # Read by the lmod provider only: the module that puts AF3 on PATH and
    # exports its databases as $DB_DIR. A site value, so it is in the profile.
    af3_module: str = ""
    # The command that runs AlphaFold 3, if not run_alphafold.py on PATH --
    # a wrapper script, say. For a container, prefer provider = "container"
    # and sif_path below: a hand-written `apptainer exec` line has to bind the
    # model and database directories to themselves, and an earlier example here
    # bound neither and named /app/run_alphafold.py, which is not where AF3's
    # own image puts it (/app/alphafold/). Split on whitespace by bf_run_af3,
    # so no quoted arguments.
    af3_exec: str = ""
    # The fold image, for BINDERFORGE_CLUSTER_PROVIDER=container. That provider
    # builds af3_exec from this path plus the bind mounts the contract already
    # carries, so a site using the published image sets this one value instead
    # of hand-writing an `apptainer exec` line. An explicit af3_exec still wins.
    # Built from containers/fold.Dockerfile; see containers/README.md.
    sif_path: Path | None = None
    # What the MSA cache keys on besides the sequence. "auto" derives it from
    # the databases themselves (sha256 over sorted (relative path, size); see
    # fold/db_fingerprint.py), so restaging them invalidates the cache without
    # anyone having to remember. Any other value is used literally, which is
    # the escape hatch for databases too slow to walk, or for making two
    # staging paths share one cache deliberately.
    db_version: str = "auto"
    # Serve a cache hit by symlinking the entry into the run directory instead
    # of copying it. An alignment is gigabytes and a complete entry can never
    # change, so the copy only duplicates data that is already on the same
    # shared filesystem. Set it false for a run that must survive the cache
    # being pruned -- one being archived, say.
    msa_cache_link: bool = True
    # Refuse larger screens without an explicit override. Stage 6 dominates
    # the cost of the whole pipeline.
    max_candidates: int = 2000

    msa: SlurmResources = SlurmResources(time="1-00:00:00", cpus=8, mem="80G")
    predict: SlurmResources = SlurmResources(time="04:00:00", cpus=4, mem="64G", gpus="1")
    prepare: SlurmResources = SlurmResources(time="00:30:00", cpus=1, mem="16G")
    fold: SlurmResources = SlurmResources(time="04:00:00", cpus=8, mem="80G", gpus="1",
                                          max_concurrent=10)
    score: SlurmResources = SlurmResources(time="00:30:00", cpus=1, mem="16G")

    @classmethod
    def from_env(cls, profile: dict[str, Any] | None = None, **kw) -> FoldStage:
        return _from_env(cls, "FOLD", profile, **kw)


@dataclass(frozen=True)
class Triage:
    """Stage 4: which designs advance to the expensive AF3 stage."""
    screen_top: int = 128  # plate-friendly, and well below a typical --n
    # Composition-preserving scrambles of the selected designs, folded as a
    # null arm. Off by default: they cost AF3 time, which dominates the run,
    # and whether they are worth it is the user's call rather than ours.
    n_controls: int = 0
    max_isoelectric_point: float = 6.0  # minibinders only; antibodies exempt
    apply_pi_filter: bool = True
    iptm_weight: float = 0.5
    iptm_proxy_weight: float = 0.5
    scaling_checkpoint_marker: str = "Fast-base"

    @classmethod
    def from_env(cls, profile: dict[str, Any] | None = None, **kw) -> Triage:
        return _from_env(cls, "TRIAGE", profile, **kw)


@dataclass(frozen=True)
class Site:
    """Which site profile is in use, and the site-specific wording of advice.

    Filled from the profile's ``[site]`` table, not from individual env vars:
    ``BINDERFORGE_SITE`` chooses the profile. Each hint is appended to a
    site-neutral message, so an empty hint still leaves correct advice.
    """
    name: str = "generic"
    profile: str = ""                # the file that was loaded, for provenance
    login_hint: str = ""             # how to reach a node that can submit jobs
    account_hint: str = ""           # how to find the scheduler account to charge
    cost_note: str = ""              # what a GPU-hour costs here, for the estimate
    storage_hint: str = ""           # how home/project storage is laid out here
    project_root_example: str = ""   # a concrete BINDERFORGE_PATHS_ROOT for this site
    scratch_note: str = ""           # this site's scratch purge policy
    apptainer_note: str = ""         # where an Apptainer image can be built


#: Built-in profiles live here; BINDERFORGE_SITE may also name a file anywhere.
CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"
SITES_DIR = CONFIG_DIR / "sites"
#: Which profile applies when BINDERFORGE_SITE is unset. A deployment choice,
#: so it lives in config, not here: this module names no site.
DEFAULT_SITE_FILE = CONFIG_DIR / "default-site"


def default_site() -> str | None:
    try:
        lines = DEFAULT_SITE_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    return next((x.strip() for x in lines if x.strip() and not x.startswith("#")), None)
_SECTIONS = ("paths", "cluster", "design", "modal", "kubernetes", "fold", "triage")


def site_profile_path(choice: str | None = None) -> Path | None:
    """Resolve BINDERFORGE_SITE to a profile file, or None for no profile.

    A value containing a path separator or ending in ``.toml`` is a path;
    anything else names a built-in profile under ``config/sites/``. When the
    variable is unset and the default profile is absent -- an install without
    the repository alongside -- the neutral defaults apply and ``doctor`` says
    so via ``site.name == "generic"``.
    """
    explicit = choice if choice is not None else os.environ.get("BINDERFORGE_SITE")
    value = (explicit or default_site() or "").strip()
    if not value:
        return None
    if "/" in value or "\\" in value or value.endswith(".toml"):
        path = _expand(value)
    else:
        path = SITES_DIR / f"{value}.toml"
    if path.is_file():
        return path
    if not explicit:
        return None
    available = sorted(f.stem for f in SITES_DIR.glob("*.toml")) if SITES_DIR.is_dir() else []
    raise ValueError(
        f"BINDERFORGE_SITE={explicit!r}: no profile at {path}. "
        f"Built-in profiles: {', '.join(available) or 'none found'}; or give a path "
        "to your own .toml (see docs/configuration.md).")


def load_site_profile(choice: str | None = None) -> tuple[Path | None, dict[str, Any]]:
    path = site_profile_path(choice)
    if path is None:
        return None, {}
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    unknown = set(data) - {"site", *_SECTIONS}
    if unknown:
        raise ValueError(f"{path}: unknown table(s) {sorted(unknown)}; "
                         f"expected [site] and any of {list(_SECTIONS)}")
    return path, data


@dataclass(frozen=True)
class Settings:
    """The whole configuration. Build with ``Settings.load()``."""
    paths: Paths = field(default_factory=Paths)
    cluster: Cluster = field(default_factory=Cluster)
    design: DesignStage = field(default_factory=DesignStage)
    modal: ModalBackend = field(default_factory=ModalBackend)
    kubernetes: KubernetesBackend = field(default_factory=KubernetesBackend)
    fold: FoldStage = field(default_factory=FoldStage)
    triage: Triage = field(default_factory=Triage)
    site: Site = field(default_factory=Site)

    @classmethod
    def load(cls, site: str | None = None) -> Settings:
        """Defaults, then the site profile, then env vars. CLI flags come after,
        through ``with_overrides``. ``site`` overrides BINDERFORGE_SITE."""
        path, prof = load_site_profile(site)
        site_tbl = dict(prof.get("site", {}))
        known = {f.name for f in fields(Site)} - {"profile"}
        if set(site_tbl) - known:
            raise ValueError(f"{path}: [site] has no field(s) "
                             f"{sorted(set(site_tbl) - known)}; known: {sorted(known)}")
        site_info = Site(**{"name": path.stem if path else "generic", **site_tbl,
                            "profile": str(path) if path else ""})
        return cls(
            paths=Paths.from_env(prof.get("paths")),
            cluster=Cluster.from_env(prof.get("cluster")),
            design=DesignStage.from_env(prof.get("design")),
            modal=ModalBackend.from_env(prof.get("modal")),
            kubernetes=KubernetesBackend.from_env(prof.get("kubernetes")),
            fold=FoldStage.from_env(prof.get("fold")),
            triage=Triage.from_env(prof.get("triage")),
            site=site_info,
        )

    def with_overrides(self, **sections) -> Settings:
        """Return a copy with named sections replaced field-wise.

        ``s.with_overrides(design={"partition": "gpu_devel"})``
        """
        patch = {}
        for name, changes in sections.items():
            if changes is None:
                continue
            current = getattr(self, name)
            clean = {k: v for k, v in changes.items() if v is not None}
            flat = _flat(type(current))
            nested = {k: v for k, v in clean.items() if flat.get(k, (k, None))[1]}
            for k, v in nested.items():
                field_name, sub, _ = flat[k]
                assert sub is not None  # nested holds only subfield keys
                clean.pop(k)
                base = clean.get(field_name, getattr(current, field_name))
                clean[field_name] = replace(base, **{sub: v})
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

    def get(self, key: str) -> Any:
        """The typed value of one setting by its ``section.field`` key."""
        section, _, name = key.partition(".")
        return _flat_get(getattr(self, section), name)

    def describe(self) -> dict:
        """Flat dict for manifests, ``doctor``, and a future settings endpoint."""
        out: dict[str, Any] = {"site.name": self.site.name,
                               "site.profile": self.site.profile}
        for f in fields(self):
            if f.name == "site":
                continue
            section = getattr(self, f.name)
            for flat_name in _flat(type(section)):
                out[f"{f.name}.{flat_name}"] = _jsonable(_flat_get(section, flat_name))
        return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, Path):
        return str(v)
    if isinstance(v, tuple):
        return list(v)
    return v


def _type_name(t: Any) -> str:
    """``int``, ``Path | None`` -- the spelling field_types() has always used."""
    base = getattr(_base(t), "__name__", str(_base(t)))
    return f"{base} | None" if _is_optional(t) else base


def field_types() -> dict[str, str]:
    """``{"section.field": "type"}`` for every env-overridable setting.

    The keys are the third column of ``env_var_table()``. Public so that tools
    and tests can reason about the surface without introspecting how the
    sections happen to be implemented.
    """
    s = Settings()
    out = {}
    for f in fields(s):
        if f.name == "site":
            continue
        for flat_name, (_, _, typ) in _flat(type(getattr(s, f.name))).items():
            out[f"{f.name}.{flat_name}"] = _type_name(typ)
    return out


_JSON = {bool: "boolean", int: "integer", float: "number", str: "string", Path: "string"}


#: Path defaults are expanded against whoever runs this, so checked-in files
#: (the profile schema, docs/configuration.md) state them symbolically: they
#: must be identical on every machine, and must not contain a home directory.
_SYMBOLIC_PATHS = {"paths.root": DEFAULT_ROOT, "paths.hf_home": "<root>/models/hf",
                   "paths.af3_model_dir": "<root>/models/af3",
                   "paths.af3_db_dir": "detected from the module system"}


def site_profile_schema() -> dict:
    """JSON Schema for ``config/sites/*.toml``, derived from the settings.

    Generated from the same flattened view the loader uses, so it cannot
    describe a key the loader would reject or miss one it accepts. Strings are
    allowed for every type because a profile string parses exactly as an env
    var does (``"yes"`` is a boolean). ``make schema`` rewrites the checked-in
    copy; a test fails while it is stale.
    """
    s = Settings()

    def prop(t: Any, default: Any, env: str | None, key: str = "") -> dict:
        kind = _JSON.get(_base(t), "string")
        out: dict[str, Any] = ({"type": "string"} if kind == "string"
                               else {"anyOf": [{"type": kind}, {"type": "string"}]})
        notes = []
        if _base(t) is Path:
            notes.append(f"Default: {_SYMBOLIC_PATHS.get(key, 'unset')}.")
        elif default is not None:
            out["default"] = _jsonable(default)
        if env:
            notes.append(f"Overridden per run by {env}.")
        if notes:
            out["description"] = " ".join(notes)
        return out

    tables: dict[str, Any] = {
        "site": {
            "type": "object", "additionalProperties": False,
            "description": "The site's name and its wording of doctor's advice.",
            "properties": {f.name: prop(str, getattr(s.site, f.name) or None, None)
                           for f in fields(Site) if f.name != "profile"},
        }
    }
    for f in fields(s):
        if f.name == "site":
            continue
        section = getattr(s, f.name)
        tables[f.name] = {
            "type": "object", "additionalProperties": False,
            "properties": {
                name: prop(t, _flat_get(section, name), _env_name(f.name, name),
                           f"{f.name}.{name}")
                for name, (_, _, t) in _flat(type(section)).items()
            },
        }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "binderforge site profile",
        "description": "config/sites/<name>.toml -- see docs/configuration.md.",
        "type": "object", "additionalProperties": False,
        "properties": tables,
    }


def env_var_table() -> list[tuple[str, str, str]]:
    """(variable, default, section.field) for documentation and ``doctor``."""
    rows = []
    s = Settings()
    for f in fields(s):
        if f.name == "site":
            continue
        section = getattr(s, f.name)
        for flat_name in _flat(type(section)):
            rows.append(
                (
                    _env_name(f.name, flat_name),
                    str(_jsonable(_flat_get(section, flat_name))),
                    f"{f.name}.{flat_name}",
                )
            )
    return rows


TABLE_BEGIN = "<!-- BEGIN GENERATED SETTINGS: run `make schema`, do not edit -->"
TABLE_END = "<!-- END GENERATED SETTINGS -->"


def settings_markdown() -> str:
    """Every setting as Markdown tables, one per section."""
    s = Settings()
    out: list[str] = []
    for f in fields(s):
        if f.name == "site":
            continue
        section = getattr(s, f.name)
        out += ["", f"### `[{f.name}]`", "", "| variable | type | default |", "|---|---|---|"]
        for name, (_, _, typ) in _flat(type(section)).items():
            key, value = f"{f.name}.{name}", _jsonable(_flat_get(section, name))
            if _base(typ) is Path:
                default = _SYMBOLIC_PATHS.get(key, "unset")
            elif value is None or value == "":
                default = "unset"
            else:
                default = str(value).lower() if isinstance(value, bool) else str(value)
            shown = default if default == "unset" else f"`{default}`"
            kind = _base(typ).__name__.lower()
            out.append(f"| `{_env_name(f.name, name)}` | {kind} | {shown} |")
    return "\n".join([*out[1:], ""])


def splice_settings_table(text: str) -> str:
    """``text`` with what lies between the markers regenerated; the rest is prose."""
    head, begin, rest = text.partition(TABLE_BEGIN)
    _, end, tail = rest.partition(TABLE_END)
    if not begin or not end:
        raise ValueError("the generated-settings markers are missing")
    return f"{head}{begin}\n\n{settings_markdown()}\n{end}{tail}"
