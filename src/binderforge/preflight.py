"""Graded environment checks.

Graded on purpose: an ``--stop-after triage`` run needs no AF3 weights and
must not be blocked for lacking them, because a check that blocks work it
needn't block is one people learn to bypass.

Every problem is a `Problem` with a fix line. "Something is wrong" is not a
useful message on a cluster where the same symptom has four causes.
"""

from __future__ import annotations

import json
import os
import shutil
import site
import stat
import sys
from dataclasses import dataclass
from pathlib import Path

from binderforge.fold import lmod, weights
from binderforge.settings import Settings, Site
from binderforge.stages import Plan, Stage


@dataclass(frozen=True)
class Problem:
    what: str
    fix: str
    fatal: bool = True

    def render(self) -> str:
        return f"{self.what}\n      fix: {self.fix}"


#: Directory prefixes that indicate a site-wide, read-only software tree.
#: EasyBuild on Yale clusters installs under /apps; others vary, so writability
#: is the real test and these are only used to word the message.
MODULE_TREE_HINTS = ("/apps/", "/software/", "/opt/software/", "/usr/local/software/")


def _env_name() -> str:
    """The active conda environment, so the fix line is copy-pasteable."""
    name = os.environ.get("CONDA_DEFAULT_ENV")
    if name and name not in ("base",):
        return name
    prefix = Path(sys.prefix)
    return prefix.name if prefix.name not in ("usr", "/") else "<env>"


def _module_name(path: Path) -> str | None:
    """Recover 'AlphaFold/3.0.1-...' from an EasyBuild site-packages path.

    Scanned in reverse: EasyBuild trees look like
    ``/apps/software/2024a/software/AlphaFold/3.0.1-.../lib/...`` with *two*
    'software' components, and matching the first one yields '2024a/software'.
    """
    parts = path.parts
    for i in range(len(parts) - 3, -1, -1):
        if parts[i] == "software" and parts[i + 1] != "software":
            name, version = parts[i + 1], parts[i + 2]
            return f"{name}/{version}"
    return None


def _is_module_tree(path: Path) -> bool:
    s = str(path)
    return any(h in s for h in MODULE_TREE_HINTS) or (
        s.startswith("/") and not os.access(path, os.W_OK) and "site-packages" in s
    )


def check_module_contamination() -> list[Problem]:
    """Detect a site-wide module tree leaking into the active environment.

    The symptom on Bouchet is an install that resolves dependencies out of
    /apps and then dies trying to uninstall one of them::

        Requirement already satisfied: pandas ... /apps/software/2024a/...
        ERROR: Could not install packages due to an OSError: [Errno 13]
        Permission denied: '/apps/.../rich-13.7.1.dist-info/'

    Loading an EasyBuild Python module sets PYTHONPATH, and `conda activate`
    does not clear it -- so the module's site-packages stay on sys.path inside
    your environment. Packages appear installed but live somewhere you cannot
    write, and vanish the moment you `module purge`.
    """
    out: list[Problem] = []
    prefix = Path(sys.prefix)

    raw = os.environ.get("PYTHONPATH", "")
    leaked = [Path(p) for p in raw.split(os.pathsep) if p and _is_module_tree(Path(p))]
    if leaked:
        modules = sorted({m for m in (_module_name(p) for p in leaked) if m})
        named = ", ".join(modules[:4]) + ("..." if len(modules) > 4 else "")
        detail = f"from module(s): {named}" if modules else f"e.g. {leaked[0]}"
        fix = (
            f"module purge && module load miniconda && conda activate "
            f"{_env_name()} && unset PYTHONPATH"
        )
        # Naming the culprit matters: loading AlphaFold on a login node to look
        # up $DB_DIR is a reasonable thing to have done, and it is not obvious
        # that it then breaks an unrelated conda environment.
        if any("alphafold" in m.lower() for m in modules):
            fix += (
                "\n           You do not need the AlphaFold module loaded here. "
                "The job scripts load it themselves inside the job; the login "
                "node only needs BINDERFORGE_PATHS_AF3_DB_DIR recorded, which "
                "it already is."
            )
        out.append(Problem(
            f"PYTHONPATH points into {len(leaked)} read-only software "
            f"director{'y' if len(leaked) == 1 else 'ies'} {detail}",
            fix,
        ))

    # Even without PYTHONPATH, a stray .pth can splice a module tree onto
    # sys.path. Check where the things we actually import come from.
    borrowed = []
    for name in ("pandas", "Bio", "typer"):
        try:
            mod = __import__(name)
        except ImportError:
            continue
        loc = Path(getattr(mod, "__file__", "") or "")
        if loc and _is_module_tree(loc) and prefix not in loc.parents:
            borrowed.append(f"{name} <- {loc.parent}")
    if borrowed:
        out.append(Problem(
            "these imports resolve outside your environment: " + "; ".join(borrowed),
            "they are borrowed from a cluster module and will disappear on "
            "`module purge`. Reinstall them into the environment: "
            "unset PYTHONPATH && pip install --force-reinstall pandas biopython typer",
            fatal=False,
        ))
    return out


def check_python_env() -> list[Problem]:
    """Catch the environment mistakes that break installs on shared clusters."""
    out: list[Problem] = check_module_contamination()
    prefix = Path(sys.prefix)
    # A read-only prefix means a shared module environment on a cluster -- one
    # the user cannot install into. Inside one of binderforge's own images it
    # means the opposite: the environment is read-only by design and correct
    # as built, and the image runs as a non-root user. Those images say so
    # with BINDERFORGE_IMAGE (containers/*.Dockerfile). Without this, the
    # published core image refused every `binderforge run`; the kind
    # acceptance test is what found it.
    in_our_image = bool(os.environ.get("BINDERFORGE_IMAGE"))
    if (not in_our_image and not os.access(prefix / "lib", os.W_OK)
            and not os.access(prefix, os.W_OK)):
        out.append(Problem(
            f"sys.prefix is not writable ({prefix}); this looks like a shared "
            "module environment rather than your own.",
            "conda create -y -n binderforge python=3.12 && conda activate binderforge "
            "  (do NOT use pip's --user suggestion; ~/.local shadows every env)",
        ))
    if not os.environ.get("PYTHONNOUSERSITE"):
        try:
            user_site = Path(site.getusersitepackages())
            if user_site.exists() and any(user_site.iterdir()):
                out.append(Problem(
                    f"{user_site} has packages and PYTHONNOUSERSITE is unset, so they "
                    "shadow this environment.",
                    "export PYTHONNOUSERSITE=1  (also in any Jupyter kernel.json)",
                    fatal=False,
                ))
        except Exception:
            pass
    try:
        import pyarrow  # noqa: F401
    except ImportError:
        out.append(Problem(
            "pyarrow is missing; ledgers and task outputs are parquet.",
            "conda install -c conda-forge pyarrow   (NOT pip: the PyPI wheel links "
            "against the system libstdc++ and fails with GLIBCXX_3.4.31 on RHEL 8)",
        ))
    except Exception as e:
        out.append(Problem(
            f"pyarrow fails to import ({type(e).__name__}: {e}).",
            "pip uninstall -y pyarrow && conda install -c conda-forge pyarrow",
        ))
    return out


#: Caches that grow without bound and belong outside a quota-limited home.
HOME_CACHE_WARN_GB = 2.0


def _dir_usage(path: Path, cap_files: int = 400_000) -> tuple[float, int, bool]:
    """(GB, file count, capped). Bounded so it cannot hang on a huge tree.

    File count matters as much as bytes: cluster home quotas limit both, and a
    single conda environment is on the order of 150,000 files against a typical
    500,000 limit. Byte-only accounting misses that entirely.

    Does not follow symlinks, so a ~/.conda/envs symlinked into project space
    is correctly reported as costing home nothing.
    """
    total = 0
    seen = 0
    try:
        for p in path.rglob("*"):
            if p.is_symlink():
                continue
            seen += 1
            if seen > cap_files:
                return total / 1e9, seen, True
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return 0.0, 0, False
    return total / 1e9, seen, False


#: A conda env is ~150k files; typical cluster home limits are 500k.
HOME_FILES_WARN = 40_000


def check_home_storage(hf_dest: Path | None = None,
                       site: Site | None = None) -> list[Problem]:
    """Caches and environments that quietly fill a quota-limited home.

    Clusters give home a small quota that counts *files* as well as bytes, and
    this workload is unusually good at exhausting both: the CUDA wheel set is
    several GB per build, and a conda environment is hundreds of thousands of
    files. The first symptom is usually something unrelated failing --

        fatal: could not create work tree dir 'binderforge': Disk quota exceeded

    -- which does not point at the cause at all.
    """
    out: list[Problem] = []
    home = Path.home()

    pip_cache = Path(os.environ.get("PIP_CACHE_DIR") or (home / ".cache" / "pip"))
    if pip_cache.is_dir() and home in pip_cache.parents:
        gb, files, _ = _dir_usage(pip_cache)
        if gb >= HOME_CACHE_WARN_GB or files >= HOME_FILES_WARN:
            out.append(Problem(
                f"pip's wheel cache is {gb:.1f} GB / {files:,} files inside your "
                f"home directory ({pip_cache}). The CUDA wheels are never reused.",
                "pip cache purge   # then keep it out of home:\n"
                '             export PIP_CACHE_DIR="${TMPDIR:-/tmp}/pip-cache-$USER"',
                fatal=False,
            ))

    hf = Path(os.environ.get("HF_HOME") or (home / ".cache" / "huggingface"))
    if hf.is_dir() and home in hf.parents:
        gb, files, _ = _dir_usage(hf)
        if gb >= HOME_CACHE_WARN_GB or files >= HOME_FILES_WARN:
            # Name the actual destination. "$PROJECT" is not a real variable,
            # and a fix you have to translate is a fix people skip.
            dest = Path(hf_dest) if hf_dest else None
            move = (f"mv {hf} {dest}" if dest
                    else "mv ~/.cache/huggingface <your project space>")
            out.append(Problem(
                f"the HuggingFace cache is {gb:.1f} GB / {files:,} files inside your "
                f"home directory ({hf}). ESMC and the critics are billions of "
                "parameters each.",
                "this is the DEFAULT HuggingFace location, separate from the one "
                "binderforge configures. Jobs already use "
                + (str(dest) if dest else "the configured path")
                + "; this copy is left over from interactive use.\n"
                f"             {move}\n"
                "           or simply delete it -- it re-downloads on demand:\n"
                f"             rm -rf {hf}",
                fatal=False,
            ))

    envs = home / ".conda" / "envs"
    if envs.is_dir() and not envs.is_symlink():
        gb, files, capped = _dir_usage(envs)
        size = f"{gb:.0f} GB / {files:,}{'+' if capped else ''} files"
        out.append(Problem(
            f"{envs} is a real directory, not a symlink, and holds {size}. "
            "Conda environments are large in BOTH bytes and file count, and "
            "cluster home quotas limit both.",
            _hinted("conda environments belong on project storage, with "
                    "~/.conda/envs a symlink to them. Check with `ls -l ~/.conda`; "
                    "if it is a real directory, move it to project storage and "
                    "symlink it back.", (site or Site()).storage_hint),
            fatal=False,
        ))

    # The checkout itself is small, but keeping work out of home is the habit
    # that prevents this, and run directories default to project already.
    here = Path.cwd()
    if home == here or home in here.parents:
        out.append(Problem(
            f"you are working inside your home directory ({here}).",
            "home has the tightest quota on the cluster, in bytes and in file "
            "count. Clone into project space instead:\n"
            "             cd ~/project && git clone <repo>",
            fatal=False,
        ))
    return out


def _same_fileset(a: Path, b: Path) -> bool:
    """Same st_dev means the same quota pool, symlinks resolved."""
    try:
        return a.resolve().stat().st_dev == b.resolve().stat().st_dev
    except OSError:
        return False


def check_root_fileset(s: Settings) -> list[Problem]:
    """The run root must not land on the home fileset.

    A site profile may default ``BINDERFORGE_PATHS_ROOT`` under ``~/project``
    (Bouchet's does), which relies on ``~/project`` being a symlink into project
    space -- the cluster convention. If it is a real directory instead, that
    path is *inside home*, and every run, every downloaded checkpoint and the
    AF3 weights are charged against the home quota. Home is the smallest fileset
    on the machine, so it fills, and the first symptom is usually an unrelated
    `git clone` failing.

    Comparing device numbers is the reliable test: it resolves symlinks and
    does not care what the path looks like.
    """
    home = Path.home()
    out: list[Problem] = []

    # All three derive from the run root, so all three inherit the same
    # assumption. Checking only the run root would leave the two largest
    # consumers -- model weights -- unexamined.
    # The suffix mirrors the defaults in PathSettings.__post_init__: both
    # caches sit under the run root, so the example path for each one has to
    # name its own subdirectory. Printing the bare run-root example for all
    # three would tell you to point the weights at the run root itself.
    for label, path, var, suffix in (
        ("run root", s.paths.root, "BINDERFORGE_PATHS_ROOT", ""),
        ("HuggingFace cache", s.paths.hf_home,
         "BINDERFORGE_PATHS_HF_HOME", "/models/hf"),
        ("AF3 weights", s.paths.af3_model_dir,
         "BINDERFORGE_PATHS_AF3_MODEL_DIR", "/models/af3"),
    ):
        d = Path(path).expanduser()
        if not d.exists() or d == home or not _same_fileset(d, home):
            continue
        gb, files, capped = _dir_usage(d)
        size = f"{gb:.0f} GB / {files:,}{'+' if capped else ''} files"
        out.append(Problem(
            f"the {label} ({d}) is on the SAME fileset as your home directory "
            f"and holds {size}. It is being charged against your home quota, "
            "which is the smallest on the cluster.",
            _hinted(f"the {label} belongs on project storage, not home. If "
                    "you reach project storage through a link such as "
                    "~/project, it must be a SYMLINK, not a real directory "
                    "inside home.",
                    s.site.storage_hint) + " "
            "Check it -- device numbers are the reliable test, since they "
            "resolve symlinks:\n"
            "             ls -ld ~/project && readlink -f ~/project\n"
            "             stat -c '%d %n' ~ ~/project\n"
            "           If identical, ~/project is a real directory inside home. "
            "Move its contents to real project space, then:\n"
            f"             export {var}="
            f"{(s.site.project_root_example or '<project storage>/binderforge')}"
            f"{suffix}",
        ))
    return out


def check_paths(s: Settings) -> list[Problem]:
    out: list[Problem] = check_root_fileset(s)
    for label, p in (("run root", s.paths.root), ("HF cache", s.paths.hf_home)):
        try:
            Path(p).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            out.append(Problem(f"cannot create {label} at {p}: {e}",
                               "check your quota and group permissions"))
            continue
        if "scratch" in str(p).lower():
            out.append(Problem(
                _hinted(f"{label} is under scratch ({p}); scratch is usually "
                        "purged on a timer, so nothing durable belongs there.",
                        s.site.scratch_note),
                "point BINDERFORGE_PATHS_ROOT at project space instead",
                fatal=False,
            ))
    return out


def check_provider(s: Settings, jobs_dir: Path) -> list[Problem]:
    """The provider named in settings must exist before any job is queued.

    Otherwise the first job to need software exits EX_CONFIG on a compute
    node, after its queue wait.
    """
    providers = jobs_dir / "providers"
    if not (providers / f"{s.cluster.provider}.sh").is_file():
        known = sorted(f.stem for f in providers.glob("*.sh")) if providers.is_dir() else []
        return [Problem(
            f"no provider '{s.cluster.provider}' in {providers}.",
            f"set BINDERFORGE_CLUSTER_PROVIDER to one of: {', '.join(known) or 'none found'} "
            "(see jobs/providers/README.md)")]
    if s.cluster.provider == "container":
        return _check_container_provider(s)
    return []


def _check_container_provider(s: Settings) -> list[Problem]:
    """What jobs/providers/container.sh would refuse, refused before the queue.

    Each of these is an exit from that provider on a compute node. They are the
    same conditions, in the same order, so `doctor` and the job agree about
    what a working container configuration is.
    """
    out: list[Problem] = []
    if s.design.env_mode != "apptainer":
        out.append(Problem(
            f"provider 'container' needs the design environment to be an image, "
            f"but design.env_mode is {s.design.env_mode!r}.",
            "set BINDERFORGE_DESIGN_ENV_MODE=apptainer and "
            "BINDERFORGE_DESIGN_SIF_PATH to the design image (containers/README.md).",
        ))
    # An explicit af3_exec wins over the image in the provider, so it does here.
    if not s.fold.af3_exec:
        if not s.fold.sif_path:
            out.append(Problem(
                "provider 'container' has no fold image to run AlphaFold 3 in.",
                "set BINDERFORGE_FOLD_SIF_PATH to the image built from "
                "containers/fold.Dockerfile, or BINDERFORGE_FOLD_AF3_EXEC to the "
                "command that runs AF3 at this site.",
            ))
        elif not Path(s.fold.sif_path).exists():
            out.append(Problem(
                f"fold image not found: {s.fold.sif_path}",
                "build it (containers/README.md), or `apptainer pull` it by digest.",
            ))
        # bf_run_af3 splits AF3_EXEC on whitespace, and the provider refuses
        # rather than build a line that would split wrongly. Say so now.
        spaced = [str(p) for p in (s.fold.sif_path, s.paths.af3_model_dir,
                                   s.paths.af3_db_dir)
                  if p is not None and any(c.isspace() for c in str(p))]
        if spaced:
            out.append(Problem(
                f"path(s) with whitespace cannot be passed through AF3_EXEC: {spaced}",
                "move them, or set BINDERFORGE_FOLD_AF3_EXEC to a wrapper script.",
            ))
    return out


def check_job_scripts(jobs_dir: Path, plan: Plan) -> list[Problem]:
    """The job scripts must exist and be readable before anything is queued.

    Checked here because the alternative is finding out from inside a Slurm
    wrapper, after the queue wait, with a one-line `Permission denied` and no
    indication of which file. Scripts are invoked through `bash`, so the
    executable bit is not required -- but a missing or unreadable file is
    still fatal, and a stripped bit is worth mentioning since it also breaks
    running them by hand.
    """
    from binderforge.stages import MODAL_DESIGN_SCRIPT, SCRIPTS

    jobs_dir = Path(jobs_dir)
    out: list[Problem] = []
    if not jobs_dir.is_dir():
        return [Problem(
            f"job script directory not found: {jobs_dir}",
            "run binderforge from a checkout, or set the jobs directory explicitly",
        )]

    needed = {SCRIPTS[s] for s in plan.stages}
    needed.add("_common.sh")
    if MODAL_DESIGN_SCRIPT in {p.name for p in jobs_dir.iterdir()}:
        needed.add(MODAL_DESIGN_SCRIPT)

    not_executable = []
    for name in sorted(needed):
        path = jobs_dir / name
        if not path.is_file():
            out.append(Problem(
                f"missing job script: {path}",
                "re-extract the release archive; downloading files one at a time "
                "loses both files and permissions",
            ))
            continue
        if not os.access(path, os.R_OK):
            out.append(Problem(f"job script not readable: {path}",
                               f"chmod u+r {path}"))
        elif not os.access(path, os.X_OK) and name != "_common.sh":
            not_executable.append(name)

    if not_executable:
        out.append(Problem(
            f"{len(not_executable)} job scripts are not executable "
            f"({', '.join(not_executable[:3])}"
            f"{'...' if len(not_executable) > 3 else ''}).",
            "binderforge run `bash <script>` so this is cosmetic, but you cannot "
            "run them by hand. Fix now:  binderforge doctor --fix\n"
            "           Fix permanently (otherwise it returns on every clone):\n"
            f"             cd {jobs_dir.parent} && git update-index --chmod=+x "
            "jobs/[0-9][0-9]_*.sh env/*.sh && git commit -m 'exec bit'",
            fatal=False,
        ))
    return out


def fix_job_script_modes(jobs_dir: Path) -> list[str]:
    """Restore the executable bit. Returns what changed.

    Not required -- job scripts are invoked through ``bash`` precisely so a
    stripped bit cannot cause a Permission denied hours into a queue -- but you
    want to be able to run them by hand while debugging.
    """
    jobs_dir = Path(jobs_dir)
    changed: list[str] = []
    if not jobs_dir.is_dir():
        return changed
    for path in sorted(jobs_dir.glob("[0-9][0-9]_*.sh")):
        mode = path.stat().st_mode & 0o777
        if not mode & stat.S_IXUSR:
            path.chmod(mode | 0o111)
            changed.append(f"chmod +x {path}")
    return changed


def check_layout(s: Settings, jobs_dir: Path | None) -> list[Problem]:
    """The code checkout and the data root must not be the same directory.

    They are easy to conflate: a typical data root ends in ``binderforge``
    (Bouchet's profile puts it in ``~/project``) and so does the repository, so
    "clone it into project space" lands one on top of the other.

    That is not merely untidy. ``.gitignore`` lists ``runs/``, ``models/`` and
    ``cache/``, and ``git clean -fdx`` removes *ignored* files -- so a single
    routine clean would delete the AF3 weights and every run in place.
    """
    out: list[Problem] = []
    if jobs_dir is None:
        return out
    repo = Path(jobs_dir).resolve().parent
    root = Path(s.paths.root).expanduser()
    try:
        root = root.resolve()
    except OSError:
        return out

    collision = repo == root or root in repo.parents or repo in root.parents
    if not collision:
        return out

    # Normally the data root is where it belongs and only the *code* has to
    # move, so the fix names that root to keep. But when the root is itself on
    # the home fileset, check_root_fileset has already said it must move, and
    # repeating it here as the path to keep contradicts that blocker.
    if _same_fileset(root, Path.home()):
        where = ("and set BINDERFORGE_PATHS_ROOT to project storage -- see "
                 "the home-fileset blocker above for the path.")
    else:
        where = ("and leave BINDERFORGE_PATHS_ROOT pointing at the data:\n"
                 f"             export BINDERFORGE_PATHS_ROOT={root}")
    out.append(Problem(
        f"the code checkout ({repo}) and the run data root ({root}) overlap.",
        "keep them apart -- `git clean -fdx` deletes ignored files, and "
        "runs/, models/ and cache/ are ignored:\n"
        "             git clone <repo> ~/project/code/binderforge\n"
        f"           {where}",
    ))
    return out


def check_scheduler(s: Settings, scheduler) -> list[Problem]:
    # Slurm's preflight mixes warnings with failures and marks neither, so its
    # failures are recognised by wording. A backend whose every finding means
    # the run cannot work says so with `preflight_is_fatal` instead, rather
    # than phrasing its messages to match these substrings.
    every_one_fatal = getattr(scheduler, "preflight_is_fatal", False)
    return [Problem(p, "see the message above",
                    fatal=every_one_fatal or "not found" in p or "account" in p)
            for p in scheduler.preflight()]


def check_concurrency_caps(s: Settings, plan: Plan, scheduler) -> list[Problem]:
    """Compare our concurrency caps against what the site actually allows.

    The caps in `settings.py` are ours, not the site's: `%8` on a fold array is
    a number someone chose. The site has real limits in its accounting
    database, and a submission that exceeds one is rejected or parked after
    everything has already been built. Reading them is cheap and asking is the
    only way to know, so `doctor` asks.

    Never fatal. A cap above the site's limit is not a broken run -- Slurm
    simply holds the surplus -- and a check that blocks work it needn't block
    is one people learn to bypass. It is also not a certainty: the limits come
    from `sacctmgr`, which reports nothing for a field a site never set, and
    nothing is reported as silence rather than as permission.
    """
    discover = getattr(scheduler, "limits", None)
    if discover is None:
        return []
    limits = discover()
    if limits is None or getattr(limits, "empty", True):
        return []

    out: list[Problem] = []
    where = ", ".join(limits.sources) or "the accounting database"

    # GPU concurrency: the two stages that ask for one. Which of them is live
    # depends on the plan, and reporting a cap for a stage that will not run
    # is noise.
    gpu_caps: list[tuple[str, int, str]] = []
    if plan.includes(Stage.DESIGN) and s.design.backend != "modal":
        gpu_caps.append(("design.max_concurrent", s.design.max_concurrent,
                         "BINDERFORGE_DESIGN_MAX_CONCURRENT"))
    if plan.includes(Stage.FOLD):
        gpu_caps.append(("fold.fold.max_concurrent", s.fold.fold.max_concurrent,
                         "BINDERFORGE_FOLD_FOLD_MAX_CONCURRENT"))
    if limits.max_gpus is not None:
        for label, value, var in gpu_caps:
            if value > limits.max_gpus:
                out.append(Problem(
                    f"{label} is {value}, but {where} allows "
                    f"{limits.max_gpus} GPU(s) at once. The surplus tasks will "
                    "queue rather than fail, so this costs wall-clock, not the "
                    "run.",
                    f"set {var}={limits.max_gpus} to make the cap match the "
                    "site, or leave it and let Slurm hold the rest.",
                    fatal=False))

    # Submission count. An array costs one submission to make but counts as one
    # job per task against MaxSubmitJobs, which is the limit a large screen
    # meets first.
    # screen_top and not --n: the design array is ceil(n / batch_size) tasks and
    # n is not known until a run is requested, while the fold array is
    # screen_top tasks and that IS a setting. The fold array is also the larger
    # of the two in every configuration we ship.
    if limits.max_submit is not None and plan.includes(Stage.FOLD):
        biggest = s.triage.screen_top
        if biggest > limits.max_submit:
            out.append(Problem(
                f"the fold array is up to {biggest} tasks, but {where} "
                f"allows {limits.max_submit} submitted job(s) -- Slurm counts "
                "an array task as a job, so sbatch will refuse the array "
                "outright rather than trim it.",
                f"lower --screen-top below {limits.max_submit}, or ask the "
                "site to raise MaxSubmitJobs.",
                fatal=False))
    return out


def check_kubernetes(s: Settings, plan: Plan) -> list[Problem]:
    """Settings that cannot work inside a pod, refused before anything queues.

    On Kubernetes the image IS the environment. A design stage told to
    activate conda, or a provider told to run `module load`, would fail on a
    GPU node after the scheduling wait.
    """
    out: list[Problem] = []
    # Only when design runs: a run from your own candidates never activates
    # the design environment, and refusing it over that would be wrong.
    if plan.includes(Stage.DESIGN) and s.design.env_mode != "none":
        out.append(Problem(
            f"design.env_mode is {s.design.env_mode!r}, but on Kubernetes the "
            "design image is the environment.",
            "set BINDERFORGE_DESIGN_ENV_MODE=none (docs/kubernetes.md)."))
    if s.cluster.provider != "path":
        out.append(Problem(
            f"cluster.provider is {s.cluster.provider!r}, but on Kubernetes every "
            "tool is already in the stage's image.",
            "set BINDERFORGE_CLUSTER_PROVIDER=path (docs/kubernetes.md)."))
    if bool(s.kubernetes.af3_db_pvc) and not s.paths.af3_db_dir:
        out.append(Problem(
            "kubernetes.af3_db_pvc is set but paths.af3_db_dir is not, so there "
            "is no path to mount the databases at.",
            "set BINDERFORGE_PATHS_AF3_DB_DIR to where stages should see them."))
    return out


def installed_esm_commit(env_prefix: Path) -> str | None:
    """Which esm commit a conda environment has, from pip's own record.

    A VCS install writes direct_url.json beside the package metadata; that is
    where `pip freeze` gets the "@ git+...@<sha>" it prints. Read rather than
    executed: asking the design environment's interpreter would mean running
    a second Python from a diagnostic.
    """
    import json as _json

    for info in sorted(Path(env_prefix).glob("lib/python3.*/site-packages/esm-*.dist-info")):
        direct = info / "direct_url.json"
        if direct.is_file():
            try:
                data = _json.loads(direct.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return None
            return (data.get("vcs_info") or {}).get("commit_id")
    return None


def check_design_env_pin(s: Settings) -> list[Problem]:
    """Warn when the design environment is not the one the repository pins.

    esm decides torch, xformers and triton, so its commit decides the whole
    environment. A cluster environment built from `esm@main` months ago can be
    a different stack entirely from the one the repository describes -- and
    nothing said so, because nothing compared them. This compares them.

    A warning, not a blocker: an environment built from a different commit may
    work perfectly well, and refusing to run over it would be wrong. What it
    must not do is go unnoticed.
    """
    pinned = _pinned_esm_commit()
    if pinned is None:
        return []
    for root in (Path.home() / ".conda" / "envs", Path.home() / "envs"):
        prefix = root / s.design.conda_env
        if not prefix.is_dir():
            continue
        found = installed_esm_commit(prefix)
        if found is None or found == pinned:
            return []
        return [Problem(
            f"the design environment {s.design.conda_env!r} has esm {found[:12]}, "
            f"but this checkout pins {pinned[:12]}.",
            "esm decides torch, xformers and triton, so the environment is a "
            "different stack from the one described here. Rebuild it "
            "(bash env/design_bouchet.sh, in a GPU job), or if that commit is "
            "the one you mean to use, move the pin in env/design_bouchet.sh, "
            "containers/images.lock.json and vendor/patches/manifest.json "
            "together and re-derive the patch series.",
            fatal=False,
        )]
    return []


def _pinned_esm_commit() -> str | None:
    import json as _json

    for rel in ("vendor/patches/manifest.json",):
        path = Path(__file__).resolve().parents[2] / rel
        if path.is_file():
            try:
                return _json.loads(path.read_text(encoding="utf-8"))["upstream"]["commit"]
            except (OSError, ValueError, KeyError):
                return None
    return None


def check_msa_db_version(s: Settings) -> list[Problem]:
    """Say when the MSA cache is keyed on a label nobody derives.

    With db_version "auto" and databases that cannot be walked from here, the
    key falls back to the bare string "auto" -- which never changes, so
    restaging the databases would not invalidate the cache. A warning: a run
    that only queues work does not need the databases mounted, and refusing
    to submit over it would be worse than saying so.
    """
    from binderforge.fold import db_fingerprint

    if s.fold.db_version != "auto":
        return []
    value, _ = db_fingerprint.resolve(s.fold.db_version, s.paths.af3_db_dir, None)
    if value != "auto":
        return []
    where = s.paths.af3_db_dir or "<unset>"
    return [Problem(
        f"the MSA cache cannot be keyed on the databases: {where} is not readable "
        "from here, so the key falls back to a constant and restaging the "
        "databases would not invalidate it.",
        "submit from somewhere the databases are mounted, or set "
        "BINDERFORGE_FOLD_DB_VERSION to a label you bump yourself.",
        fatal=False,
    )]


def check_af3_digest(s: Settings) -> list[Problem]:
    """Warn when the parameters are not ones this site has listed.

    A warning, never fatal: there is no published digest, two official
    variants exist, and an empty config/weights.sha256 is the shipped state
    -- in which case there is nothing to compare against and nothing is said.
    """
    known = weights.known_digests()
    if not known or s.paths.af3_model_dir is None:
        return []
    found = weights.describe(s.paths.af3_model_dir,
                             s.paths.cache_dir / "weights-digests.json", known)
    if found is None or found["known_as"] is not None:
        return []
    return [Problem(
        f"the AF3 parameters at {s.paths.af3_model_dir / found['file']} "
        f"({found['digest']}) are not among those listed in config/weights.sha256.",
        "if this copy is the one you meant to use, add its digest there "
        "(sha256sum af3.bin); otherwise point BINDERFORGE_PATHS_AF3_MODEL_DIR at it.",
        fatal=False,
    )]


def check_af3(s: Settings) -> list[Problem]:
    out: list[Problem] = []
    st = weights.locate(s.paths.af3_model_dir)
    if not st.present:
        out.extend(Problem(p, "see docs/installation.md section 3 for getting them, "
                              "then set BINDERFORGE_PATHS_AF3_MODEL_DIR") for p in st.problems)
    else:
        for p in st.problems:
            out.append(Problem(p, "see the message above", fatal=st.compressed))

    module = s.fold.af3_module if s.cluster.provider == "lmod" else ""
    db, how = lmod.find_db_dir(s.paths.af3_db_dir, module)
    if db is None and module:
        out.append(Problem(
            "AF3 genetic databases not found (tried the setting, $DB_DIR, and the "
            f"module system for {module}).",
            f"module load {module} && echo $DB_DIR, then set "
            "BINDERFORGE_PATHS_AF3_DB_DIR",
        ))
    elif db is None:
        out.append(Problem(
            "AF3 genetic databases not found (tried the setting and $DB_DIR; the "
            f"'{s.cluster.provider}' provider has no way to discover them).",
            "set BINDERFORGE_PATHS_AF3_DB_DIR to the staged databases",
        ))
    elif not Path(db).is_dir():
        out.append(Problem(f"AF3 database directory {db} (from {how}) does not exist.",
                           "check the path, or unset it to re-detect"))
    return out


def _hinted(base: str, hint: str) -> str:
    """A site-neutral message, with the site profile's wording appended."""
    return f"{base} {hint}" if hint else base


#: Mirrors the ``marker`` fields of vendor/patches/manifest.json, which is the
#: one authoritative enumeration of the vendored patch set. Kept here so an
#: install without the repository alongside still checks; tests/test_vendor.py
#: fails if the two disagree.
VENDOR_PATCH_MARKERS: tuple[int, ...] = (1, 2, 3, 4)
_VENDOR_MANIFEST = (Path(__file__).resolve().parents[2]
                    / "vendor" / "patches" / "manifest.json")


def vendor_patch_markers() -> tuple[int, ...]:
    """The BINDERFORGE PATCH numbers the shipped engine must carry."""
    try:
        data = json.loads(_VENDOR_MANIFEST.read_text(encoding="utf-8"))
        markers = tuple(p["marker"] for p in data["patches"] if p.get("marker"))
    except (OSError, ValueError, KeyError, TypeError):
        return VENDOR_PATCH_MARKERS
    return markers or VENDOR_PATCH_MARKERS


def check_design_engine() -> list[Problem]:
    """The design engine source must be present before any GPU is requested.

    This is a file stat on the login node. Skipping it costs a queue wait plus
    N array tasks that each die in seconds with the same import error, in a
    per-task log you have to go looking for.

    ``engine.py`` imports ``esmfold2`` lazily, so its absence is invisible
    until the worker runs -- which is why it has to be checked here.
    """
    out: list[Problem] = []
    engine_dir = Path(__file__).resolve().parent / "design"
    src = engine_dir / "esmfold2.py"

    if not src.exists():
        out.append(Problem(
            f"the design engine source is missing: {src}",
            "your checkout predates the vendored engine. Pull the latest "
            "revision, or copy the reference implementation there yourself "
            "(see docs/porting.md).",
        ))
        return out

    if src.stat().st_size < 10_000:
        out.append(Problem(
            f"{src} is only {src.stat().st_size} bytes, which is too small to "
            "be the design engine.",
            "re-fetch it; a truncated download or an LFS pointer looks like this",
        ))
        return out

    text = src.read_text(errors="replace")
    if "class ESMFold2Design" not in text:
        out.append(Problem(
            f"{src} does not define ESMFold2Design.",
            "the adapter in design/engine.py expects that class -- see "
            "docs/porting.md for the interface",
        ))
    missing = [n for n in vendor_patch_markers() if f"BINDERFORGE PATCH {n}" not in text]
    if missing:
        out.append(Problem(
            f"design engine is missing patch(es) {missing}.",
            "see docs/vendoring.md, or docs/porting.md if you replaced the engine "
            "with your own. Patch 3 (autocast around the fold call) is the "
            "one without which every design task dies in confidence_head with an "
            "addmm dtype mismatch.",
            fatal=3 in missing,
        ))
    return out


def check_design_env(s: Settings) -> list[Problem]:
    """The design environment is separate and cannot be imported from here."""
    out: list[Problem] = check_design_engine()
    if s.design.env_mode == "conda":
        # It cannot activate it, but we can see whether it exists.
        roots = [Path.home() / ".conda" / "envs", Path.home() / "envs"]
        found = any((r / s.design.conda_env).is_dir() for r in roots)
        if not found and shutil.which("conda"):
            out.append(Problem(
                f"conda environment {s.design.conda_env!r} not found under "
                f"{roots[0]}.",
                "bash env/design_bouchet.sh   (run it inside an interactive GPU job; "
                "flash-attn compiles from source and login nodes forbid that)",
            ))
    # SIM102 is suppressed: the env_mode chain dispatches, the inner test
    # validates.
    # Folding them together would merge those two jobs into one condition
    # and break the symmetry with the conda branch above.
    elif s.design.env_mode == "apptainer":  # noqa: SIM102
        if not s.design.sif_path or not Path(s.design.sif_path).exists():
            out.append(Problem(
                f"Apptainer image not found: {s.design.sif_path}",
                _hinted("build containers/design.Dockerfile and `apptainer pull` "
                        "it by digest (containers/README.md). env/design_apptainer.def "
                        "still builds one, but not reproducibly.", s.site.apptainer_note),
            ))
    return out


def run(s: Settings, plan: Plan, scheduler=None,
        jobs_dir: Path | None = None) -> list[Problem]:
    """All checks relevant to the stages that will actually run."""
    problems = (check_python_env() + check_home_storage(s.paths.hf_home, s.site)
                + check_paths(s))
    if jobs_dir is not None:
        problems += check_job_scripts(jobs_dir, plan)
        problems += check_provider(s, jobs_dir)
        problems += check_layout(s, jobs_dir)
    if scheduler is not None:
        problems += check_scheduler(s, scheduler)
        problems += check_concurrency_caps(s, plan, scheduler)
        if getattr(scheduler, "name", "") == "kubernetes":
            problems += check_kubernetes(s, plan)
    if plan.includes(Stage.DESIGN):
        # The engine source is needed on both backends; only the conda/apptainer
        # environment check is Slurm-specific.
        if s.design.backend == "modal":
            problems += check_design_engine()
        else:
            problems += check_design_env(s)
            problems += check_design_env_pin(s)
    needs_af3 = any(plan.includes(x) for x in (Stage.MSA, Stage.APO, Stage.PREPARE,
                                               Stage.FOLD, Stage.SCORE))
    if needs_af3:
        # An MSA-only run never loads the weights, so do not demand them.
        weights_needed = any(plan.includes(x) for x in (Stage.APO, Stage.FOLD))
        for p in check_af3(s):
            if not weights_needed and "af3.bin" in p.what:
                continue
            problems.append(p)
        if weights_needed:
            problems += check_af3_digest(s)
        if plan.includes(Stage.MSA):
            problems += check_msa_db_version(s)
    return problems


def fatal(problems: list[Problem]) -> list[Problem]:
    return [p for p in problems if p.fatal]
