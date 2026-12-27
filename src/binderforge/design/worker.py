"""Stage 3 entrypoint. Runs on a GPU node, inside the design environment.

Module-scope ``import torch`` is permitted only in
``src/binderforge/design/esmfold2.py``; imports inside functions are
unrestricted. This module does not import torch at all -- it reaches the
engine through ``binderforge.design.engine``, which keeps its own torch
imports inside functions. That is what makes
``python -m binderforge.design.worker --help`` work on a login node.

The heavy lifting is your ESMFold2/ESMC optimisation loop, which lives in
``binderforge.design.engine`` -- see docs/porting.md. This module owns
everything around it: reading the contract, picking the right task from the
ledger, aggregating output, and writing exactly one parquet and one tarball
per array task rather than thousands of small files.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tarfile
import time
from pathlib import Path

from binderforge import ids, runs
from binderforge.ledger import DesignPlan
from binderforge.targets.resolver import Target


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one design array task.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--dry-run", action="store_true",
                   help="Resolve the task and exit without loading any model.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_dir = Path(args.run_dir)
    rd = runs.RunDir(run_id=run_dir.name, path=run_dir)

    plan = DesignPlan.read(rd.design_plan_path)
    task = plan.task(args.task_id)
    target = Target.read(rd.target_path)
    env = runs.read_env_file(rd.design_env)

    print(f"[worker] run={plan.run_id} task={task.task_id} seed={task.seed} "
          f"batch={task.batch_size} scaffold={task.scaffold_canonical}", flush=True)
    print(f"[worker] target={target.label} ({target.length} aa)", flush=True)

    if args.dry_run:
        print(json.dumps({"task": task.to_dict(), "target_id": target.id}, indent=2))
        return 0

    # Prove the parquet writer works BEFORE spending model-loading time and a
    # design loop on it. This is the pyarrow/libstdc++ trap: pyarrow imports
    # fine on its own, but importing torch first pulls the system
    # libstdc++.so.6 into the process, and pyarrow's extension then fails
    # against it. Discovering that after 150 optimisation steps loses the work.
    _check_output_writable()

    # Before the engine loads: seeding after a model has initialised its
    # weights would seed nothing that mattered.
    if env.get("DESIGN_DETERMINISTIC") == "1":
        from binderforge.design import determinism

        report = determinism.enable(task.seed)
        print(f"[worker] deterministic: {json.dumps(report)}", flush=True)

    t0 = time.time()
    engine = _load_engine(env)
    print(f"[worker] models loaded in {time.time() - t0:.0f}s", flush=True)

    t1 = time.time()
    results = engine.design(
        target_sequence=target.sequence,
        binder_prompt=task.prompt,
        is_antibody=task.is_antibody,
        seed=task.seed,
        batch_size=task.batch_size,
        hotspots=list(target.hotspots) or None,
    )
    print(f"[worker] designed {task.batch_size} in {time.time() - t1:.0f}s", flush=True)

    n_rows, n_structs = write_task_output(rd, plan.run_id, task, results)
    print(json.dumps({
        "task_id": task.task_id, "rows": n_rows, "structures": n_structs,
        "load_seconds": round(t1 - t0, 1), "design_seconds": round(time.time() - t1, 1),
    }, indent=2), flush=True)
    return 0


def _check_output_writable() -> None:
    """Import pyarrow the way the writer will, and explain any failure."""
    try:
        import pyarrow  # noqa: F401
    except ImportError as e:
        msg = str(e)
        hint = (
            "conda install -c conda-forge pyarrow   (never pip: the PyPI wheel "
            "links against the system libstdc++)"
        )
        if "GLIBCXX" in msg or "libstdc++" in msg:
            hint = (
                "the system libstdc++ is being used instead of the environment's. "
                "Put conda's first:\n"
                "      export LD_LIBRARY_PATH=\"$CONDA_PREFIX/lib:$LD_LIBRARY_PATH\"\n"
                "  env/design_bouchet.sh installs an activate.d hook that does "
                "this; rebuild the environment, or add the line above.\n"
                "  (It only fails once torch has been imported: torch loads the "
                "system libstdc++ first, and the linker then reuses it.)"
            )
        raise SystemExit(
            f"[worker] cannot import pyarrow, so task output could not be "
            f"written:\n    {msg}\n  fix: {hint}"
        ) from e


def _engine_kwargs(env: dict[str, str]) -> dict:
    """The engine's construction keywords, read from the contract.

    Shared by the real engine and any stand-in, so a stand-in is driven by the
    same contract values and cannot quietly honour a different set.
    """
    return {
        "steps": int(env.get("DESIGN_STEPS", "150") or 150),
        "learning_rate": float(env.get("DESIGN_LEARNING_RATE", "0.1") or 0.1),
        "compile_model": env.get("DESIGN_COMPILE", "0") == "1",
        "use_scaling_critics": env.get("DESIGN_SCALING_CRITICS", "1") == "1",
    }


def _engine_from_file(path: str):
    """Load a ``DesignEngine`` class from a Python file named by DESIGN_ENGINE.

    A path rather than a dotted name, for the same reason ``AF3_EXEC`` is a
    path: the stand-in is deliberately not installed, and making it importable
    would mean putting test fixtures (or a site's private loop) on the package
    path. The file is executed under a private module name so it cannot shadow
    an installed module of the same name.
    """
    import importlib.util

    file = Path(path).expanduser()
    if not file.is_file():
        raise SystemExit(
            f"[worker] DESIGN_ENGINE names {file}, which is not a file.\n"
            "  It must be a Python file exposing a DesignEngine class with the "
            "same interface as binderforge/design/engine.py.\n"
            "  Leave BINDERFORGE_DESIGN_ENGINE_PATH unset to use the vendored "
            "ESMFold2 engine."
        )
    spec = importlib.util.spec_from_file_location("binderforge_design_engine_plugin", file)
    if spec is None or spec.loader is None:
        raise SystemExit(f"[worker] DESIGN_ENGINE at {file} could not be loaded as Python.")
    module = importlib.util.module_from_spec(spec)
    # Registered before execution: a module that imports itself, or whose own
    # dataclasses resolve by name, needs to find itself in sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    engine = getattr(module, "DesignEngine", None)
    if engine is None:
        raise SystemExit(
            f"[worker] DESIGN_ENGINE at {file} defines no DesignEngine class."
        )
    return engine


def _load_engine(env: dict[str, str]):
    """Import and construct the design engine. Torch enters here and nowhere else."""
    plugin = (env.get("DESIGN_ENGINE") or "").strip()
    if plugin:
        print(f"[worker] DESIGN_ENGINE={plugin} (not the vendored engine)", flush=True)
        return _engine_from_file(plugin)(**_engine_kwargs(env)).load()

    from binderforge.design.engine import DesignEngine, DesignEngineNotInstalled

    try:
        return DesignEngine(**_engine_kwargs(env)).load()
    except DesignEngineNotInstalled as e:
        raise SystemExit(str(e)) from e


def write_task_output(rd: runs.RunDir, run_id: str, task, results) -> tuple[int, int]:
    """One parquet and one tarball per ARRAY TASK.

    Not per candidate: YCRC asks users to avoid workflows that create thousands
    of files on the shared filesystem, and a 500-design run writing a structure
    and a table each would produce exactly that.

    Each member is named for the format the engine actually produced, so a
    reader never has to guess: ``<candidate_id>.cif`` for mmCIF, which is what
    AlphaFold 3 writes for the same complex downstream, and ``.pdb`` only when
    the engine could offer nothing better.
    """
    import pandas as pd

    rows: list[dict] = []
    structures: dict[str, str] = {}

    for index, design in enumerate(results):
        cid = ids.new_candidate_id(run_id, task.seed, index)
        seq = design["binder_sequence"]
        text, fmt = _structure_of(design)
        if text:
            structures[f"{cid}.{_EXTENSION.get(fmt or '', 'pdb')}"] = text
        for critic in design.get("critics", []):
            rows.append({
                "candidate_id": cid,
                "binder_sequence": seq,
                "target_sequence": design.get("target_sequence"),
                "is_antibody": bool(task.is_antibody),
                "seed": task.seed,
                "task_id": task.task_id,
                "scaffold_canonical": task.scaffold_canonical,
                **{k: _to_python(v) for k, v in critic.items()},
            })

    df = pd.DataFrame(rows)
    # Each file is written beside its final name and renamed into place, so it
    # is either absent or complete. A task stopped mid-write -- preempted and
    # requeued, or out of time -- must not leave a truncated parquet for its
    # rerun or for triage to read. The parquet goes last, so wherever it
    # exists the tarball beside it is complete too.
    if structures:
        with _atomic(rd.task_structures(task.task_id)) as tmp, \
                tarfile.open(tmp, "w:gz") as tar:
            for name, text in structures.items():
                data = text.encode()
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    with _atomic(rd.task_parquet(task.task_id)) as tmp:
        df.to_parquet(tmp, index=False)
    return len(df), len(structures)


#: Format name -> archive member extension. ``.cif`` rather than ``.mmcif``
#: because that is what AlphaFold 3 names its own models, and a run should not
#: spell the same format two ways.
_EXTENSION = {"mmcif": "cif", "pdb": "pdb"}


def _structure_of(design: dict) -> tuple[str | None, str | None]:
    """The design's structure text and its format.

    ``pdb`` is the pre-mmCIF spelling of this field. It is still read, because
    docs/porting.md published it as the interface a third-party engine has to
    present and a plugin written against it should not silently stop producing
    structures -- it reports no format, so it is taken as PDB, which is what it
    always was.
    """
    text = design.get("structure")
    if text:
        return text, design.get("structure_format") or "pdb"
    legacy = design.get("pdb")
    return (legacy, "pdb") if legacy else (None, None)


@contextlib.contextmanager
def _atomic(path: Path):
    """Yield a temporary path beside `path`; rename it into place on success.

    Beside, not in /tmp: rename is atomic only within one filesystem. The
    name carries the pid so a rerun never adopts a dead attempt's half-file,
    and a failure removes it rather than leaving litter in the run directory.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _to_python(value):
    """Coerce tensors to something parquet accepts.

    NumPy has no bfloat16, so ``.numpy()`` on a bf16 tensor raises
    ``Got unsupported ScalarType BFloat16``. The engine should call ``.float()``
    first, but one missed conversion should not lose a finished GPU job at the
    write step.
    """
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        try:
            v = value.detach().float().cpu()
            return v.item() if v.numel() == 1 else v.numpy().tolist()
        except Exception:
            return None
    return value


if __name__ == "__main__":
    sys.exit(main())
