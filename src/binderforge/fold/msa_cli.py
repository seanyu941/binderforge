"""Stage 1 helper: MSA cache key, AF3 input JSON, store/restore.

Four subcommands, each a pure function of the run directory, because the job
script calls them at different points and must not carry state between them.

The cache exists because an alignment depends only on the sequence and the
database version -- not on the user, the run, or the PDB id. Key by
sha256(sorted(sequences) + db_version) and a repeat lookup becomes a two-second
link instead of a multi-hour job. Writes are atomic with a DONE marker written
last, so a concurrent reader sees either nothing or a complete entry.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from binderforge import ids, runs
from binderforge.fold import msa_cache
from binderforge.targets.resolver import Target


def cache_key(target: Target, db_version: str) -> str:
    return ids.content_key([target.sequence], db_version)


def af3_input(target: Target, run_id: str, seeds: list[int] | None = None) -> dict:
    """The AF3 input JSON for the target alone.

    ``name`` is the run id on purpose: AF3 derives its output directory from
    this field, so making it the run id makes stage 1's output path
    deterministic and stages 2/5 can be *told* where to look instead of
    globbing for "the most recent" anything.
    """
    return {
        "name": run_id,
        "modelSeeds": seeds or [1],
        "sequences": [{"protein": {"id": "A", "sequence": target.sequence}}],
        "dialect": "alphafold3",
        "version": 1,
    }


def _rd(run_dir: str) -> runs.RunDir:
    p = Path(run_dir)
    return runs.RunDir(run_id=p.name, path=p)


def _ctx(run_dir: str) -> tuple[runs.RunDir, Target, dict[str, str]]:
    rd = _rd(run_dir)
    return rd, Target.read(rd.target_path), runs.read_env_file(rd.run_env)


def store(rd: runs.RunDir, cache_dir: Path, key: str) -> Path:
    return msa_cache.store(cache_dir, key, rd.path / "msa").path


def restore(rd: runs.RunDir, cache_dir: Path, key: str, *, link: bool = True) -> Path:
    return msa_cache.restore(cache_dir, key, rd.path / "msa", link=link)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MSA cache and AF3 input helpers.")
    ap.add_argument("command", choices=["key", "input", "store", "restore"])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--key", default=None)
    args = ap.parse_args(argv)

    rd, target, env = _ctx(args.run_dir)
    key = args.key or cache_key(target, env.get("MSA_DB_VERSION", "unknown"))
    cache_dir = Path(env.get("MSA_CACHE_DIR") or (rd.path / "_cache"))

    if args.command == "key":
        print(key)
    elif args.command == "input":
        (rd.path / "input").mkdir(parents=True, exist_ok=True)
        print(json.dumps(af3_input(target, rd.run_id), indent=2))
    elif args.command == "store":
        print(store(rd, cache_dir, key))
    elif args.command == "restore":
        # Absent from an older run's contract, the default is the one the
        # setting has: link.
        print(restore(rd, cache_dir, key,
                      link=env.get("MSA_CACHE_LINK", "1") != "0"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
