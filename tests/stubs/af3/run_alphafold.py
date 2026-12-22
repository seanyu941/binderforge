#!/usr/bin/env python3
"""A stand-in for AlphaFold 3's run_alphafold.py, for tests and dry pilots.

It predicts nothing. It reproduces what binderforge depends on in AF3 3.0.1,
read from that version's source rather than remembered:

* flags: --json_path, --output_dir, --db_dir, --model_dir,
  --[no]run_data_pipeline, --[no]run_inference, --num_diffusion_samples;
  an unknown flag is an error, as in AF3;
* the output directory is <output_dir>/<sanitised job name>, where the name
  is lowercased, spaces become "_", and only [a-z0-9_.-] survive; if that
  directory exists and is non-empty, a "_YYYYmmdd_HHMMSS" suffix is added;
* <name>_data.json is written on every run;
* inference writes seed-<s>_sample-<i>/{model.cif, summary_confidences.json,
  confidences.json} per sample, and the best sample again at the root as
  <name>_model.cif etc., plus ranking_scores.csv and TERMS_OF_USE.md;
* under --norun_data_pipeline, a protein chain without unpairedMsa,
  pairedMsa and templates is rejected, as AF3 rejects it.

One flag is NOT AlphaFold 3's: --stub_sleep_s=N pauses before inference
writes anything, so a test can stop a fold task while it is genuinely running
(scripts/kind-acceptance.sh evicts one). Named so it cannot be mistaken for a
real flag; AF3 would reject it, and the stub accepts nothing else AF3 lacks.

Confidences are deterministic functions of the sequences, seed and sample,
so a run is reproducible and different candidates rank differently.
Standard library only: it must run in whatever Python a job has.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
import string
import sys

ALLOWED = set(string.ascii_lowercase + string.digits + "_-.")


def sanitised_name(name: str) -> str:
    """AF3 3.0.1 folding_input.Input.sanitised_name()."""
    return "".join(c for c in name.lower().replace(" ", "_") if c in ALLOWED)


def parse_flags(argv: list[str]) -> dict:
    flags = {"run_data_pipeline": True, "run_inference": True,
             "num_diffusion_samples": 5, "stub_sleep_s": 0}
    valued = {"json_path", "output_dir", "db_dir", "model_dir",
              "num_diffusion_samples", "stub_sleep_s"}
    booleans = {"run_data_pipeline", "run_inference"}
    for arg in argv:
        if not arg.startswith("--"):
            raise SystemExit(f"FATAL Flags parsing error: unexpected argument {arg!r}")
        key, eq, value = arg[2:].partition("=")
        if key in booleans and not eq:
            flags[key] = True
        elif key.startswith("no") and key[2:] in booleans and not eq:
            flags[key[2:]] = False
        elif key in booleans:
            flags[key] = value.lower() in ("1", "true")
        elif key in valued and eq:
            flags[key] = (int(value) if key in ("num_diffusion_samples", "stub_sleep_s")
                          else value)
        else:
            raise SystemExit(f"FATAL Flags parsing error: Unknown command line flag {key!r}")
    for required in ("json_path", "output_dir"):
        if not flags.get(required):
            raise SystemExit(f"FATAL Flags parsing error: --{required} must be set")
    if not (flags["run_data_pipeline"] or flags["run_inference"]):
        raise SystemExit("At least one of --run_inference or --run_data_pipeline must be set")
    return flags


def unit(*parts: object) -> float:
    """A stable number in [0, 1) from its inputs."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def proteins(doc: dict) -> list[dict]:
    return [e["protein"] for e in doc.get("sequences", []) if "protein" in e]


def mmcif(name: str, chains: list[dict]) -> str:
    """A minimal, parseable mmCIF: one CA per residue, along a line."""
    # label_alt_id and pdbx_formal_charge are not decoration: Biopython's
    # MMCIFParser raises KeyError without the former, so a file lacking them
    # is not a structure any standard tool can open.
    columns = ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id",
               "label_comp_id", "label_asym_id", "label_entity_id", "label_seq_id",
               "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
               "B_iso_or_equiv", "pdbx_formal_charge", "auth_seq_id", "auth_comp_id",
               "auth_asym_id", "auth_atom_id", "pdbx_PDB_model_num")
    lines = [f"data_{name}", "#", "loop_", *[f"_atom_site.{k}" for k in columns]]
    serial = 0
    for c, chain in enumerate(chains):
        for i, _ in enumerate(chain["sequence"], 1):
            serial += 1
            lines.append(
                f"ATOM {serial} C CA . ALA {chain['id']} {c + 1} {i} ? "
                f"{3.8 * i:.3f} {10.0 * c:.3f} 0.000 1.00 70.00 ? "
                f"{i} ALA {chain['id']} CA 1")
    return "\n".join(lines) + "\n#\n"


def summary(chains: list[dict], seed: int, sample: int) -> dict:
    key = [c["sequence"] for c in chains]
    n = len(chains)
    pair = [[round(0.3 + 0.6 * unit(key, seed, sample, i, j), 4) for j in range(n)]
            for i in range(n)]
    iptm = round(sum(pair[i][j] for i in range(n) for j in range(n) if i != j)
                 / max(1, n * (n - 1)), 4) if n > 1 else None
    ptm = round(0.4 + 0.5 * unit(key, seed, sample, "ptm"), 4)
    ranking = round(0.8 * (iptm if iptm is not None else ptm) + 0.2 * ptm, 4)
    return {
        "chain_iptm": [round(sum(r) / n, 4) for r in pair] if n > 1 else [None],
        "chain_pair_iptm": pair,
        "chain_pair_pae_min": [[round(1 + 20 * unit(key, seed, sample, "pae", i, j), 2)
                                for j in range(n)] for i in range(n)],
        "chain_ptm": [ptm] * n,
        "fraction_disordered": round(0.2 * unit(key, seed, sample, "dis"), 4),
        "has_clash": 0.0,
        "iptm": iptm,
        "num_recycles": 10.0,
        "ptm": ptm,
        "ranking_score": ranking,
    }


def main(argv: list[str]) -> int:
    flags = parse_flags(argv)
    with open(flags["json_path"], encoding="utf-8") as fh:
        doc = json.load(fh)
    if doc.get("dialect") != "alphafold3" or not doc.get("name"):
        raise SystemExit("input is not an alphafold3-dialect fold input with a name")
    chains = proteins(doc)
    if not chains:
        raise SystemExit("Fold input has no chains.")

    if flags["run_data_pipeline"]:
        db = flags.get("db_dir")
        if not db or not os.path.isdir(db):
            raise SystemExit(f"data pipeline needs --db_dir to exist: {db!r}")
        for c in chains:
            c.setdefault("unpairedMsa", f">query\n{c['sequence']}\n")
            c.setdefault("pairedMsa", "")
            c.setdefault("templates", [])
    else:
        for c in chains:
            missing = [k for k in ("unpairedMsa", "pairedMsa", "templates") if c.get(k) is None]
            if missing:
                raise SystemExit(f"chain {c.get('id')}: {missing} must be set when the "
                                 "data pipeline is skipped")

    name = sanitised_name(doc["name"])
    out = os.path.join(flags["output_dir"], name)
    if os.path.exists(out) and os.listdir(out):
        out = f"{out}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"{name}_data.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2)

    if not flags["run_inference"]:
        return 0
    # Here, after _data.json and before any inference output, is where a real
    # AF3 job spends its time -- so it is where a stopped task really stops,
    # leaving this non-empty directory behind for its rerun to find.
    if flags["stub_sleep_s"]:
        import time
        time.sleep(flags["stub_sleep_s"])
    model = flags.get("model_dir")
    if not model or not os.path.isdir(model):
        raise SystemExit(f"inference needs --model_dir to exist: {model!r}")

    scores, best = [], None
    for seed in doc.get("modelSeeds") or [1]:
        for sample in range(flags["num_diffusion_samples"]):
            s = summary(chains, seed, sample)
            d = os.path.join(out, f"seed-{seed}_sample-{sample}")
            write_sample(d, "", s, chains)
            scores.append((seed, sample, s["ranking_score"]))
            if best is None or s["ranking_score"] > best["ranking_score"]:
                best = s
    write_sample(out, f"{name}_", best, chains)
    with open(os.path.join(out, "ranking_scores.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "sample", "ranking_score"])
        w.writerows(scores)
    with open(os.path.join(out, "TERMS_OF_USE.md"), "w", encoding="utf-8") as fh:
        fh.write("Output of a test stub. Not an AlphaFold 3 prediction.\n")
    return 0


def write_sample(directory: str, prefix: str, s: dict, chains: list[dict]) -> None:
    os.makedirs(directory, exist_ok=True)
    with open(os.path.join(directory, f"{prefix}model.cif"), "w", encoding="utf-8") as fh:
        fh.write(mmcif(prefix.rstrip("_") or "sample", chains))
    with open(os.path.join(directory, f"{prefix}summary_confidences.json"), "w",
              encoding="utf-8") as fh:
        json.dump(s, fh, indent=1)
    with open(os.path.join(directory, f"{prefix}confidences.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"atom_plddts": [70.0] * sum(len(c["sequence"]) for c in chains)}, fh)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
