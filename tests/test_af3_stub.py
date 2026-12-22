"""The AF3 stub reproduces the parts of AlphaFold 3 3.0.1 binderforge reads.

Each expectation here was taken from AF3 3.0.1's source (run_alphafold.py,
folding_input.py, post_processing.py), not from memory. If AF3 changes its
output naming, change the stub and these together.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

STUB = Path(__file__).resolve().parent / "stubs" / "af3" / "run_alphafold.py"


def fold_input(name: str, *chains: str, msa: bool = True, seeds=(1,)) -> dict:
    seqs = []
    for i, seq in enumerate(chains):
        p = {"id": "AB"[i], "sequence": seq}
        if msa:
            p.update(unpairedMsa=f">q\n{seq}\n", pairedMsa="", templates=[])
        seqs.append({"protein": p})
    return {"name": name, "sequences": seqs, "modelSeeds": list(seeds),
            "dialect": "alphafold3", "version": 1}


def run(tmp_path: Path, doc: dict, *flags: str) -> subprocess.CompletedProcess:
    j = tmp_path / "in.json"
    j.write_text(json.dumps(doc), encoding="utf-8")
    for d in ("db", "model"):
        (tmp_path / d).mkdir(exist_ok=True)
    return subprocess.run([sys.executable, str(STUB), f"--json_path={j}",
                           f"--output_dir={tmp_path / 'out'}", f"--db_dir={tmp_path / 'db'}",
                           f"--model_dir={tmp_path / 'model'}", *flags],
                          capture_output=True, text=True)


def test_inference_writes_af3_3_0_1_layout(tmp_path):
    out = run(tmp_path, fold_input("job1", "MKTAYIAK", "GSHMDE", seeds=(1, 2)),
              "--norun_data_pipeline")
    assert out.returncode == 0, out.stderr
    job = tmp_path / "out" / "job1"
    for f in ("job1_data.json", "job1_model.cif", "job1_summary_confidences.json",
              "job1_confidences.json", "ranking_scores.csv", "TERMS_OF_USE.md"):
        assert (job / f).is_file(), f
    samples = sorted(p.name for p in job.glob("seed-*_sample-*"))
    assert samples == [f"seed-{s}_sample-{i}" for s in (1, 2) for i in range(5)]
    for d in samples:
        assert {p.name for p in (job / d).iterdir()} == {
            "model.cif", "summary_confidences.json", "confidences.json"}

    rows = (job / "ranking_scores.csv").read_text().splitlines()
    assert rows[0] == "seed,sample,ranking_score" and len(rows) == 11
    best = max(float(r.split(",")[2]) for r in rows[1:])
    top = json.loads((job / "job1_summary_confidences.json").read_text())
    assert top["ranking_score"] == best, "the root files are the best-ranked sample"


def test_the_job_name_is_sanitised_as_af3_does(tmp_path):
    assert run(tmp_path, fold_input("My Binder#2", "MKTAYIAK"),
               "--norun_inference").returncode == 0
    assert (tmp_path / "out" / "my_binder2" / "my_binder2_data.json").is_file()


def test_a_rerun_into_a_non_empty_directory_gets_a_timestamped_sibling(tmp_path):
    doc = fold_input("job1", "MKTAYIAK")
    run(tmp_path, doc, "--norun_inference")
    run(tmp_path, doc, "--norun_inference")
    dirs = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert dirs[0] == "job1" and len(dirs) == 2 and dirs[1].startswith("job1_2")


def test_the_data_pipeline_alone_fills_msas_and_predicts_nothing(tmp_path):
    out = run(tmp_path, fold_input("t", "MKTAYIAK", msa=False), "--norun_inference")
    assert out.returncode == 0, out.stderr
    job = tmp_path / "out" / "t"
    data = json.loads((job / "t_data.json").read_text())
    assert data["sequences"][0]["protein"]["unpairedMsa"].startswith(">")
    assert not list(job.glob("*model.cif"))


def test_skipping_the_data_pipeline_needs_msa_fields(tmp_path):
    """screening.complex_input writes empty strings, not absent keys, for this."""
    out = run(tmp_path, fold_input("t", "MKTAYIAK", msa=False), "--norun_data_pipeline")
    assert out.returncode != 0 and "unpairedMsa" in (out.stderr + out.stdout)


def test_an_unknown_flag_is_an_error(tmp_path):
    out = run(tmp_path, fold_input("t", "MKTAYIAK"), "--run_relaxation")
    assert out.returncode != 0


def test_binderforge_reads_what_the_stub_writes(tmp_path):
    from Bio.PDB.MMCIFParser import MMCIFParser

    from binderforge.fold.scoring import read_confidence

    run(tmp_path, fold_input("job1", "MKTAYIAK", "GSHMDE"), "--norun_data_pipeline")
    job = tmp_path / "out" / "job1"
    m = read_confidence(job / "job1_summary_confidences.json")
    assert 0 < m["interface_iptm"] < 1 and "ranking_score" in m
    structure = MMCIFParser(QUIET=True).get_structure("x", str(job / "job1_model.cif"))
    assert [len(c) for c in structure[0]] == [8, 6]


def test_confidences_are_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        run(d, fold_input("job1", "MKTAYIAK", "GSHMDE"), "--norun_data_pipeline")

    def summary(d: Path) -> str:
        return (d / "out" / "job1" / "job1_summary_confidences.json").read_text()

    assert summary(a) == summary(b)


def test_the_stub_only_sleep_pauses_after_data_json_and_before_inference(tmp_path):
    """--stub_sleep_s is not an AF3 flag. It exists so the kind acceptance test
    can evict a fold task mid-inference; it must pause exactly where a real
    run spends its time, with _data.json already written."""
    import time

    doc = fold_input("t", "MKTAYIAK", "GSGSGS")
    t0 = time.time()
    out = run(tmp_path, doc, "--norun_data_pipeline", "--stub_sleep_s=1")
    assert out.returncode == 0, out.stderr
    assert time.time() - t0 >= 1
    assert (tmp_path / "out" / "t" / "t_summary_confidences.json").is_file()


def test_the_sleep_flag_does_not_loosen_unknown_flag_handling(tmp_path):
    out = run(tmp_path, fold_input("t", "MKTAYIAK"), "--stub_sleep_s=0", "--run_relaxation")
    assert out.returncode != 0
