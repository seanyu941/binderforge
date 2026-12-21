"""End-to-end: a whole run through the local scheduler with stub stages.

The GPU work is stubbed -- there is no AF3 and no ESMFold2 here -- but every
contract, ledger, path, dependency and marker file in between is the real
thing. This is the test that would catch a stage writing where the next stage
does not look.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from _platform import requires_posix_shell, sh_path
from binderforge import ids, runs
from binderforge.api import Service
from binderforge.fold import screening
from binderforge.ledger import DesignPlan, ScreenLedger
from binderforge.schedulers.local_sched import LocalScheduler
from binderforge.settings import Settings
from binderforge.targets.resolver import Target

# Every test here drives LocalScheduler, which runs each stage as
# `bash <script>` by design (local_sched.py:57-59).
pytestmark = [pytest.mark.integration, requires_posix_shell]

SRC = str(Path(__file__).resolve().parent.parent / "src")

#: `sys.executable` as a word the stage stubs' shell will resolve. The stubs
#: below are bash, and a Windows interpreter path interpolated into a shell
#: word loses its backslashes to escape processing -- every stage log then
#: reads `C:Usersseanyanaconda3python.exe: command not found`. The Python-side
#: subprocess calls keep the native `sys.executable`: CreateProcess cannot
#: resolve the shell's spelling.
SH_PYTHON = sh_path(sys.executable)

TARGET = Target(id="rcsb:1mkc:1", label="1mkc", sequence="MKTVRQERLK" * 12,
                source="RCSB 1mkc", pdb_id="1mkc", entity_id=1)


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/bin/bash\nset -euo pipefail\n" + body)
    path.chmod(0o755)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A jobs/ directory of stubs that behave like the real stages."""
    monkeypatch.setenv("BINDERFORGE_PATHS_ROOT", str(tmp_path / "forge"))
    monkeypatch.setenv("PYTHONPATH", SRC)
    jobs = tmp_path / "jobs"
    jobs.mkdir()

    # stage 1: pretend AF3 produced an MSA document
    _stub(jobs / "01_msa.sbatch", f"""
RUN_DIR="$1"
mkdir -p "$RUN_DIR/msa/$(basename "$RUN_DIR")" "$RUN_DIR/input"
{SH_PYTHON} -m binderforge.fold.msa_cli input --run-dir "$RUN_DIR" > "$RUN_DIR/input/target.json"
{SH_PYTHON} - "$RUN_DIR" <<'PY'
import json, sys
from pathlib import Path
rd = Path(sys.argv[1]); rid = rd.name
doc = json.loads((rd / "input" / "target.json").read_text())
doc["sequences"][0]["protein"]["unpairedMsa"] = ">q\\n" + doc["sequences"][0]["protein"]["sequence"] + "\\n"
doc["sequences"][0]["protein"]["pairedMsa"] = ""
doc["sequences"][0]["protein"]["templates"] = []
out = rd / "msa" / rid
out.mkdir(parents=True, exist_ok=True)
(out / f"{{rid}}_data.json").write_text(json.dumps(doc))
PY
mkdir -p "$RUN_DIR/status"; date -Is > "$RUN_DIR/status/msa.ok"
""")

    # stage 3: write a task parquet exactly as the real worker would
    _stub(jobs / "03_design_array.sbatch", f"""
RUN_DIR="$1"
{SH_PYTHON} - "$RUN_DIR" "${{SLURM_ARRAY_TASK_ID:-0}}" <<'PY'
import sys
from pathlib import Path
import pandas as pd
from binderforge import ids, runs
from binderforge.ledger import DesignPlan
rd_path = Path(sys.argv[1]); task_id = int(sys.argv[2])
rd = runs.RunDir(run_id=rd_path.name, path=rd_path)
plan = DesignPlan.read(rd.design_plan_path)
task = plan.task(task_id)
rows = []
for i in range(task.batch_size):
    cid = ids.new_candidate_id(plan.run_id, task.seed, i)
    seq = "DDEECCGGAA" * 6
    for critic, iptm, proxy in [("ESMFold2-Cutoff2025", 0.9 - 0.01 * (task.seed * 10 + i), None),
                                ("ESMFold2-Fast-base300M", None, 0.8 - 0.01 * (task.seed * 10 + i))]:
        rows.append(dict(candidate_id=cid, binder_sequence=seq, is_antibody=task.is_antibody,
                         seed=task.seed, task_id=task_id, critic_name=critic,
                         iptm=iptm, distogram_iptm_proxy=proxy,
                         cdr_distogram_iptm_proxy=proxy))
pd.DataFrame(rows).to_parquet(rd.task_parquet(task_id), index=False)
PY
mkdir -p "$RUN_DIR/status"; date -Is > "$RUN_DIR/status/design.ok"
""")

    _stub(jobs / "04_triage.sbatch",
          f'RUN_DIR="$1"\n{SH_PYTHON} -m binderforge.design.triage_cli --run-dir "$RUN_DIR"\n'
          'mkdir -p "$RUN_DIR/status"; date -Is > "$RUN_DIR/status/triage.ok"\n')

    _stub(jobs / "05_prepare_screen.sbatch",
          f'RUN_DIR="$1"\n{SH_PYTHON} -m binderforge.fold.screen_cli materialize --run-dir "$RUN_DIR"\n'
          'mkdir -p "$RUN_DIR/status"; date -Is > "$RUN_DIR/status/prepare.ok"\n')

    # stage 6: pretend AF3 folded each complex
    _stub(jobs / "06_fold_array.sbatch", f"""
RUN_DIR="$1"
JOB_JSON="$({SH_PYTHON} -m binderforge.fold.screen_cli path --run-dir "$RUN_DIR" --index "${{SLURM_ARRAY_TASK_ID:-0}}")"
{SH_PYTHON} - "$RUN_DIR" "$JOB_JSON" "${{SLURM_ARRAY_TASK_ID:-0}}" <<'PY'
import json, sys
from pathlib import Path
rd, job_json, idx = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
cid = json.loads(job_json.read_text())["name"]
out = rd / "fold" / cid
out.mkdir(parents=True, exist_ok=True)
(out / f"{{cid}}_summary_confidences.json").write_text(json.dumps({{
    "ranking_score": 0.9 - idx * 0.05,
    "iptm": 0.7, "ptm": 0.8, "has_clash": False, "fraction_disordered": 0.1,
    "chain_pair_iptm": [[0.9, 0.85 - idx * 0.03], [0.85 - idx * 0.03, 0.9]],
    "chain_pair_pae_min": [[0.5, 1.2 + idx * 0.1], [1.2 + idx * 0.1, 0.5]],
}}))
PY
mkdir -p "$RUN_DIR/status"; date -Is > "$RUN_DIR/status/fold.ok"
""")

    _stub(jobs / "07_score.sbatch",
          f'RUN_DIR="$1"\n{SH_PYTHON} -m binderforge.fold.score_cli --run-dir "$RUN_DIR"\n'
          'mkdir -p "$RUN_DIR/status"; date -Is > "$RUN_DIR/status/score.ok"\n')

    for extra in ("02_apo_predict.sbatch", "03_design_modal.sbatch"):
        _stub(jobs / extra, 'true\n')

    return jobs


def _run(repo, **kw):
    svc = Service(settings=Settings.load(), jobs_dir=repo, scheduler_name="local")
    svc._scheduler = LocalScheduler
    kw.setdefault("target", "1mkc=" + TARGET.sequence)
    kw.setdefault("scaffold", "60aa minibinder")
    kw.setdefault("n", 12)
    kw.setdefault("screen_top", 5)
    kw.setdefault("batch_size", 4)
    kw.setdefault("skip_preflight", True)
    return svc.create_run(**kw)


def test_full_pipeline_end_to_end(repo):
    result = _run(repo)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)

    # every stage ran and succeeded
    assert rd.all_states() == {
        "msa": "ok", "design": "ok", "triage": "ok",
        "prepare": "ok", "fold": "ok", "score": "ok",
    }, rd.all_states()

    # the funnel narrowed
    plan = DesignPlan.read(rd.design_plan_path)
    assert plan.n_designs == 12 and plan.n_tasks == 3
    led = ScreenLedger.read(rd.screen_ledger_path)
    assert led.n == 5, "screen_top must cap what reaches AF3"

    # results exist and are ranked
    scores = pd.read_csv(rd.results_dir / "scores.csv")
    assert len(scores) == 5
    assert scores.interface_iptm.is_monotonic_decreasing
    assert scores.candidate_id.is_unique

    report = json.loads((rd.results_dir / "report.json").read_text())
    assert report["n_scored"] == 5 and report["n_failed"] == 0
    assert report["sort_by"] == "interface_iptm"


def test_identity_survives_every_hand_off(repo):
    """candidate_id must be the same string in the parquet, the FASTA, the
    complex JSON, the AF3 output path and scores.csv."""
    result = _run(repo)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)

    led = ScreenLedger.read(rd.screen_ledger_path)
    chosen = {c.candidate_id for c in led.entries}

    from binderforge import seqio
    fasta_ids = {r.id for r in seqio.read_fasta_dir(rd.candidates_dir)}
    assert fasta_ids == chosen

    json_names = {json.loads(p.read_text())["name"]
                  for p in (rd.path / "screen" / "jobs").glob("*.json")}
    assert json_names == chosen

    scored = set(pd.read_csv(rd.results_dir / "scores.csv").candidate_id)
    assert scored == chosen

    for cid in chosen:
        parsed = ids.parse_candidate_id(cid)
        assert parsed["rand"] == ids.run_suffix(result.run_id)


def test_array_index_maps_to_the_right_candidate(repo):
    result = _run(repo)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    led = ScreenLedger.read(rd.screen_ledger_path)
    for i, cand in enumerate(led.entries):
        path = screening.job_path(rd.path, i)
        assert json.loads(path.read_text())["name"] == cand.candidate_id


def test_complex_json_has_blank_binder_msa(repo):
    """Under --norun_data_pipeline AF3 rejects a chain with no MSA fields, so
    they must be present and empty rather than absent."""
    result = _run(repo)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    job = next(iter((rd.path / "screen" / "jobs").glob("*.json")), None)
    assert job is not None, "no complex JSON was written to screen/jobs"
    doc = json.loads(job.read_text())
    binder = doc["sequences"][1]["protein"]
    assert binder["id"] == "B"
    assert binder["unpairedMsa"] == "" and binder["pairedMsa"] == ""
    assert binder["templates"] == []
    target = doc["sequences"][0]["protein"]
    assert target["id"] == "A" and target["unpairedMsa"], "target keeps its MSA"


def test_dead_design_task_is_reported_not_hidden(repo):
    """A task that produces nothing must show up in the triage summary."""
    svc = Service(settings=Settings.load(), jobs_dir=repo, scheduler_name="local")
    sched = LocalScheduler()
    svc._scheduler = lambda: sched
    # Make task 1 fail by pointing the design stub at a bad task id.
    result = svc.create_run(target="1mkc=" + TARGET.sequence, scaffold="60aa minibinder",
                            n=12, screen_top=5, batch_size=4, stop_after="design",
                            skip_preflight=True)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    rd.task_parquet(1).unlink()

    out = subprocess.run(
        [sys.executable, "-m", "binderforge.design.triage_cli", "--run-dir", str(rd.path)],
        capture_output=True, text=True, env={**os.environ, "PYTHONPATH": SRC},
    )
    assert out.returncode == 0, out.stderr
    summary = json.loads((rd.results_dir / "triage_summary.json").read_text())
    assert summary["dead_tasks"] == [1]
    assert summary["n_designs_found"] == 8
    assert summary["n_designs_expected"] == 12


def test_byo_candidates_end_to_end(repo, tmp_path):
    cdir = tmp_path / "mine"
    cdir.mkdir()
    (cdir / "a.fasta").write_text(">my_binder_1\nDDEECCGGAA\n>my_binder_2\nEEDDCCGGAA\n")
    result = _run(repo, candidates_dir=str(cdir), scaffold=None)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    assert "design" not in rd.all_states() and "triage" not in rd.all_states()
    scores = pd.read_csv(rd.results_dir / "scores.csv")
    assert set(scores.candidate_id) == {"my_binder_1", "my_binder_2"}
    assert (scores.source == "byo").all()


def test_stop_after_triage(repo):
    result = _run(repo, stop_after="triage")
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    # MSA is still queued: --stop-after trims the tail but validation is still on,
    # so the alignment the fold half would need is not cancelled.
    assert set(rd.all_states()) == {"msa", "design", "triage"}
    assert (rd.results_dir / "design_triage.csv").exists()
    assert not (rd.results_dir / "scores.csv").exists()


def test_msa_cache_makes_a_second_run_a_copy(repo):
    from binderforge.fold import msa_cache

    first = _run(repo, stop_after="triage")
    rd1 = runs.RunDir(run_id=first.run_id, path=first.run_dir)
    env = runs.read_env_file(rd1.run_env)
    cache_dir = Path(env["MSA_CACHE_DIR"])
    key = msa_cache.key_for([TARGET.sequence], env["MSA_DB_VERSION"])
    msa_cache.store(cache_dir, key, rd1.path / "msa")

    second = _run(repo, stop_after="triage")
    rd2 = runs.RunDir(run_id=second.run_id, path=second.run_dir)
    restored = msa_cache.restore(cache_dir, key, rd2.path / "msa2")
    assert any(restored.rglob("*_data.json"))
    assert msa_cache.entry(cache_dir, key).complete


def test_run_status_reports_progress(repo):
    result = _run(repo)
    svc = Service(settings=Settings.load(), jobs_dir=repo, scheduler_name="local")
    out = svc.run_status(result.run_id)
    assert out["states"]["score"] == "ok"
    assert out["screen"]["n_candidates"] == 5
    assert out["report"]["n_scored"] == 5
    json.dumps(out, default=str)


def test_results_are_readable_through_the_service(repo):
    result = _run(repo)
    svc = Service(settings=Settings.load(), jobs_dir=repo, scheduler_name="local")
    out = svc.run_results(result.run_id, top=3)
    assert out["n"] == 5 and len(out["rows"]) == 3
    assert out["rows"][0]["interface_iptm"] >= out["rows"][-1]["interface_iptm"]


def test_no_stray_files_and_outputs_are_aggregated(repo):
    """YCRC asks users to avoid thousands of files; design output is per-task."""
    result = _run(repo, n=40, batch_size=10, screen_top=5)
    rd = runs.RunDir(run_id=result.run_id, path=result.run_dir)
    task_files = list((rd.path / "design" / "tasks").glob("*.parquet"))
    assert len(task_files) == 4, "one parquet per array task, not per design"
    fasta_files = list(rd.candidates_dir.glob("*.fasta"))
    assert len(fasta_files) == 1, "candidates are chunked, not one file each"
