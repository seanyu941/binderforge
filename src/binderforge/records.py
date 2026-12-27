"""The shapes of the files a run is made of, checked when they are written.

A run directory is a set of hand-offs between stages that never import each
other: ``target.json`` (every stage), ``design/plan.json`` (stage 3 sizes its
array from it), ``screen/candidates.json`` (array task N folds entry N), and
the three ``.env`` contracts the job scripts read. The manifest already has a
model (manifest.py). These are the rest of the plan's enumerated schemas.

Each record is a pydantic model that forbids unknown keys, and checks the
invariants the readers silently rely on -- not just that the fields exist:

* a design plan's task ids are 0..n-1, no gaps, because the Slurm array is
  sized from ``n_tasks`` and task N looks itself up by id;
* a screen ledger's ``array_index`` equals its position, because array task N
  folds entry N, and its candidate ids are unique, because every join is on
  them;
* a target's ``length`` and ``crc64`` agree with its sequence.

The writers call ``check_*`` before writing, so a record that would break a
later stage fails at the stage that made it, with the reason. JSON Schemas
are generated into config/schemas/ (``make schema``) for anything outside
Python that reads a run; tests fail if a checked-in copy is stale.

Readers are not changed: a run written before this must still be readable.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ------------------------------------------------------------- target.json --

class TargetRecord(_Strict):
    id: str
    label: str
    sequence: str
    source: str
    pdb_id: str | None = None
    entity_id: int | None = None
    uniprot: str | None = None
    organism: str | None = None
    residue_range: list[int] | None = None
    hotspots: list[str] = []
    n_entities: int | None = None
    description: str | None = None
    source_url: str | None = None
    source_revision: str | None = None
    source_revision_date: str | None = None
    retrieved_at: str | None = None
    length: int
    crc64: str

    @model_validator(mode="after")
    def _agrees_with_its_sequence(self) -> TargetRecord:
        from binderforge.seqio import crc64

        if self.length != len(self.sequence):
            raise ValueError(f"length {self.length} but the sequence has "
                             f"{len(self.sequence)} residues")
        if self.crc64 != crc64(self.sequence):
            raise ValueError("crc64 does not match the sequence")
        if self.residue_range is not None and len(self.residue_range) != 2:
            raise ValueError("residue_range must be [first, last]")
        return self


# -------------------------------------------------------- design/plan.json --

class DesignTaskRecord(_Strict):
    task_id: int
    seed: int
    prompt: str
    scaffold_canonical: str
    is_antibody: bool
    batch_size: int


class DesignPlanRecord(_Strict):
    run_id: str
    target_id: str
    scaffold_canonical: str
    created_at: str
    n_requested: int
    n_tasks: int
    n_designs: int
    tasks: list[DesignTaskRecord]

    @model_validator(mode="after")
    def _sizes_the_array_it_claims_to(self) -> DesignPlanRecord:
        ids = [t.task_id for t in self.tasks]
        if ids != list(range(len(ids))):
            raise ValueError(
                "task ids must be 0..n-1 in order: the Slurm array is sized from "
                f"n_tasks and task N finds itself by id (got {ids[:10]}...)")
        if self.n_tasks != len(self.tasks):
            raise ValueError(f"n_tasks {self.n_tasks} but {len(self.tasks)} tasks")
        if self.n_designs != sum(t.batch_size for t in self.tasks):
            raise ValueError("n_designs is not the sum of the tasks' batch sizes")
        if any(t.batch_size < 1 for t in self.tasks):
            raise ValueError("every task must design at least one binder")
        return self


# --------------------------------------------------- screen/candidates.json --

class CandidateRecord(_Strict):
    array_index: int
    candidate_id: str
    sequence: str
    source: str
    seed: int | None = None
    task_id: int | None = None
    design_score: float | None = None
    is_antibody: bool = False
    control_of: str | None = None


class ScreenLedgerRecord(_Strict):
    run_id: str
    target_id: str
    created_at: str
    n: int
    entries: list[CandidateRecord]

    @model_validator(mode="after")
    def _index_is_position_and_ids_are_unique(self) -> ScreenLedgerRecord:
        idx = [e.array_index for e in self.entries]
        if idx != list(range(len(idx))):
            raise ValueError("array_index must equal each entry's position: array "
                             "task N folds entry N")
        if self.n != len(self.entries):
            raise ValueError(f"n {self.n} but {len(self.entries)} entries")
        ids = [e.candidate_id for e in self.entries]
        if len(set(ids)) != len(ids):
            raise ValueError("candidate ids must be unique: every join is on them")
        # Imported here, not at module level: this module is the schema for the
        # run directory and deliberately depends on nothing that reads it.
        from binderforge.ledger import SOURCES

        if any(e.source not in SOURCES for e in self.entries):
            raise ValueError(f"source must be one of {', '.join(SOURCES)}")
        return self


# --------------------------------------------------------- .env contracts --
# Values are written as text (runs.write_env_file), so the models say which
# KEYS a contract has. A key that is missing makes a job script fall back to a
# default nobody chose; an extra one is a typo nothing reads.

Scalar = str | int | float | bool


class _Common(_Strict):
    BINDERFORGE_RUN_ID: Scalar
    BINDERFORGE_RUN_DIR: Scalar
    BINDERFORGE_TARGET_JSON: Scalar
    BINDERFORGE_PYTHON: Scalar
    BF_PROVIDER: Scalar
    BF_SRUN: Scalar


class _Af3(_Strict):
    AF3_MODULE: Scalar
    AF3_EXEC: Scalar
    FOLD_SIF: Scalar
    AF3_MODEL_DIR: Scalar
    AF3_DB_DIR: Scalar


class RunEnv(_Common, _Af3):
    MSA_DB_VERSION: Scalar
    MSA_CACHE_DIR: Scalar
    MSA_CACHE_LINK: Scalar
    MSA_DATA_JSON: Scalar


class DesignEnv(_Common):
    DESIGN_PLAN_JSON: Scalar
    DESIGN_BACKEND: Scalar
    DESIGN_ENV_MODE: Scalar
    DESIGN_CONDA_ENV: Scalar
    DESIGN_SIF: Scalar
    DESIGN_STEPS: Scalar
    DESIGN_LEARNING_RATE: Scalar
    DESIGN_COMPILE: Scalar
    DESIGN_DETERMINISTIC: Scalar
    DESIGN_SCALING_CRITICS: Scalar
    DESIGN_ENGINE: Scalar
    HF_HOME: Scalar
    MODAL_APP_NAME: Scalar
    MODAL_CLS_NAME: Scalar
    MODAL_ENVIRONMENT_NAME: Scalar
    SCREEN_TOP: Scalar
    N_CONTROLS: Scalar
    N_KNOWN: Scalar


class ScreenEnv(_Common, _Af3):
    CANDIDATES_DIR: Scalar
    SCREEN_LEDGER: Scalar
    SCREEN_TOP: Scalar
    HAVE_DESIGN: Scalar


CONTRACTS: dict[str, type[_Strict]] = {
    "run.env": RunEnv, "design.env": DesignEnv, "screen.env": ScreenEnv,
}

#: Every record with a generated schema, by the file name it is written to.
SCHEMAS: dict[str, type[_Strict]] = {
    "target.schema.json": TargetRecord,
    "design-plan.schema.json": DesignPlanRecord,
    "screen-ledger.schema.json": ScreenLedgerRecord,
    "run-env.schema.json": RunEnv,
    "design-env.schema.json": DesignEnv,
    "screen-env.schema.json": ScreenEnv,
}


def check(model: type[_Strict], data: dict[str, Any]) -> dict[str, Any]:
    """Raise pydantic.ValidationError unless ``data`` is a valid ``model``.

    Returns ``data`` itself, so checking changes nothing that is written.
    """
    model.model_validate(data)
    return data


def check_contract(name: str, values: dict[str, Any]) -> dict[str, Any]:
    return check(CONTRACTS[name], values)


def json_schema(filename: str) -> dict[str, Any]:
    schema = SCHEMAS[filename].model_json_schema()
    schema["$id"] = f"https://github.com/seanyu941/binderforge/config/schemas/{filename}"
    schema["description"] = ("binderforge run record. Generated from "
                             "src/binderforge/records.py; do not edit by hand.")
    return schema
