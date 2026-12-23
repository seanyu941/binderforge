"""The shape of a run's manifest.json, checked every time it is written.

The manifest is the record of what a run was: what it was asked to do, with
which settings, and -- since schema version 1 -- what produced it
(``provenance``). It was a dict assembled in pipeline.py and nothing checked
it; a misspelt key, or a field that silently stopped being written, would
only surface when someone tried to compare two runs.

Now it is a pydantic model that forbids unknown keys, validated in the two
places it is written (``pipeline.submit`` and ``RunDir.update_manifest``).
``config/schemas/manifest.schema.json`` is generated from it, for anything
outside Python that reads manifests; ``tests/test_provenance.py`` fails if the
checked-in copy is stale.

A manifest of an older schema version -- or none, from before versioning --
is not validated: those runs exist, and updating one must not fail because
the schema has moved on since it was written. Bump ``SCHEMA_VERSION``
whenever a field is added, removed or changes meaning, and say what changed
in CHANGELOG.md.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

#: 1: first versioned manifest; adds ``provenance``.
#: 2: ``provenance.weights`` -- the AF3 parameters a run used, by digest.
#: 3: ``provenance.msa_databases`` -- what the MSA cache keyed on.
#: 4: ``provenance.deterministic`` -- whether the run demanded repeatability.
SCHEMA_VERSION = 4


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Binderforge(_Strict):
    version: str
    installed_version: str


class Git(_Strict):
    commit: str
    dirty: bool | None
    source: str


class Python(_Strict):
    version: str
    implementation: str


class Platform(_Strict):
    system: str
    machine: str


class Weights(_Strict):
    file: str
    bytes: int
    digest: str
    known_as: str | None


class Deterministic(_Strict):
    requested: bool
    cublas_workspace_config: str | None
    note: str


class MsaDatabases(_Strict):
    value: str
    n_files: int
    n_dirs: int = 0
    total_bytes: int
    seconds: float
    db_dir: str


class Provenance(_Strict):
    binderforge: Binderforge
    git: Git
    image: str | None
    python: Python
    platform: Platform
    packages: dict[str, str]
    locks: dict[str, str]
    weights: dict[str, Weights | None]
    #: None when the databases were not visible from where the run was
    #: submitted, or when the site names its own db_version label.
    msa_databases: MsaDatabases | None = None
    deterministic: Deterministic | None = None


class Manifest(_Strict):
    schema_version: int
    run_id: str
    created_at: str
    updated_at: str | None = None
    target: dict[str, Any]
    scaffold: str | None
    n_designs: int
    screen_top: int
    stages: list[str]
    skipped: dict[str, str]
    design_backend: str
    scheduler: str
    settings: dict[str, Any]
    notes: str | None
    provenance: Provenance
    jobs: dict[str, str] = {}


def validate(data: dict[str, Any]) -> dict[str, Any]:
    """Raise pydantic.ValidationError unless ``data`` is a valid manifest.

    Only a manifest of the CURRENT schema version is checked. An older one --
    including the unversioned manifests from before schema version 1 -- was
    valid when it was written and is left as it is, so updating an old run
    cannot fail because the schema has moved on since. Returns ``data``
    itself, not a re-serialisation, so validating changes nothing written.
    """
    if data.get("schema_version") != SCHEMA_VERSION:
        return data
    Manifest.model_validate(data)
    return data


def json_schema() -> dict[str, Any]:
    schema = Manifest.model_json_schema()
    schema["$id"] = "https://github.com/seanyu941/binderforge/config/schemas/manifest.schema.json"
    schema["description"] = (
        f"binderforge run manifest, schema_version {SCHEMA_VERSION}. Generated "
        "from src/binderforge/manifest.py; do not edit by hand."
    )
    return schema
