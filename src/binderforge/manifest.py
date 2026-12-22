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

A manifest written before schema version 1 has no ``schema_version`` and is
not validated: those runs exist, and updating one must not fail because it
predates this. Bump ``SCHEMA_VERSION`` whenever a field is added, removed or
changes meaning, and say what changed in CHANGELOG.md.
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

#: 1: first versioned manifest; adds ``provenance``.
SCHEMA_VERSION = 1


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


class Provenance(_Strict):
    binderforge: Binderforge
    git: Git
    image: str | None
    python: Python
    platform: Platform
    packages: dict[str, str]
    locks: dict[str, str]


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

    Pre-versioned manifests pass through untouched (see the module docstring).
    Returns ``data`` itself, not a re-serialisation, so validating changes
    nothing that is written.
    """
    if "schema_version" not in data:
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
