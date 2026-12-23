# Thin wrappers over the commands CI runs, so "what does CI do" has one answer.
# Every target works on a login node with only the core environment present.

.DEFAULT_GOAL := help
.PHONY: help install lint typecheck test test-unit test-all layout containers check docs-links schema clean

help:  ## Show this help
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
	  | awk -F':.*?## ' '{printf "  %-12s %s\n", $$1, $$2}'

install:  ## Editable install with dev and parquet extras
	python -m pip install -e '.[dev,parquet]'

lint:  ## ruff, pinned to the version CI uses
	ruff check src tests

typecheck:  ## mypy, non-strict -- 17 known errors, not yet clean
	@echo 'mypy reports 17 pre-existing errors, almost all Optional handling'
	@echo 'that needs a behaviour decision per call site. Not a regression.'
	mypy src

test:  ## Default suite (slow tests gated out)
	python -m pytest -q

test-unit:  ## Unit tests only -- seconds, for the inner loop
	python -m pytest -q -m unit

test-all:  ## Everything CI runs, slow tests included
	python -m pytest -q --runslow --durations=15

layout:  ## Repository invariants: basenames, torch rule, vendored engine, schemas
	python tests/test_repo_invariants.py

schema:  ## Regenerate the checked-in JSON Schemas (site profiles, run manifests)
	python -c "import json; from binderforge.settings import site_profile_schema as s; \
	  open('config/sites/site-profile.schema.json', 'w', newline='\\n').write(json.dumps(s(), indent=2) + '\\n')"
	python -c "import json; from binderforge.manifest import json_schema as s; \
	  open('config/schemas/manifest.schema.json', 'w', newline='\\n').write(json.dumps(s(), indent=2) + '\\n')"
	python -c "import json; from binderforge.records import SCHEMAS, json_schema; \
	  [open('config/schemas/' + n, 'w', newline='\\n').write(json.dumps(json_schema(n), indent=2) + '\\n') for n in SCHEMAS]"

docs-links:  ## Offline link check over the Markdown
	lychee --offline --config lychee.toml '**/*.md'

containers:  ## Container definitions match containers/images.lock.json (no runtime needed)
	bash scripts/containers.sh --check

check: lint layout test  ## What a PR must pass before review

clean:  ## Remove build and test caches (never touches runs/ or models/)
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
