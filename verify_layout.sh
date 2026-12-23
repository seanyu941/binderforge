#!/bin/bash
# Confirm the repo layout is intact before installing.
#
# Two things this catches that a human review misses:
#   1. A file saved to the wrong directory. Several files are named
#      __init__.py and downloading them one at a time can overwrite one with
#      another.
#   2. Two files sharing a basename. That is banned here: copying a file into
#      the wrong package would silently shadow the other, and the resulting
#      AttributeError points at the importing file rather than the broken one.
cd "$(dirname "$0")"
fail=0

required=(
  pyproject.toml README.md LICENSE NOTICE CITATION.cff verify_layout.sh
  jobs/_common.sh jobs/01_msa.sh jobs/02_apo_predict.sh
  jobs/03_design_array.sh jobs/03_design_modal.sh jobs/04_triage.sh
  jobs/05_prepare_screen.sh jobs/06_fold_array.sh jobs/07_score.sh
  env/design_bouchet.sh env/design_apptainer.def env/migrate_home_to_project.sh
  containers/core.Dockerfile containers/design.Dockerfile containers/fold.Dockerfile
  containers/images.lock.json containers/README.md
  scripts/containers.sh scripts/resolve_digest.py
  docs/installation.md docs/usage.md docs/configuration.md
  docs/architecture.md docs/design-engine.md docs/troubleshooting.md
  docs/hpc.md docs/modal.md docs/sites/yale-bouchet.md
  src/binderforge/__init__.py src/binderforge/errors.py src/binderforge/ids.py
  src/binderforge/settings.py src/binderforge/runs.py src/binderforge/ledger.py
  src/binderforge/seqio.py src/binderforge/stages.py src/binderforge/pipeline.py
  src/binderforge/preflight.py src/binderforge/units.py
  src/binderforge/provenance.py src/binderforge/manifest.py
  uv.lock config/schemas/manifest.schema.json config/weights.sha256
  src/binderforge/records.py config/schemas/target.schema.json
  src/binderforge/fold/db_fingerprint.py src/binderforge/accounting.py
  src/binderforge/design/determinism.py
  src/binderforge/schedulers/__init__.py src/binderforge/schedulers/protocol.py
  src/binderforge/schedulers/slurm_sched.py src/binderforge/schedulers/local_sched.py
  src/binderforge/schedulers/k8s_sched.py src/binderforge/schedulers/k8s_controller.py
  docs/kubernetes.md deploy/kubernetes/kustomization.yaml scripts/kind-acceptance.sh
  src/binderforge/targets/__init__.py src/binderforge/targets/aliases.py
  src/binderforge/targets/rcsb_client.py src/binderforge/targets/resolver.py
  src/binderforge/design/__init__.py src/binderforge/design/scaffold.py
  src/binderforge/design/planner.py src/binderforge/design/triage.py
  src/binderforge/design/emit.py src/binderforge/design/worker.py
  src/binderforge/design/engine.py src/binderforge/design/esmfold2.py
  src/binderforge/design/triage_cli.py src/binderforge/design/modal_proxy.py
  src/binderforge/fold/__init__.py src/binderforge/fold/weights.py
  src/binderforge/fold/lmod.py src/binderforge/fold/msa_cache.py
  src/binderforge/fold/msa_cli.py src/binderforge/fold/screening.py
  src/binderforge/fold/screen_cli.py src/binderforge/fold/scoring.py
  src/binderforge/fold/score_cli.py
  src/binderforge/cli/__init__.py src/binderforge/cli/app.py
  src/binderforge/cli/cmd_run.py src/binderforge/cli/cmd_status.py
  src/binderforge/cli/cmd_doctor.py src/binderforge/cli/cmd_inspect.py
  src/binderforge/api/__init__.py src/binderforge/api/service.py
)
for f in "${required[@]}"; do
  [[ -f "$f" ]] || { echo "MISSING: $f"; fail=1; }
done

# No two files may share a basename. The rule is about files that can SHADOW
# one another -- a module copied into the wrong package is imported in place of
# the other and the AttributeError points at the wrong file. Two exceptions,
# both structural and neither shadowable: __init__.py, which every package
# needs, and a directory's README.md, which nothing imports and whose being in
# the wrong directory is plain to see.
dupes=$(find src jobs env docs containers scripts -type f -not -path '*/__pycache__/*' \
             -not -name '*.pyc' -printf '%f\n' 2>/dev/null \
        | grep -vE '^(__init__\.py|README\.md)$' | sort | uniq -d)
if [[ -n "$dupes" ]]; then
  echo "DUPLICATE BASENAMES (banned in this repo):"; echo "$dupes"; fail=1
fi

# Each __init__.py must be the right one.
head -1 src/binderforge/__init__.py 2>/dev/null | grep -q "de novo binder generation" \
  || { echo "WRONG CONTENT: src/binderforge/__init__.py"; fail=1; }

# The vendored file must keep its upstream copyright notice (MIT requires it)
# and must be exactly the pinned baseline plus the recorded patches. The patch
# set is enumerated once, in vendor/patches/manifest.json; this does not count.
grep -q "Chan Zuckerberg Biohub" src/binderforge/design/esmfold2.py \
  || { echo "MISSING ATTRIBUTION in design/esmfold2.py -- the MIT licence requires it"; fail=1; }
bash scripts/vendor.sh --check >/dev/null \
  || { echo "design/esmfold2.py is not baseline + patches -- run scripts/vendor.sh --check (see docs/vendoring.md)"; fail=1; }

# Container bases pinned by digest, pinned versions in step with the lock, and
# no AlphaFold 3 parameters in any layer. Enumerated once, in
# containers/images.lock.json; this does not re-count it. Needs no runtime.
bash scripts/containers.sh --check >/dev/null \
  || { echo "container definitions do not match containers/images.lock.json -- run scripts/containers.sh --check (see containers/README.md)"; fail=1; }
grep -q "^COMPILE = False" src/binderforge/design/esmfold2.py \
  || { echo "design/esmfold2.py: COMPILE must default to False"; fail=1; }
# ^import at line start only: the docstring legitimately mentions the removal.
grep -qE "^(import|from) modal" src/binderforge/design/esmfold2.py \
  && { echo "design/esmfold2.py still imports modal; the Modal section must be removed"; fail=1; }

while IFS= read -r f; do
  python -c "import ast,sys;ast.parse(open(sys.argv[1]).read())" "$f" 2>/dev/null \
    || { echo "SYNTAX ERROR: $f"; fail=1; }
done < <(find src tests -name '*.py' -not -path '*/__pycache__/*' 2>/dev/null)

for f in jobs/*.sh jobs/providers/*.sh env/*.sh; do
  [[ -f "$f" ]] || continue
  bash -n "$f" 2>/dev/null || { echo "SHELL SYNTAX ERROR: $f"; fail=1; }
done

# The executable bit is not required -- binderforge invokes job scripts through
# `bash` precisely so that a stripped bit cannot cause a Permission denied
# hours into a queue. But it is lost by downloading files one at a time, and
# you want to be able to run them by hand, so restore it here.
restored=0
for f in jobs/[0-9][0-9]_*.sh env/*.sh verify_layout.sh; do
  [[ -f "$f" && ! -x "$f" ]] && { chmod +x "$f" 2>/dev/null && restored=$((restored+1)); }
done
[[ $restored -gt 0 ]] && echo "note: restored the executable bit on $restored file(s)"

# Module-scope `import torch` is permitted only in
# `src/binderforge/design/esmfold2.py`; imports inside functions are
# unrestricted. Only a TOP-LEVEL import counts: the module then stays
# importable on a login node, which is the property this rule protects.
# design/attention.py and design/engine.py both import inside functions.
torchy=$(grep -rl '^import torch\|^from torch' src/binderforge \
          --include='*.py' --exclude-dir=__pycache__ 2>/dev/null || true)
allowed='^src/binderforge/design/esmfold2\.py$'
while IFS= read -r f; do
  [[ -z "$f" ]] && continue
  [[ "$f" =~ $allowed ]] || { echo "TORCH LEAKED into: $f"; fail=1; }
done <<< "$torchy"

if [[ $fail -eq 0 ]]; then echo "layout OK -- safe to pip install -e ."
else echo; echo "Fix the above, then rerun."; exit 1; fi
