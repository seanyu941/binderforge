#!/usr/bin/env bash
# Rebuild the vendored design engine from its pinned upstream baseline.
#
#   scripts/vendor.sh --check   exit 0 iff baseline + patches == shipped file,
#                               byte for byte. Changes nothing.
#   scripts/vendor.sh --apply   write baseline + patches over the shipped file.
#
# vendor/patches/manifest.json is the one place the patch set is enumerated:
# order, purpose, and which patches carry a BINDERFORGE PATCH marker. This
# script reads the order from it and nothing else. See docs/vendoring.md.
set -euo pipefail

mode="${1:-}"
case "$mode" in
  --check|--apply) ;;
  *) echo "usage: $0 --check | --apply" >&2; exit 64 ;;   # EX_USAGE
esac

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
manifest="$repo/vendor/patches/manifest.json"
py="${BINDERFORGE_PYTHON:-python3}"
command -v "$py" >/dev/null 2>&1 || py=python

# One field per line: baseline path, target path, then each patch file in order.
# tr strips the CR a Windows Python puts on every line it prints.
#
# A while-read loop rather than `mapfile`, which is bash 4 and macOS ships
# 3.2 -- this script runs from tests/test_repo_invariants.py, so the whole
# suite would have failed there on the first line it reached.
fields=()
while IFS= read -r line; do
    fields+=("$line")
done < <("$py" - "$manifest" <<'PY' | tr -d '\r'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
print(m["baseline"]["path"]); print(m["target"]["path"])
for p in m["patches"]:
    print(p["file"])
PY
)
baseline="$repo/${fields[0]}"
target_rel="${fields[1]}"
patches=("${fields[@]:2}")

work="$(mktemp -d)"
trap 'rm -rf -- "${work:?}"' EXIT
mkdir -p "$work/$(dirname "$target_rel")"
cp -- "$baseline" "$work/$target_rel"

# git apply works outside a repository; -p1 matches the a/ b/ paths in the
# patches. core.autocrlf is forced off because git applies the user's global
# setting even here, and autocrlf=true (the Git for Windows default) would
# write CRLF and fail the byte comparison on every line. Each patch is
# --checked before it is applied, so one that no longer applies names itself
# instead of leaving a half-patched file behind.
for p in "${patches[@]}"; do
  if ! (cd "$work" && git -c core.autocrlf=false apply -p1 --check "$repo/vendor/patches/$p" 2>/dev/null); then
    echo "vendor: $p does not apply on top of the patches before it" >&2
    exit 65                                               # EX_DATAERR
  fi
  (cd "$work" && git -c core.autocrlf=false apply -p1 "$repo/vendor/patches/$p")
done

if [[ "$mode" == "--apply" ]]; then
  cp -- "$work/$target_rel" "$repo/$target_rel"
  echo "vendor: wrote $target_rel from baseline + ${#patches[@]} patches"
  exit 0
fi

if cmp -s -- "$work/$target_rel" "$repo/$target_rel"; then
  echo "vendor: OK -- $target_rel == baseline + ${#patches[@]} patches, byte for byte"
else
  echo "vendor: $target_rel differs from baseline + ${#patches[@]} patches:" >&2
  diff -u -- "$work/$target_rel" "$repo/$target_rel" | head -40 >&2 || true
  echo "If the change is deliberate, record it as a new patch in" >&2
  echo "vendor/patches/manifest.json -- see docs/vendoring.md." >&2
  exit 1
fi
