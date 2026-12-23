#!/bin/bash
# Build, publish and verify binderforge's container images.
#
#   bash scripts/containers.sh --check            verify the Dockerfiles against the lock
#   bash scripts/containers.sh --digests          re-resolve base digests from the registry
#   bash scripts/containers.sh build <core|design|fold>
#   bash scripts/containers.sh push  <core|design|fold>
#
# --check needs NO container runtime and NO network: it is a static comparison
# of containers/*.Dockerfile against containers/images.lock.json, so CI and
# tests/test_repo_invariants.py can run it anywhere. Everything else needs docker or podman.
#
# The same shape as scripts/vendor.sh: one authoritative record
# (containers/images.lock.json), and a --check that fails if the files drift
# from it.
set -euo pipefail

cd "$(dirname "$0")/.."
LOCK=containers/images.lock.json
die() { echo "[containers] $*" >&2; exit 1; }

# `|| true`: under set -e a failed command substitution in an assignment ends
# the script on the spot, so without it a missing Python exited 1 with no
# message at all, and the die below never ran.
PY=$(command -v python3 || command -v python || true)

[[ -f "$LOCK" ]] || die "missing $LOCK"
[[ -n "$PY" ]] || die "no python3 or python on PATH; the lock is JSON and is read with it"

lock() { "$PY" -c "
import json, sys
d = json.load(open('$LOCK'))
cur = d
for k in sys.argv[1:]:
    cur = cur[k] if isinstance(cur, dict) else cur[int(k)]
print('' if cur is None else cur)
" "$@"; }

images() { "$PY" -c "
import json
print(' '.join(json.load(open('$LOCK'))['images']))
"; }

runtime() {
    local r
    for r in docker podman; do
        command -v "$r" >/dev/null 2>&1 && { echo "$r"; return 0; }
    done
    die "no docker or podman on PATH. --check works without one; build and push do not."
}

# ---------------------------------------------------------------- check ----

check() {
    local fail=0 name dockerfile
    for name in $(images); do
        dockerfile=$(lock images "$name" dockerfile)
        [[ -f "$dockerfile" ]] || { echo "MISSING: $dockerfile (named by $LOCK)"; fail=1; continue; }

        # Every FROM must be pinned. Two forms are allowed, and nothing else:
        #   FROM name:tag@sha256:...     a digest, which must match the lock
        #   FROM ${ARG}                  a base built locally, which the lock
        #                                must describe under built_from
        local from_lines
        from_lines=$(grep -iE '^[[:space:]]*FROM[[:space:]]' "$dockerfile" || true)
        [[ -n "$from_lines" ]] || { echo "NO FROM LINE: $dockerfile"; fail=1; }

        local line ref
        while IFS= read -r line; do
            [[ -n "$line" ]] || continue
            ref=$(echo "$line" | sed -E 's/^[[:space:]]*[Ff][Rr][Oo][Mm][[:space:]]+//; s/[[:space:]]+[Aa][Ss][[:space:]]+.*$//')
            if [[ "$ref" == *'${'* ]]; then
                # A build-arg base. The lock must say what it is built from,
                # or "pinned" is an empty claim.
                local built_commit
                built_commit=$(lock images "$name" base built_from commit 2>/dev/null || true)
                if [[ -z "$built_commit" ]]; then
                    echo "UNPINNED: $dockerfile FROM $ref is a build arg, but $LOCK"
                    echo "  records no images.$name.base.built_from.commit for it"
                    fail=1
                fi
            elif [[ "$ref" == *@sha256:* ]]; then
                local want got
                want=$(lock images "$name" base digest)
                got="sha256:${ref##*@sha256:}"
                if [[ "$got" != "$want" ]]; then
                    echo "DIGEST DRIFT: $dockerfile"
                    echo "  Dockerfile: $got"
                    echo "  $LOCK:      $want"
                    fail=1
                fi
                local want_ref got_ref
                want_ref=$(lock images "$name" base ref)
                got_ref="${ref%@sha256:*}"
                if [[ "$got_ref" != "$want_ref" ]]; then
                    echo "BASE REF DRIFT: $dockerfile names '$got_ref', $LOCK says '$want_ref'"
                    fail=1
                fi
            else
                echo "UNPINNED: $dockerfile has 'FROM $ref' with no @sha256 digest."
                echo "  A tag names a different image every time the publisher rebuilds."
                echo "  Run: bash scripts/containers.sh --digests"
                fail=1
            fi
        done <<< "$from_lines"

        # Every ARG <NAME>=<value> that the lock pins must match the file.
        local keys key want got
        keys=$("$PY" -c "
import json
print(' '.join(json.load(open('$LOCK'))['images']['$name'].get('pins', {})))
")
        for key in $keys; do
            want=$(lock images "$name" pins "$key")
            got=$(sed -nE "s/^[[:space:]]*ARG[[:space:]]+${key}=(.*)$/\1/p" "$dockerfile" | head -1)
            if [[ -z "$got" ]]; then
                echo "PIN NOT IN FILE: $dockerfile has no 'ARG ${key}=', but $LOCK pins it to '$want'"
                fail=1
            elif [[ "$got" != "$want" ]]; then
                echo "PIN DRIFT: $dockerfile ARG ${key}=${got}, $LOCK says '${want}'"
                fail=1
            fi
        done
    done

    # The design image installs the same esm commit the engine was vendored
    # from. If these diverge, the code in the image is not the code the patches
    # were derived against, and nothing else would notice.
    local esm_lock esm_vendor
    esm_lock=$(lock images design pins ESM_COMMIT)
    esm_vendor=$("$PY" -c "
import json
print(json.load(open('vendor/patches/manifest.json'))['upstream']['commit'])
")
    if [[ "$esm_lock" != "$esm_vendor" ]]; then
        echo "ESM COMMIT MISMATCH -- the design image and the vendored engine disagree:"
        echo "  $LOCK images.design.pins.ESM_COMMIT: $esm_lock"
        echo "  vendor/patches/manifest.json upstream.commit: $esm_vendor"
        echo "  See docs/vendoring.md. One of the two is stale."
        fail=1
    fi

    check_no_baked_parameters || fail=1

    (( fail == 0 )) || die "container definitions do not match $LOCK"
    echo "[containers] OK -- Dockerfiles match $LOCK"
}

check_no_baked_parameters() {
    # AF3 model parameters must never enter an image. DeepMind's terms:
    # "You must not publish or share AlphaFold 3 model parameters", and
    # pushing an image publishes everything in it. This is the one check here
    # whose failure is a licence violation rather than a build problem, so it
    # looks for the act (fetching or copying parameters) in every Dockerfile,
    # not only the fold one.
    local fail=0 f hits
    for f in containers/*.Dockerfile; do
        # A COPY/ADD of a parameter bundle, or a download of one. The names are
        # AF3's own: af3.bin / af3.bin.zst, and the directory it unpacks to.
        hits=$(grep -inE '^[[:space:]]*(COPY|ADD)[[:space:]].*(af3\.bin|af3_model|model_para|\.npz|weights/)' "$f" || true)
        if [[ -n "$hits" ]]; then
            echo "BAKED PARAMETERS in $f -- AF3 parameters must not be in an image:"
            echo "$hits"; fail=1
        fi
        hits=$(grep -inE '(curl|wget|gsutil|aws s3|huggingface-cli download).*(af3\.bin|af3_model|model_parameters)' "$f" || true)
        if [[ -n "$hits" ]]; then
            echo "PARAMETER DOWNLOAD in $f -- the parameters are bind-mounted, never fetched at build:"
            echo "$hits"; fail=1
        fi
    done
    return "$fail"
}

# -------------------------------------------------------------- digests ----

digests() {
    # Re-resolve each base tag to the digest the registry serves now, and print
    # what to paste. It does not edit anything: a base bump is a decision, and
    # the commit message has to say why it was taken.
    local name ref
    for name in $(images); do
        ref=$(lock images "$name" base ref)
        [[ -n "$(lock images "$name" base digest)" ]] || {
            echo "$name: built from source, no registry digest -- $(lock images "$name" base built_from repo)@$(lock images "$name" base built_from commit)"
            continue; }
        echo "$name: $ref"
        "$PY" scripts/resolve_digest.py "$ref"
    done
}

# ---------------------------------------------------------- build / push ----

image_tag() {
    local name="$1"
    echo "$(lock registry)/binderforge-${name}:$(git rev-parse --short HEAD)"
}

build() {
    local name="${1:?usage: build <core|design|fold>}"
    local rt; rt=$(runtime)
    local dockerfile; dockerfile=$(lock images "$name" dockerfile)
    [[ -f "$dockerfile" ]] || die "no such image: $name"
    check

    if [[ "$name" == "fold" ]]; then
        build_af3_base "$rt"
    fi

    echo "[containers] building $name with $rt"
    "$rt" build \
        --file "$dockerfile" \
        --tag "$(image_tag "$name")" \
        --tag "binderforge-${name}:latest" \
        --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" \
        --build-arg "BINDERFORGE_GIT_COMMIT=$(git rev-parse HEAD)" \
        .
    echo "[containers] built $(image_tag "$name")"
}

build_af3_base() {
    # AF3 publishes no image, so the fold image's base is built here from the
    # pinned commit of AF3's own repository using AF3's own Dockerfile. The
    # clone is shallow and thrown away; only the image is kept.
    local rt="$1"
    local base; base="binderforge-alphafold3-base:pinned"
    if "$rt" image inspect "$base" >/dev/null 2>&1; then
        echo "[containers] reusing $base (remove it to rebuild)"
        return 0
    fi
    local repo commit tmp
    repo=$(lock images fold base built_from repo)
    commit=$(lock images fold base built_from commit)
    tmp=$(mktemp -d)
    # shellcheck disable=SC2064  # expand tmp now, not at trap time
    trap "rm -rf '$tmp'" RETURN
    echo "[containers] cloning $repo at $commit"
    git -c advice.detachedHead=false clone --quiet "$repo" "$tmp/alphafold3"
    git -C "$tmp/alphafold3" -c advice.detachedHead=false checkout --quiet "$commit"
    echo "[containers] building $base from AlphaFold 3's own docker/Dockerfile"
    "$rt" build --file "$tmp/alphafold3/$(lock images fold base built_from dockerfile)" \
        --tag "$base" "$tmp/alphafold3"
}

push() {
    local name="${1:?usage: push <core|design|fold>}"
    local rt; rt=$(runtime)
    [[ "$(lock images "$name" published)" == "True" ]] \
        || die "images.$name.published is false in $LOCK. Set it deliberately, in a commit that says why."
    local tag; tag=$(image_tag "$name")
    "$rt" push "$tag"
    echo "[containers] pushed $tag"
    "$rt" image inspect "$tag" --format '{{index .RepoDigests 0}}' 2>/dev/null \
        || echo "[containers] record the published digest in $LOCK"
}

# ------------------------------------------------------------------ main ----

case "${1:---check}" in
    --check|check) check ;;
    --digests)     digests ;;
    build)         shift; build "$@" ;;
    push)          shift; push "$@" ;;
    -h|--help)     sed -n '2,12p' "$0" ;;
    *)             die "unknown argument: $1 (try --help)" ;;
esac
